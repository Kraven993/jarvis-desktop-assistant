"""The desktop interface's demo-readiness fixes, each pinned by the bug it came from.

    .venv\\Scripts\\python.exe -m pytest tests/test_desktop_demo_readiness.py -q

Found by driving the real window on 2026-12-02:

* the wake word, switched on mid-session, stayed deaf until the next button press;
* a failed turn left the interface on "Thinking" with every control refusing a new turn;
* pressing SPEAK while JARVIS was talking did nothing;
* Whisper's own VAD discarded speech heard from across a room;
* there was no way to type a request at all.

Plus the offline demonstration model, which must never claim what did not happen.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from typing import Any

import pytest

from jarvis.config.settings import Settings
from jarvis.core.agent.context import ContextBuilder
from jarvis.core.agent.loop import AgentLoop
from jarvis.core.audit.log import AuditLog
from jarvis.memory.working import WorkingMemory
from jarvis.providers.llm.demo import DEMO_FOLDER, OfflineDemoLLM
from jarvis.providers.llm.protocol import LLMResponse, Message
from jarvis.providers.llm.scripted import ScriptedLLM
from jarvis.providers.stt.scripted import ScriptedSTT
from jarvis.providers.tts.null import NullTTS
from jarvis.providers.wake.manual import HybridTrigger, ManualTrigger
from jarvis.providers.wake.protocol import TriggerInfo
from jarvis.runtime import events as E
from jarvis.runtime.bus import EventBus
from jarvis.runtime.errors import AudioError
from jarvis.tools.registry import ToolRegistry
from jarvis.ui.desktop.state import AssistantState, next_state
from tests.conftest import EventRecorder, make_executor

# --- typed requests ------------------------------------------------------------------


async def test_a_typed_request_is_a_trigger_carrying_its_text() -> None:
    manual = ManualTrigger()
    manual.request("  what time is it  ")
    info = await manual.wait(_no_frames())
    assert info == TriggerInfo(source="typed", text="what time is it")
    assert manual.pending is False


async def test_a_button_press_is_still_a_plain_manual_trigger() -> None:
    manual = ManualTrigger()
    manual.request()
    assert await manual.wait(_no_frames()) == TriggerInfo(source="manual")


def test_a_typed_trigger_goes_straight_to_thinking() -> None:
    """Nothing is listened for, so the core must not show "Listening"."""
    state = next_state(E.TriggerFired(source="typed"), AssistantState.IDLE)
    assert state is AssistantState.THINKING
    assert next_state(E.TriggerFired(source="manual"), AssistantState.IDLE) is (
        AssistantState.LISTENING
    )


# --- the wake word, switched at runtime -------------------------------------------------


class _Detector:
    """Fires on the n-th frame it is shown."""

    name = "fake-wake"

    def __init__(self, fire_on: int = 2) -> None:
        self.seen = 0
        self._fire_on = fire_on

    def is_available(self) -> bool:
        return True

    def reset(self) -> None:
        pass

    def score_frame(self, frame: Any) -> float | None:
        self.seen += 1
        return 0.9 if self.seen >= self._fire_on else None


async def _endless_frames() -> AsyncIterator[Any]:
    while True:
        await asyncio.sleep(0.005)
        yield b"frame"


async def _no_frames() -> AsyncIterator[Any]:
    for _ in ():
        yield _


async def test_switching_the_wake_word_on_takes_effect_while_waiting() -> None:
    """It used to wait on the button alone until something else started a turn."""
    detector = _Detector()
    hybrid = HybridTrigger(ManualTrigger(), detector, wake_enabled=False)
    waiting = asyncio.create_task(hybrid.wait(_endless_frames()))
    await asyncio.sleep(0.05)
    assert detector.seen == 0, "with the wake word off, no audio is consumed"

    hybrid.wake_enabled = True
    info = await asyncio.wait_for(waiting, timeout=2)
    assert info.source == "wakeword" and detector.seen >= 2


async def test_switching_the_wake_word_off_returns_to_the_quiet_wait() -> None:
    detector = _Detector(fire_on=10_000)
    manual = ManualTrigger()
    hybrid = HybridTrigger(manual, detector, wake_enabled=True)
    waiting = asyncio.create_task(hybrid.wait(_endless_frames()))
    await asyncio.sleep(0.05)
    assert detector.seen > 0

    hybrid.wake_enabled = False
    await asyncio.sleep(0.05)
    seen = detector.seen
    await asyncio.sleep(0.05)
    assert detector.seen == seen, "switched off, it must stop scoring audio"

    manual.request("hello")
    info = await asyncio.wait_for(waiting, timeout=2)
    assert info == TriggerInfo(source="typed", text="hello")


async def test_a_typed_request_is_noticed_while_the_wake_word_listens() -> None:
    manual = ManualTrigger()
    hybrid = HybridTrigger(manual, _Detector(fire_on=10_000), wake_enabled=True)
    waiting = asyncio.create_task(hybrid.wait(_endless_frames()))
    await asyncio.sleep(0.03)
    manual.request("status report")
    info = await asyncio.wait_for(waiting, timeout=2)
    assert info.text == "status report"


def test_the_wake_word_cannot_be_armed_without_a_detector() -> None:
    hybrid = HybridTrigger(ManualTrigger(), None)
    hybrid.wake_enabled = True
    assert hybrid.wake_enabled is False and hybrid.wake_available is False


# --- the pipeline ----------------------------------------------------------------------


class _Capture:
    sample_rate = 16000
    frame_size = 1280

    def start(self) -> None: ...

    def stop(self) -> None: ...

    def drain(self) -> None: ...

    async def frames(self) -> AsyncIterator[Any]:
        for _ in ():
            yield _


class _ScriptTrigger:
    """Fires the given infos in order, then ends the loop as a vanished device would."""

    name = "script"

    def __init__(self, *infos: TriggerInfo) -> None:
        self._infos = list(infos)

    def is_available(self) -> bool:
        return True

    def reset(self) -> None: ...

    async def wait(self, frames: AsyncIterator[Any]) -> TriggerInfo:
        if not self._infos:
            raise AudioError("end of the scripted session")
        return self._infos.pop(0)


def _pipeline(
    settings: Settings, audit: AuditLog, bus: EventBus, trigger: Any, llm: Any,
    stt: Any, tts: NullTTS,
) -> Any:
    from jarvis.voice.pipeline import VoicePipeline

    registry = ToolRegistry()
    agent = AgentLoop(
        llm=llm,
        registry=registry,
        executor=make_executor(registry, audit, settings, bus=bus),
        context_builder=ContextBuilder(WorkingMemory(3000)),
        settings=settings,
        bus=bus,
    )
    return VoicePipeline(
        capture=_Capture(),  # type: ignore[arg-type]
        trigger=trigger,
        stt=stt,
        tts=tts,
        agent=agent,
        settings=settings,
        bus=bus,
    )


async def test_a_typed_turn_skips_the_microphone_but_is_answered_aloud(
    settings: Settings, audit: AuditLog, bus: EventBus
) -> None:
    recorder = EventRecorder().attach(bus)
    stt = ScriptedSTT([])  # would fail if consulted
    tts = NullTTS(echo=False)
    pipeline = _pipeline(
        settings, audit, bus, _ScriptTrigger(TriggerInfo(source="typed", text="hello")),
        ScriptedLLM([LLMResponse(text="Good evening.")]), stt, tts,
    )
    await pipeline.run_once("s1")

    assert [e.text for e in recorder.of_type(E.TranscriptReady)] == ["hello"]  # type: ignore[attr-defined]
    assert recorder.of_type(E.ListeningStarted) == [] and recorder.of_type(
        E.TranscriptionStarted
    ) == []
    assert tts.spoken == ["Good evening."]
    assert recorder.of_type(E.TurnCompleted)[-1].reason == "answered"  # type: ignore[attr-defined]


async def test_a_failed_turn_ends_idle_not_stuck_thinking(
    settings: Settings, audit: AuditLog, bus: EventBus
) -> None:
    """The apology used to be spoken after TurnCompleted, leaving the interface busy."""
    from jarvis.runtime.errors import ProviderError

    recorder = EventRecorder().attach(bus)
    tts = NullTTS(echo=False)
    pipeline = _pipeline(
        settings, audit, bus, _ScriptTrigger(TriggerInfo(source="typed", text="hi")),
        ScriptedLLM([]), ScriptedSTT([]), tts,
    )

    async def unreachable(text: str, session_id: str) -> Any:
        raise ProviderError("tried 1 model(s) and none could answer")

    pipeline._agent.run = unreachable  # the live failure: the turn itself raises
    with pytest.raises(AudioError):
        await pipeline.run_forever("s1")

    names = [type(e).__name__ for e in recorder.events]
    assert names.index("TurnFailed") < names.index("SpeechStarted") < names.index(
        "TurnCompleted"
    ), names
    assert tts.spoken and "wrong" in tts.spoken[0]

    state = AssistantState.IDLE
    for event in recorder.events:
        state = next_state(event, state)
    assert state is AssistantState.IDLE, "the interface must be usable again"


# --- the view model ----------------------------------------------------------------------


def test_speaking_is_interrupted_by_a_new_request(bus: EventBus) -> None:
    from jarvis.ui.desktop.view_model import JarvisViewModel

    manual = ManualTrigger()
    vm = JarvisViewModel(bus, manual, HybridTrigger(manual))
    cancelled: list[bool] = []
    vm.cancel_requested = lambda: (cancelled.append(True), True)[1]
    vm._state = AssistantState.SPEAKING

    vm.startListening()
    assert cancelled == [True] and manual.pending


def test_a_request_while_working_is_refused_with_a_reason(bus: EventBus) -> None:
    from jarvis.ui.desktop.view_model import JarvisViewModel

    manual = ManualTrigger()
    vm = JarvisViewModel(bus, manual, HybridTrigger(manual))
    vm.cancel_requested = lambda: True
    vm._state = AssistantState.THINKING

    vm.submitText("another thing")
    assert manual.pending is False
    assert "busy" in vm.activity.lower()


def test_typed_text_reaches_the_trigger(bus: EventBus) -> None:
    from jarvis.ui.desktop.view_model import JarvisViewModel

    manual = ManualTrigger()
    vm = JarvisViewModel(bus, manual, HybridTrigger(manual))
    vm.submitText("   ")
    assert manual.pending is False
    vm.submitText("what is the date")
    assert manual.take() == TriggerInfo(source="typed", text="what is the date")


def test_the_runtime_readout_marks_simulation(bus: EventBus) -> None:
    from jarvis.ui.desktop.view_model import JarvisViewModel

    manual = ManualTrigger()
    vm = JarvisViewModel(bus, manual, HybridTrigger(manual))
    vm.describe_runtime("OFFLINE DEMO · SIMULATED REASONING", True, "GOOGLE · OFF")
    assert vm.simulated is True and vm.modeLabel.startswith("OFFLINE DEMO")


# --- the offline demonstration model --------------------------------------------------------


_TOOLS = [
    {"name": n}
    for n in ("get_time", "system_info", "remember", "recall", "create_file", "list_directory",
              "classroom_list_courses", "gmail_search")
]


async def _ask(text: str) -> LLMResponse:
    return await OfflineDemoLLM().complete([Message(role="user", content=text)], _TOOLS)


@pytest.mark.parametrize(
    ("said", "tool"),
    [
        ("What time is it?", "get_time"),
        ("How much memory is free on this computer?", "system_info"),
        ("Remember that the demo is on Friday", "remember"),
        ("What do you remember about the demo?", "recall"),
        ("Create a note saying the demo works", "create_file"),
        ("Show my notes", "list_directory"),
    ],
)
async def test_the_demo_model_calls_real_local_tools(said: str, tool: str) -> None:
    response = await _ask(said)
    assert [c.name for c in response.tool_calls] == [tool]


async def test_the_demo_model_only_writes_into_its_own_folder() -> None:
    (call,) = (await _ask("create a note saying hello")).tool_calls
    assert call.arguments["path"].startswith(f"{DEMO_FOLDER}/note-")
    assert "hello" in call.arguments["content"]


@pytest.mark.parametrize(
    "said",
    ["Show my Google Classroom assignments", "Check my email", "Submit my assignment"],
)
async def test_the_demo_model_never_touches_google(said: str) -> None:
    response = await _ask(said)
    assert response.tool_calls == ()
    assert "not reachable" in response.text and "won't pretend" in response.text


async def test_the_demo_model_admits_what_it_cannot_do() -> None:
    response = await _ask("Write me a poem about the sea")
    assert response.tool_calls == () and "language model" in response.text


async def test_a_declined_action_is_reported_as_declined_not_done() -> None:
    messages = [
        Message(role="user", content="create a note saying hi"),
        Message(
            role="tool",
            tool_name="create_file",
            content="Permission to run create_file was refused (declined in the interface). "
            "Do not retry this call.",
        ),
    ]
    text = (await OfflineDemoLLM().complete(messages, _TOOLS)).text
    assert "declined" in text and "saved" not in text.lower()
    assert "retry" not in text.lower(), "guidance meant for a model is not read out"


async def test_only_a_created_file_is_reported_as_saved() -> None:
    messages = [
        Message(role="user", content="create a note saying hi"),
        Message(role="tool", tool_name="create_file",
                content="Created documents/jarvis-demo/note-1.md (40 characters)."),
    ]
    assert (await OfflineDemoLLM().complete(messages, _TOOLS)).text.startswith("Note saved.")


async def test_the_demo_script_runs_end_to_end_on_the_real_stack(
    settings: Settings, tmp_path: Any
) -> None:
    """docs/desktop-demo.md, steps 3-6, through the real application: agent, executor,
    permission broker, memory and tools -- with the offline model, in a throwaway home."""
    from jarvis.app import build_application
    from jarvis.core.permissions.approvers import QueuedApprover

    documents = tmp_path / "Documents"
    documents.mkdir()
    settings.filesystem.roots = {"documents": documents}
    settings.filesystem.include_project_root = False
    settings.google.enabled = False
    settings.planner.enabled = False
    # The note is declined once, then allowed -- exactly as in the script.
    app = build_application(
        settings, llm=OfflineDemoLLM(), approver=QueuedApprover([False, True, True, True])
    )
    try:
        async def say(text: str) -> str:
            return (await app.agent.run(text, "demo-session")).text

        assert (await say("How much memory is free?")).startswith("System probe: Memory")
        await say("Remember that the staff demo is today")
        assert "staff demo is today" in await say("What do you remember about the demo?")

        declined = await say("Create a note saying the demo works")
        assert "declined" in declined and not list((documents).rglob("*.md"))
        saved = await say("Create a note saying the demo works")
        assert saved.startswith("Note saved.")
        (note,) = (documents / "jarvis-demo").glob("note-*.md")
        assert "the demo works" in note.read_text(encoding="utf-8")

        google = await say("Show my Google Classroom assignments")
        assert "not reachable" in google
    finally:
        app.close()


# --- speech recognition across a room ------------------------------------------------------


class _Segment:
    def __init__(self, text: str, no_speech: float = 0.1, logprob: float = -0.3) -> None:
        self.text = text
        self.no_speech_prob = no_speech
        self.avg_logprob = logprob


class _Info:
    language = "en"
    duration = 2.0


class _Engine:
    """VAD on: hears nothing (as measured with speaker audio). VAD off: the given segments."""

    def __init__(self, without_vad: list[_Segment]) -> None:
        self._without_vad = without_vad
        self.calls: list[bool] = []

    def transcribe(self, audio: Any, **kwargs: Any) -> tuple[list[_Segment], _Info]:
        self.calls.append(kwargs["vad_filter"])
        return ([] if kwargs["vad_filter"] else self._without_vad), _Info()


def _whisper(engine: _Engine) -> Any:
    from jarvis.providers.stt.faster_whisper import FasterWhisperSTT

    stt = FasterWhisperSTT.__new__(FasterWhisperSTT)
    stt._engine = engine  # type: ignore[attr-defined]
    stt._beam_size = 1  # type: ignore[attr-defined]
    return stt


async def test_speech_the_vad_discards_is_recovered() -> None:
    import numpy as np

    engine = _Engine([_Segment(" What is the date today?")])
    transcript = await _whisper(engine).transcribe(np.zeros(16000, dtype=np.float32))
    assert transcript.text == "What is the date today?"
    assert engine.calls == [True, False]


async def test_the_recovery_pass_does_not_invent_words() -> None:
    import numpy as np

    engine = _Engine([_Segment(" Thank you.", no_speech=0.9), _Segment(" you", logprob=-1.6)])
    transcript = await _whisper(engine).transcribe(np.zeros(16000, dtype=np.float32))
    assert transcript.text == ""
