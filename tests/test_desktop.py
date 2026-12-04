"""The desktop interface's backend half.

Run:  .venv\\Scripts\\python.exe -m pytest tests/test_desktop.py

Covers the trigger, the state derivation, the view model's event handling and the
approval bridge -- everything except the QML, which is checked separately by loading
it (``test_desktop_qml.py``).

No window is created here. These run headless in the default suite.
"""

from __future__ import annotations

import asyncio

import pytest

from jarvis.providers.wake.manual import HybridTrigger, ManualTrigger
from jarvis.runtime import events as E
from jarvis.ui.desktop.state import STATUS_TEXT, AssistantState, next_state

pytest.importorskip("PySide6", reason="the desktop extra is not installed")

from jarvis.core.permissions.risk import ActionRequest, RiskLevel
from jarvis.ui.desktop.approver import GuiApprover
from jarvis.ui.desktop.view_model import JarvisViewModel


async def _empty_frames():
    """An audio stream that yields nothing, for triggers that ignore audio."""
    return
    yield  # pragma: no cover - makes this an async generator


# --- the manual trigger ----------------------------------------------------


async def test_manual_trigger_waits_until_asked() -> None:
    trigger = ManualTrigger()
    task = asyncio.create_task(trigger.wait(_empty_frames()))
    await asyncio.sleep(0)

    assert not task.done(), "the trigger must not fire on its own"

    trigger.request()
    info = await asyncio.wait_for(task, timeout=1.0)

    assert info.source == "manual"


async def test_manual_trigger_rearms_after_firing() -> None:
    """A second turn must need a second click, not inherit the first one."""
    trigger = ManualTrigger()
    trigger.request()
    await asyncio.wait_for(trigger.wait(_empty_frames()), timeout=1.0)

    task = asyncio.create_task(trigger.wait(_empty_frames()))
    await asyncio.sleep(0)
    assert not task.done()
    task.cancel()


async def test_repeated_requests_coalesce() -> None:
    trigger = ManualTrigger()
    trigger.request()
    trigger.request()
    await asyncio.wait_for(trigger.wait(_empty_frames()), timeout=1.0)

    task = asyncio.create_task(trigger.wait(_empty_frames()))
    await asyncio.sleep(0)
    assert not task.done(), "two clicks must not queue two turns"
    task.cancel()


async def test_hybrid_ignores_audio_when_the_wake_word_is_off() -> None:
    """With the wake word off, an idle assistant should not be reading the microphone."""
    manual = ManualTrigger()
    consumed = 0

    async def counting_frames():
        nonlocal consumed
        for _ in range(5):
            consumed += 1
            yield object()

    hybrid = HybridTrigger(manual, wake=None, wake_enabled=False)
    manual.request()
    await asyncio.wait_for(hybrid.wait(counting_frames()), timeout=1.0)

    assert consumed == 0


async def test_hybrid_fires_on_the_wake_word() -> None:
    class FakeWake:
        name = "fake"
        model_name = "hey_jarvis"

        def is_available(self) -> bool:
            return True

        def reset(self) -> None:
            return None

        def score_frame(self, frame: object) -> float | None:
            return 0.91 if frame == "wake" else None

    async def frames():
        for item in ("quiet", "quiet", "wake", "quiet"):
            yield item

    hybrid = HybridTrigger(ManualTrigger(), FakeWake(), wake_enabled=True)
    info = await asyncio.wait_for(hybrid.wait(frames()), timeout=1.0)

    assert info.source == "wakeword"
    assert info.score == pytest.approx(0.91)


async def test_a_broken_wake_detector_disables_itself_rather_than_the_assistant() -> None:
    class ExplodingWake:
        name = "exploding"
        model_name = "hey_jarvis"

        def is_available(self) -> bool:
            return True

        def reset(self) -> None:
            return None

        def score_frame(self, frame: object) -> float | None:
            raise RuntimeError("the model is not there")

    async def frames():
        for _ in range(3):
            yield object()
            await asyncio.sleep(0)

    manual = ManualTrigger()
    hybrid = HybridTrigger(manual, ExplodingWake(), wake_enabled=True)

    # Let it chew through the frames first, so the detector actually gets called and
    # has the chance to fail, and only then press the button.
    task = asyncio.create_task(hybrid.wait(frames()))
    await asyncio.sleep(0.05)
    assert hybrid.wake_enabled is False, "the broken detector should switch itself off"

    manual.request()
    info = await asyncio.wait_for(task, timeout=1.0)

    assert info.source == "manual", "the button must still work"


# --- state derivation ------------------------------------------------------


@pytest.mark.parametrize(
    ("event", "expected"),
    [
        (E.ListeningStarted(), AssistantState.LISTENING),
        (E.TranscriptionStarted(duration_s=1.0), AssistantState.TRANSCRIBING),
        (E.AgentThinking(iteration=1), AssistantState.THINKING),
        (E.ToolCallRequested(call_id="1", tool="t", arguments={}), AssistantState.TOOL),
        (E.SpeechStarted(text="hi"), AssistantState.SPEAKING),
        (E.TurnCompleted(reason="answered"), AssistantState.IDLE),
        (E.TurnFailed(stage="agent", error="x"), AssistantState.ERROR),
        (
            E.TaskRecoveryStarted(task_id="t", step_id="s1", ordinal=1, total=1),
            AssistantState.THINKING,
        ),
        (
            E.TaskStepVerifying(task_id="t", step_id="s1", ordinal=1, total=1),
            AssistantState.THINKING,
        ),
        (E.TurnAcknowledged(text="On it.", route="planned_task"), AssistantState.THINKING),
    ],
)
def test_events_map_to_states(event: E.Event, expected: AssistantState) -> None:
    assert next_state(event, AssistantState.IDLE) is expected


def test_a_finished_tool_returns_to_thinking_not_idle() -> None:
    """Otherwise the 'working' state sticks after the tool has already returned."""
    state = next_state(
        E.ToolCallCompleted(call_id="1", tool="t", ok=True, latency_s=0.1, preview=""),
        AssistantState.TOOL,
    )
    assert state is AssistantState.THINKING


def test_an_error_survives_until_the_turn_ends() -> None:
    """A late event from a failed turn must not quietly clear the error."""
    after_speech = next_state(E.SpeechStarted(text="sorry"), AssistantState.ERROR)
    assert after_speech is AssistantState.ERROR

    after_end = next_state(E.TurnCompleted(reason="failed"), AssistantState.ERROR)
    assert after_end is AssistantState.IDLE


def test_content_events_do_not_change_the_state() -> None:
    state = next_state(E.TranscriptReady(text="hello", latency_s=1.0), AssistantState.THINKING)
    assert state is AssistantState.THINKING


def test_every_state_has_status_text() -> None:
    for state in AssistantState:
        assert STATUS_TEXT[state], f"{state} has no status line"


# --- the view model --------------------------------------------------------


@pytest.fixture
def view_model(bus):
    manual = ManualTrigger()
    return JarvisViewModel(bus, manual, HybridTrigger(manual)), manual


async def test_the_view_model_follows_the_bus(bus, view_model) -> None:
    """The interface is a subscriber -- it must react to real published events."""
    vm, _manual = view_model

    await bus.publish(E.ListeningStarted())
    assert vm.state == "listening"

    await bus.publish(E.AgentThinking(iteration=1))
    assert vm.state == "thinking"
    assert vm.status == "Thinking"

    await bus.publish(E.TurnCompleted(reason="answered"))
    assert vm.state == "idle"


async def test_transcript_collects_both_sides(bus, view_model) -> None:
    vm, _manual = view_model
    assert vm.hasHistory is False

    await bus.publish(E.TranscriptReady(text="what time is it", latency_s=1.0))
    await bus.publish(E.AgentReplyReady(text="Half past nine.", latency_s=1.0, iterations=1))

    assert vm.hasHistory is True
    assert vm.transcript.rowCount() == 2


async def test_an_empty_transcript_is_not_recorded(bus, view_model) -> None:
    """Whisper returning nothing should not put a blank line in the conversation."""
    vm, _manual = view_model
    await bus.publish(E.TranscriptReady(text="   ", latency_s=1.0))
    assert vm.transcript.rowCount() == 0


async def test_tool_activity_is_shown_then_cleared(bus, view_model) -> None:
    vm, _manual = view_model

    await bus.publish(E.ToolCallRequested(call_id="1", tool="get_time", arguments={}))
    # The HUD names the faculty, not the function the model called. "get_time" belongs
    # in the audit log, which is where it still goes.
    assert vm.activity == "CHRONOMETER"
    assert "get_time" not in vm.activity
    assert vm.subsystem == "CHRONOMETER"

    await bus.publish(
        E.ToolCallCompleted(call_id="1", tool="get_time", ok=True, latency_s=0.1, preview="")
    )
    assert vm.activity == ""
    assert vm.subsystem == "", "a finished tool must stop claiming to be working"


async def test_a_failed_tool_says_so(bus, view_model) -> None:
    vm, _manual = view_model
    await bus.publish(
        E.ToolCallCompleted(call_id="1", tool="forget", ok=False, latency_s=0.1, preview="")
    )
    assert vm.activity == "MEMORY CORE fault"


def test_the_microphone_button_asks_the_trigger(view_model) -> None:
    vm, manual = view_model
    vm.startListening()
    assert manual.pending is True


async def test_the_microphone_button_is_ignored_mid_turn(bus, view_model) -> None:
    """Clicking again while it is already thinking must not queue a second turn."""
    vm, manual = view_model
    await bus.publish(E.AgentThinking(iteration=1))

    vm.startListening()

    assert manual.pending is False


async def test_the_button_works_again_after_an_error(bus, view_model) -> None:
    vm, manual = view_model
    await bus.publish(E.TurnFailed(stage="agent", error="nope"))

    vm.startListening()

    assert manual.pending is True, "an error must not leave the interface unusable"


def test_cancel_pulls_the_pipeline_handle(view_model) -> None:
    """The interface must not implement cancellation, only request it."""
    vm, _manual = view_model
    called = False

    def cancel() -> bool:
        nonlocal called
        called = True
        return True

    vm.cancel_requested = cancel
    vm.cancel()

    assert called is True


class _FakeDetector:
    name = "fake-wake"

    def is_available(self) -> bool:
        return True

    def reset(self) -> None:
        pass

    def score_frame(self, frame) -> float | None:
        return None


def test_the_wake_toggle_flips_the_trigger(bus) -> None:
    manual = ManualTrigger()
    vm = JarvisViewModel(bus, manual, HybridTrigger(manual, _FakeDetector()))
    assert vm.wakeAvailable is True
    assert vm.wakeEnabled is False
    vm.setWakeEnabled(True)
    assert vm.wakeEnabled is True
    vm.setWakeEnabled(False)
    assert vm.wakeEnabled is False


def test_the_wake_toggle_refuses_without_a_detector(view_model) -> None:
    """"WAKE ARMED" with no detector behind it would be a claim nothing backs."""
    vm, _manual = view_model
    assert vm.wakeAvailable is False
    vm.setWakeEnabled(True)
    assert vm.wakeEnabled is False
    assert "unavailable" in vm.activity.lower()


async def test_the_transcript_is_bounded(bus, view_model) -> None:
    """A display buffer, not storage -- the real history is in SQLite."""
    vm, _manual = view_model
    for i in range(260):
        await bus.publish(E.AgentReplyReady(text=f"line {i}", latency_s=0.1, iterations=1))

    assert vm.transcript.rowCount() <= 200


# --- the approval bridge ---------------------------------------------------


def _request() -> ActionRequest:
    return ActionRequest(
        tool="forget", arguments={"key": "x"}, risk=RiskLevel.CONFIRM, summary="delete a fact"
    )


async def test_approval_waits_for_the_dialog() -> None:
    approver = GuiApprover(timeout_s=5.0)
    asked: list[tuple[str, str, str]] = []
    approver.approvalRequested.connect(lambda *args: asked.append(args))

    task = asyncio.create_task(approver.approve(_request()))
    await asyncio.sleep(0)

    assert asked, "the dialog should have been raised"
    approver.respond(True)
    allowed, _reason = await asyncio.wait_for(task, timeout=1.0)

    assert allowed is True


async def test_declining_is_a_denial() -> None:
    approver = GuiApprover(timeout_s=5.0)
    task = asyncio.create_task(approver.approve(_request()))
    await asyncio.sleep(0)

    approver.respond(False)
    allowed, _reason = await asyncio.wait_for(task, timeout=1.0)

    assert allowed is False


async def test_no_answer_denies() -> None:
    """Absence of a yes is a no -- the same rule the console approver follows."""
    approver = GuiApprover(timeout_s=0.05)
    allowed, reason = await approver.approve(_request())

    assert allowed is False
    assert "no answer" in reason


async def test_a_second_prompt_is_refused_rather_than_confused() -> None:
    """Two open dialogs would mean one answer resolving the other's question."""
    approver = GuiApprover(timeout_s=5.0)
    first = asyncio.create_task(approver.approve(_request()))
    await asyncio.sleep(0)

    allowed, reason = await approver.approve(_request())
    assert allowed is False
    assert "already" in reason

    approver.respond(True)
    assert (await first)[0] is True


# --- the HUD's own readouts ------------------------------------------------


def test_unknown_tools_still_get_a_readable_label() -> None:
    """A tool with no mapping must not put a raw snake_case name on the HUD."""
    from jarvis.ui.desktop.view_model import subsystem_for

    assert subsystem_for("get_time") == "CHRONOMETER"
    assert subsystem_for("classroom_list_coursework") == "CLASSROOM LIST COURSEWORK"


async def test_the_activity_feed_records_a_turn(bus, view_model) -> None:
    """The feed is what the ACTIVITY panel shows, and it must fill from real events."""
    vm, _manual = view_model
    assert vm.hasActivity is False

    await bus.publish(E.ListeningStarted())
    await bus.publish(E.ToolCallRequested(call_id="1", tool="recall", arguments={}))

    assert vm.hasActivity is True, "the panel is bound to this; a method call never updates"
    assert vm.feed.rowCount() == 2


async def test_recovery_and_verifying_appear_on_the_activity_feed(bus, view_model) -> None:
    """Phase 8F: the two new lifecycle events must reach the HUD, not just the bus."""
    vm, _manual = view_model

    await bus.publish(E.TaskRecoveryStarted(task_id="t", step_id="s1", ordinal=1, total=2))
    await bus.publish(E.TaskStepVerifying(task_id="t", step_id="s1", ordinal=1, total=2))

    assert vm.feed.rowCount() == 2
    assert vm.state == "thinking"


async def test_turn_acknowledged_appears_in_the_transcript(bus, view_model) -> None:
    """The deterministic acknowledgement is shown as JARVIS speaking, like any reply."""
    vm, _manual = view_model

    await bus.publish(E.TurnAcknowledged(text="On it -- I'll take a look.", route="planned_task"))

    assert vm.transcript.rowCount() == 1


def test_the_clock_is_populated_at_construction(view_model) -> None:
    """The header would otherwise show two empty strings until the first tick."""
    vm, _manual = view_model
    assert vm.clock
    assert vm.date
