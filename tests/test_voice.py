"""Endpointing and the voice pipeline.

Run:  .venv\\Scripts\\python.exe -m pytest tests/test_voice.py

The pipeline is exercised against a fake microphone and scripted speech, so a full
voice turn -- trigger, record, transcribe, think, speak -- is tested without any audio
hardware. What is *not* tested here is whether the real endpointer thresholds suit your
room; that is what `jarvis listen` is for.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

import pytest

from jarvis.config.settings import Settings
from jarvis.core.agent.context import ContextBuilder
from jarvis.core.agent.loop import AgentLoop
from jarvis.core.audit.log import AuditLog
from jarvis.memory.working import WorkingMemory
from jarvis.providers.llm.protocol import LLMResponse
from jarvis.providers.llm.scripted import ScriptedLLM
from jarvis.providers.stt.scripted import ScriptedSTT
from jarvis.providers.tts.null import NullTTS
from jarvis.providers.wake.protocol import TriggerInfo
from jarvis.runtime.bus import EventBus
from jarvis.runtime.events import ListeningStopped, TranscriptReady, TriggerFired
from jarvis.tools.registry import ToolRegistry
from jarvis.voice.vad import EndpointerConfig, EndpointState, EnergyEndpointer
from tests.conftest import EventRecorder, make_executor

np = pytest.importorskip("numpy", reason="the voice stack needs numpy")

SAMPLE_RATE = 16000
FRAME = 1280


def _frame(amplitude: int) -> Any:
    """One frame of steady tone at the given amplitude. Deterministic on purpose."""
    return np.full(FRAME, amplitude, dtype=np.int16)


def _config(**overrides: Any) -> EndpointerConfig:
    defaults: dict[str, Any] = {
        "sample_rate": SAMPLE_RATE,
        "frame_size": FRAME,
        "calibration_frames": 2,
        "trailing_silence_s": 0.16,  # two frames
        "min_speech_s": 0.08,  # one frame
        "max_utterance_s": 2.0,
        "initial_silence_timeout_s": 0.8,
    }
    defaults.update(overrides)
    return EndpointerConfig(**defaults)


# --- endpointer ------------------------------------------------------------


def test_calibration_happens_before_any_judgement() -> None:
    endpointer = EnergyEndpointer(_config())
    assert endpointer.feed(_frame(10)) is EndpointState.CALIBRATING
    assert endpointer.feed(_frame(10)) is EndpointState.WAITING


def test_threshold_adapts_to_a_noisy_room() -> None:
    """A fixed threshold is right in exactly one room. This is the reason for calibrating."""
    quiet = EnergyEndpointer(_config(absolute_floor_rms=1.0))
    for _ in range(2):
        quiet.feed(_frame(10))

    noisy = EnergyEndpointer(_config(absolute_floor_rms=1.0))
    for _ in range(2):
        noisy.feed(_frame(1000))

    assert noisy.threshold > quiet.threshold


def test_speech_then_silence_ends_the_utterance() -> None:
    endpointer = EnergyEndpointer(_config(absolute_floor_rms=100.0))
    for _ in range(2):
        endpointer.feed(_frame(10))  # calibrate

    assert endpointer.feed(_frame(8000)) is EndpointState.SPEAKING
    assert endpointer.feed(_frame(8000)) is EndpointState.SPEAKING
    endpointer.feed(_frame(5))
    assert endpointer.feed(_frame(5)) is EndpointState.DONE


def test_silence_after_the_trigger_aborts() -> None:
    """Saying nothing after 'hey Jarvis' means you changed your mind."""
    endpointer = EnergyEndpointer(_config(absolute_floor_rms=100.0))
    states = [endpointer.feed(_frame(5)) for _ in range(20)]
    assert EndpointState.ABORTED in states


def test_a_cough_is_not_a_command() -> None:
    """One loud frame followed by silence is a chair, not an instruction."""
    endpointer = EnergyEndpointer(_config(absolute_floor_rms=100.0, min_speech_s=0.5))
    for _ in range(2):
        endpointer.feed(_frame(10))

    endpointer.feed(_frame(9000))
    endpointer.feed(_frame(5))
    state = endpointer.feed(_frame(5))

    assert state is EndpointState.WAITING, "too-short speech should be discarded, not transcribed"


def test_a_stuck_microphone_times_out() -> None:
    endpointer = EnergyEndpointer(_config(absolute_floor_rms=100.0, max_utterance_s=0.5))
    for _ in range(2):
        endpointer.feed(_frame(10))

    states = [endpointer.feed(_frame(9000)) for _ in range(20)]
    assert EndpointState.TIMED_OUT in states


def test_rms_does_not_overflow_on_loud_audio() -> None:
    """Squaring int16 in place overflows above ~180, which would read loud speech as quiet."""
    from jarvis.voice.vad import _rms

    assert _rms(np.full(FRAME, 30000, dtype=np.int16)) == pytest.approx(30000, rel=0.01)


def test_reset_clears_calibration() -> None:
    endpointer = EnergyEndpointer(_config())
    for _ in range(3):
        endpointer.feed(_frame(10))
    endpointer.reset()
    assert endpointer.state is EndpointState.CALIBRATING


# --- pipeline --------------------------------------------------------------


class FakeCapture:
    """A microphone that plays a fixed script of frames."""

    def __init__(self, frames: list[Any]) -> None:
        self._frames = frames
        self.sample_rate = SAMPLE_RATE
        self.frame_size = FRAME
        self.drains = 0
        self.started = False

    def start(self) -> None:
        self.started = True

    def stop(self) -> None:
        self.started = False

    def drain(self) -> None:
        self.drains += 1

    async def frames(self) -> AsyncIterator[Any]:
        for frame in self._frames:
            yield frame


class OneShotTrigger:
    """Fires once, then ends the loop so the test terminates."""

    name = "test"

    def __init__(self) -> None:
        self.fired = 0

    def is_available(self) -> bool:
        return True

    def reset(self) -> None:
        return None

    async def wait(self, frames: AsyncIterator[Any]) -> TriggerInfo:
        self.fired += 1
        return TriggerInfo(source="test", score=1.0)


def _utterance_frames() -> list[Any]:
    """Two quiet frames to calibrate, three loud, then enough silence to end."""
    return [_frame(10)] * 2 + [_frame(9000)] * 3 + [_frame(5)] * 4


def _pipeline(
    settings: Settings,
    audit: AuditLog,
    bus: EventBus,
    capture: FakeCapture,
    stt: ScriptedSTT,
    tts: NullTTS,
    llm: Any,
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
        capture=capture,  # type: ignore[arg-type]
        trigger=OneShotTrigger(),  # type: ignore[arg-type]
        stt=stt,
        tts=tts,
        agent=agent,
        settings=settings,
        bus=bus,
    )


async def test_a_full_voice_turn(
    settings: Settings, audit: AuditLog, bus: EventBus
) -> None:
    settings.vad.calibration_frames = 2
    settings.vad.trailing_silence_s = 0.16
    settings.vad.min_speech_s = 0.08
    settings.vad.absolute_floor_rms = 100.0

    recorder = EventRecorder().attach(bus)
    tts = NullTTS(echo=False)
    pipeline = _pipeline(
        settings,
        audit,
        bus,
        FakeCapture(_utterance_frames()),
        ScriptedSTT(["what time is it"]),
        tts,
        ScriptedLLM([LLMResponse(text="It is rather late, sir.")]),
    )

    await pipeline.run_once("s1")

    assert len(recorder.of_type(TriggerFired)) == 1
    assert recorder.of_type(TranscriptReady)[0].text == "what time is it"  # type: ignore[attr-defined]
    assert recorder.of_type(ListeningStopped)[0].reason == "silence"  # type: ignore[attr-defined]
    assert tts.spoken == ["It is rather late, sir."]


async def test_the_wake_phrase_is_not_transcribed(
    settings: Settings, audit: AuditLog, bus: EventBus
) -> None:
    """Buffered audio is dropped after the trigger, or 'hey Jarvis' lands in the transcript."""
    settings.vad.calibration_frames = 2
    settings.vad.trailing_silence_s = 0.16
    settings.vad.min_speech_s = 0.08
    settings.vad.absolute_floor_rms = 100.0

    capture = FakeCapture(_utterance_frames())
    pipeline = _pipeline(
        settings,
        audit,
        bus,
        capture,
        ScriptedSTT(["hello"]),
        NullTTS(echo=False),
        ScriptedLLM([LLMResponse(text="Good evening.")]),
    )

    await pipeline.run_once("s1")

    assert capture.drains >= 2, "drain after the trigger, and again after speaking"


async def test_an_empty_transcript_does_not_reach_the_model(
    settings: Settings, audit: AuditLog, bus: EventBus
) -> None:
    settings.vad.calibration_frames = 2
    settings.vad.trailing_silence_s = 0.16
    settings.vad.min_speech_s = 0.08
    settings.vad.absolute_floor_rms = 100.0

    llm = ScriptedLLM([])  # would raise if consulted
    tts = NullTTS(echo=False)
    pipeline = _pipeline(
        settings, audit, bus, FakeCapture(_utterance_frames()), ScriptedSTT([""]), tts, llm
    )

    await pipeline.run_once("s1")

    assert llm.calls == [], "silence must not cost an LLM call"
    assert tts.spoken == ["I did not catch that."]


async def test_no_speech_after_the_trigger_is_a_quiet_no_op(
    settings: Settings, audit: AuditLog, bus: EventBus
) -> None:
    settings.vad.calibration_frames = 2
    settings.vad.absolute_floor_rms = 100.0
    settings.vad.initial_silence_timeout_s = 0.3

    llm = ScriptedLLM([])
    tts = NullTTS(echo=False)
    pipeline = _pipeline(
        settings, audit, bus, FakeCapture([_frame(5)] * 20), ScriptedSTT(["never"]), tts, llm
    )

    await pipeline.run_once("s1")

    assert llm.calls == []
    assert tts.spoken == [], "a false wake should pass in silence, not announce itself"
