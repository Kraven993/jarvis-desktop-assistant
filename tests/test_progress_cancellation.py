"""F-4: cancelling a turn silences progress that has not started speaking yet.

    .venv\\Scripts\\python.exe -m pytest tests/test_progress_cancellation.py -q

`interrupt()` calls `tts.stop()`, which silences audio that is *playing*. The Phase 8
audit found it says nothing about a phrase that was scheduled a moment earlier and has
not reached `speak()` yet: `_announce` fires `asyncio.create_task`, and that task went on
to acquire the lock and start narrating a turn the user had already stopped. Reproduced
at the time as `stop() calls: 2`, `spoken AFTER cancel: ['Reading your files...']`.

The existing narrator tests could not catch it because they assert `tts.stop_calls >= 1`
-- true whether or not something speaks afterwards. Everything here asserts on *what was
spoken after the cancellation*, which is the thing the user actually experiences.

The fix is an epoch counter compared on both sides of the lock, so the no-queue design is
untouched: a stale phrase is dropped, never deferred to the next turn.
"""

from __future__ import annotations

import asyncio
import contextlib
from typing import Any

import pytest

from jarvis.runtime.bus import EventBus
from jarvis.runtime.events import (
    AgentReplyReady,
    TaskFinished,
    ToolCallRequested,
    TurnCompleted,
    TurnFailed,
)
from jarvis.voice.progress_narrator import ProgressNarrator


class GatedTTS:
    """A provider whose `speak` does not begin until the test lets it.

    The defect lives in the gap between "a task was created" and "that task called
    `speak`". A provider that can be held open exactly there is the only way to place a
    cancellation inside the window rather than hoping the scheduler puts it there.
    """

    name = "gated"
    voice = "test"

    def __init__(self) -> None:
        self.spoken: list[str] = []
        self.stop_calls = 0
        self.stopped_after: list[str] = []
        self._release = asyncio.Event()
        self._cancelled = False

    async def speak(self, text: str) -> float:
        self.spoken.append(text)
        if self._cancelled:
            self.stopped_after.append(text)
        return 0.0

    def is_available(self) -> bool:
        return True

    def stop(self) -> None:
        self.stop_calls += 1
        self._cancelled = True

    async def prewarm(self) -> None:
        return None

    async def close(self) -> None:
        return None


class SlowTTS:
    """Speaks slowly, so a second phrase can be scheduled while the first holds the lock."""

    name = "slow"
    voice = "test"

    def __init__(self, delay_s: float = 0.3) -> None:
        self.spoken: list[str] = []
        self.stop_calls = 0
        self._delay_s = delay_s
        self._stopped = asyncio.Event()

    async def speak(self, text: str) -> float:
        # Only slow until something interrupts it once. A real provider's `stop()`
        # silences what is playing; it does not also slow down whatever speaks next, and
        # modelling it otherwise would make the authoritative reply hang the test.
        delay = self._delay_s if self.stop_calls == 0 else 0.0
        self.spoken.append(text)
        self._stopped.clear()
        if delay:
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self._stopped.wait(), timeout=delay)
        return 0.0

    def is_available(self) -> bool:
        return True

    def stop(self) -> None:
        self.stop_calls += 1
        self._stopped.set()

    async def prewarm(self) -> None:
        return None

    async def close(self) -> None:
        return None


async def _settle() -> None:
    for _ in range(4):
        await asyncio.sleep(0)


# --- the window the audit found ---------------------------------------------------


async def test_a_phrase_scheduled_before_a_cancellation_never_speaks(bus: EventBus) -> None:
    """The headline regression. The task exists; the cancellation lands; it must not run."""
    tts = GatedTTS()
    narrator = ProgressNarrator(tts, bus, min_interval_s=0.0)

    await bus.publish(ToolCallRequested(call_id="1", tool="read_file", arguments={}))
    # The task is created synchronously inside `_announce`, but has not been run by the
    # event loop yet -- exactly the window. Cancel without yielding first.
    narrator.interrupt()
    await _settle()

    assert tts.spoken == [], f"progress leaked after cancellation: {tts.spoken}"


async def test_the_same_window_via_the_pipelines_cancel_turn(bus: EventBus) -> None:
    """`VoicePipeline.cancel_turn` calls `interrupt()` directly and synchronously, which
    is how a user pressing stop actually reaches this code."""
    tts = GatedTTS()
    narrator = ProgressNarrator(tts, bus, min_interval_s=0.0)

    await bus.publish(ToolCallRequested(call_id="1", tool="gmail_search", arguments={}))
    narrator.interrupt()
    await _settle()
    await _settle()

    assert tts.stopped_after == [], "something spoke after stop() was called"
    assert tts.spoken == []


@pytest.mark.parametrize(
    "ending",
    [
        TurnCompleted(reason="cancelled"),
        TurnFailed(stage="agent", error="x"),
        AgentReplyReady(text="the answer", latency_s=0.1, iterations=1),
        TaskFinished(task_id="t", status="complete", steps_completed=1, step_count=1),
    ],
)
async def test_every_turn_ending_event_invalidates_pending_progress(
    bus: EventBus, ending: Any
) -> None:
    tts = GatedTTS()
    ProgressNarrator(tts, bus, min_interval_s=0.0)

    await bus.publish(ToolCallRequested(call_id="1", tool="read_file", arguments={}))
    await bus.publish(ending)
    await _settle()

    assert tts.spoken == [], f"{type(ending).__name__} left progress able to speak"


# --- a cancellation while speaking still interrupts -------------------------------


async def test_progress_already_playing_is_still_interrupted(bus: EventBus) -> None:
    """The epoch must not have replaced the behaviour that already worked."""
    tts = SlowTTS(delay_s=5.0)  # would hang the test if `stop()` stopped working
    narrator = ProgressNarrator(tts, bus, min_interval_s=0.0)

    await bus.publish(ToolCallRequested(call_id="1", tool="read_file", arguments={}))
    await asyncio.sleep(0.02)
    assert tts.spoken == ["Reading your files..."], "it really is mid-utterance"

    narrator.interrupt()
    await asyncio.wait_for(_settle(), timeout=1.0)

    assert tts.stop_calls >= 1


# --- nothing leaks across the boundary into the next turn --------------------------


async def test_a_stale_phrase_cannot_leak_into_the_following_turn(bus: EventBus) -> None:
    """Dropped, not deferred. A queue would make the next turn open with the last
    turn's narration, which is worse than silence -- see the module docstring."""
    tts = GatedTTS()
    narrator = ProgressNarrator(tts, bus, min_interval_s=0.0)

    await bus.publish(ToolCallRequested(call_id="1", tool="read_file", arguments={}))
    narrator.interrupt()
    await bus.publish(ToolCallRequested(call_id="2", tool="gmail_search", arguments={}))
    await _settle()

    assert tts.spoken == ["Looking through your mail..."], (
        "the new turn's phrase, and only that"
    )


async def test_a_new_turn_narrates_normally_after_a_cancellation(bus: EventBus) -> None:
    """Cancellation must not wedge narration permanently off."""
    tts = GatedTTS()
    narrator = ProgressNarrator(tts, bus, min_interval_s=0.0)

    narrator.interrupt()
    await bus.publish(ToolCallRequested(call_id="1", tool="read_file", arguments={}))
    await _settle()

    assert tts.spoken == ["Reading your files..."]


# --- the authoritative reply wins ---------------------------------------------------


async def test_say_now_invalidates_progress_scheduled_just_before_it(bus: EventBus) -> None:
    """The answer is imminent; a phrase decided a moment ago belongs to the question."""
    tts = GatedTTS()
    narrator = ProgressNarrator(tts, bus, min_interval_s=0.0)

    await bus.publish(ToolCallRequested(call_id="1", tool="read_file", arguments={}))
    await narrator.say_now("Here is your answer.")
    await _settle()

    assert tts.spoken == ["Here is your answer."]


async def test_say_now_still_works_and_still_interrupts(bus: EventBus) -> None:
    tts = SlowTTS(delay_s=5.0)
    narrator = ProgressNarrator(tts, bus, min_interval_s=0.0)

    await bus.publish(ToolCallRequested(call_id="1", tool="read_file", arguments={}))
    await asyncio.sleep(0.02)

    duration = await asyncio.wait_for(narrator.say_now("The answer."), timeout=1.0)

    assert tts.spoken[-1] == "The answer."
    assert isinstance(duration, float)
    assert tts.stop_calls >= 1


async def test_two_answers_in_a_row_both_speak(bus: EventBus) -> None:
    """`say_now` bumps the epoch, which must not make a later authoritative message
    invalidate itself."""
    tts = GatedTTS()
    narrator = ProgressNarrator(tts, bus, min_interval_s=0.0)

    await narrator.say_now("First.")
    await narrator.say_now("Second.")

    assert tts.spoken == ["First.", "Second."]


# --- the closed vocabulary is unchanged ---------------------------------------------


async def test_the_leak_could_never_have_been_arbitrary_text(bus: EventBus) -> None:
    """Bounding the blast radius of the original defect, and pinning that it stays
    bounded: whatever escaped was always a fixed literal, never anything a model, a tool
    or a page supplied."""
    from jarvis.core.agent import progress

    tts = GatedTTS()
    ProgressNarrator(tts, bus, min_interval_s=0.0)

    for tool in ("read_file", "gmail_search", "browser_inspect", "made_up_tool_name"):
        await bus.publish(ToolCallRequested(call_id=tool, tool=tool, arguments={}))
        await _settle()

    known = set(progress._TOOL_PHRASES.values())
    known |= {phrase for _prefix, phrase in progress._PREFIX_PHRASES}
    known |= {progress.GENERIC_TOOL_PHRASE, progress.RECOVERY_PHRASE, progress.VERIFYING_PHRASE}
    assert set(tts.spoken) <= known
