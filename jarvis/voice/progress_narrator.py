"""Speaking progress out loud, without ever competing with the real answer.

This is the one place :class:`~jarvis.providers.tts.protocol.TTSProvider` is called
from outside :class:`~jarvis.voice.pipeline.VoicePipeline`'s own turn -- so it is also
the one place that has to make sure two things never happen at once: a progress phrase
overlapping the authoritative reply, or two progress phrases overlapping each other.

**How this stays simple.** There is no queue. At most one progress phrase is ever
"pending" -- if a second one arrives while the first is still being spoken, it is
dropped, not queued. Given how short these phrases are ("Checking your calendar..."),
this is the right trade rather than a missing feature: a user who cares about every
transition can look at the screen, and a user listening only needs to know, roughly,
that something is happening. A backlog of narration read out after the fact would be
worse than silence.

**How the real answer is protected.** :meth:`say_now` -- what
:class:`VoicePipeline` calls for the authoritative reply, an apology, or an error --
stops whatever progress phrase is currently playing before it starts, then speaks under
the same lock a progress phrase would have used. So the answer is never delayed by more
than the time it takes to interrupt one short utterance, and it can never be *drowned
out* by one, because nothing else can be speaking while it plays.

Nothing here is authority. This module reads exactly four kinds of typed lifecycle
event -- a tool name, a fixed acknowledgement, a recovery marker, a recheck marker --
and turns each into one of a small number of pre-written sentences
(:mod:`jarvis.core.agent.progress`). It cannot call a tool, and it cannot change what a
tool call means; if the audio device vanished tonight, every task in the system would
run exactly as it does now, just silently.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from collections.abc import Callable

from jarvis.core.agent.progress import (
    RECOVERY_PHRASE,
    VERIFYING_PHRASE,
    tool_progress_phrase,
)
from jarvis.providers.tts.protocol import TTSProvider
from jarvis.runtime.bus import EventBus
from jarvis.runtime.events import (
    AgentReplyReady,
    TaskFinished,
    TaskRecoveryStarted,
    TaskStepVerifying,
    ToolCallRequested,
    TurnAcknowledged,
    TurnCompleted,
    TurnFailed,
)

log = logging.getLogger("jarvis.voice.progress")


class ProgressNarrator:
    """Turns a handful of safe lifecycle events into short, spoken progress lines.

    Constructing one subscribes it to ``bus`` for as long as it exists; call
    :meth:`close` to unsubscribe (a session tearing down its pipeline does this, the
    same way it releases the microphone). There is no separate ``start()``: unlike the
    turn loop itself, listening for events has no state worth deferring, and
    :meth:`say_now` works correctly even if narration is disabled or nothing has fired
    yet, which keeps every existing caller of "speak the final answer" trivially
    compatible with a narrator now sitting in front of the same TTS provider.
    """

    def __init__(
        self,
        tts: TTSProvider,
        bus: EventBus,
        *,
        enabled: bool = True,
        min_interval_s: float = 1.5,
    ) -> None:
        self._tts = tts
        self._enabled = enabled
        self._min_interval_s = min_interval_s
        # Guards every call to `tts.speak` -- progress and the authoritative reply
        # alike -- so at most one is ever in flight. `asyncio.Lock`, not a queue: see
        # the module docstring for why a backlog is the wrong thing to have here.
        self._lock = asyncio.Lock()
        self._last_phrase = ""
        self._last_spoken_at = 0.0
        #: Which "generation" of narration is current. Bumped by anything that ends a
        #: turn -- a cancellation, the authoritative reply, a fault -- and captured by
        #: each fire-and-forget speak task when it is created (F-4).
        #:
        #: `interrupt()` calls `tts.stop()`, which silences audio that is *playing*. It
        #: has nothing to say about a task created a moment earlier that has not reached
        #: `speak()` yet: that task was already scheduled, so it would acquire the lock
        #: afterwards and start narrating a turn the user had just stopped. A counter
        #: compared on both sides of the lock is the whole fix, and it keeps the
        #: no-queue design intact -- a stale phrase is dropped, never deferred.
        self._epoch = 0
        self._unsubscribers: list[Callable[[], None]] = []
        if enabled:
            self._subscribe(bus)

    def _subscribe(self, bus: EventBus) -> None:
        self._unsubscribers = [
            bus.subscribe(TurnAcknowledged, lambda e: self._announce(e.text)),
            bus.subscribe(ToolCallRequested, self._on_tool_call),
            bus.subscribe(
                TaskRecoveryStarted, lambda e: self._announce(RECOVERY_PHRASE)
            ),
            bus.subscribe(TaskStepVerifying, lambda e: self._announce(VERIFYING_PHRASE)),
            # The authoritative reply is imminent from each of these; whatever is
            # still pending or playing is now stale. `AgentReplyReady` covers the
            # plain direct-loop path, `TaskFinished` the planned/assignment path --
            # between them, every route out of a turn is covered.
            bus.subscribe(AgentReplyReady, lambda e: self.interrupt()),
            bus.subscribe(TaskFinished, lambda e: self.interrupt()),
            bus.subscribe(TurnFailed, lambda e: self.interrupt()),
            bus.subscribe(TurnCompleted, lambda e: self.interrupt()),
        ]

    def close(self) -> None:
        """Stop listening. Idempotent."""
        for unsubscribe in self._unsubscribers:
            unsubscribe()
        self._unsubscribers = []

    # --- event handlers (sync, so `bus.publish` never waits on us) ---------

    def _on_tool_call(self, event: ToolCallRequested) -> None:
        # `event.tool` is a model's choice of *which* registered tool to call; it is
        # used only as a lookup key into a fixed table, never as text. See
        # `tool_progress_phrase`'s own docstring for why that distinction is the
        # whole of this function's safety.
        self._announce(tool_progress_phrase(event.tool))

    def _announce(self, text: str) -> None:
        if not self._enabled:
            return
        now = time.monotonic()
        if text == self._last_phrase:
            return  # identical to what was just said; nothing new to add
        if now - self._last_spoken_at < self._min_interval_s:
            return  # routine throttle -- a burst of tool calls narrates once
        self._last_phrase = text
        self._last_spoken_at = now
        # The epoch is read *now*, not inside the task: the point is to record which
        # turn this phrase belongs to at the moment it was decided on.
        asyncio.create_task(  # noqa: RUF006 -- fire-and-forget by design
            self._speak_progress(text, self._epoch)
        )

    def interrupt(self) -> None:
        """A turn is ending, its authoritative reply is imminent, or the user asked
        JARVIS to stop talking. Clear the stage.

        Resets dedup/throttle state (so the next turn starts fresh) and stops any
        audio genuinely in flight. Both are safe no-ops when nothing is playing. Public
        because :meth:`~jarvis.voice.pipeline.VoicePipeline.cancel_turn` calls this
        directly, synchronously, from outside any event -- a user pressing "stop" must
        not wait for a ``TurnCompleted`` event to make its way through the bus.
        """
        # Invalidate first, then silence. In this order a progress task that is at this
        # instant waiting on the lock sees the new epoch and drops itself; the other
        # order would leave a window in which it had already passed its check.
        self._epoch += 1
        self._last_phrase = ""
        self._last_spoken_at = 0.0
        if self._enabled:
            with contextlib.suppress(Exception):
                self._tts.stop()

    async def _speak_progress(self, text: str, epoch: int) -> None:
        if epoch != self._epoch:
            return  # the turn ended between scheduling this and running it
        if self._lock.locked():
            return  # something is already playing; dropped, not queued -- see module docstring
        try:
            async with self._lock:
                # Checked again on the far side of the lock. Acquiring it is an await,
                # so a cancellation can land in between -- and that is exactly the
                # interleaving the audit reproduced: `stop()` had already been called,
                # and then this task woke up and began speaking into the silence after
                # it.
                if epoch != self._epoch:
                    return
                await self._tts.speak(text)
        except Exception:
            log.warning("progress narration failed", exc_info=True)

    # --- the authoritative path ---------------------------------------------

    async def say_now(self, text: str) -> float:
        """Speak ``text`` as the authoritative message, ahead of any progress line.

        Used by :class:`VoicePipeline` for the final reply, an apology, or an error --
        anything that must be heard, in full, without competing with narration. Stops
        whatever progress phrase is currently playing (a no-op if none is), then speaks
        under the same lock a progress phrase would use, so the two can never overlap.
        Works whether or not narration is enabled or has ever fired.
        """
        # The authoritative message ends the narration generation as surely as a
        # cancellation does: a progress phrase still pending belongs to the turn this
        # message is the answer to, and would speak over the top of it.
        self._epoch += 1
        with contextlib.suppress(Exception):
            self._tts.stop()
        async with self._lock:
            return await self._tts.speak(text)
