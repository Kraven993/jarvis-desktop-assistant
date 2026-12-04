"""Triggers driven by a user interface rather than by the console.

This is the whole integration point for the desktop GUI, and it is the reason the GUI
needed no changes to the voice pipeline: :meth:`VoicePipeline.run_once` waits on a
``Trigger``, so a trigger that resolves when a button is clicked is all a graphical
front end has to supply.

:class:`HybridTrigger` additionally watches for the wake word, so the microphone button
and "Hey Jarvis" are the same code path rather than two competing ones. It consumes the
audio stream exactly once -- racing two triggers over one async generator would raise,
and having each open its own microphone reliably produces silence on Windows.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from typing import TYPE_CHECKING, Any

from jarvis.providers.wake.protocol import Trigger, TriggerInfo

if TYPE_CHECKING:
    import numpy as np

log = logging.getLogger("jarvis.providers.wake.manual")


class ManualTrigger:
    """Fires when something calls :meth:`request` -- a button, a hotkey, a menu item.

    Knows nothing about Qt or any other toolkit: it is an ``asyncio.Event`` behind the
    ``Trigger`` protocol, so any front end can use it.
    """

    name = "manual"

    def __init__(self) -> None:
        self._requested = asyncio.Event()
        self._text = ""

    def request(self, text: str = "") -> None:
        """Ask for a turn to begin. Safe to call more than once; extra calls coalesce.

        With ``text``, the turn is a typed request: nothing is recorded or transcribed.
        """
        self._text = text.strip()
        self._requested.set()

    def take(self) -> TriggerInfo:
        """Consume the pending request (typed text, if any) as a trigger."""
        text, self._text = self._text, ""
        self._requested.clear()
        return TriggerInfo(source="typed", text=text) if text else TriggerInfo(source="manual")

    @property
    def pending(self) -> bool:
        return self._requested.is_set()

    def is_available(self) -> bool:
        return True

    def reset(self) -> None:
        self._requested.clear()
        self._text = ""

    async def wait_pending(self) -> None:
        """Return once a request is pending, without consuming it."""
        await self._requested.wait()

    async def wait(self, frames: AsyncIterator[np.ndarray[Any, Any]]) -> TriggerInfo:
        # `frames` is deliberately not consumed. The pipeline owns the microphone and
        # keeps it open; capture drops the oldest frames rather than blocking when
        # nobody is reading, and run_once drains the buffer straight after a trigger.
        await self._requested.wait()
        return self.take()


class HybridTrigger:
    """A button *or* the wake word, whichever comes first.

    The wake detector is optional and can be switched off at runtime (via
    :attr:`wake_enabled`), because a wake word that keeps firing at the television is
    worse than no wake word at all, and you should be able to silence it without
    restarting.

    With the wake word off this delegates to the manual event and never touches the
    audio stream, so an idle assistant does no work at all.
    """

    name = "hybrid"

    def __init__(
        self,
        manual: ManualTrigger,
        wake: Trigger | None = None,
        wake_enabled: bool = False,
    ) -> None:
        self._manual = manual
        self._wake = wake
        self._mode_changed = asyncio.Event()
        self._wake_enabled = False
        self.wake_enabled = wake_enabled and wake is not None

    def is_available(self) -> bool:
        return True

    @property
    def wake_available(self) -> bool:
        """Whether a wake-word detector exists to switch on."""
        return self._wake is not None

    def reset(self) -> None:
        self._manual.reset()
        if self._wake is not None:
            self._wake.reset()

    @property
    def wake_enabled(self) -> bool:
        return self._wake_enabled

    @wake_enabled.setter
    def wake_enabled(self, value: bool) -> None:
        self._wake_enabled = bool(value) and self._wake is not None
        # Wakes a quiet wait, so switching the wake word on takes effect now rather than
        # after the next button press (it used to stay deaf until then).
        self._mode_changed.set()

    async def wait(self, frames: AsyncIterator[np.ndarray[Any, Any]]) -> TriggerInfo:
        while True:
            if not self.wake_enabled or self._wake is None:
                # Quiet: no audio is consumed. Ends on a click, or on the wake word being
                # switched on.
                self._mode_changed.clear()
                if await self._manual_or_mode_change():
                    return self._manual.take()
                continue

            # One consumer of the stream, checking both activation paths per frame.
            # Frames arrive every 80 ms, so a click is noticed well inside the time it
            # takes to move your hand away from the mouse.
            switched_off = False
            async for frame in frames:
                if self._manual.pending:
                    return self._manual.take()
                # Re-checked each frame: switched off from the interface, or a detector
                # that failed and switched itself off -- back to the quiet wait.
                if not self.wake_enabled:
                    switched_off = True
                    break
                score = self._feed_wake(frame)
                if score is not None:
                    return TriggerInfo(source="wakeword", score=score)
            if switched_off:
                continue

            # The stream ended -- the device went away, or we are shutting down. Fall
            # back to the manual path so the interface stays usable rather than dying.
            log.warning("audio stream ended while listening for the wake word")
            return await self._manual.wait(frames)

    async def _manual_or_mode_change(self) -> bool:
        """Wait for a click or a wake-word toggle. True when it was a click."""
        clicked = asyncio.ensure_future(self._manual.wait_pending())
        toggled = asyncio.ensure_future(self._mode_changed.wait())
        try:
            await asyncio.wait({clicked, toggled}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for task in (clicked, toggled):
                task.cancel()
        return self._manual.pending

    def _feed_wake(self, frame: np.ndarray[Any, Any]) -> float | None:
        """Score one frame, tolerating a detector that will not load or work.

        A failure switches the wake word off for now rather than propagating: a missing
        model should cost you "Hey Jarvis", not the whole assistant, and the microphone
        button still works.
        """
        detector = self._wake
        if detector is None:
            return None
        score_frame = getattr(detector, "score_frame", None)
        if score_frame is None:
            log.warning("%s cannot score single frames; wake word disabled", detector.name)
            self.wake_enabled = False
            return None
        try:
            score: float | None = score_frame(frame)
            return score
        except Exception:
            log.exception("wake word detection failed; disabling it for now")
            self.wake_enabled = False
            return None
