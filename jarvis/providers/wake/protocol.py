"""The seam for "JARVIS, are you listening?".

Named ``Trigger`` rather than ``WakeWord`` because a wake word is only one way to get
his attention. Pressing a key is another; a hotkey, a gesture, or an incoming message
could be later ones. All of them answer the same question -- *has the user asked for a
turn to begin?* -- so they belong behind one interface.

Triggers are handed the audio stream rather than owning it. The pipeline opens the
microphone once and passes frames along, so a trigger that ignores audio entirely (the
console one) costs nothing, and two triggers can never fight over the device.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    import numpy as np


@dataclass(frozen=True)
class TriggerInfo:
    """Why a turn started."""

    source: str
    score: float | None = None
    #: A request typed rather than spoken (the desktop command line). When set, the
    #: pipeline skips recording and transcription and hands this text to the agent.
    text: str = ""


class Trigger(Protocol):
    """Waits for the user to ask for attention."""

    name: str

    async def wait(self, frames: AsyncIterator[np.ndarray[Any, Any]]) -> TriggerInfo:
        """Consume audio frames until the user wants a turn, then return.

        Frames are mono 16 kHz int16, ``audio.frame_size`` samples each.
        """
        ...

    def reset(self) -> None:
        """Clear any internal state between turns."""
        ...

    def is_available(self) -> bool: ...
