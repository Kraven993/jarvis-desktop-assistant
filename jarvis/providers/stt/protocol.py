"""The speech-to-text seam."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    import numpy as np


@dataclass(frozen=True)
class Transcript:
    """What was heard, and what it cost to hear it.

    ``latency_s`` is recorded on every transcript because speech latency is the thing
    most likely to make this unpleasant to use, and you cannot tune what you do not
    measure.
    """

    text: str
    latency_s: float
    duration_s: float = 0.0
    language: str = "en"

    @property
    def is_empty(self) -> bool:
        return not self.text.strip()


class STTProvider(Protocol):
    """Turns audio into text."""

    name: str
    model: str

    async def transcribe(self, audio: np.ndarray[Any, Any]) -> Transcript:
        """Transcribe mono 16 kHz float32 samples in the range [-1, 1].

        The format is fixed rather than negotiated because both the wake word model
        and Whisper want exactly this, and resampling between stages would add latency
        and error for no benefit.
        """
        ...

    def is_available(self) -> bool:
        """Whether this provider can actually run right now (model present, deps installed)."""
        ...
