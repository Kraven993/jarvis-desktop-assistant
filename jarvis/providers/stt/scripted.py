"""A speech-to-text provider that ignores the audio and returns queued strings.

Lets the voice pipeline be tested end to end without a microphone, a model, or a human
willing to say "hey Jarvis" forty times.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from jarvis.providers.stt.protocol import Transcript

if TYPE_CHECKING:
    import numpy as np


class ScriptedSTT:
    """Returns pre-set transcripts in order. Test double."""

    name = "scripted"

    def __init__(self, transcripts: list[str], model: str = "scripted") -> None:
        self.model = model
        self._transcripts = list(transcripts)
        #: Number of samples handed to each call, so tests can assert the endpointer
        #: passed on something plausible.
        self.received_lengths: list[int] = []

    def is_available(self) -> bool:
        return True

    async def transcribe(self, audio: np.ndarray[Any, Any]) -> Transcript:
        self.received_lengths.append(len(audio))
        text = self._transcripts.pop(0) if self._transcripts else ""
        return Transcript(text=text, latency_s=0.0, duration_s=len(audio) / 16000.0)
