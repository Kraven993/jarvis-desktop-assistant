"""The text-to-speech seam.

Note what is *not* here: nothing about JARVIS, British accents, or a particular model
file. A TTS provider takes text and makes a noise. Which voice it is wearing is
configuration, so the persona and the voice can be changed independently -- and so a
future ElevenLabs or Kokoro provider is a new file, not an edit to the pipeline.
"""

from __future__ import annotations

from typing import Protocol


class TTSProvider(Protocol):
    """Turns text into speech and plays it."""

    name: str
    voice: str

    async def speak(self, text: str) -> float:
        """Say ``text``, returning how long it took in seconds.

        Blocks until the audio has finished playing, so a caller can rely on speech
        having been heard before it prompts for something.
        """
        ...

    def is_available(self) -> bool:
        """Whether this provider can run right now.

        That means: the binary is present, the model is on disk, and the optional
        dependencies are installed. Used by the CLI to pick a fallback voice, and by
        ``jarvis doctor`` to report what is missing.
        """
        ...

    def stop(self) -> None:
        """Silence playback immediately, if any is in progress.

        Synchronous and safe to call from anywhere, because the caller is usually a
        user interface reacting to a Stop button and cannot wait. Speech runs on a
        worker thread that cancellation cannot interrupt, so this is the only way to
        make the assistant actually stop talking.

        A no-op when nothing is playing.
        """
        ...

    async def prewarm(self) -> None:
        """Do any expensive setup now, so the first utterance is not slower.

        Optional. A provider that loads a model, opens a connection or starts a
        subprocess should do it here rather than on the first ``speak``: the cost is
        the same, but paid while the user is not waiting for a reply.

        Must be safe to call repeatedly, and must never raise -- a provider that
        cannot warm up should simply be cold, not broken.
        """
        ...

    async def close(self) -> None:
        """Release any device or subprocess handles."""
        ...
