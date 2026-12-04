"""Local speech-to-text with faster-whisper (CTranslate2).

Runs entirely on the CPU in int8, which is not a compromise here so much as the only
option: the integrated Radeon in this laptop has 512 MB of VRAM and no CUDA. On a
Ryzen 5 5500U, ``base.en`` transcribes roughly five to eight times faster than
realtime, so a four-second command comes back in well under a second.

The model is loaded lazily, on the first transcription rather than at construction.
That keeps ``jarvis chat`` and the test suite from paying for a model they never use,
and it keeps startup fast enough that the assistant feels present when you launch it.

Transcription is blocking C++, so it runs on a worker thread; doing it inline would
freeze audio capture for the duration.
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import TYPE_CHECKING, Any

from jarvis.providers.stt.protocol import Transcript
from jarvis.runtime.errors import ProviderError, ProviderUnavailable

if TYPE_CHECKING:
    import numpy as np

log = logging.getLogger("jarvis.providers.stt.faster_whisper")

#: For a decode without Whisper's VAD: a segment is kept only if Whisper itself is fairly
#: sure it is speech, and fairly sure of the words.
_NO_SPEECH_MAX = 0.6
_LOGPROB_MIN = -1.0


class FasterWhisperSTT:
    """Whisper on the CPU."""

    name = "faster_whisper"

    def __init__(
        self,
        model: str = "base.en",
        device: str = "cpu",
        compute_type: str = "int8",
        beam_size: int = 1,
        download_root: str | None = None,
    ) -> None:
        self.model = model
        self._device = device
        self._compute_type = compute_type
        self._beam_size = beam_size
        self._download_root = download_root
        self._engine: Any | None = None
        self._load_lock = asyncio.Lock()

    def is_available(self) -> bool:
        try:
            import faster_whisper  # noqa: F401
        except ImportError:
            return False
        return True

    async def _ensure_loaded(self) -> Any:
        """Load the model once, even if two turns race to be first."""
        if self._engine is not None:
            return self._engine
        async with self._load_lock:
            if self._engine is not None:
                return self._engine
            try:
                from faster_whisper import WhisperModel
            except ImportError as exc:
                raise ProviderUnavailable(
                    "faster-whisper is not installed",
                    remediation='Install the voice extras with: pip install -e ".[voice]"',
                ) from exc

            log.info(
                "loading whisper model %s (%s, %s)",
                self.model,
                self._device,
                self._compute_type,
            )
            started = time.monotonic()
            try:
                self._engine = await asyncio.to_thread(
                    WhisperModel,
                    self.model,
                    device=self._device,
                    compute_type=self._compute_type,
                    download_root=self._download_root,
                )
            except Exception as exc:
                raise ProviderUnavailable(
                    f"could not load the whisper model {self.model!r}: {exc}",
                    remediation=(
                        "The first use downloads the model, so check your connection. "
                        "Run `python scripts/fetch_models.py --whisper` to fetch it ahead of time."
                    ),
                ) from exc
            log.info("whisper model ready in %.1fs", time.monotonic() - started)
            return self._engine

    async def prewarm(self) -> None:
        """Load the model before the first turn, so the first command is not 3 s slower."""
        await self._ensure_loaded()

    async def transcribe(self, audio: np.ndarray[Any, Any]) -> Transcript:
        engine = await self._ensure_loaded()
        started = time.monotonic()

        def _decode(vad_filter: bool) -> tuple[str, str, float]:
            segments, info = engine.transcribe(
                audio,
                beam_size=self._beam_size,
                vad_filter=vad_filter,
                condition_on_previous_text=False,
            )
            kept = [
                segment.text
                for segment in segments
                # Without the VAD, only segments Whisper itself is confident hold speech:
                # this is the guard against inventing words in a quiet stretch.
                if vad_filter
                or (
                    getattr(segment, "no_speech_prob", 0.0) < _NO_SPEECH_MAX
                    and getattr(segment, "avg_logprob", 0.0) > _LOGPROB_MIN
                )
            ]
            text = "".join(kept).strip()
            return text, getattr(info, "language", "en"), getattr(info, "duration", 0.0)

        def _run() -> tuple[str, str, float]:
            # Whisper's own VAD trims leading and trailing silence that our endpointer
            # deliberately leaves in as padding; without it Whisper sometimes hallucinates
            # words into the quiet parts. But that VAD also discards real speech heard from
            # across a room (measured: a question played through laptop speakers came back
            # '' with it and word-perfect without). Our endpointer has already decided this
            # audio holds speech, so an empty answer is retried once without the filter.
            text, language, duration = _decode(vad_filter=True)
            if not text:
                text, language, duration = _decode(vad_filter=False)
                if text:
                    log.info("speech recovered without the VAD filter")
            return text, language, duration

        try:
            text, language, duration = await asyncio.to_thread(_run)
        except Exception as exc:
            log.exception("transcription failed")
            raise ProviderError(f"transcription failed: {exc}") from exc

        latency = time.monotonic() - started
        log.debug("transcribed %.1fs of audio in %.2fs: %r", duration, latency, text)
        return Transcript(text=text, latency_s=latency, duration_s=duration, language=language)
