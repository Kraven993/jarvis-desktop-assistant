"""Kokoro text-to-speech: a small neural model, run in-process via ONNX Runtime.

Chosen over Piper for voice quality. Piper's VITS vocoder at 22 kHz has a persistent
grain that no synthesis parameter smooths away; Kokoro's decoder at 24 kHz is measured
~8x cleaner on the same sentences (spectral flatness 0.028 vs 0.18). The production
voice is ``bm_daniel`` -- a calm British male.

Three things about how it runs here:

  * **The model is loaded once.** :class:`Kokoro` holds a ~330 MB ONNX session plus a
    ~28 MB voice bank, about 1 GB resident once warm. Loading takes ~2 s, done in
    :meth:`prewarm` so the first reply does not pay for it. Never reloaded.
  * **Synthesis is blocking, so it runs on a worker thread.** ``kokoro.create`` is a
    synchronous ONNX inference call. Left on the event loop it would freeze the whole
    interface for the length of the reply; ``asyncio.to_thread`` keeps it off.
  * **There is no useful streaming.** ``create_stream`` only splits text at 510
    phonemes -- roughly five sentences -- so every realistic reply comes back as one
    batch and the generator yields nothing early. We synthesise the whole reply, then
    play it. Time to first audio is therefore the synthesis time: RTF ~0.5 on this
    CPU, so about half the spoken duration.

Splitting shorter replies into sentences to start speaking sooner is deliberately not
done: Kokoro's own inter-sentence pauses are part of what makes its multi-sentence
prosody good, and chopping the text up to shave latency would trade the voice quality
this migration exists to gain.

The class knows nothing about JARVIS, the accent, or which voice file: it takes an
identifier and two paths, exactly as the Piper provider does.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from jarvis.runtime.errors import ModelNotFoundError, ProviderError, ProviderUnavailable

if TYPE_CHECKING:
    import numpy as np

log = logging.getLogger("jarvis.providers.tts.kokoro")

_INSTALL_HINT = 'Install the voice extras with: pip install -e ".[voice]"'
_FETCH_HINT = "Run: python scripts/fetch_models.py --kokoro"

#: 24 kHz mono 16-bit -> ~85 ms per block. Small enough to start promptly and to make
#: stop() land within a block; large enough not to thrash the callback.
_CHUNK_FRAMES = 2048

#: Kokoro voice ids carry their accent: bm_ = British male, am_ = American male, etc.
#: The model needs the matching phonemiser language or the vowels drift.
_LANG_BY_PREFIX = {"bm": "en-gb", "bf": "en-gb", "am": "en-us", "af": "en-us"}


class KokoroTTS:
    """Speech via the kokoro-onnx model, played through sounddevice."""

    name = "kokoro"

    def __init__(
        self,
        model_path: Path,
        voices_path: Path,
        voice: str = "bm_daniel",
        speed: float = 1.0,
        output_device: int | str | None = None,
    ) -> None:
        self._model_path = Path(model_path)
        self._voices_path = Path(voices_path)
        self.voice = voice
        self._speed = speed
        self._output_device = output_device
        self._lang = _LANG_BY_PREFIX.get(voice[:2], "en-us")
        self._sample_rate = 24000
        #: The loaded model. Built once, in prewarm() or on first speak().
        self._engine: Any = None
        self._engine_lock = asyncio.Lock()
        #: The output stream currently playing, so stop() can abort it mid-reply.
        self._stream: Any = None
        self._closed = False

    def is_available(self) -> bool:
        if not self._model_path.exists() or not self._voices_path.exists():
            return False
        try:
            import kokoro_onnx  # noqa: F401
            import sounddevice  # noqa: F401
        except ImportError:
            return False
        return True

    def stop(self) -> None:
        """Cut playback immediately.

        Synthesis cannot be interrupted -- it is one ONNX call on a worker thread --
        but it is usually already finished by the time Stop is pressed, and aborting
        the output stream silences whatever is playing within a block.
        """
        stream = self._stream
        if stream is not None:
            with contextlib.suppress(Exception):
                stream.abort()
        try:
            import sounddevice as sd

            sd.stop()
        except Exception:
            log.debug("nothing to stop", exc_info=True)

    async def prewarm(self) -> None:
        """Load the model now, so the first reply is not ~2 s slower."""
        if not self.is_available():
            return
        with contextlib.suppress(Exception):
            await self._ensure_engine()

    async def close(self) -> None:
        """Drop the model and stop any playback.

        The ONNX session is released by dropping the reference; there is no subprocess
        to reap. Guards against a prewarm still in flight during shutdown.
        """
        self.stop()
        async with self._engine_lock:
            self._closed = True
            self._engine = None

    # --- speaking --------------------------------------------------------

    async def speak(self, text: str) -> float:
        """Synthesise ``text`` in full, then play it. Returns playback duration."""
        text = text.strip()
        if not text:
            return 0.0

        audio = await self._synthesize(text)
        started = time.monotonic()
        await self._play(audio)
        return time.monotonic() - started

    async def synthesize(self, text: str) -> np.ndarray[Any, Any]:
        """Render ``text`` to an int16 numpy array at 24 kHz. Used by tooling."""
        return await self._synthesize(text)

    async def _synthesize(self, text: str) -> np.ndarray[Any, Any]:
        try:
            import numpy as np
        except ImportError as exc:
            raise ProviderUnavailable("numpy is not installed", remediation=_INSTALL_HINT) from exc

        engine = await self._ensure_engine()

        def _run() -> Any:
            samples, _sr = engine.create(
                text, voice=self.voice, speed=self._speed, lang=self._lang
            )
            return samples

        try:
            samples = await asyncio.to_thread(_run)
        except Exception as exc:
            raise ProviderError(
                f"Kokoro synthesis failed: {exc}",
                remediation="Check the model and voice bank with `jarvis doctor`.",
            ) from exc

        # kokoro returns float32 in [-1, 1]; the output stream wants int16.
        clipped = np.clip(np.asarray(samples, dtype=np.float32), -1.0, 1.0)
        return (clipped * 32767.0).astype("<i2")

    async def _play(self, audio: np.ndarray[Any, Any]) -> None:
        """Play int16 samples through sounddevice, on a worker thread.

        Feeds the card in blocks rather than one shot so that stop() can abort partway
        through, and so the event loop is never blocked for the length of a reply.
        """
        sd = _sounddevice()
        if len(audio) == 0:
            return

        stream = sd.RawOutputStream(
            samplerate=self._sample_rate,
            channels=1,
            dtype="int16",
            device=self._output_device,
        )

        def _blocking() -> None:
            stream.start()
            view = memoryview(audio)
            for start in range(0, len(audio), _CHUNK_FRAMES):
                stream.write(view[start : start + _CHUNK_FRAMES])

        self._stream = stream
        try:
            await asyncio.to_thread(_blocking)
        except Exception as exc:
            raise ProviderError(
                f"audio playback failed: {exc}",
                remediation=(
                    "Run `jarvis doctor` to list output devices, then set "
                    "audio.output_device."
                ),
            ) from exc
        finally:
            self._stream = None
            with contextlib.suppress(Exception):
                stream.stop()
                stream.close()

    # --- the loaded model ----------------------------------------------

    async def _ensure_engine(self) -> Any:
        async with self._engine_lock:
            if self._closed:
                raise ProviderError("the Kokoro provider is closed")
            if self._engine is not None:
                return self._engine
            self._engine = await asyncio.to_thread(self._build_engine)
            return self._engine

    def _build_engine(self) -> Any:
        try:
            from kokoro_onnx import Kokoro
        except ImportError as exc:
            raise ProviderUnavailable(
                "kokoro-onnx is not installed", remediation=_INSTALL_HINT
            ) from exc

        if not self._model_path.exists() or not self._voices_path.exists():
            raise ModelNotFoundError(
                f"the Kokoro model or voice bank is missing "
                f"({self._model_path.name}, {self._voices_path.name})",
                remediation=_FETCH_HINT,
            )

        started = time.monotonic()
        engine = Kokoro(str(self._model_path), str(self._voices_path))
        if self.voice not in engine.get_voices():
            available = ", ".join(sorted(engine.get_voices())[:8])
            raise ProviderError(
                f"Kokoro voice {self.voice!r} is not in the bank (have: {available}, ...)",
                remediation="Set JARVIS_TTS__KOKORO_VOICE to a valid id.",
            )
        log.info("Kokoro model loaded in %.1f s (voice %s)", time.monotonic() - started, self.voice)
        return engine


def _sounddevice() -> Any:
    try:
        import sounddevice as sd
    except ImportError as exc:
        raise ProviderUnavailable(
            "sounddevice is not installed, so speech cannot be played",
            remediation=_INSTALL_HINT,
        ) from exc
    return sd
