"""Piper text-to-speech, driven as a subprocess.

Running Piper as a separate process rather than importing it is a deliberate choice,
and it buys three things:

  * **Licensing distance.** Piper's maintained home (``OHF-Voice/piper1-gpl``) is
    GPL-3.0. Invoking a binary is arm's-length in a way that linking a library is not,
    which keeps this project's own licensing options open.
  * **Installability.** The Python package's ``piper-phonemize`` dependency has been
    the single most common Windows install failure for years. The prebuilt binary has
    no such problem.
  * **Isolation.** A native crash in the synthesiser kills a subprocess, not JARVIS.

The cost is *not* process startup -- that measures 7-8 ms. It is model loading, which
measures ~1.1 s, and it was being paid on every single utterance. Two things fix that
without giving up the subprocess boundary:

  * **A pre-warmed spare.** One Piper process is spawned ahead of time and sits with
    the model already in memory. Speaking hands it the text and immediately spawns a
    replacement, so the load cost is always paid while nobody is waiting. Measured:
    1780 ms to first audio cold, 722 ms warm. The spare costs ~154 MB resident.
  * **Streaming playback.** ``--output_raw`` emits each sentence as it is finished, so
    audio starts playing while the rest is still being synthesised instead of after.

One process per utterance is kept deliberately: EOF is then an unambiguous end-of-audio
marker. A single long-lived process would need a silence heuristic to find utterance
boundaries, and getting that wrong bleeds one reply's audio into the next.

Voice model licensing: the default voice is the community "JARVIS" model, which is a
fan-trained clone of a copyrighted performance. It is personal use only, it is never
committed to this repository, and ``docs/voice-models.md`` says so at greater length.
This class knows none of that -- it takes a path.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import shutil
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from jarvis.runtime.errors import ModelNotFoundError, ProviderError, ProviderUnavailable

if TYPE_CHECKING:
    import numpy as np

log = logging.getLogger("jarvis.providers.tts.piper")

_FETCH_HINT = "Run: python scripts/fetch_models.py --piper"

#: Windows: start the child with no console at all.
#:
#: The GUI runs under pythonw.exe, which has no console of its own, so Windows hands
#: each child process a brand new one -- that was the black window flashing up on every
#: reply. CREATE_NO_WINDOW suppresses it. Harmless from a console parent too.
_NO_WINDOW = 0x08000000 if sys.platform == "win32" else 0

#: How much raw audio to hand the sound card at a time. At 22.05 kHz mono 16-bit this
#: is ~93 ms: small enough that playback starts promptly, large enough not to thrash.
_CHUNK = 4096


class PiperTTS:
    """Speech via the Piper binary, played through sounddevice."""

    name = "piper"

    def __init__(
        self,
        voice_path: Path,
        binary: Path | None = None,
        length_scale: float = 1.0,
        output_device: int | str | None = None,
    ) -> None:
        self.voice_path = Path(voice_path)
        self.voice = self.voice_path.stem
        self._binary = _resolve_binary(binary)
        self._length_scale = length_scale
        self._output_device = output_device
        self._sample_rate = _read_sample_rate(self.voice_path)
        #: A Piper process with the model already loaded, waiting for text.
        self._spare: asyncio.subprocess.Process | None = None
        self._spare_lock = asyncio.Lock()
        #: The stream currently playing, so stop() can abort it mid-sentence.
        self._stream: Any = None
        #: Set by close(). Speaking schedules a background refill, so without this a
        #: refill already in flight when we shut down would spawn a spare that nobody
        #: ever reaps -- a stray 154 MB Piper process outliving the application.
        self._closed = False

    def is_available(self) -> bool:
        if self._binary is None or not self.voice_path.exists():
            return False
        try:
            import sounddevice  # noqa: F401
        except ImportError:
            return False
        return True

    def stop(self) -> None:
        """Cut playback immediately.

        Aborts the stream rather than letting it drain, so Stop lands on the current
        syllable instead of at the end of whatever is already buffered.
        """
        stream = self._stream
        if stream is not None:
            with contextlib.suppress(Exception):
                stream.abort()
        try:
            import sounddevice as sd

            sd.stop()
        except Exception:
            # Nothing playing, or no audio stack at all. A Stop button must not raise.
            log.debug("nothing to stop", exc_info=True)

    async def prewarm(self) -> None:
        """Spawn the spare, so the first reply does not pay to load the model."""
        if not self.is_available():
            return
        with contextlib.suppress(Exception):
            await self._ensure_spare()

    async def close(self) -> None:
        """Shut the spare down. Without this it outlives the interface."""
        async with self._spare_lock:
            self._closed = True
            spare, self._spare = self._spare, None
        await _terminate(spare)

    # --- speaking ---------------------------------------------------------

    async def speak(self, text: str) -> float:
        """Say ``text``, returning how long playback lasted.

        Audio starts as soon as Piper emits its first sentence; the remainder is
        synthesised while that sentence is already being heard.
        """
        text = text.strip()
        if not text:
            return 0.0

        started = time.monotonic()
        await self.stream(text)
        return time.monotonic() - started

    async def stream(self, text: str) -> None:
        """Synthesise and play ``text`` incrementally."""
        process = await self._take_process()
        try:
            assert process.stdin is not None
            process.stdin.write(text.encode("utf-8"))
            await process.stdin.drain()
            process.stdin.close()
        except (BrokenPipeError, ConnectionResetError) as exc:
            await _terminate(process)
            raise ProviderError(
                f"Piper closed its input before speaking: {exc}", remediation=_FETCH_HINT
            ) from exc

        played = await self._pump(process)
        await process.wait()

        if process.returncode != 0 and not played:
            detail = b""
            if process.stderr is not None:
                with contextlib.suppress(Exception):
                    detail = await process.stderr.read()
            raise ProviderError(
                f"Piper exited with code {process.returncode}: "
                f"{detail.decode('utf-8', 'replace').strip()[:300] or 'no output'}",
                remediation="Check that the voice .onnx and its .onnx.json sit side by side.",
            )

    async def _pump(self, process: asyncio.subprocess.Process) -> int:
        """Read raw PCM and feed it to the sound card as it arrives.

        Returns bytes played. The stream is opened lazily on the first chunk, so a
        Piper that fails without producing audio never touches the audio device.
        """
        sd = _sounddevice()
        assert process.stdout is not None
        stream = None
        played = 0
        try:
            while True:
                chunk = await process.stdout.read(_CHUNK)
                if not chunk:
                    break
                if stream is None:
                    stream = sd.RawOutputStream(
                        samplerate=self._sample_rate,
                        channels=1,
                        dtype="int16",
                        device=self._output_device,
                    )
                    stream.start()
                    self._stream = stream
                # write() blocks while the card's buffer is full, which is what paces
                # this loop. It has to be off the event loop, or the whole interface
                # freezes for the length of the reply.
                await asyncio.to_thread(stream.write, chunk)
                played += len(chunk)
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
            if stream is not None:
                with contextlib.suppress(Exception):
                    stream.stop()
                    stream.close()
        return played

    # --- the pre-warmed spare ---------------------------------------------

    async def _take_process(self) -> asyncio.subprocess.Process:
        """Hand over the warm process, and start warming its replacement."""
        async with self._spare_lock:
            process = self._spare
            self._spare = None
        if process is None or process.returncode is not None:
            process = await self._spawn()
        # Refilling now means the ~1.1 s model load happens while this reply is being
        # spoken, rather than at the start of the next one.
        if not self._closed:
            asyncio.get_running_loop().create_task(self._refill())
        return process

    async def _refill(self) -> None:
        with contextlib.suppress(Exception):
            await self._ensure_spare()

    async def _ensure_spare(self) -> None:
        async with self._spare_lock:
            if self._closed:
                return
            if self._spare is not None and self._spare.returncode is None:
                return
            self._spare = await self._spawn()

    async def _spawn(self) -> asyncio.subprocess.Process:
        if self._binary is None:
            raise ModelNotFoundError("the Piper binary was not found", remediation=_FETCH_HINT)
        if not self.voice_path.exists():
            raise ModelNotFoundError(
                f"the Piper voice model {self.voice_path} is not on disk",
                remediation=_FETCH_HINT,
            )
        args = [
            str(self._binary),
            "--model",
            str(self.voice_path),
            "--output_raw",
            "--length_scale",
            str(self._length_scale),
            "--quiet",
        ]
        try:
            return await asyncio.create_subprocess_exec(
                *args,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                creationflags=_NO_WINDOW,
            )
        except OSError as exc:
            raise ProviderError(f"could not run Piper: {exc}", remediation=_FETCH_HINT) from exc

    # --- whole-buffer synthesis, for callers that want samples ------------

    async def synthesize(self, text: str) -> np.ndarray[Any, Any]:
        """Render ``text`` to an int16 numpy array at the voice's sample rate."""
        try:
            import numpy as np
        except ImportError as exc:
            raise ProviderUnavailable(
                "numpy is not installed",
                remediation='Install the voice extras with: pip install -e ".[voice]"',
            ) from exc

        process = await self._take_process()
        assert process.stdin is not None
        process.stdin.write(text.encode("utf-8"))
        await process.stdin.drain()
        process.stdin.close()
        stdout = await process.stdout.read() if process.stdout is not None else b""
        await process.wait()
        if process.returncode != 0 or not stdout:
            raise ProviderError(
                f"Piper exited with code {process.returncode}",
                remediation="Check that the voice .onnx and its .onnx.json sit side by side.",
            )
        # Piper writes headerless signed 16-bit little-endian mono PCM to stdout.
        return np.frombuffer(stdout, dtype="<i2")


def _sounddevice() -> Any:
    try:
        import sounddevice as sd
    except ImportError as exc:
        raise ProviderUnavailable(
            "sounddevice is not installed, so speech cannot be played",
            remediation='Install the voice extras with: pip install -e ".[voice]"',
        ) from exc
    return sd


async def _terminate(process: asyncio.subprocess.Process | None) -> None:
    """End a Piper process without letting shutdown hang on it."""
    if process is None or process.returncode is not None:
        return
    with contextlib.suppress(ProcessLookupError, OSError):
        process.terminate()
    with contextlib.suppress(TimeoutError, asyncio.TimeoutError):
        await asyncio.wait_for(process.wait(), timeout=2.0)


def _resolve_binary(explicit: Path | None) -> Path | None:
    """Find the Piper executable: explicit setting, then PATH, then nothing."""
    if explicit is not None:
        return explicit if Path(explicit).exists() else None
    found = shutil.which("piper.exe" if sys.platform == "win32" else "piper")
    return Path(found) if found else None


def _read_sample_rate(voice_path: Path) -> int:
    """Read the voice's sample rate from its sidecar JSON.

    Piper voices are 16 kHz or 22.05 kHz depending on quality tier, and playing one at
    the other's rate produces a chipmunk or a ghost. Falling back to 22050 rather than
    failing keeps a missing sidecar from silencing the assistant entirely.
    """
    config_path = voice_path.with_suffix(voice_path.suffix + ".json")
    try:
        with config_path.open(encoding="utf-8") as handle:
            config = json.load(handle)
        return int(config["audio"]["sample_rate"])
    except (OSError, KeyError, ValueError, json.JSONDecodeError):
        log.warning("could not read a sample rate from %s; assuming 22050 Hz", config_path)
        return 22050


async def _play(
    audio: np.ndarray[Any, Any], sample_rate: int, device: int | str | None
) -> None:
    """Play int16 samples, blocking until done, on a worker thread."""
    try:
        import sounddevice as sd
    except ImportError as exc:
        raise ProviderUnavailable(
            "sounddevice is not installed, so speech cannot be played",
            remediation='Install the voice extras with: pip install -e ".[voice]"',
        ) from exc

    def _blocking() -> None:
        sd.play(audio, samplerate=sample_rate, device=device)
        sd.wait()

    try:
        await asyncio.to_thread(_blocking)
    except Exception as exc:
        raise ProviderError(
            f"audio playback failed: {exc}",
            remediation="Run `jarvis doctor` to list output devices, then set audio.output_device.",
        ) from exc
