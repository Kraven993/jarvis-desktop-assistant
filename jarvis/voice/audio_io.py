"""Microphone capture and device enumeration.

One process, one open input stream, shared by everything. The wake word detector and
the utterance recorder both read from :meth:`AudioCapture.frames`, one after the other,
rather than each opening the device -- two open streams on the same microphone is a
reliable way to get silence on Windows.

The bridge from PortAudio's callback thread to asyncio is a bounded queue. When it
fills, the *oldest* frame is dropped rather than blocking the callback, because
blocking inside a PortAudio callback causes an audible glitch and, if it lasts, a
device error. Dropping 80 ms of audio while the assistant is busy thinking is the right
trade; the alternative is a stutter in whatever it says next.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from typing import TYPE_CHECKING, Any

from jarvis.runtime.errors import AudioError, ProviderUnavailable

if TYPE_CHECKING:
    import numpy as np

log = logging.getLogger("jarvis.voice.audio_io")

#: About four seconds of 80 ms frames. Enough to ride out a slow turn without letting
#: the assistant answer something you said a minute ago.
_QUEUE_FRAMES = 50


class AudioCapture:
    """An open microphone, exposed as an async stream of int16 frames."""

    def __init__(
        self,
        sample_rate: int = 16000,
        frame_size: int = 1280,
        device: int | str | None = None,
    ) -> None:
        self.sample_rate = sample_rate
        self.frame_size = frame_size
        self._device = device
        self._stream: Any | None = None
        self._queue: asyncio.Queue[Any] = asyncio.Queue(maxsize=_QUEUE_FRAMES)
        self._loop: asyncio.AbstractEventLoop | None = None
        self._dropped = 0

    def start(self) -> None:
        """Open the device. Idempotent."""
        if self._stream is not None:
            return
        try:
            import numpy as np  # noqa: F401
            import sounddevice as sd
        except ImportError as exc:
            raise ProviderUnavailable(
                "sounddevice and numpy are needed to use the microphone",
                remediation='Install the voice extras with: pip install -e ".[voice]"',
            ) from exc

        self._loop = asyncio.get_running_loop()

        def callback(indata: Any, frames: int, time_info: Any, status: Any) -> None:
            if status:
                # Overflows are common and usually harmless; log rather than raise,
                # because raising here would kill the PortAudio thread.
                log.debug("input stream status: %s", status)
            self._enqueue(indata[:, 0].copy())

        try:
            self._stream = sd.InputStream(
                samplerate=self.sample_rate,
                blocksize=self.frame_size,
                dtype="int16",
                channels=1,
                device=self._device,
                callback=callback,
            )
            self._stream.start()
        except Exception as exc:
            raise AudioError(
                f"could not open the microphone: {exc}",
                remediation=(
                    "Run `jarvis doctor` to list input devices, then set "
                    "JARVIS_AUDIO__INPUT_DEVICE to one of the listed indices."
                ),
            ) from exc
        log.info("microphone open at %d Hz, %d-sample frames", self.sample_rate, self.frame_size)

    def _enqueue(self, frame: Any) -> None:
        """Hand a frame to the event loop from PortAudio's thread."""
        loop = self._loop
        if loop is None:
            return

        def _put() -> None:
            if self._queue.full():
                try:
                    self._queue.get_nowait()  # drop the oldest; see the module docstring
                    self._dropped += 1
                except asyncio.QueueEmpty:
                    pass
            self._queue.put_nowait(frame)

        loop.call_soon_threadsafe(_put)

    async def frames(self) -> AsyncIterator[np.ndarray[Any, Any]]:
        """Yield captured frames until the stream is stopped."""
        while self._stream is not None:
            frame = await self._queue.get()
            yield frame

    def drain(self) -> None:
        """Discard buffered audio.

        Called before recording an utterance so that the wake phrase itself, and
        anything said while JARVIS was talking, does not end up in the transcript.
        """
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
            except asyncio.QueueEmpty:
                break

    @property
    def dropped_frames(self) -> int:
        """Frames discarded through queue pressure. A rising count means slow turns."""
        return self._dropped

    def stop(self) -> None:
        if self._stream is None:
            return
        try:
            self._stream.stop()
            self._stream.close()
        except Exception:
            log.exception("error while closing the input stream")
        finally:
            self._stream = None
        log.info("microphone closed (%d frames dropped this session)", self._dropped)

    def __enter__(self) -> AudioCapture:
        self.start()
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.stop()


def list_devices() -> list[dict[str, Any]]:
    """Enumerate audio devices for ``jarvis doctor``.

    Returns an empty list rather than raising when sounddevice is absent, because
    ``doctor``'s job is to report what is missing, not to fall over on it.
    """
    try:
        import sounddevice as sd
    except ImportError:
        return []
    try:
        return [
            {
                "index": index,
                "name": device["name"],
                "inputs": device["max_input_channels"],
                "outputs": device["max_output_channels"],
            }
            for index, device in enumerate(sd.query_devices())
        ]
    except Exception:
        log.exception("could not enumerate audio devices")
        return []
