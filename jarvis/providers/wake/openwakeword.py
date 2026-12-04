"""Wake word detection with openWakeWord.

openWakeWord ships a pretrained ``hey_jarvis`` model, which is a piece of luck this
project would have been foolish to ignore: it is free, permissively licensed, runs on
the CPU in a couple of milliseconds per 80 ms frame, and is already trained on exactly
the phrase we want. The alternative, Porcupine, is more accurate out of the box and
costs thousands a year.

Expect false positives. Television dialogue and anything rhythmically similar will set
it off, which is why the threshold is configurable, every activation is written to the
audit log, and ``--trigger console`` is always available when you need him to stop
interrupting.

The refractory period exists because one spoken "hey Jarvis" spans several frames and
would otherwise fire several turns.
"""

from __future__ import annotations

import logging
import time
from collections.abc import AsyncIterator
from typing import TYPE_CHECKING, Any

from jarvis.providers.wake.protocol import TriggerInfo
from jarvis.runtime.errors import ProviderUnavailable

if TYPE_CHECKING:
    import numpy as np

log = logging.getLogger("jarvis.providers.wake.openwakeword")


class OpenWakeWordTrigger:
    """Fires when the wake phrase is heard."""

    name = "wake"

    def __init__(
        self,
        model: str = "hey_jarvis",
        threshold: float = 0.5,
        refractory_s: float = 2.0,
        download_root: str | None = None,
    ) -> None:
        self.model_name = model
        self._threshold = threshold
        self._refractory_s = refractory_s
        self._download_root = download_root
        self._model: Any | None = None
        self._last_fired = 0.0

    def is_available(self) -> bool:
        try:
            import openwakeword  # noqa: F401
        except ImportError:
            return False
        return True

    def _ensure_loaded(self) -> Any:
        if self._model is not None:
            return self._model
        try:
            from openwakeword.model import Model
        except ImportError as exc:
            raise ProviderUnavailable(
                "openwakeword is not installed",
                remediation='Install the voice extras with: pip install -e ".[voice]"',
            ) from exc

        try:
            # ONNX rather than tflite: tflite-runtime has no wheels for modern Windows.
            self._model = Model(
                wakeword_models=[self.model_name], inference_framework="onnx"
            )
        except Exception as exc:
            raise ProviderUnavailable(
                f"could not load the wake word model {self.model_name!r}: {exc}",
                remediation="Run: python scripts/fetch_models.py --wakeword",
            ) from exc
        log.info("wake word model %s ready (threshold %.2f)", self.model_name, self._threshold)
        return self._model

    def score_frame(self, frame: np.ndarray[Any, Any]) -> float | None:
        """Feed one frame; return its score if the wake word fired, else ``None``.

        Public so that a front end owning its own audio loop -- the desktop UI watches
        for a button click and the wake word together, over a single consumer of the
        stream -- can use the detector without reimplementing the threshold and
        refractory rules, and without reaching into private attributes.

        :meth:`wait` is this method plus a loop.
        """
        model = self._ensure_loaded()
        # predict() is a few milliseconds of ONNX on 80 ms of audio; running it inline
        # is cheaper than the cost of handing it to a thread.
        scores = model.predict(frame)
        score = float(scores.get(self.model_name, 0.0))
        if score < self._threshold:
            return None

        now = time.monotonic()
        if now - self._last_fired < self._refractory_s:
            return None  # still the same utterance
        self._last_fired = now
        log.info("wake word fired (score %.2f)", score)
        self.reset()
        return score

    async def wait(self, frames: AsyncIterator[np.ndarray[Any, Any]]) -> TriggerInfo:
        self._ensure_loaded()
        async for frame in frames:
            score = self.score_frame(frame)
            if score is not None:
                return TriggerInfo(source=f"wakeword:{self.model_name}", score=score)

        # The audio stream ended -- the device went away or we are shutting down.
        raise ProviderUnavailable(
            "the audio stream ended while waiting for the wake word",
            remediation="Run `jarvis doctor` to check the input device is still present.",
        )

    def reset(self) -> None:
        """Clear the model's internal buffers so the next turn starts clean."""
        if self._model is not None:
            try:
                self._model.reset()
            except Exception:
                # Not all openWakeWord versions expose reset(); losing it only means
                # slightly staler activation history, which is not worth failing over.
                log.debug("wake word model has no reset(); continuing")
