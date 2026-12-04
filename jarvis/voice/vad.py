"""Endpointing: deciding when you have finished speaking.

Frame energy against a noise floor *measured at the start of each utterance*, rather
than against a fixed threshold. That distinction is the whole reason this works: a
fixed RMS threshold is correct in exactly one room, and wrong in a lecture hall, a
noisy kitchen, or with a different microphone. Calibrating for 640 ms before judging
costs almost nothing and makes the thing portable.

This is honest about what it is. Energy VAD cannot tell speech from a door slamming,
and it will end an utterance early if you pause for longer than ``trailing_silence_s``
mid-sentence. A neural VAD (Silero, which runs on the same onnxruntime already pulled
in by the wake word model) is a Phase 2 swap behind this same interface. In a quiet
room, at a desk, this is genuinely fine.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np

log = logging.getLogger("jarvis.voice.vad")


class EndpointState(Enum):
    """What the endpointer thinks is happening."""

    CALIBRATING = "calibrating"
    WAITING = "waiting"  # calibrated, nobody has spoken yet
    SPEAKING = "speaking"
    DONE = "done"  # speech, then enough silence
    TIMED_OUT = "timed_out"  # hit max_utterance_s
    ABORTED = "aborted"  # nothing was ever said


@dataclass
class EndpointerConfig:
    sample_rate: int = 16000
    frame_size: int = 1280
    calibration_frames: int = 8
    speech_multiplier: float = 3.0
    absolute_floor_rms: float = 120.0
    trailing_silence_s: float = 0.8
    min_speech_s: float = 0.3
    max_utterance_s: float = 20.0
    #: Give up if nobody says anything after the trigger. Shorter than the utterance
    #: cap, because silence after "hey Jarvis" means you changed your mind.
    initial_silence_timeout_s: float = 4.0


class EnergyEndpointer:
    """Feeds on frames, says when the utterance is over."""

    def __init__(self, config: EndpointerConfig | None = None) -> None:
        self._config = config or EndpointerConfig()
        self._frame_duration = self._config.frame_size / self._config.sample_rate
        self.reset()

    def reset(self) -> None:
        self._state = EndpointState.CALIBRATING
        self._noise_samples: list[float] = []
        self._threshold = self._config.absolute_floor_rms
        self._speech_frames = 0
        self._silence_frames = 0
        self._total_frames = 0

    @property
    def state(self) -> EndpointState:
        return self._state

    @property
    def threshold(self) -> float:
        """The RMS above which a frame counts as speech. Useful when tuning."""
        return self._threshold

    def feed(self, frame: np.ndarray[Any, Any]) -> EndpointState:
        """Process one frame and return the current state."""
        self._total_frames += 1
        rms = _rms(frame)

        if self._state is EndpointState.CALIBRATING:
            self._noise_samples.append(rms)
            if len(self._noise_samples) >= self._config.calibration_frames:
                floor = sum(self._noise_samples) / len(self._noise_samples)
                self._threshold = max(
                    floor * self._config.speech_multiplier, self._config.absolute_floor_rms
                )
                self._state = EndpointState.WAITING
                log.debug(
                    "endpointer calibrated: floor=%.0f threshold=%.0f", floor, self._threshold
                )
            return self._state

        elapsed = self._total_frames * self._frame_duration
        if elapsed >= self._config.max_utterance_s:
            self._state = EndpointState.TIMED_OUT
            return self._state

        is_speech = rms >= self._threshold

        if self._state is EndpointState.WAITING:
            if is_speech:
                self._state = EndpointState.SPEAKING
                self._speech_frames = 1
                self._silence_frames = 0
            elif elapsed >= self._config.initial_silence_timeout_s:
                self._state = EndpointState.ABORTED
            return self._state

        # SPEAKING
        if is_speech:
            self._speech_frames += 1
            self._silence_frames = 0
            return self._state

        self._silence_frames += 1
        silence_s = self._silence_frames * self._frame_duration
        speech_s = self._speech_frames * self._frame_duration
        if silence_s >= self._config.trailing_silence_s:
            if speech_s >= self._config.min_speech_s:
                self._state = EndpointState.DONE
            else:
                # Too short to be a command -- a cough, a chair, a stray consonant.
                # Go back to waiting rather than transcribing noise.
                self._state = EndpointState.WAITING
                self._speech_frames = 0
                self._silence_frames = 0
        return self._state


try:  # numpy belongs to the optional voice extra, but this module is unit-tested without it
    import numpy as _np
except ImportError:  # pragma: no cover - exercised only in a minimal install
    _np = None  # type: ignore[assignment]


def _rms(frame: np.ndarray[Any, Any]) -> float:
    """Root-mean-square amplitude of an int16 frame.

    Always computed in float: squaring int16 samples in place overflows at anything
    above about 180, which would make loud speech read as quiet.
    """
    if len(frame) == 0:
        return 0.0
    if _np is not None:
        return float(_np.sqrt(_np.mean(_np.square(_np.asarray(frame, dtype=_np.float64)))))
    total = sum(float(sample) * float(sample) for sample in frame)
    return math.sqrt(total / len(frame))
