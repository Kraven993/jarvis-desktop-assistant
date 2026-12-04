"""The voice turn, start to finish.

    trigger -> record -> transcribe -> agent -> speak

Everything it does is announced on the bus; it holds no reference to any UI. That is
what lets ``jarvis listen`` render a live console while the same pipeline could later
drive a tray icon or an overlay without modification.

Failure policy: **one bad turn must not end the session.** A failed transcription, an
unreachable model, a speech error -- each publishes a :class:`TurnFailed`, apologises
out loud if it can, and goes back to waiting. The only things that stop the loop are
the user interrupting it and the microphone genuinely disappearing.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from typing import TYPE_CHECKING, Any

from jarvis.config.settings import Settings
from jarvis.core.agent.loop import AgentLoop
from jarvis.providers.stt.protocol import STTProvider
from jarvis.providers.tts.protocol import TTSProvider
from jarvis.providers.wake.protocol import Trigger
from jarvis.runtime.bus import EventBus
from jarvis.runtime.errors import AudioError, JarvisError
from jarvis.runtime.events import (
    ListeningStarted,
    ListeningStopped,
    SpeechFinished,
    SpeechStarted,
    TranscriptionStarted,
    TranscriptReady,
    TriggerFired,
    TurnCompleted,
    TurnFailed,
)
from jarvis.voice.audio_io import AudioCapture
from jarvis.voice.progress_narrator import ProgressNarrator
from jarvis.voice.vad import EndpointerConfig, EndpointState, EnergyEndpointer

if TYPE_CHECKING:
    import numpy as np

log = logging.getLogger("jarvis.voice.pipeline")

_APOLOGY = "I did not catch that."
_TROUBLE = "Something went wrong on my end, I'm afraid."


class VoicePipeline:
    """Runs voice turns until stopped."""

    def __init__(
        self,
        capture: AudioCapture,
        trigger: Trigger,
        stt: STTProvider,
        tts: TTSProvider,
        agent: AgentLoop,
        settings: Settings,
        bus: EventBus,
    ) -> None:
        self._capture = capture
        self._trigger = trigger
        self._stt = stt
        self._tts = tts
        self._agent = agent
        self._settings = settings
        self._bus = bus
        # Owns every call to `tts.speak` from here on (Phase 8F): progress narration
        # and the authoritative `_speak`/`_try_say` below both go through it, so the
        # two can never play over each other. See its own module docstring.
        self._narrator = ProgressNarrator(
            tts,
            bus,
            enabled=settings.progress.enabled,
            min_interval_s=settings.progress.min_interval_s,
        )
        self._endpointer = EnergyEndpointer(
            EndpointerConfig(
                sample_rate=settings.audio.sample_rate,
                frame_size=settings.audio.frame_size,
                calibration_frames=settings.vad.calibration_frames,
                speech_multiplier=settings.vad.speech_multiplier,
                absolute_floor_rms=settings.vad.absolute_floor_rms,
                trailing_silence_s=settings.vad.trailing_silence_s,
                min_speech_s=settings.vad.min_speech_s,
                max_utterance_s=settings.vad.max_utterance_s,
                initial_silence_timeout_s=settings.vad.initial_silence_timeout_s,
            )
        )
        self._running = False
        #: The turn currently in flight, so it can be cancelled on its own.
        self._turn: asyncio.Task[None] | None = None

    async def run_forever(self, session_id: str) -> None:
        """Handle turns until stopped or the microphone goes away."""
        self._capture.start()
        # Load the voice now rather than during the first reply. Providers that have
        # nothing to warm return immediately, and a provider that cannot warm is
        # simply cold -- never a reason to refuse to start.
        # Speech recognition too: otherwise the first spoken command waits ~3 s for Whisper
        # to load. Both happen while the window is already up and the button works.
        for provider in (self._tts, self._stt):
            prewarm = getattr(provider, "prewarm", None)
            if prewarm is None:
                continue
            try:
                await prewarm()
            except Exception:
                log.debug("could not pre-warm %s", getattr(provider, "name", "a provider"),
                          exc_info=True)
        self._running = True
        try:
            while self._running:
                # Each turn is its own task so that :meth:`cancel_turn` can abandon the
                # current one without taking the loop down with it.
                self._turn = asyncio.create_task(self.run_once(session_id))
                try:
                    await self._turn
                except asyncio.CancelledError:
                    if not self._running:
                        raise  # we are shutting down, not skipping a turn
                    log.info("turn cancelled by the user")
                    await self._bus.publish(TurnCompleted(reason="cancelled"))
                except AudioError:
                    raise  # the device is gone; there is nothing to recover to
                # The apology is spoken *before* the turn is declared over. Spoken after
                # it, its speech events arrived once the turn had ended, and the desktop
                # interface was left on "Thinking" with every control refusing a new turn.
                except JarvisError as exc:
                    log.error("turn failed: %s", exc)
                    await self._bus.publish(TurnFailed(stage="turn", error=str(exc)))
                    await self._try_say(_TROUBLE)
                    await self._bus.publish(TurnCompleted(reason="failed"))
                except Exception as exc:
                    log.exception("unexpected error during a turn")
                    await self._bus.publish(TurnFailed(stage="turn", error=str(exc)))
                    await self._try_say(_TROUBLE)
                    await self._bus.publish(TurnCompleted(reason="failed"))
                finally:
                    self._turn = None
        finally:
            self._capture.stop()
            self._narrator.close()
            # Release the voice: a Piper spare subprocess, or Kokoro's ONNX session.
            # Reached on every exit -- shutdown, cancellation, a dead microphone.
            close = getattr(self._tts, "close", None)
            if close is not None:
                with contextlib.suppress(Exception):
                    await close()

    def stop(self) -> None:
        """End the loop after the current turn."""
        self._running = False

    def cancel_turn(self) -> bool:
        """Abandon the turn in progress. Returns whether there was one.

        Stops playback first, through the narrator rather than the provider directly:
        speech runs on a worker thread inside ``asyncio.to_thread``, which cancellation
        cannot interrupt, so without this the assistant would keep talking after you
        asked it to stop -- and going through the narrator also clears any progress
        phrase still pending, so a stale "Checking your calendar..." cannot start up
        immediately after.
        """
        try:
            self._narrator.interrupt()
        except Exception:
            log.exception("could not stop playback")

        if self._turn is None or self._turn.done():
            return False
        self._turn.cancel()
        return True

    async def run_once(self, session_id: str) -> None:
        """One complete turn: wait, listen, transcribe, think, speak."""
        info = await self._trigger.wait(self._capture.frames())
        await self._bus.publish(TriggerFired(source=info.source, score=info.score))

        # Drop whatever is buffered so the wake phrase itself is not transcribed.
        self._capture.drain()

        if info.text:
            # Typed at the desktop command line: the same agent and the same spoken
            # answer, without recording or transcribing anything.
            await self._bus.publish(TranscriptReady(text=info.text, latency_s=0.0))
            result = await self._agent.run(info.text, session_id)
            if result.text:
                await self._speak(result.text)
            await self._bus.publish(TurnCompleted(reason="answered"))
            return

        audio, reason, duration = await self._record_utterance()
        await self._bus.publish(ListeningStopped(duration_s=duration, reason=reason))

        if audio is None:
            log.info("no speech captured (%s)", reason)
            await self._bus.publish(TurnCompleted(reason="no_speech"))
            return

        started = time.monotonic()
        await self._bus.publish(TranscriptionStarted(duration_s=duration))
        transcript = await self._stt.transcribe(_to_float32(audio))
        await self._bus.publish(
            TranscriptReady(text=transcript.text, latency_s=time.monotonic() - started)
        )
        if transcript.is_empty:
            await self._try_say(_APOLOGY)
            await self._bus.publish(TurnCompleted(reason="no_speech"))
            return

        result = await self._agent.run(transcript.text, session_id)
        if result.text:
            await self._speak(result.text)
        await self._bus.publish(TurnCompleted(reason="answered"))

    async def _record_utterance(self) -> tuple[Any | None, str, float]:
        """Collect frames until the endpointer says the utterance is over."""
        self._endpointer.reset()
        await self._bus.publish(ListeningStarted())

        frames: list[Any] = []
        started = time.monotonic()

        async for frame in self._capture.frames():
            frames.append(frame)
            state = self._endpointer.feed(frame)
            if state is EndpointState.DONE:
                return _concatenate(frames), "silence", time.monotonic() - started
            if state is EndpointState.TIMED_OUT:
                return _concatenate(frames), "max_duration", time.monotonic() - started
            if state is EndpointState.ABORTED:
                return None, "no_speech", time.monotonic() - started

        return None, "stream_ended", time.monotonic() - started

    async def _speak(self, text: str) -> None:
        await self._bus.publish(SpeechStarted(text=text))
        duration = await self._narrator.say_now(text)
        await self._bus.publish(SpeechFinished(duration_s=duration))
        # Anything the microphone picked up while he was talking is his own voice.
        self._capture.drain()

    async def _try_say(self, text: str) -> None:
        """Speak, tolerating a broken voice.

        Used on the error paths, where failing to apologise must not itself raise --
        that would turn one bad turn into a dead session.
        """
        try:
            await self._speak(text)
        except Exception:
            log.exception("could not speak the error message")


def _concatenate(frames: list[Any]) -> Any:
    import numpy as np

    return np.concatenate(frames) if frames else np.zeros(0, dtype=np.int16)


def _to_float32(audio: Any) -> np.ndarray[Any, Any]:
    """Convert int16 samples to the float32 range [-1, 1] that Whisper expects."""
    import numpy as np

    return audio.astype(np.float32) / 32768.0
