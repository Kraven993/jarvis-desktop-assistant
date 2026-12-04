"""Windows' built-in speech, as the fallback that always works.

Its purpose is that first run is never silent. Downloading a Piper binary and a voice
model is a step people put off, and an assistant that says nothing while you work out
why is a bad first impression. SAPI is already on the machine.

It does not sound like JARVIS. It picks a British voice if Windows has one installed
(Hazel or George, usually), which is the closest it gets.
"""

from __future__ import annotations

import asyncio
import logging
import time

from jarvis.runtime.errors import ProviderError, ProviderUnavailable

log = logging.getLogger("jarvis.providers.tts.sapi")

# Substrings of SAPI voice names worth preferring, best first.
_PREFERRED = ("george", "hazel", "susan", "english (united kingdom)")


class SapiTTS:
    """Speech via the Windows Speech API.

    A fresh COM object is created per utterance. SAPI's COM apartment model does not
    survive being shared across the worker threads ``asyncio.to_thread`` hands out, and
    creating one costs a millisecond.
    """

    name = "sapi"

    def __init__(self, voice: str = "auto", rate: int = 0) -> None:
        self.voice = voice
        self._rate = rate  # SAPI scale, -10..10. 0 is default; -1 sounds more measured.

    def is_available(self) -> bool:
        if not _on_windows():
            return False
        try:
            import win32com.client  # noqa: F401
        except ImportError:
            return False
        return True

    async def speak(self, text: str) -> float:
        text = text.strip()
        if not text:
            return 0.0
        if not _on_windows():
            raise ProviderUnavailable(
                "the SAPI voice is only available on Windows",
                remediation="Use the piper or null TTS provider instead.",
            )

        started = time.monotonic()
        try:
            await asyncio.to_thread(self._speak_blocking, text)
        except ImportError as exc:
            raise ProviderUnavailable(
                "pywin32 is not installed",
                remediation='Install it with: pip install -e ".[windows]"',
            ) from exc
        except Exception as exc:
            raise ProviderError(f"SAPI speech failed: {exc}") from exc
        return time.monotonic() - started

    def _speak_blocking(self, text: str) -> None:
        import pythoncom
        import win32com.client

        pythoncom.CoInitialize()
        try:
            speaker = win32com.client.Dispatch("SAPI.SpVoice")
            speaker.Rate = self._rate
            chosen = self._select_voice(speaker)
            if chosen is not None:
                speaker.Voice = chosen
            speaker.Speak(text)  # synchronous by default
        finally:
            pythoncom.CoUninitialize()

    def _select_voice(self, speaker: object) -> object | None:
        """Pick the most British-sounding installed voice, or leave the default alone."""
        try:
            voices = list(speaker.GetVoices())  # type: ignore[attr-defined]
        except Exception:
            return None

        if self.voice != "auto":
            for candidate in voices:
                if self.voice.lower() in candidate.GetDescription().lower():
                    return candidate
            log.warning("SAPI voice %r not found; using the system default", self.voice)
            return None

        for preference in _PREFERRED:
            for candidate in voices:
                if preference in candidate.GetDescription().lower():
                    return candidate
        return None

    def stop(self) -> None:
        """Not supported.

        Interrupting SAPI needs the speaking ``SpVoice`` instance, and a fresh one is
        created per utterance inside the worker thread (its COM apartment does not
        survive being shared). Holding that reference across threads to support Stop is
        not worth it for the fallback voice -- Piper is the one you actually use.
        """
        log.debug("SAPI playback cannot be interrupted; the utterance will finish")

    async def prewarm(self) -> None:
        """Nothing to warm: SAPI creates its voice per utterance, inside the worker
        thread, and a COM apartment does not survive being shared across threads."""
        return None

    async def close(self) -> None:
        return None


def _on_windows() -> bool:
    import sys

    return sys.platform == "win32"
