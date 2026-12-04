"""Turning configuration into provider objects.

An explicit if/elif rather than a decorator-driven registry. A registry would be
shorter and would hide the two things that matter most here:

  * **imports are lazy**, inside each branch, because ``faster-whisper``,
    ``openwakeword`` and ``google-genai`` are optional extras. A registry that imports
    every adapter at module load would make a minimal install fail on startup;
  * **the mapping is greppable.** "Which class does ``tts.provider = piper`` build?" is
    answered by reading twelve lines, not by tracing decorator side effects.

Each builder raises :class:`~jarvis.runtime.errors.ProviderUnavailable` with a
remediation when a dependency or model is missing, so ``jarvis doctor`` can report the
exact fix rather than a traceback.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

from jarvis.config.settings import Settings
from jarvis.providers.llm.protocol import LLMProvider
from jarvis.providers.stt.protocol import STTProvider
from jarvis.providers.tts.protocol import TTSProvider
from jarvis.providers.wake.protocol import Trigger
from jarvis.runtime.errors import ConfigError

log = logging.getLogger("jarvis.providers.factory")


def build_llm(settings: Settings) -> LLMProvider:
    provider = settings.llm.provider

    if provider == "gemini":
        from jarvis.providers.llm.gemini import GeminiLLM

        return GeminiLLM(
            api_key=settings.require_gemini_key(),
            model=settings.llm.model,
            temperature=settings.llm.temperature,
            max_output_tokens=settings.llm.max_output_tokens,
            timeout_s=settings.llm.request_timeout_s,
        )

    if provider == "ollama":
        from jarvis.providers.llm.ollama import OllamaLLM

        # The Gemini default model name would be meaningless to Ollama, so fall back
        # to something it plausibly has rather than sending an obvious 404.
        model = settings.llm.model
        if model.startswith("gemini"):
            model = "qwen2.5:7b"
            log.warning("llm.model %r is not an Ollama model; using %s", settings.llm.model, model)
        return OllamaLLM(
            model=model,
            host=settings.llm.ollama_host,
            temperature=settings.llm.temperature,
            max_output_tokens=settings.llm.max_output_tokens,
            timeout_s=settings.llm.request_timeout_s,
        )

    if provider == "scripted":
        from jarvis.providers.llm.scripted import RuleBasedLLM

        return RuleBasedLLM()

    raise ConfigError(
        f"unknown LLM provider {provider!r}",
        remediation="Set JARVIS_LLM__PROVIDER to one of: gemini, ollama, scripted.",
    )


def provider_supports_vision(provider: str) -> bool:
    """Whether an LLM adapter can be shown an image, without building one.

    Asked of the adapter class rather than hardcoded against a provider name, so `doctor`
    keeps telling the truth if an adapter gains the capability. Importing the class is
    cheap; constructing one needs an API key, which a diagnostic should not require.
    """
    try:
        if provider == "gemini":
            from jarvis.providers.llm.gemini import GeminiLLM

            return bool(GeminiLLM.supports_vision)
        if provider == "ollama":
            from jarvis.providers.llm.ollama import OllamaLLM

            return bool(OllamaLLM.supports_vision)
        if provider == "scripted":
            from jarvis.providers.llm.scripted import RuleBasedLLM

            return bool(RuleBasedLLM.supports_vision)
    except Exception:  # pragma: no cover - an adapter whose import fails cannot see
        return False
    return False


def build_stt(settings: Settings) -> STTProvider:
    provider = settings.stt.provider

    if provider == "faster_whisper":
        from jarvis.providers.stt.faster_whisper import FasterWhisperSTT

        return FasterWhisperSTT(
            model=settings.stt.model,
            device=settings.stt.device,
            compute_type=settings.stt.compute_type,
            beam_size=settings.stt.beam_size,
            download_root=str(settings.paths.models_dir / "whisper"),
        )

    if provider == "scripted":
        from jarvis.providers.stt.scripted import ScriptedSTT

        return ScriptedSTT(transcripts=[])

    raise ConfigError(
        f"unknown STT provider {provider!r}",
        remediation="Set JARVIS_STT__PROVIDER to one of: faster_whisper, scripted.",
    )


def build_tts(settings: Settings) -> TTSProvider:
    provider = settings.tts.provider

    if provider == "kokoro":
        from jarvis.providers.tts.kokoro import KokoroTTS

        model_path, voices_path = resolve_kokoro_paths(settings)
        return KokoroTTS(
            model_path=model_path,
            voices_path=voices_path,
            voice=settings.tts.kokoro_voice,
            speed=settings.tts.kokoro_speed,
            output_device=settings.audio.output_device,
        )

    if provider == "piper":
        from jarvis.providers.tts.piper import PiperTTS

        return PiperTTS(
            voice_path=resolve_voice_path(settings),
            binary=settings.tts.piper_binary or default_piper_binary(settings),
            length_scale=settings.tts.length_scale,
            output_device=settings.audio.output_device,
        )

    if provider == "sapi":
        from jarvis.providers.tts.sapi import SapiTTS

        return SapiTTS()

    if provider == "null":
        from jarvis.providers.tts.null import NullTTS

        return NullTTS()

    raise ConfigError(
        f"unknown TTS provider {provider!r}",
        remediation="Set JARVIS_TTS__PROVIDER to one of: kokoro, piper, sapi, null.",
    )


def build_trigger(settings: Settings) -> Trigger:
    provider = settings.wake.provider

    if provider == "wake":
        from jarvis.providers.wake.openwakeword import OpenWakeWordTrigger

        return OpenWakeWordTrigger(
            model=settings.wake.model,
            threshold=settings.wake.threshold,
            refractory_s=settings.wake.refractory_s,
        )

    if provider == "console":
        from jarvis.providers.wake.console import ConsoleTrigger

        return ConsoleTrigger()

    raise ConfigError(
        f"unknown trigger provider {provider!r}",
        remediation="Set JARVIS_WAKE__PROVIDER to one of: wake, console.",
    )


# --- path resolution -------------------------------------------------------


def default_piper_binary(settings: Settings) -> Path | None:
    """Where ``scripts/fetch_models.py`` puts the Piper executable."""
    name = "piper.exe" if sys.platform == "win32" else "piper"
    candidate = settings.paths.models_dir / "piper" / name
    return candidate if candidate.exists() else None


def resolve_kokoro_paths(settings: Settings) -> tuple[Path, Path]:
    """Where the Kokoro model and voice bank live.

    Returns the paths whether or not the files exist -- ``KokoroTTS`` raises a
    ``ModelNotFoundError`` naming the fetch command, which reads better than anything
    this function could say.
    """
    base = settings.paths.models_dir / "kokoro"
    model = settings.tts.kokoro_model_path or base / "kokoro-v1.0.onnx"
    voices = settings.tts.kokoro_voices_path or base / "voices-v1.0.bin"
    return Path(model), Path(voices)


def resolve_voice_path(settings: Settings) -> Path:
    """Where the configured Piper voice should live.

    Returns the path whether or not the file exists -- ``PiperTTS`` raises a
    ``ModelNotFoundError`` naming the fetch command, which is a better message than
    anything this function could produce.
    """
    if settings.tts.voice_path is not None:
        return Path(settings.tts.voice_path)
    return settings.paths.models_dir / "piper" / "voices" / f"{settings.tts.voice}.onnx"


def build_fallback_tts(settings: Settings) -> TTSProvider:
    """A voice that will definitely work, for when the configured one will not.

    Tries SAPI (present on every Windows machine), then falls back to printing. Used by
    the CLI so a missing Piper download degrades to a usable assistant rather than a
    crash on the first thing he tries to say.
    """
    from jarvis.providers.tts.null import NullTTS
    from jarvis.providers.tts.sapi import SapiTTS

    sapi = SapiTTS()
    if sapi.is_available():
        return sapi
    return NullTTS()
