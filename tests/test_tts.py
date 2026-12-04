"""The TTS providers: contract, lifecycle, and cleanup.

None of this needs a model on disk or a sound card. It checks that each provider
satisfies the :class:`TTSProvider` protocol, degrades sensibly when its assets are
missing, and does not leak resources on ``close()``.
"""

from __future__ import annotations

import inspect

import pytest

from jarvis.providers.tts.kokoro import KokoroTTS
from jarvis.providers.tts.null import NullTTS
from jarvis.providers.tts.protocol import TTSProvider


@pytest.fixture
def missing_kokoro(tmp_path):
    """A Kokoro provider pointed at paths that do not exist."""
    return KokoroTTS(
        model_path=tmp_path / "kokoro.onnx",
        voices_path=tmp_path / "voices.bin",
        voice="bm_daniel",
    )


def test_kokoro_satisfies_the_provider_protocol(missing_kokoro) -> None:
    provider: TTSProvider = missing_kokoro
    for member in ("speak", "is_available", "stop", "prewarm", "close"):
        assert hasattr(provider, member), member
    assert provider.name == "kokoro"
    assert provider.voice == "bm_daniel"


def test_kokoro_reports_unavailable_when_the_model_is_missing(missing_kokoro) -> None:
    assert missing_kokoro.is_available() is False


async def test_prewarm_never_raises_when_assets_are_missing(missing_kokoro) -> None:
    # A provider that cannot warm up should be cold, not an exception on startup.
    await missing_kokoro.prewarm()


async def test_speak_on_a_missing_model_raises_a_useful_error(missing_kokoro) -> None:
    from jarvis.runtime.errors import JarvisError

    with pytest.raises(JarvisError) as caught:
        await missing_kokoro.speak("Good evening, sir.")
    # The message should point at the fetch command, not just fail opaquely.
    assert "kokoro" in str(caught.value).lower()


async def test_empty_text_is_a_no_op(missing_kokoro) -> None:
    assert await missing_kokoro.speak("   ") == 0.0


def test_stop_is_safe_with_nothing_playing(missing_kokoro) -> None:
    missing_kokoro.stop()  # must not raise


async def test_close_is_idempotent_and_blocks_further_use(missing_kokoro) -> None:
    await missing_kokoro.close()
    await missing_kokoro.close()  # again, still fine
    from jarvis.runtime.errors import JarvisError

    with pytest.raises(JarvisError):
        await missing_kokoro.speak("anything")


def test_kokoro_language_follows_the_voice_prefix(tmp_path) -> None:
    british = KokoroTTS(tmp_path / "m", tmp_path / "v", voice="bm_daniel")
    american = KokoroTTS(tmp_path / "m", tmp_path / "v", voice="am_michael")
    assert british._lang == "en-gb"
    assert american._lang == "en-us"


def test_speak_is_a_coroutine_so_the_gui_can_await_it() -> None:
    assert inspect.iscoroutinefunction(KokoroTTS.speak)
    assert inspect.iscoroutinefunction(NullTTS.speak)


def test_factory_builds_kokoro_by_default(settings) -> None:
    from jarvis.providers import factory

    provider = factory.build_tts(settings)
    assert provider.name == "kokoro"
    assert provider.voice == "bm_daniel"


def test_factory_still_builds_piper_when_asked(settings) -> None:
    from jarvis.providers import factory

    settings.tts.provider = "piper"
    provider = factory.build_tts(settings)
    assert provider.name == "piper"
