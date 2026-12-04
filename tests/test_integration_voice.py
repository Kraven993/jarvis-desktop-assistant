"""The real voice stack, with real models. Deselected by default.

Run:  .venv\\Scripts\\python.exe -m pytest tests/test_integration_voice.py -m integration

Needs the models on disk (``python scripts/fetch_models.py --all``). No microphone and
no speakers are required: the synthesiser's output is fed straight into Whisper rather than
through the sound card, which turns "does the voice stack work" into an assertion
instead of something you have to listen to.

Everything here is marked ``integration`` and excluded from the default run, so
``pytest`` stays green on a machine with none of this installed.
"""

from __future__ import annotations

import pytest

from jarvis.config.settings import load_settings
from jarvis.providers import factory
from jarvis.providers.stt.faster_whisper import FasterWhisperSTT

np = pytest.importorskip("numpy")

pytestmark = pytest.mark.integration

PHRASE = "Good evening. The DAA assignment is due on Friday."


@pytest.fixture(scope="module")
def real_settings():
    """Deliberately uses the real ~/.jarvis, because that is where the models are."""
    return load_settings()


@pytest.fixture(scope="module")
def tts(real_settings):
    provider = factory.build_tts(real_settings)
    if not provider.is_available():
        pytest.skip(
            f"the {provider.name} voice is not set up. "
            "Run: python scripts/fetch_models.py --all"
        )
    return provider


@pytest.fixture(scope="module")
def stt(real_settings):
    return FasterWhisperSTT(
        model=real_settings.stt.model,
        download_root=str(real_settings.paths.models_dir / "whisper"),
    )


def _to_whisper_input(audio, sample_rate: int):
    """The voice renders at its own rate; Whisper wants 16 kHz float32 in [-1, 1].

    Linear interpolation is not a good resampler, but it is good enough to prove the
    pipeline, and the real pipeline never needs it -- the microphone captures at 16 kHz
    directly.
    """
    as_float = audio.astype(np.float32) / 32768.0
    indices = np.linspace(0, len(as_float) - 1, int(len(as_float) * 16000 / sample_rate))
    return np.interp(indices, np.arange(len(as_float)), as_float).astype(np.float32)


async def test_the_voice_synthesises_audible_speech(tts) -> None:
    audio = await tts.synthesize(PHRASE)
    sample_rate = tts._sample_rate

    assert len(audio) > sample_rate * 0.5, "less than half a second of audio for a full sentence"
    assert int(np.abs(audio).max()) > 1000, "audio is silent or near-silent"


async def test_a_sentence_survives_the_round_trip(tts, stt) -> None:
    """Synthesise, transcribe, and check the words come back.

    This is the single most valuable test in the suite for the voice path: it exercises
    the configured synthesiser, the sample-rate handling, the PCM conversion, and the
    Whisper model in one assertion.
    """
    audio = await tts.synthesize(PHRASE)
    transcript = await stt.transcribe(_to_whisper_input(audio, tts._sample_rate))

    heard = transcript.text.lower()
    for word in ("evening", "assignment", "friday"):
        assert word in heard, f"{word!r} did not survive: heard {transcript.text!r}"


async def test_transcription_latency_is_bounded(tts, stt) -> None:
    """Guards the number quoted in the docs, so it cannot rot silently.

    On this laptop a short utterance costs a near-constant 1.1-1.3s. The bound is
    generous because a cold cache or a busy machine legitimately doubles it; the point
    is to catch an order-of-magnitude regression, not to benchmark.
    """
    audio = await tts.synthesize("What time is it?")
    whisper_input = _to_whisper_input(audio, tts._sample_rate)

    await stt.transcribe(whisper_input)  # warm the engine
    transcript = await stt.transcribe(whisper_input)

    assert transcript.latency_s < 5.0, (
        f"transcription took {transcript.latency_s:.1f}s; something has regressed badly"
    )


def test_the_wake_word_model_loads_and_stays_quiet() -> None:
    """It should load, and it should not fire on speech that is not the wake phrase."""
    openwakeword = pytest.importorskip("openwakeword.model")

    model = openwakeword.Model(wakeword_models=["hey_jarvis"], inference_framework="onnx")
    silence = np.zeros(1280, dtype=np.int16)
    scores = model.predict(silence)

    assert "hey_jarvis" in scores
    assert scores["hey_jarvis"] < 0.5, "the wake word fired on silence"
