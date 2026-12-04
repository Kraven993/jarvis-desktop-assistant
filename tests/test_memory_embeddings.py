"""Embedding providers: determinism, serialisation, the factory, graceful absence.

Run:  .venv\\Scripts\\python.exe -m pytest tests/test_memory_embeddings.py
"""

from __future__ import annotations

from jarvis.config.settings import Settings
from jarvis.memory.embeddings import (
    HashingEmbedder,
    OnnxEmbedder,
    build_embedder,
    cosine,
    from_blob,
    to_blob,
)


def test_hashing_embedder_is_deterministic() -> None:
    a = HashingEmbedder().embed(["the user prefers python"])[0]
    b = HashingEmbedder().embed(["the user prefers python"])[0]
    assert a == b


def test_hashing_embedder_returns_unit_vectors() -> None:
    vec = HashingEmbedder(dim=64).embed(["something with words in it"])[0]
    assert len(vec) == 64
    assert abs(sum(x * x for x in vec) - 1.0) < 1e-6


def test_hashing_embedder_handles_empty_text() -> None:
    vec = HashingEmbedder().embed([""])[0]
    assert all(x == 0.0 for x in vec)


def test_related_text_scores_higher_than_unrelated() -> None:
    e = HashingEmbedder()
    base, near, far = e.embed(
        [
            "the user prefers concise answers",
            "the user likes short replies",
            "the capital of France",
        ]
    )
    assert cosine(base, near) > cosine(base, far)


def test_char_ngrams_give_fuzzy_matching() -> None:
    e = HashingEmbedder()
    a, b = e.embed(["python programming", "pythonic programmer"])
    assert cosine(a, b) > 0.3  # shared stems, not identical words


def test_blob_round_trips() -> None:
    vec = HashingEmbedder(dim=32).embed(["round trip me"])[0]
    restored = from_blob(to_blob(vec))
    assert len(restored) == len(vec)
    assert max(abs(x - y) for x, y in zip(restored, vec, strict=True)) < 1e-5


def test_cosine_of_mismatched_lengths_is_zero() -> None:
    assert cosine([1.0, 0.0], [1.0, 0.0, 0.0]) == 0.0
    assert cosine([], [1.0]) == 0.0


# --- factory ------------------------------------------------------------


def test_factory_default_is_hashing_when_no_model_present(settings: Settings) -> None:
    assert settings.memory.embedding_provider == "auto"
    assert build_embedder(settings).name == "hashing"


def test_factory_honours_an_explicit_choice(settings: Settings) -> None:
    settings.memory.embedding_provider = "none"
    assert build_embedder(settings).name == "none"
    settings.memory.embedding_provider = "hashing"
    assert build_embedder(settings).name == "hashing"


def test_none_provider_yields_empty_vectors(settings: Settings) -> None:
    settings.memory.embedding_provider = "none"
    embedder = build_embedder(settings)
    assert embedder.embed(["anything"]) == [[]]


def test_onnx_embedder_reports_unavailable_without_files(tmp_path) -> None:
    embedder = OnnxEmbedder(tmp_path / "embeddings")
    assert embedder.is_available() is False
    assert "not downloaded" in embedder.is_available_verbose()
