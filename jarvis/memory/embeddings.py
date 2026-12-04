"""Turning a memory into a vector, so retrieval can match meaning and not just words.

The contract is small on purpose (:class:`EmbeddingProvider`): given some strings,
return a unit vector each. Everything above -- similarity, ranking, thresholds -- is
the retriever's job, and the provider can be swapped without touching it.

Two providers ship:

* :class:`HashingEmbedder` -- the default. Pure Python, no model to download, no
  optional dependency. It hashes word tokens and character n-grams into a fixed-width
  vector, so "python" and "pythonic" land near each other and a typo does not sink a
  match. It is a strong *lexical/fuzzy* signal, not true semantics: "language" and
  "Python" share nothing, so it will not connect them on its own. Combined with the
  hybrid retriever's keyword and importance terms it still handles most real queries.

* :class:`OnnxEmbedder` -- optional. A small sentence-transformer exported to ONNX
  (~90 MB), run on CPU via onnxruntime. Real cross-vocabulary semantics. Used only
  when ``onnxruntime`` and ``tokenizers`` are installed *and* the model files are
  present under ``~/.jarvis/models/embeddings/``; otherwise the factory falls back to
  hashing and says so. Fetch it with ``python scripts/fetch_models.py --embeddings``.

Neither provider needs numpy: vectors are plain ``list[float]``, serialised to the
database as a little-endian float32 ``array``.
"""

from __future__ import annotations

import array
import hashlib
import logging
import math
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    from jarvis.config.settings import Settings

log = logging.getLogger("jarvis.memory.embeddings")

_WORD_RE = re.compile(r"[a-z0-9]+")


class EmbeddingProvider(Protocol):
    """Produces a unit vector for each input string."""

    name: str
    dim: int

    def is_available(self) -> bool: ...

    def embed(self, texts: list[str]) -> list[list[float]]: ...


# --- serialisation ---------------------------------------------------------


def to_blob(vector: list[float]) -> bytes:
    return array.array("f", vector).tobytes()


def from_blob(blob: bytes) -> list[float]:
    out = array.array("f")
    out.frombytes(blob)
    return list(out)


def cosine(a: list[float], b: list[float]) -> float:
    """Dot product. Both inputs are expected to be unit vectors already; this stays
    correct (just not normalised) if they are not."""
    if not a or not b or len(a) != len(b):
        return 0.0
    return sum(x * y for x, y in zip(a, b, strict=False))


def _normalise(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vec))
    if norm == 0.0:
        return vec
    return [x / norm for x in vec]


# --- the zero-dependency default ----------------------------------------


class HashingEmbedder:
    """Hashes word tokens and character n-grams into a fixed-width unit vector."""

    name = "hashing"

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim

    def is_available(self) -> bool:
        return True

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(text) for text in texts]

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        tokens = _WORD_RE.findall(text.lower())
        if not tokens:
            return vec
        for token in tokens:
            self._add(vec, f"w:{token}", 1.0)
            padded = f"^{token}$"
            for n in (3, 4):
                for i in range(len(padded) - n + 1):
                    self._add(vec, f"c:{padded[i : i + n]}", 0.5)
        return _normalise(vec)

    def _add(self, vec: list[float], feature: str, weight: float) -> None:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        bucket = int.from_bytes(digest, "little") % self.dim
        # Sign hashing keeps unrelated features from only ever adding up.
        sign = 1.0 if digest[0] & 1 else -1.0
        vec[bucket] += sign * weight


# --- the optional semantic model --------------------------------------


class OnnxEmbedder:
    """A sentence-transformer exported to ONNX, run on CPU. Optional."""

    name = "onnx"

    def __init__(self, model_dir: Path, dim: int = 384) -> None:
        self._model_dir = Path(model_dir)
        self.dim = dim
        self._session: Any = None
        self._tokenizer: Any = None

    @property
    def _model_path(self) -> Path:
        return self._model_dir / "model.onnx"

    @property
    def _tokenizer_path(self) -> Path:
        return self._model_dir / "tokenizer.json"

    def is_available(self) -> bool:
        if not self._model_path.exists() or not self._tokenizer_path.exists():
            return False
        try:
            import onnxruntime  # noqa: F401
            import tokenizers  # noqa: F401
        except ImportError:
            return False
        return True

    def _ensure_loaded(self) -> None:
        if self._session is not None:
            return
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self._tokenizer = Tokenizer.from_file(str(self._tokenizer_path))
        self._tokenizer.enable_truncation(max_length=256)
        self._session = ort.InferenceSession(
            str(self._model_path), providers=["CPUExecutionProvider"]
        )
        log.info("loaded ONNX embedding model from %s", self._model_dir)

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        self._ensure_loaded()
        assert self._tokenizer is not None and self._session is not None

        encodings = self._tokenizer.encode_batch([t or " " for t in texts])
        max_len = max(len(e.ids) for e in encodings)
        input_ids = [e.ids + [0] * (max_len - len(e.ids)) for e in encodings]
        attention = [
            e.attention_mask + [0] * (max_len - len(e.attention_mask)) for e in encodings
        ]

        feeds: dict[str, Any] = {}
        wanted = {i.name for i in self._session.get_inputs()}
        if "input_ids" in wanted:
            feeds["input_ids"] = input_ids
        if "attention_mask" in wanted:
            feeds["attention_mask"] = attention
        if "token_type_ids" in wanted:
            feeds["token_type_ids"] = [[0] * max_len for _ in texts]

        outputs = self._session.run(None, feeds)
        token_vectors = outputs[0]  # (batch, seq, hidden)
        return [
            _normalise(_mean_pool(token_vectors[b], attention[b]))
            for b in range(len(texts))
        ]

    def is_available_verbose(self) -> str:
        if not self._model_path.exists():
            return "model.onnx not downloaded"
        if not self._tokenizer_path.exists():
            return "tokenizer.json not downloaded"
        try:
            import onnxruntime  # noqa: F401
            import tokenizers  # noqa: F401
        except ImportError:
            return "onnxruntime / tokenizers not installed"
        return "ready"


def _mean_pool(token_vectors: Any, mask: list[int]) -> list[float]:
    hidden = len(token_vectors[0])
    summed = [0.0] * hidden
    count = 0
    for vec, m in zip(token_vectors, mask, strict=False):
        if not m:
            continue
        count += 1
        for i in range(hidden):
            summed[i] += float(vec[i])
    if count == 0:
        return summed
    return [x / count for x in summed]


# --- factory ---------------------------------------------------------


def build_embedder(settings: Settings) -> EmbeddingProvider:
    """Pick an embedding provider from configuration and what is actually installed.

    ``auto`` (the default) uses the ONNX model when it is fully available and falls
    back to hashing otherwise. ``hashing`` and ``onnx`` force one; ``none`` disables
    semantic vectors (retrieval then leans entirely on keyword + importance + recency).
    """
    choice = settings.memory.embedding_provider.strip().lower()
    model_dir = settings.paths.models_dir / "embeddings"

    if choice == "none":
        return _NullEmbedder()
    if choice == "hashing":
        return HashingEmbedder(dim=settings.memory.hashing_dim)
    if choice == "onnx":
        return OnnxEmbedder(model_dir)

    # auto
    onnx = OnnxEmbedder(model_dir)
    if onnx.is_available():
        return onnx
    log.debug(
        "semantic embedding model not available (%s); using the hashing embedder",
        onnx.is_available_verbose(),
    )
    return HashingEmbedder(dim=settings.memory.hashing_dim)


class _NullEmbedder:
    """No vectors at all. Retrieval falls back to keyword + importance + recency."""

    name = "none"
    dim = 0

    def is_available(self) -> bool:
        return True

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [[] for _ in texts]
