"""The Phase-1 keyed-fact API, now a thin view over the Phase-2C memory store.

Phase 1 had its own ``facts`` table. Phase 2C folded it into ``memories`` (the
migration carried every row across), and this module became a compatibility layer:
same method names, same behaviour, same ranking semantics -- so ``jarvis memory`` and
any keyed ``remember_fact`` call keep working -- but backed by the one store that
``LongTermMemory`` also writes to. There is no second table to drift.

A :class:`~jarvis.memory.protocol.Fact` is just a narrow projection of a
:class:`~jarvis.memory.types.MemoryRecord`: key, value, category (the memory's type),
source, timestamps.

The keyword-and-recency ``search`` below is unchanged from Phase 1 on purpose. It has
a documented contract that tests pin (a query of nothing but stopwords falls back to
recent facts; content words that match nothing return nothing), and the richer hybrid
retrieval lives in :mod:`jarvis.memory.retrieval` for the agent loop to use instead.
"""

from __future__ import annotations

import re
import time

from jarvis.memory.longterm import LongTermMemory
from jarvis.memory.protocol import Fact
from jarvis.memory.types import Confidence, MemoryRecord, MemorySource, MemoryType

_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "but", "by", "do", "does", "for",
        "from", "had", "has", "have", "he", "his", "how", "i", "if", "in", "is", "it",
        "its", "me", "my", "of", "on", "or", "she", "that", "the", "their", "them",
        "then", "there", "they", "this", "to", "was", "were", "what", "when", "where",
        "which", "who", "why", "will", "with", "you", "your",
    }
)
_WORD_RE = re.compile(r"[a-z0-9']+")
_RECENCY_WINDOW_S = 7 * 24 * 3600.0
_RECENCY_WEIGHT = 0.5

_CATEGORY_TO_TYPE = {
    "preference": MemoryType.PREFERENCE,
    "project": MemoryType.PROJECT,
    "person": MemoryType.RELATIONSHIP,
    "relationship": MemoryType.RELATIONSHIP,
    "instruction": MemoryType.INSTRUCTION,
    "routine": MemoryType.ROUTINE,
    "personal_fact": MemoryType.PERSONAL_FACT,
    "fact": MemoryType.PERSONAL_FACT,
}


class SemanticMemory:
    """Keyed facts with keyword-and-recency retrieval, over ``LongTermMemory``."""

    def __init__(self, longterm: LongTermMemory) -> None:
        self._lt = longterm

    def remember(
        self, key: str, value: str, category: str = "general", source: str = "user"
    ) -> Fact:
        key = key.strip().lower().replace(" ", "_")
        if not key:
            raise ValueError("a fact needs a non-empty key")
        mtype = _CATEGORY_TO_TYPE.get(category.strip().lower(), MemoryType.NOTE)
        src = (
            MemorySource.AUTO_EXTRACTED
            if source == "auto"
            else MemorySource.EXPLICIT_REQUEST
        )
        record = self._lt.upsert_keyed(
            key=key, content=value, type=mtype, confidence=Confidence.HIGH, source=src
        )
        return _to_fact(record)

    def forget(self, key: str) -> bool:
        record = self._lt.get_by_key(key.strip().lower().replace(" ", "_"))
        if record is None:
            return False
        return self._lt.deactivate(record.id, reason="forget_fact")

    def get(self, key: str) -> Fact | None:
        record = self._lt.get_by_key(key.strip().lower().replace(" ", "_"))
        return _to_fact(record) if record else None

    def all(self, limit: int = 100) -> list[Fact]:
        return [_to_fact(r) for r in self._lt.records(active=True, limit=limit)]

    def search(self, query: str, limit: int = 10) -> list[Fact]:
        """Rank facts by keyword overlap, breaking ties by recency.

        A query with no usable terms (empty, or nothing but stopwords) falls back to
        the most recently updated facts. A query that has content words and matches
        nothing returns nothing. See the module docstring.
        """
        terms = _tokenise(query)
        candidates = self.all(limit=1000)
        if not terms:
            return candidates[:limit]

        now = time.time()
        scored: list[tuple[float, Fact]] = []
        for fact in candidates:
            haystack = _tokenise(f"{fact.key.replace('_', ' ')} {fact.value} {fact.category}")
            if not haystack:
                continue
            overlap = len(terms & haystack)
            if overlap == 0:
                continue
            relevance = overlap / len(terms)
            age = max(0.0, now - fact.updated_at)
            recency = max(0.0, 1.0 - age / _RECENCY_WINDOW_S)
            scored.append((relevance + _RECENCY_WEIGHT * recency, fact))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [fact for _score, fact in scored[:limit]]


def _tokenise(text: str) -> set[str]:
    return {word for word in _WORD_RE.findall(text.lower()) if word not in _STOPWORDS}


def _to_fact(record: MemoryRecord) -> Fact:
    return Fact(
        key=record.key or f"mem_{record.id[:8]}",
        value=record.content,
        category=str(record.type),
        source=str(record.source),
        created_at=record.created_at,
        updated_at=record.updated_at,
    )
