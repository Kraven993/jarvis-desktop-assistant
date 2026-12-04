"""Choosing which memories, if any, belong in this turn's context.

The objective is *relevance*, not nearest-vector. A memory that literally says
"physics teacher - SI units" must beat a memory that merely shares the word "teacher",
and neither should appear at all for "what time is it?". So the score blends several
signals and then a threshold and a budget decide what actually gets injected:

    relevance = semantic cosine  +  keyword overlap        (the "is this on topic" part)
    score     = relevance  weighted by confidence, importance, standing authority,
                and a little recency

Nothing is injected unless its relevance clears ``min_relevance``; low-confidence
memories (the model's own guesses) have to clear a higher bar. The final list is
capped by count and by total characters, so an ordinary turn carries 0-5 short lines.

A *standing instruction* -- something the user themselves told JARVIS to do, verified
by provenance (Phase 8D) -- is favoured among memories that already cleared the floor,
so a model-composed note cannot quietly crowd the user's own directive out of a budgeted
context. It is a weighting, not an override: an irrelevant instruction is still not
retrieved, because the relevance gate runs first and knows nothing about authority.

No numpy: a personal store holds hundreds of memories, and scoring a few hundred
short vectors in Python is sub-millisecond.
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable
from dataclasses import dataclass

from jarvis.memory.embeddings import cosine
from jarvis.memory.types import Confidence, MemoryRecord

_WORD_RE = re.compile(r"[a-z0-9']+")
_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "but", "by", "do", "does", "for",
        "from", "had", "has", "have", "he", "his", "how", "i", "if", "in", "is", "it",
        "its", "me", "my", "of", "on", "or", "she", "should", "that", "the", "their",
        "them", "then", "there", "they", "this", "to", "was", "were", "what", "when",
        "where", "which", "who", "why", "will", "with", "you", "your",
    }
)

#: A memory loses half its recency bonus after this long. Deliberately gentle -- a
#: two-year-old preference is worth less than today's, not worthless.
_RECENCY_HALF_LIFE_S = 120 * 24 * 3600.0

_CONFIDENCE_WEIGHT = {Confidence.LOW: 0.40, Confidence.MEDIUM: 0.75, Confidence.HIGH: 1.0}

#: How much a *standing instruction* is favoured once it has already cleared the
#: relevance floor (Phase 8D). A standing instruction is something the user actually
#: told JARVIS to do, so among memories that are equally on-topic it should be the one
#: that survives the budget -- and without this, a model-composed note with a high
#: importance could crowd the user's own directive out of the context entirely, which
#: is suppression by a quieter route than deletion.
#:
#: Applied to the *weighting* term, never to relevance, so it cannot drag an unrelated
#: instruction into a prompt: an instruction about SI units still scores zero against
#: "what is the weather", and the floor still rejects it. It only reorders things that
#: were all going to be considered anyway.
_STANDING_INSTRUCTION_WEIGHT = 0.25


@dataclass(frozen=True)
class ScoredMemory:
    record: MemoryRecord
    score: float
    relevance: float
    semantic: float
    keyword: float


EmbeddingsGetter = Callable[[list[str]], dict[str, list[float]]]


class HybridRetriever:
    """Ranks memories against a query with a blended, thresholded score."""

    def __init__(
        self,
        *,
        semantic_weight: float = 0.62,
        keyword_weight: float = 0.38,
        min_relevance: float = 0.28,
    ) -> None:
        self._w_sem = semantic_weight
        self._w_kw = keyword_weight
        self._min_relevance = min_relevance

    def rank(
        self,
        query: str,
        candidates: list[MemoryRecord],
        query_vector: list[float],
        embeddings_getter: EmbeddingsGetter,
        *,
        limit: int = 10,
    ) -> list[ScoredMemory]:
        query_terms = _tokenise(query)
        vectors = embeddings_getter([c.id for c in candidates]) if query_vector else {}
        now = time.time()

        scored: list[ScoredMemory] = []
        for record in candidates:
            sem = 0.0
            mvec = vectors.get(record.id)
            if query_vector and mvec:
                sem = max(0.0, min(1.0, cosine(query_vector, mvec)))

            kw = _keyword_overlap(query_terms, record)

            if sem > 0.0:
                relevance = self._w_sem * sem + self._w_kw * kw
            else:
                relevance = kw  # no comparable vector: keyword carries it alone

            floor = self._min_relevance
            if record.confidence is Confidence.LOW:
                floor += 0.15
            if relevance < floor:
                continue

            conf = _CONFIDENCE_WEIGHT[record.confidence]
            imp = record.importance / 5.0
            age = max(0.0, now - record.updated_at)
            recency = 0.5 ** (age / _RECENCY_HALF_LIFE_S)
            standing = (
                _STANDING_INSTRUCTION_WEIGHT if record.is_standing_instruction else 0.0
            )
            score = (
                relevance * (0.55 + 0.25 * conf + 0.20 * imp + standing) + 0.05 * recency
            )

            scored.append(ScoredMemory(record, score, relevance, sem, kw))

        scored.sort(key=lambda s: s.score, reverse=True)
        return scored[:limit]

    def select(
        self,
        query: str,
        candidates: list[MemoryRecord],
        query_vector: list[float],
        embeddings_getter: EmbeddingsGetter,
        *,
        max_count: int,
        max_chars: int,
    ) -> list[ScoredMemory]:
        """Rank, then keep only what fits the count and character budget."""
        ranked = self.rank(
            query, candidates, query_vector, embeddings_getter, limit=max_count * 2
        )
        chosen: list[ScoredMemory] = []
        used = 0
        for item in ranked:
            if len(chosen) >= max_count:
                break
            cost = len(item.record.content) + 3
            if chosen and used + cost > max_chars:
                continue
            chosen.append(item)
            used += cost
        return chosen


def _tokenise(text: str) -> set[str]:
    return {w for w in _WORD_RE.findall(text.lower()) if w not in _STOPWORDS}


def _keyword_overlap(query_terms: set[str], record: MemoryRecord) -> float:
    if not query_terms:
        return 0.0
    haystack = _tokenise(f"{record.content} {record.type} {' '.join(record.tags)}")
    if record.key:
        haystack |= _tokenise(record.key.replace("_", " "))
    if not haystack:
        return 0.0
    return len(query_terms & haystack) / len(query_terms)
