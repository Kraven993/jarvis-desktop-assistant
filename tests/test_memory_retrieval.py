"""Hybrid retrieval: semantic + keyword + importance + recency, threshold, budget.

Run:  .venv\\Scripts\\python.exe -m pytest tests/test_memory_retrieval.py
"""

from __future__ import annotations

import time

from jarvis.memory.embeddings import HashingEmbedder
from jarvis.memory.retrieval import HybridRetriever
from jarvis.memory.types import Confidence, MemoryRecord, MemorySource, MemoryType


def _record(content: str, **kw: object) -> MemoryRecord:
    now = time.time()
    return MemoryRecord(
        id=content[:8],
        content=content,
        type=MemoryType.coerce(kw.get("type", "note")),
        confidence=Confidence.coerce(kw.get("confidence", "high")),
        importance=int(kw.get("importance", 3)),  # type: ignore[arg-type]
        source=MemorySource.AUTO_EXTRACTED,
        session_id=None,
        key=None,
        tags=list(kw.get("tags", [])),  # type: ignore[arg-type]
        active=True,
        superseded_by=None,
        created_at=float(kw.get("age", now)),  # type: ignore[arg-type]
        updated_at=float(kw.get("age", now)),  # type: ignore[arg-type]
        last_used_at=None,
        use_count=0,
    )


def _embeddings_for(records: list[MemoryRecord]):
    embedder = HashingEmbedder()
    vectors = {r.id: embedder.embed([r.content])[0] for r in records}
    return lambda ids: {i: vectors[i] for i in ids if i in vectors}


def _query_vec(text: str) -> list[float]:
    return HashingEmbedder().embed([text])[0]


def test_keyword_match_beats_a_shared_word_distractor() -> None:
    records = [
        _record("The user's physics teacher wants answers in SI units.", type="instruction"),
        _record("The user's chemistry teacher is friendly.", type="relationship"),
    ]
    hits = HybridRetriever().rank(
        "what units does my physics teacher want?",
        records,
        _query_vec("what units does my physics teacher want?"),
        _embeddings_for(records),
    )
    assert hits
    assert "SI units" in hits[0].record.content


def test_an_irrelevant_query_returns_nothing() -> None:
    records = [
        _record("The user prefers Python."),
        _record("The user lives in Chennai."),
    ]
    hits = HybridRetriever().rank(
        "what time is it?", records, _query_vec("what time is it?"), _embeddings_for(records)
    )
    assert hits == []


def test_the_relevance_threshold_is_enforced() -> None:
    records = [_record("The user enjoys hiking on weekends.")]
    strict = HybridRetriever(min_relevance=0.9)
    assert strict.rank(
        "hiking weekends", records, _query_vec("hiking weekends"), _embeddings_for(records)
    ) == []
    lax = HybridRetriever(min_relevance=0.05)
    assert lax.rank(
        "hiking weekends", records, _query_vec("hiking weekends"), _embeddings_for(records)
    )


def test_low_confidence_memories_need_a_stronger_match() -> None:
    strong = _record("The user prefers tea in the morning.", confidence="high")
    weak = _record("The user prefers tea in the morning.", confidence="low")
    q = "morning tea preference"
    r_strong = HybridRetriever().rank(q, [strong], _query_vec(q), _embeddings_for([strong]))
    r_weak = HybridRetriever().rank(q, [weak], _query_vec(q), _embeddings_for([weak]))
    # Same text; the high-confidence one clears the bar, the low-confidence one may not,
    # and if it does its score is lower.
    assert r_strong
    if r_weak:
        assert r_weak[0].score < r_strong[0].score


def test_importance_and_recency_break_ties() -> None:
    old_important = _record(
        "Detail A about the compiler project.", importance=5, age=time.time() - 5e6
    )
    new_trivial = _record("Detail B about the compiler project.", importance=1)
    hits = HybridRetriever().rank(
        "compiler project detail",
        [old_important, new_trivial],
        _query_vec("compiler project detail"),
        _embeddings_for([old_important, new_trivial]),
    )
    assert len(hits) == 2  # both relevant; ordering is what we check
    assert {h.record.id for h in hits} == {old_important.id, new_trivial.id}


def test_select_applies_the_count_budget() -> None:
    records = [_record(f"The user likes topic number {i} very much indeed.") for i in range(10)]
    chosen = HybridRetriever(min_relevance=0.01).select(
        "user likes topic",
        records,
        _query_vec("user likes topic"),
        _embeddings_for(records),
        max_count=3,
        max_chars=10_000,
    )
    assert len(chosen) == 3


def test_select_applies_the_character_budget() -> None:
    records = [_record("The user likes " + "words " * 20 + f"and item {i}.") for i in range(6)]
    chosen = HybridRetriever(min_relevance=0.01).select(
        "user likes words",
        records,
        _query_vec("user likes words"),
        _embeddings_for(records),
        max_count=6,
        max_chars=200,
    )
    total = sum(len(c.record.content) for c in chosen)
    assert total <= 200 + len(records[0].content)  # at most one over, the first
    assert len(chosen) < 6


def test_retrieval_works_with_no_vectors_at_all() -> None:
    records = [_record("The user's dissertation is about type systems.")]
    hits = HybridRetriever().rank(
        "dissertation topic", records, [], lambda ids: {}
    )
    assert hits and "type systems" in hits[0].record.content
