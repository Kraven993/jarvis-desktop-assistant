"""The single memory dependency the agent and the tools take.

Composition: episodic history, the keyed-fact compatibility view, and the rich
long-term store (with its embedder, retriever and extractor) are separate concerns
joined here. The Phase-1 :class:`jarvis.memory.protocol.Memory` surface is still
present as a subset.

Every long-term operation here is wrapped so a failure -- a broken embedder, a locked
database, a malformed row -- is logged and turned into an empty result, never an
exception that reaches the turn. Memory is an enhancement; it is not allowed to be a
single point of failure.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

from jarvis.memory.embeddings import EmbeddingProvider, HashingEmbedder, build_embedder
from jarvis.memory.episodic import EpisodicMemory
from jarvis.memory.extraction import CandidateExtractor
from jarvis.memory.longterm import LongTermMemory
from jarvis.memory.protocol import Fact, Turn
from jarvis.memory.retrieval import HybridRetriever, ScoredMemory
from jarvis.memory.semantic import SemanticMemory
from jarvis.memory.store import MemoryStore
from jarvis.memory.types import (
    Confidence,
    MemoryOrigin,
    MemoryRecord,
    MemorySource,
    MemoryType,
    RememberedContext,
)

if TYPE_CHECKING:
    from jarvis.config.settings import Settings

log = logging.getLogger("jarvis.memory.service")


class MemoryService:
    """Facade over episodic, keyed-fact, and long-term memory."""

    def __init__(
        self,
        store: MemoryStore,
        *,
        embedder: EmbeddingProvider | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.store = store
        self._settings = settings
        self.embedder: EmbeddingProvider = embedder or (
            build_embedder(settings) if settings is not None else HashingEmbedder()
        )

        mem = settings.memory if settings is not None else None
        self.longterm = LongTermMemory(
            store,
            self.embedder,
            dedupe_threshold=mem.dedupe_threshold if mem else 0.86,
            conflict_threshold=mem.conflict_threshold if mem else 0.72,
        )
        self.episodic = EpisodicMemory(store)
        self.semantic = SemanticMemory(self.longterm)
        self._retriever = HybridRetriever(
            min_relevance=mem.min_relevance if mem else 0.28
        )
        self._extractor = CandidateExtractor()
        self._auto_extract = mem.auto_extract if mem else True
        self._max_retrieved = mem.max_retrieved if mem else 5
        self._max_context_chars = mem.max_context_chars if mem else 700

        # Give imported / provider-switched memories a vector so they take part in
        # semantic retrieval. Cheap for the hashing embedder; a bounded one-off for ONNX.
        try:
            self.longterm.backfill_embeddings()
        except Exception:
            log.warning("embedding backfill failed; keyword retrieval still works", exc_info=True)

    @classmethod
    def open(cls, db_path: Path | str, *, settings: Settings | None = None) -> MemoryService:
        return cls(MemoryStore(db_path), settings=settings)

    def close(self) -> None:
        self.store.close()

    # --- episodic --------------------------------------------------------

    def start_session(self, session_id: str, label: str | None = None) -> None:
        self.episodic.start_session(session_id, label)

    def end_session(self, session_id: str) -> None:
        self.episodic.end_session(session_id)

    def add_turn(
        self, session_id: str, role: str, content: str, meta: dict[str, Any] | None = None
    ) -> Turn:
        return self.episodic.add_turn(session_id, role, content, meta)

    def recent_turns(self, session_id: str, limit: int = 20) -> list[Turn]:
        return self.episodic.recent_turns(session_id, limit)

    def search_turns(self, query: str, limit: int = 5) -> list[Turn]:
        return self.episodic.search_turns(query, limit)

    # --- keyed facts (compatibility) -----------------------------------

    def remember_fact(
        self, key: str, value: str, category: str = "general", source: str = "user"
    ) -> Fact:
        return self.semantic.remember(key, value, category, source)

    def forget_fact(self, key: str) -> bool:
        return self.semantic.forget(key)

    def get_fact(self, key: str) -> Fact | None:
        return self.semantic.get(key)

    def search_facts(self, query: str, limit: int = 10) -> list[Fact]:
        return self.semantic.search(query, limit)

    def all_facts(self, limit: int = 100) -> list[Fact]:
        return self.semantic.all(limit)

    # --- long-term memory ----------------------------------------------

    def remember(
        self,
        content: str,
        *,
        type: MemoryType | str = MemoryType.NOTE,
        confidence: Confidence | str = Confidence.MEDIUM,
        importance: object = None,
        source: MemorySource | str = MemorySource.AUTO_EXTRACTED,
        origin: MemoryOrigin | str = MemoryOrigin.MODEL,
        session_id: str | None = None,
        tags: list[str] | None = None,
    ) -> MemoryRecord:
        """Store a durable memory. Raises :class:`MemoryRejected` for unsafe content.

        Every default here is the unprivileged one (Phase 8D). They used to be HIGH
        confidence and EXPLICIT_REQUEST -- the most authoritative values in the system
        handed out to any caller that said nothing -- which is how a tool came to be
        able to assert that the model's own words were the user's. A caller that wants
        more has to say so, and :mod:`jarvis.memory.authority` decides whether its
        provenance actually supports it.
        """
        return self.longterm.remember(
            content,
            type=type,
            confidence=confidence,
            importance=importance,
            source=source,
            origin=origin,
            session_id=session_id,
            tags=tags,
        )

    def recall(
        self, query: str, *, max_count: int | None = None, max_chars: int | None = None
    ) -> list[ScoredMemory]:
        """The hybrid retrieval used for context injection. Never raises."""
        try:
            candidates = self.longterm.records(active=True, limit=2000)
            if not candidates:
                return []
            query_vector = self.longterm._safe_embed(query)
            hits = self._retriever.select(
                query,
                candidates,
                query_vector,
                self.longterm._embeddings_for,
                max_count=max_count or self._max_retrieved,
                max_chars=max_chars or self._max_context_chars,
            )
            self.longterm.mark_used([h.record.id for h in hits])
            return hits
        except Exception:
            log.warning("memory recall failed; continuing without memory", exc_info=True)
            return []

    def context_for_task(
        self, query: str, *, max_count: int = 4
    ) -> list[tuple[str, str, str]]:
        """Relevant memory as ``(key, value, source)`` seed facts for a planned task.

        The same ranked, thresholded retrieval an ordinary turn uses -- so a task gets
        memory for the same reason and under the same budget, and a task about
        something memory knows nothing about carries none. Never raises; empty on any
        failure, because a task must not depend on memory being available.

        The ``source`` label is where the trust boundary is expressed. Task facts are
        rendered ``[source] ...`` and are ``trusted=False`` regardless, but the label
        distinguishes a standing instruction the user actually gave from background the
        model or a document supplied -- and only the former is described as something
        to follow. Nothing here can touch the task's contract: seed facts are content,
        and :class:`~jarvis.core.tasks.contract.TaskContract` is set from the
        ``contract=`` argument alone, frozen at ``run()`` entry.
        """
        facts: list[tuple[str, str, str]] = []
        for hit in self.recall(query, max_count=max_count):
            record = hit.record
            if record.is_standing_instruction:
                facts.append(
                    ("a standing instruction from the user", record.content, "memory")
                )
            else:
                facts.append(
                    (f"remembered {record.type.value}", record.content, "memory (unverified)")
                )
        return facts

    def preferences_for(
        self, query: str, *, max_count: int = 4
    ) -> list[RememberedContext]:
        """Remembered working preferences, each still carrying its provenance.

        For the assignment layer, whose :class:`AssignmentContext` renders these as
        untrusted context. Narrower than :meth:`context_for_task` on purpose: an
        assignment wants "how does this user like their work done", not every
        remembered fact.

        It returns :class:`RememberedContext`, not strings. That is deliberate and it is
        a fix: returning bare text let the assignment layer describe model-composed
        lines as "user preferences", which is the one thing Phase 8D exists to prevent.
        Provenance now travels with the content, and the renderer decides what each
        origin may be called. Never raises; `recall` already absorbs failure.
        """
        wanted = {MemoryType.PREFERENCE, MemoryType.INSTRUCTION, MemoryType.ROUTINE}
        return [
            RememberedContext(
                content=hit.record.content,
                origin=hit.record.origin,
                type=hit.record.type,
            )
            for hit in self.recall(query, max_count=max_count * 2)
            if hit.record.type in wanted
        ][:max_count]

    def list_memories(
        self,
        *,
        type: MemoryType | str | None = None,
        active: bool | None = True,
        limit: int = 100,
    ) -> list[MemoryRecord]:
        try:
            return self.longterm.records(type=type, active=active, limit=limit)
        except Exception:
            log.warning("listing memories failed", exc_info=True)
            return []

    def get_memory(self, memory_id: str) -> MemoryRecord | None:
        return self.longterm.get(memory_id)

    def forget_memory(self, memory_id: str) -> bool:
        return self.longterm.deactivate(memory_id)

    def forget_memories_matching(self, query: str, *, limit: int = 5) -> list[MemoryRecord]:
        try:
            return self.longterm.deactivate_matching(query, limit=limit)
        except Exception:
            log.warning("forget-by-query failed", exc_info=True)
            return []

    def update_memory(self, memory_id: str, **fields: Any) -> MemoryRecord | None:
        return self.longterm.update(memory_id, **fields)

    def memory_history(self, memory_id: str) -> list[dict[str, object]]:
        try:
            return self.longterm.history(memory_id)
        except Exception:
            log.warning("reading memory history failed", exc_info=True)
            return []

    def extract_and_store(self, session_id: str, user_text: str) -> list[MemoryRecord]:
        """Look at one user utterance for a durable fact worth keeping. Never raises.

        **This is the only writer that may claim USER provenance**, and it is why the
        claim is safe: ``user_text`` is what the human actually typed or said, the
        extractor is rule-based rather than model-based, and the content it stores is a
        deterministic rewrite of *their* words. The model never chooses the wording of
        a memory written here, so it cannot smuggle a directive in through one --
        which is what makes a standing instruction meaningful at all.
        """
        if not self._auto_extract:
            return []
        try:
            return self.longterm.remember_user_utterance(user_text, session_id=session_id)
        except Exception:
            log.warning("memory extraction failed; the turn is unaffected", exc_info=True)
            return []
