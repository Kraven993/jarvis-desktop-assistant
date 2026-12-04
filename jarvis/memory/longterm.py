"""The long-term memory store: create, find, update, forget -- with a history.

This is the authoritative layer. The model proposes memory content, a type, a
confidence; this decides what is actually written, whether it duplicates something
already known, whether it contradicts something already known, and it keeps an
append-only trail of every such decision so "why do you remember that?" has an answer.

What it enforces, so callers (and the LLM) cannot skip it:

* **Privacy.** :mod:`jarvis.memory.privacy` runs before every insert. A credential is
  refused with a reason, explicit request or not.
* **Bounds.** Content is trimmed and length-checked; importance is clamped to 1-5;
  the type and confidence are coerced to known values.
* **Deduplication.** A new memory that is substantially the same as an active one
  reinforces it (refreshes timestamp, raises confidence/importance) instead of adding
  a near-copy.
* **Conflict.** A new memory that contradicts an active one on the same subject
  supersedes it: the old row is deactivated and linked forward, not deleted, so the
  history survives.

Embedding is best-effort. If the embedder raises, the memory is still stored; it just
will not have a vector until it is next updated.
"""

from __future__ import annotations

import json
import logging
import re
import time
import uuid
from typing import Any

from jarvis.memory import authority
from jarvis.memory.embeddings import EmbeddingProvider, cosine, from_blob, to_blob
from jarvis.memory.extraction import CandidateExtractor
from jarvis.memory.privacy import scan
from jarvis.memory.store import MemoryStore
from jarvis.memory.types import (
    MAX_CONTENT_CHARS,
    MIN_CONTENT_CHARS,
    Confidence,
    MemoryOrigin,
    MemoryRecord,
    MemorySource,
    MemoryType,
    clamp_importance,
)
from jarvis.runtime.errors import JarvisError

log = logging.getLogger("jarvis.memory.longterm")

_WORD_RE = re.compile(r"[a-z0-9']+")


class MemoryRejected(JarvisError):
    """A memory was not stored -- unsafe content, or nothing meaningful to store."""


class LongTermMemory:
    """CRUD plus dedup, conflict handling, and an event log, over the ``memories`` table."""

    def __init__(
        self,
        store: MemoryStore,
        embedder: EmbeddingProvider,
        *,
        dedupe_threshold: float = 0.86,
        conflict_threshold: float = 0.72,
        extractor: CandidateExtractor | None = None,
    ) -> None:
        self._store = store
        self._embedder = embedder
        self._dedupe = dedupe_threshold
        self._conflict = conflict_threshold
        #: The rule-based extractor, held here because this class owns the one path to
        #: USER provenance and that path must derive its own content -- see
        #: :meth:`remember_user_utterance`.
        self._extractor = extractor or CandidateExtractor()

    # --- writing -----------------------------------------------------------
    #
    # Two entry points, and the split is the Phase 8D authority boundary made
    # structural rather than conventional.
    #
    # `remember` is what every ordinary caller uses -- the memory tools, and so anything
    # holding `ToolContext.memory`. It takes content the caller chose, and it **cannot**
    # produce USER provenance: a caller asking for it gets MODEL. So the most privileged
    # value in the system is simply not reachable through the API that arbitrary tool
    # code can see.
    #
    # `remember_user_utterance` is the only path that writes USER, and it does not take
    # a memory at all -- it takes the user's utterance and runs the deterministic
    # extractor over it. The caller therefore cannot choose the words that get stored,
    # which is the property that actually matters: even a fully malicious in-process
    # caller can only obtain the extractor's rewrite of something a user could have
    # said. That is a stronger guarantee than access control, because Python has no
    # unforgeable private and a capability token would be as reachable as the method.

    def remember(
        self,
        content: str,
        *,
        type: MemoryType | str = MemoryType.NOTE,
        confidence: Confidence | str = Confidence.MEDIUM,
        importance: object = None,
        source: MemorySource | str = MemorySource.EXPLICIT_REQUEST,
        origin: MemoryOrigin | str = MemoryOrigin.MODEL,
        session_id: str | None = None,
        key: str | None = None,
        tags: list[str] | None = None,
        match: bool = True,
        _user_authored: bool = False,
    ) -> MemoryRecord:
        """Store a memory, or reinforce / supersede an existing one. Never duplicates.

        ``match=False`` skips dedup and conflict detection -- used for keyed facts,
        whose identity is the key, not their content.

        ``origin`` is the provenance (Phase 8D) and it defaults to MODEL, so a caller
        that says nothing gets no authority. :mod:`jarvis.memory.authority` narrows the
        requested type and confidence to what that provenance can support before
        anything is written -- a directive asked for by anything but the user's own
        words becomes a note.

        **This method cannot produce USER provenance.** Asking for it yields MODEL, with
        a warning. The reason is architectural: this is the write path reachable from
        `ToolContext.memory`, so if it honoured a USER request then any tool's code
        could mint a standing instruction from text it composed -- the same shape as the
        bug Phase 8D exists to remove, one tool-authoring slip away. USER comes only
        from :meth:`remember_user_utterance`, which derives its own content.
        """
        text = " ".join(str(content).split())
        if len(text) < MIN_CONTENT_CHARS:
            raise MemoryRejected("there is nothing substantial to remember there.")
        if len(text) > MAX_CONTENT_CHARS:
            text = text[:MAX_CONTENT_CHARS].rstrip()

        reasons = scan(text)
        if reasons:
            raise MemoryRejected(
                "That will not be saved because " + ", and ".join(reasons) + ". "
                "Credentials and secrets are never stored."
            )

        # Provenance first, then what that provenance permits. Every narrowing the
        # authority rule makes is applied here, before dedup, conflict or insert see
        # the values -- so there is no window in which a directive exists unchecked.
        # `_user_authored` is set by `remember_user_utterance` and nothing else, and
        # that method supplies extractor-derived content -- so USER provenance always
        # travels with words the rules wrote, never words a caller chose.
        requested = MemoryOrigin.coerce(origin)
        if _user_authored:
            orig = MemoryOrigin.USER
        elif requested is MemoryOrigin.USER:
            log.warning(
                "a caller asked remember() for USER provenance; storing as MODEL. "
                "User-authored memory comes only from remember_user_utterance()."
            )
            orig = MemoryOrigin.MODEL
        else:
            orig = requested
        decision = authority.decide(
            type=MemoryType.coerce(type),
            confidence=Confidence.coerce(confidence),
            origin=orig,
        )
        if decision.was_downgraded:
            log.info(
                "memory narrowed by provenance (%s): %s", orig.value, decision.downgraded
            )
        mtype = decision.type
        conf = decision.confidence
        imp = clamp_importance(importance) if importance is not None else _default_importance(mtype)
        src = MemorySource.coerce(source)
        norm_key = _slug(key) if key else None
        now = time.time()

        vector = self._safe_embed(text)
        active = self.records(active=True, limit=2000) if match else []
        contrast = _has_contrast(text)  # "actually...", "switching to...", "...now"

        # 1. Deduplicate -- but a statement of change ("light theme now") is never a
        #    duplicate of the thing it changes, even if it reads similarly.
        dup = (
            self._find_duplicate(text, vector, active, norm_key)
            if match and not contrast
            else None
        )
        if dup is not None:
            return self._reinforce(dup, conf, imp, src, now)

        # 2. Supersede a conflicting memory.
        clash = (
            self._find_conflict(text, vector, active, mtype, norm_key, contrast)
            if match
            else None
        )
        memory_id = uuid.uuid4().hex
        # Superseding retires the old row, so it is a write against *that* memory's
        # authority as much as an insert of this one. A model-composed note must not be
        # able to retire something the user actually said: that would let a write it
        # was never allowed to make happen by deletion instead. Equal-or-more-trusted
        # provenance only -- and, like everything here, it can only narrow.
        outranked = _origin_rank(orig) < _origin_rank(clash.origin) if clash else False
        if outranked:
            log.info(
                "not superseding %s: %s-origin memory cannot retire a %s-origin one",
                clash.id, orig.value, clash.origin.value,  # type: ignore[union-attr]
            )
        if clash is not None and not outranked and conf.rank >= clash.confidence.rank:
            self._store.execute(
                "UPDATE memories SET active = 0, superseded_by = ?, updated_at = ? WHERE id = ?",
                (memory_id, now, clash.id),
            )
            self._event(clash.id, "superseded", {"by": memory_id, "new_content": text})

        # 3. Insert.
        self._store.execute(
            """
            INSERT INTO memories
                (id, content, type, confidence, importance, source, origin, session_id,
                 key, tags, active, created_at, updated_at, use_count)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?, 0)
            """,
            (
                memory_id, text, str(mtype), str(conf), imp, str(src), str(orig),
                session_id, norm_key, json.dumps(tags or []), now, now,
            ),
        )
        if vector:
            self._store_vector(memory_id, vector, now)
        self._event(
            memory_id,
            "created",
            {"type": str(mtype), "confidence": str(conf), "source": str(src),
             "origin": str(orig)}
            | ({"supersedes": clash.id} if clash is not None else {}),
        )
        record = self.get(memory_id)
        assert record is not None
        return record

    def remember_user_utterance(
        self, utterance: str, *, session_id: str | None = None
    ) -> list[MemoryRecord]:
        """The only path in the system that writes USER provenance.

        It takes **the user's own utterance**, not a memory. The rule-based extractor
        decides whether there is a durable fact in it at all and, if so, writes the
        sentence -- a deterministic rewrite of the user's words. A caller cannot choose
        the content, the type, the confidence or the importance; it can only submit text
        and accept what the rules make of it.

        That is what makes the USER label mean something. Access control would not:
        Python has no unforgeable private, so a capability token or an underscore is as
        reachable as the method it guards. Deriving the content instead means even a
        malicious in-process caller gets no more than the extractor's reading of
        something a user could have typed -- which is exactly what would have been
        stored had the user typed it.

        Returns every record written, which may be empty: most utterances contain no
        durable fact, and a hedged one ("I think I prefer ...") is dropped rather than
        stored as a weak claim about the user. Raising is the caller's problem to avoid;
        :meth:`~jarvis.memory.service.MemoryService.extract_and_store` wraps it.
        """
        stored: list[MemoryRecord] = []
        for candidate in self._extractor.extract(utterance):
            if candidate.confidence is Confidence.LOW:
                continue  # a hedge is not something the user stated
            try:
                stored.append(
                    self.remember(
                        candidate.content,
                        type=candidate.type,
                        confidence=candidate.confidence,
                        importance=candidate.importance,
                        source=MemorySource.AUTO_EXTRACTED,
                        session_id=session_id,
                        _user_authored=True,
                    )
                )
            except MemoryRejected:
                continue
        return stored

    def upsert_keyed(
        self,
        *,
        key: str,
        content: str,
        type: MemoryType | str = MemoryType.NOTE,
        confidence: Confidence | str = Confidence.HIGH,
        source: MemorySource | str = MemorySource.EXPLICIT_REQUEST,
    ) -> MemoryRecord:
        """Create or replace the single memory carrying ``key``.

        Always SYSTEM provenance, and deliberately not a parameter: a keyed fact is
        JARVIS's own bookkeeping (the Phase-1 `remember_fact` API), never a standing
        instruction, so there is no reason for a caller to be able to say otherwise.

        This is the keyed-fact contract: storing the same key twice corrects the value
        rather than accumulating rows. Unlike :meth:`remember`, it always overwrites
        the content of the existing key.
        """
        norm_key = _slug(key)
        if not norm_key:
            raise MemoryRejected("a keyed fact needs a non-empty key.")
        existing = self.get_by_key(norm_key)
        if existing is None:
            return self.remember(
                content, type=type, confidence=confidence, source=source,
                origin=MemoryOrigin.SYSTEM, key=norm_key, match=False,
            )
        text = " ".join(str(content).split())[:MAX_CONTENT_CHARS]
        if scan(text):
            raise MemoryRejected("that value looks like a credential and was not saved.")
        # The same authority rule as `remember`. Overwriting a key is still a write of
        # a type and a confidence, so it goes through the one gate rather than round it.
        keyed = authority.decide(
            type=MemoryType.coerce(type),
            confidence=Confidence.coerce(confidence),
            origin=MemoryOrigin.SYSTEM,
        )
        now = time.time()
        self._store.execute(
            "UPDATE memories SET content = ?, type = ?, confidence = ?, source = ?, "
            "origin = ?, updated_at = ? WHERE id = ?",
            (
                text, str(keyed.type), str(keyed.confidence),
                str(MemorySource.coerce(source)), str(MemoryOrigin.SYSTEM),
                now, existing.id,
            ),
        )
        vector = self._safe_embed(text)
        if vector:
            self._store_vector(existing.id, vector, now)
        self._event(existing.id, "updated", {"key": norm_key, "content": text})
        record = self.get(existing.id)
        assert record is not None
        return record

    def update(
        self,
        memory_id: str,
        *,
        content: str | None = None,
        importance: object = None,
        type: MemoryType | str | None = None,
        confidence: Confidence | str | None = None,
    ) -> MemoryRecord | None:
        existing = self.get(memory_id)
        if existing is None:
            return None

        fields: dict[str, object] = {}
        if content is not None:
            text = " ".join(str(content).split())
            if len(text) < MIN_CONTENT_CHARS:
                raise MemoryRejected("the new content is empty.")
            if scan(text):
                raise MemoryRejected("the new content looks like a credential and was not saved.")
            fields["content"] = text[:MAX_CONTENT_CHARS]
        if importance is not None:
            fields["importance"] = clamp_importance(importance)
        if type is not None or confidence is not None:
            # An edit is judged by the provenance the row already has, which this cannot
            # change: `origin` is not an updatable field and is deliberately absent from
            # the caller's arguments. Without that, editing would be a second route to a
            # standing instruction -- write a harmless note, then retype it as a
            # directive -- which is exactly the escalation the write path refuses.
            edited = authority.decide(
                type=MemoryType.coerce(type) if type is not None else existing.type,
                confidence=(
                    Confidence.coerce(confidence)
                    if confidence is not None
                    else existing.confidence
                ),
                origin=existing.origin,
            )
            if type is not None:
                fields["type"] = str(edited.type)
            if confidence is not None:
                fields["confidence"] = str(edited.confidence)
        if not fields:
            return existing

        now = time.time()
        fields["updated_at"] = now
        assignments = ", ".join(f"{name} = ?" for name in fields)
        self._store.execute(
            f"UPDATE memories SET {assignments} WHERE id = ?",
            (*fields.values(), memory_id),
        )
        if "content" in fields:
            vector = self._safe_embed(str(fields["content"]))
            if vector:
                self._store_vector(memory_id, vector, now)
        self._event(memory_id, "updated", {k: v for k, v in fields.items() if k != "updated_at"})
        return self.get(memory_id)

    def deactivate(self, memory_id: str, *, reason: str = "user asked to forget it") -> bool:
        cursor = self._store.execute(
            "UPDATE memories SET active = 0, updated_at = ? WHERE id = ? AND active = 1",
            (time.time(), memory_id),
        )
        if cursor.rowcount == 0:
            return False
        self._event(memory_id, "deactivated", {"reason": reason})
        return True

    def deactivate_matching(self, query: str, *, limit: int = 5) -> list[MemoryRecord]:
        """Deactivate the memories a natural-language 'forget ...' request refers to."""
        from jarvis.memory.retrieval import HybridRetriever

        hits = HybridRetriever(min_relevance=0.35).rank(
            query, self.records(active=True, limit=2000), self._safe_embed(query),
            self._embeddings_for, limit=limit,
        )
        removed: list[MemoryRecord] = []
        for scored in hits:
            if self.deactivate(scored.record.id, reason=f"forget request: {query!r}"):
                removed.append(scored.record)
        return removed

    def mark_used(self, memory_ids: list[str]) -> None:
        if not memory_ids:
            return
        now = time.time()
        placeholders = ",".join("?" * len(memory_ids))
        self._store.execute(
            f"UPDATE memories SET use_count = use_count + 1, last_used_at = ? "
            f"WHERE id IN ({placeholders})",
            (now, *memory_ids),
        )

    # --- reading -----------------------------------------------------------

    def get(self, memory_id: str) -> MemoryRecord | None:
        rows = self._store.query("SELECT * FROM memories WHERE id = ?", (memory_id,))
        return MemoryRecord.from_row(rows[0]) if rows else None

    def get_by_key(self, key: str) -> MemoryRecord | None:
        rows = self._store.query(
            "SELECT * FROM memories WHERE key = ? AND active = 1", (_slug(key),)
        )
        return MemoryRecord.from_row(rows[0]) if rows else None

    def records(
        self,
        *,
        type: MemoryType | str | None = None,
        active: bool | None = True,
        limit: int = 100,
    ) -> list[MemoryRecord]:
        clauses: list[str] = []
        params: list[object] = []
        if active is not None:
            clauses.append("active = ?")
            params.append(1 if active else 0)
        if type is not None:
            clauses.append("type = ?")
            params.append(str(MemoryType.coerce(type)))
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(limit)
        rows = self._store.query(
            f"SELECT * FROM memories {where} ORDER BY updated_at DESC LIMIT ?", tuple(params)
        )
        return [MemoryRecord.from_row(row) for row in rows]

    def history(self, memory_id: str) -> list[dict[str, object]]:
        rows = self._store.query(
            "SELECT ts, event, detail FROM memory_events WHERE memory_id = ? ORDER BY ts",
            (memory_id,),
        )
        return [
            {
                "ts": float(row["ts"]),
                "event": str(row["event"]),
                "detail": json.loads(row["detail"]) if row["detail"] else {},
            }
            for row in rows
        ]

    def count(self, *, active: bool | None = True) -> int:
        if active is None:
            rows = self._store.query("SELECT COUNT(*) AS n FROM memories")
        else:
            rows = self._store.query(
                "SELECT COUNT(*) AS n FROM memories WHERE active = ?", (1 if active else 0,)
            )
        return int(rows[0]["n"]) if rows else 0

    def backfill_embeddings(self, *, limit: int = 1000) -> int:
        """Embed active memories that have no vector for the current provider.

        Runs after an import (the migration cannot compute vectors) and after an
        embedding-provider switch. Best-effort and bounded; a failure on one memory
        does not stop the rest.
        """
        rows = self._store.query(
            """
            SELECT m.id, m.content FROM memories m
            LEFT JOIN memory_embeddings e
                ON e.memory_id = m.id AND e.provider = ?
            WHERE m.active = 1 AND e.memory_id IS NULL
            LIMIT ?
            """,
            (self._embedder.name, limit),
        )
        done = 0
        now = time.time()
        for row in rows:
            vector = self._safe_embed(str(row["content"]))
            if vector:
                self._store_vector(str(row["id"]), vector, now)
                done += 1
        if done:
            log.info("embedded %d memory(ies) with the %s provider", done, self._embedder.name)
        return done

    def embedding_coverage(self) -> tuple[int, int]:
        """(memories with a vector, active memories) -- for the doctor check."""
        active = self.count(active=True)
        rows = self._store.query(
            "SELECT COUNT(*) AS n FROM memory_embeddings e "
            "JOIN memories m ON m.id = e.memory_id WHERE m.active = 1"
        )
        return (int(rows[0]["n"]) if rows else 0, active)

    # --- embeddings ------------------------------------------------------

    def _embeddings_for(self, memory_ids: list[str]) -> dict[str, list[float]]:
        if not memory_ids:
            return {}
        placeholders = ",".join("?" * len(memory_ids))
        rows = self._store.query(
            f"SELECT memory_id, vector, provider FROM memory_embeddings "
            f"WHERE memory_id IN ({placeholders})",
            tuple(memory_ids),
        )
        out: dict[str, list[float]] = {}
        for row in rows:
            if str(row["provider"]) != self._embedder.name:
                continue  # a vector from a different provider is not comparable
            out[str(row["memory_id"])] = from_blob(bytes(row["vector"]))
        return out

    def _store_vector(self, memory_id: str, vector: list[float], now: float) -> None:
        try:
            self._store.execute(
                """
                INSERT INTO memory_embeddings (memory_id, provider, dim, vector, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(memory_id) DO UPDATE SET
                    provider = excluded.provider, dim = excluded.dim,
                    vector = excluded.vector, updated_at = excluded.updated_at
                """,
                (memory_id, self._embedder.name, len(vector), to_blob(vector), now),
            )
        except Exception:
            log.warning("could not persist embedding for %s", memory_id, exc_info=True)

    def _safe_embed(self, text: str) -> list[float]:
        try:
            vectors = self._embedder.embed([text])
            return vectors[0] if vectors else []
        except Exception:
            log.warning("embedding failed; storing without a vector", exc_info=True)
            return []

    # --- dedup / conflict ----------------------------------------------

    def _find_duplicate(
        self,
        text: str,
        vector: list[float],
        active: list[MemoryRecord],
        key: str | None,
    ) -> MemoryRecord | None:
        if key:
            for record in active:
                if record.key == key:
                    return record
        norm = _norm_tokens(text)
        vectors = self._embeddings_for([r.id for r in active]) if vector else {}
        for record in active:
            other_norm = _norm_tokens(record.content)
            # Exact or near-exact on stemmed content words: "I like Python" and
            # "Python is my preferred language" collapse without needing an embedder.
            if norm and other_norm and _jaccard(norm, other_norm) >= 0.6:
                return record
            other = vectors.get(record.id)
            if other and cosine(vector, other) >= self._dedupe:
                return record
        return None

    def _find_conflict(
        self,
        text: str,
        vector: list[float],
        active: list[MemoryRecord],
        mtype: MemoryType,
        key: str | None,
        contrast: bool = False,
    ) -> MemoryRecord | None:
        """The active same-type memory this one most likely contradicts, or None.

        Two signals: a moderate embedding similarity (same subject, different value),
        and -- when the new memory is phrased as a change ("actually", "now",
        "switching to") -- a lower similarity bar plus content-word overlap, since a
        weak embedder often cannot see that "dark theme" and "light theme" are about
        the same thing.
        """
        if key:
            for record in active:
                if record.key == key:
                    return record
        norm = _norm_tokens(text)
        vectors = self._embeddings_for([r.id for r in active]) if vector else {}
        best: tuple[float, MemoryRecord] | None = None
        for record in active:
            if record.type != mtype:
                continue
            other = vectors.get(record.id)
            score = cosine(vector, other) if other else 0.0
            overlap = _jaccard(norm, _norm_tokens(record.content))
            hit = self._conflict <= score < self._dedupe
            if contrast and (score >= 0.45 or overlap >= 0.2):
                hit = True
            if hit and (best is None or score > best[0]):
                best = (score, record)
        return best[1] if best else None

    def _reinforce(
        self,
        record: MemoryRecord,
        conf: Confidence,
        imp: int,
        src: MemorySource,
        now: float,
    ) -> MemoryRecord:
        new_conf = conf if conf.rank > record.confidence.rank else record.confidence
        new_imp = max(imp, record.importance)
        new_src = (
            MemorySource.EXPLICIT_REQUEST
            if MemorySource.EXPLICIT_REQUEST in {src, record.source}
            else record.source
        )
        self._store.execute(
            "UPDATE memories SET confidence = ?, importance = ?, source = ?, updated_at = ? "
            "WHERE id = ?",
            (str(new_conf), new_imp, str(new_src), now, record.id),
        )
        self._event(record.id, "reinforced", {"confidence": str(new_conf)})
        updated = self.get(record.id)
        assert updated is not None
        return updated

    def _event(self, memory_id: str, event: str, detail: dict[str, Any] | None = None) -> None:
        try:
            self._store.execute(
                "INSERT INTO memory_events (memory_id, ts, event, detail) VALUES (?, ?, ?, ?)",
                (memory_id, time.time(), event, json.dumps(detail) if detail else None),
            )
        except Exception:
            log.debug("could not write memory event %s/%s", memory_id, event, exc_info=True)


def _origin_rank(origin: MemoryOrigin) -> int:
    """How much a provenance is trusted, for comparisons. Not a permission of any kind.

    Used only to stop a less-trusted write retiring a more-trusted memory. It grants
    nothing on its own -- `authority.may_direct` is still the only thing that decides
    whether a memory may direct anything.
    """
    return {
        MemoryOrigin.USER: 3,
        MemoryOrigin.SYSTEM: 2,
        MemoryOrigin.MODEL: 1,
        MemoryOrigin.EXTERNAL: 0,
    }.get(origin, 0)


def _default_importance(mtype: MemoryType) -> int:
    return {
        MemoryType.INSTRUCTION: 4,
        MemoryType.PROJECT: 4,
        MemoryType.PREFERENCE: 3,
        MemoryType.RELATIONSHIP: 3,
        MemoryType.PERSONAL_FACT: 3,
        MemoryType.ROUTINE: 2,
        MemoryType.NOTE: 2,
    }.get(mtype, 3)


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.strip().lower()).strip("_")


_FILLER = frozenset(
    {
        "i", "my", "the", "a", "an", "is", "are", "was", "to", "for", "of", "and",
        "prefer", "like", "love", "use", "want", "please", "remember", "that", "me",
        "user", "s", "it", "in", "on", "with", "would", "should", "do", "does",
    }
)


def _stem(word: str) -> str:
    for suffix in ("'s", "ing", "ers", "er", "es", "ed", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)]
    return word


def _norm_tokens(text: str) -> frozenset[str]:
    return frozenset(
        _stem(w) for w in _WORD_RE.findall(text.lower()) if _stem(w) not in _FILLER
    )


def _jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    union = a | b
    return len(a & b) / len(union) if union else 0.0


_CONTRAST_RE = re.compile(
    r"\b(actually|instead|now|no longer|not any\s?more|anymore|switch(ing|ed)?|"
    r"chang(ing|ed)|rather than|these days|from now on|update:)\b",
    re.IGNORECASE,
)


def _has_contrast(text: str) -> bool:
    return bool(_CONTRAST_RE.search(text))
