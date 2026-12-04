"""Persisting review metadata so an approval can outlive the process that prepared it.

``jarvis assignments approve <id>`` runs in a fresh process. For that approval to be
safe it has to reconstruct the exact review the user saw and re-check it against the
files on disk -- so the review's metadata and fingerprint must be on disk too.

This stores **only** metadata: identity, timestamps, status, and the frozen snapshot
(product paths + content hashes + requirement verdicts). Never file contents, never a
credential. It reuses the existing ``jarvis.db`` and the ``assignment_reviews`` table
from migration 6.

When there is no database (memory disabled), an in-process dict stands in. Conversational
and GUI approval within one run still work; a cross-process ``approve`` command finds
nothing and fails closed, which is the correct outcome -- an approval that cannot be
verified must not be honoured.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from jarvis.core.assignments.review import (
    ProductDigest,
    RequirementDigest,
    Review,
    ReviewDecision,
    ReviewSnapshot,
    ReviewStatus,
)
from jarvis.memory.store import MemoryStore

log = logging.getLogger("jarvis.assignments.review_store")


class ReviewStore:
    """Reads and writes :class:`Review` rows. Metadata only."""

    def __init__(self, store: MemoryStore | None) -> None:
        self._store = store
        self._mem: dict[str, Review] = {}

    @property
    def persistent(self) -> bool:
        return self._store is not None

    # --- writes -------------------------------------------------------

    def save(self, review: Review) -> None:
        if self._store is None:
            self._mem[review.review_id] = review
            return
        self._store.execute(
            """
            INSERT INTO assignment_reviews (
                review_id, session_id, assignment_source, assignment_source_id,
                assignment_course_id, assignment_key, title, course_name, fingerprint,
                snapshot, status, decision, reason, decided_by, created_at, presented_at,
                decided_at, expires_at
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            ON CONFLICT(review_id) DO UPDATE SET
                status = excluded.status,
                decision = excluded.decision,
                reason = excluded.reason,
                decided_by = excluded.decided_by,
                presented_at = excluded.presented_at,
                decided_at = excluded.decided_at
            """,
            (
                review.review_id,
                review.session_id,
                review.assignment_source,
                review.assignment_source_id,
                review.assignment_course_id,
                review.snapshot.assignment_key,
                review.title,
                review.course_name,
                review.fingerprint,
                json.dumps(_snapshot_to_dict(review.snapshot)),
                review.status.value,
                review.decision.value if review.decision else None,
                review.reason or None,
                review.decided_by or None,
                review.created_at,
                review.presented_at,
                review.decided_at,
                review.expires_at,
            ),
        )

    # --- reads -------------------------------------------------------

    def get(self, review_id: str) -> Review | None:
        if self._store is None:
            return self._mem.get(review_id)
        rows = self._store.query(
            "SELECT * FROM assignment_reviews WHERE review_id = ?", (review_id,)
        )
        return _row_to_review(rows[0]) if rows else None

    def latest_for_assignment(self, assignment_key: str) -> Review | None:
        """The most recent review for this assignment, with ties broken by insertion.

        The tiebreak is not a nicety. ``created_at`` is ``time.time()``, whose
        resolution on Windows is coarse enough that several consecutive calls routinely
        return the *same* float -- so two reviews created in one rework are very often
        recorded as simultaneous. Ordering by ``created_at`` alone then picks between
        them arbitrarily, and picking wrong means handing the user the review that was
        just superseded: the old findings, the old fingerprint, and an approval that no
        longer describes the work on disk.

        Insertion order is the honest answer to "which of these two was written second",
        and both backends already have it -- SQLite in ``rowid``, which increases per
        insert, and the in-memory map in Python's dict ordering.
        """
        if self._store is None:
            candidates = [
                r for r in self._mem.values()
                if r.snapshot.assignment_key == assignment_key
            ]
            if not candidates:
                return None
            # `max` returns the *first* maximal element, so a tie would yield the older
            # review. Enumerating makes the later insertion win the comparison outright.
            return max(enumerate(candidates), key=lambda pair: (pair[1].created_at, pair[0]))[1]
        rows = self._store.query(
            "SELECT * FROM assignment_reviews WHERE assignment_key = ? "
            "ORDER BY created_at DESC, rowid DESC LIMIT 1",
            (assignment_key,),
        )
        return _row_to_review(rows[0]) if rows else None

    def open_for_assignment(
        self, assignment_key: str, *, now: float | None = None
    ) -> list[Review]:
        """Reviews for this assignment that are not final -- candidates to supersede.

        With ``now``, a review whose window has already closed is not open: nobody can
        decide it any more, so new work has nothing to supersede there. It is left exactly
        as it was -- its status, reason and timestamps are history, not something a later
        preparation should rewrite.
        """
        latest_all = self._all_for_assignment(assignment_key)
        open_states = (
            ReviewStatus.DRAFT,
            ReviewStatus.READY_FOR_REVIEW,
            ReviewStatus.APPROVED,
        )
        return [
            r
            for r in latest_all
            if r.status in open_states and (now is None or not r.is_expired(now))
        ]

    def _all_for_assignment(self, assignment_key: str) -> list[Review]:
        """Every review for this assignment, newest first. Same tiebreak as above."""
        if self._store is None:
            return list(
                reversed([
                    r for r in self._mem.values()
                    if r.snapshot.assignment_key == assignment_key
                ])
            )
        rows = self._store.query(
            "SELECT * FROM assignment_reviews WHERE assignment_key = ? "
            "ORDER BY created_at DESC, rowid DESC",
            (assignment_key,),
        )
        return [_row_to_review(row) for row in rows]


# --- (de)serialisation -------------------------------------------------


def _snapshot_to_dict(snap: ReviewSnapshot) -> dict[str, Any]:
    return {
        "assignment_key": snap.assignment_key,
        "account_label": snap.account_label,
        "task_id": snap.task_id,
        "work_dir": snap.work_dir,
        "outcome": snap.outcome,
        "outcome_reason": snap.outcome_reason,
        "products": [
            {
                "path": p.path,
                "sha256": p.sha256,
                "kind": p.kind,
                "size_bytes": p.size_bytes,
                "line_count": p.line_count,
            }
            for p in snap.products
        ],
        "requirements": [
            {"requirement": r.requirement, "status": r.status, "evidence": r.evidence}
            for r in snap.requirements
        ],
        "material_gaps": list(snap.material_gaps),
        "unresolved": list(snap.unresolved),
    }


def _snapshot_from_dict(data: dict[str, Any]) -> ReviewSnapshot:
    return ReviewSnapshot(
        assignment_key=str(data["assignment_key"]),
        account_label=str(data.get("account_label", "unknown")),
        task_id=str(data.get("task_id", "")),
        work_dir=str(data.get("work_dir", "")),
        outcome=str(data.get("outcome", "not_started")),
        outcome_reason=str(data.get("outcome_reason", "")),
        products=tuple(
            ProductDigest(
                path=str(p["path"]),
                sha256=str(p.get("sha256", "")),
                kind=str(p.get("kind", "other")),
                size_bytes=int(p.get("size_bytes", 0)),
                line_count=p.get("line_count"),
            )
            for p in data.get("products", [])
        ),
        requirements=tuple(
            RequirementDigest(
                requirement=str(r["requirement"]),
                status=str(r.get("status", "inconclusive")),
                evidence=str(r.get("evidence", "")),
            )
            for r in data.get("requirements", [])
        ),
        material_gaps=tuple(str(g) for g in data.get("material_gaps", [])),
        unresolved=tuple(str(q) for q in data.get("unresolved", [])),
    )


def _row_to_review(row: Any) -> Review:
    snapshot = _snapshot_from_dict(json.loads(row["snapshot"]))
    decision = row["decision"]
    return Review(
        review_id=row["review_id"],
        session_id=row["session_id"] or "",
        assignment_source=row["assignment_source"],
        assignment_source_id=row["assignment_source_id"],
        assignment_course_id=row["assignment_course_id"],
        title=row["title"],
        course_name=row["course_name"],
        snapshot=snapshot,
        fingerprint=row["fingerprint"],
        status=ReviewStatus(row["status"]),
        decision=ReviewDecision(decision) if decision else None,
        reason=row["reason"] or "",
        decided_by=row["decided_by"] or "",
        created_at=float(row["created_at"]),
        presented_at=_opt_float(row["presented_at"]),
        decided_at=_opt_float(row["decided_at"]),
        expires_at=float(row["expires_at"]),
    )


def _opt_float(value: Any) -> float | None:
    return None if value is None else float(value)


__all__ = ["ReviewStore"]
