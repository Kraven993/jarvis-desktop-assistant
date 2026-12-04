"""The review lifecycle: create a snapshot, present it, record a human decision.

**Approval is a user decision, and the model has no path to this module.** There is no
tool that reaches :meth:`ReviewService.approve`, no argument that carries an approval,
and every decision method takes an ``actor`` that must name a human channel
(``human:cli``, ``human:desktop``, ``human:voice``, ``human:conversation``). The callers
are: the CLI ``approve`` / ``reject`` / ``changes`` commands, a GUI control, and the
coordinator's deterministic classifier for an unambiguous spoken decision. None of them
is a tool the language model can invoke.

**Approval fails closed.** :meth:`approve` refuses an unknown id, a review that is
already decided or cancelled, an expired one, and -- the point of the whole phase -- one
whose files have changed since the snapshot. A changed file produces a different
recomputed fingerprint; the review is marked STALE and the approval is refused. There is
no fuzzy "close enough".

**Approval is not submission.** ``APPROVED`` records that the user accepts this local
prepared work. Nothing here, and nothing that reads a review, can turn that into a
Classroom turn-in, a Gmail send, a Drive upload, or any external write.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from typing import Any

from jarvis.core.assignments.review import (
    Review,
    ReviewDecision,
    ReviewInvalid,
    ReviewStale,
    ReviewStatus,
    build_snapshot,
    current_fingerprint,
    new_review_id,
    render_review,
)
from jarvis.core.assignments.review_store import ReviewStore
from jarvis.core.assignments.workbench import WorkSession

log = logging.getLogger("jarvis.assignments.review_service")

#: Prefix every legitimate decision actor carries. A decision request whose actor does
#: not start with this is rejected before anything is recorded -- defence in depth behind
#: the fact that no model-invocable code path reaches these methods at all.
_HUMAN_ACTOR_PREFIX = "human:"

_TRUNCATE_REASON = 500


class ReviewService:
    """Owns review creation and the human decision on it. No model calls, ever."""

    def __init__(
        self,
        store: ReviewStore,
        *,
        audit: Any = None,
        on_change: Callable[[str, Review], None] | None = None,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self._store = store
        self._audit = audit
        #: A plain sync callback ``(kind, review)`` for a surface that wants to react --
        #: the desktop view model turns it into a Qt signal, and the coordinator uses it
        #: to drop a pending review decided elsewhere. Never a model-facing hook.
        self._on_change = on_change
        self._now = clock or time.time

    def set_change_hook(self, on_change: Callable[[str, Review], None]) -> None:
        """Register a surface callback after construction (the coordinator needs the
        service to exist before it can be the target)."""
        self._on_change = on_change

    # --- creation ---------------------------------------------------

    def create(
        self,
        session: WorkSession,
        *,
        session_id: str,
        account_label: str,
        settings: Any,
    ) -> Review:
        """Freeze a review from a finished work session, superseding any open one.

        An earlier review for the same assignment that is still open or approved becomes
        STALE: the moment new work exists, the old approval cannot describe it. One that
        has already expired is left untouched -- it is history, not an open decision.
        """
        snapshot = build_snapshot(session, account_label=account_label, settings=settings)
        ref = session.ref
        review = Review(
            review_id=new_review_id(),
            session_id=session_id,
            assignment_source=getattr(ref, "source", "classroom"),
            assignment_source_id=getattr(ref, "source_id", ""),
            assignment_course_id=getattr(ref, "course_id", ""),
            title=getattr(ref, "title", "the assignment"),
            course_name=getattr(ref, "course_name", ""),
            snapshot=snapshot,
            fingerprint=snapshot.fingerprint(),
            status=ReviewStatus.READY_FOR_REVIEW,
            created_at=self._now(),
        )

        # An expired review is not superseded: its window closed without a decision, and
        # it stays in the record exactly as it was (see `open_for_assignment`).
        for prior in self._store.open_for_assignment(
            snapshot.assignment_key, now=self._now()
        ):
            prior.mark_stale("superseded by newly prepared work", self._now())
            self._store.save(prior)
            self._record("review_stale", prior, reason="superseded")

        self._store.save(review)
        self._record("review_created", review)
        self._publish("ready", review)
        log.info(
            "review %s created for %s (%d product(s), outcome %s)",
            review.review_id, snapshot.assignment_key, len(snapshot.products), snapshot.outcome,
        )
        return review

    def present(self, review_id: str) -> Review | None:
        review = self._store.get(review_id)
        if review is None:
            return None
        review.mark_presented(self._now())
        self._store.save(review)
        self._record("review_presented", review)
        return review

    def render(self, review: Review) -> str:
        return render_review(review)

    def get(self, review_id: str) -> Review | None:
        return self._store.get(review_id)

    def latest_for_assignment(self, assignment_key: str) -> Review | None:
        return self._store.latest_for_assignment(assignment_key)

    # --- staleness ------------------------------------------------

    def check_current(self, review: Review, settings: Any) -> tuple[bool, list[str]]:
        """Is the reviewed work still exactly what the snapshot recorded?

        Returns ``(ok, drift_notes)``. Expiry counts as drift. Reads files, runs nothing.
        """
        notes: list[str] = []
        if review.is_expired(self._now()):
            notes.append("the review has expired")
        live_fp, file_notes = current_fingerprint(review.snapshot, settings)
        notes.extend(file_notes)
        if live_fp != review.fingerprint and not file_notes:
            notes.append("the reviewed work no longer matches its fingerprint")
        return (not notes), notes

    def refresh(self, review_id: str, settings: Any) -> Review | None:
        """Re-check an approved or ready review and flip it to STALE if it has drifted."""
        review = self._store.get(review_id)
        if review is None:
            return None
        if review.status not in (ReviewStatus.READY_FOR_REVIEW, ReviewStatus.APPROVED):
            return review
        ok, notes = self.check_current(review, settings)
        if not ok:
            review.mark_stale("; ".join(notes) or "the prepared work changed", self._now())
            self._store.save(review)
            self._record("review_stale", review, reason="; ".join(notes)[:_TRUNCATE_REASON])
            self._publish("stale", review)
        return review

    # --- the human decision --------------------------------------

    def decide(
        self,
        review_id: str,
        decision: ReviewDecision,
        *,
        actor: str,
        settings: Any,
        reason: str = "",
    ) -> Review:
        """Single entry point for a human decision. Raises :class:`ReviewInvalid` on any
        failure -- an unknown id, a spent review, a stale one, a bad actor."""
        self._require_human(actor)
        if decision is ReviewDecision.APPROVE:
            return self.approve(review_id, actor=actor, settings=settings)
        review = self._load_open(review_id)
        if decision is ReviewDecision.REJECT:
            review.reject(by=actor, reason=reason, now=self._now())
            self._store.save(review)
            self._record("review_rejected", review, reason=reason[:_TRUNCATE_REASON])
            self._publish("rejected", review)
            return review
        review.request_changes(by=actor, reason=reason, now=self._now())
        self._store.save(review)
        self._record("review_changes_requested", review, reason=reason[:_TRUNCATE_REASON])
        self._publish("changes_requested", review)
        return review

    def approve(self, review_id: str, *, actor: str, settings: Any) -> Review:
        """Record a human approval -- only if the reviewed work is unchanged.

        The validation cascade fails closed: unknown id, already-decided, expired, any
        file drift -> refused, and a drift marks the review STALE.
        """
        self._require_human(actor)
        review = self._store.get(review_id)
        if review is None:
            raise ReviewInvalid(
                f"there is no review {review_id!r}. It may have been on a different "
                "machine, or the record was lost -- prepare the work again to review it."
            )
        if review.status is ReviewStatus.APPROVED:
            raise ReviewInvalid(
                "that review is already approved. An approval is not re-issued; if the "
                "work changed, prepare it again for a fresh review."
            )
        if not review.status.is_open:
            raise ReviewInvalid(
                f"that review is {review.describe_state().lower()} and cannot be approved."
            )
        if not review.snapshot.products:
            # Phase 15 live finding. An approval is a decision about work that exists.
            # The coordinator no longer creates a review for a run that wrote nothing,
            # but this is the gate, and it cannot rely on every row having come through
            # that door -- one written before the fix is still in the live database.
            # Rejecting such a review stays possible, so it can be cleared.
            raise ReviewInvalid(
                "that review has no prepared work in it, so there is nothing to approve. "
                "Prepare the assignment again to get something to review; you can still "
                "reject this one to clear it."
            )

        ok, notes = self.check_current(review, settings)
        if not ok:
            review.mark_stale("; ".join(notes) or "the prepared work changed", self._now())
            self._store.save(review)
            self._record("review_stale", review, reason="; ".join(notes)[:_TRUNCATE_REASON])
            self._publish("stale", review)
            raise ReviewStale(
                "the prepared work has changed since you reviewed it "
                f"({'; '.join(notes)}). The approval does not apply -- review the "
                "current version and approve that."
            )

        review.approve(by=actor, now=self._now())
        self._store.save(review)
        self._record("review_approved", review)
        self._publish("approved", review)
        log.info("review %s approved by %s", review.review_id, actor)
        return review

    # --- internals ----------------------------------------------

    def _load_open(self, review_id: str) -> Review:
        review = self._store.get(review_id)
        if review is None:
            raise ReviewInvalid(f"there is no review {review_id!r}.")
        if not review.status.is_open:
            if review.status is ReviewStatus.STALE:
                raise ReviewStale(
                    "that review is stale -- the work changed since you saw it. Review "
                    "the current version."
                )
            raise ReviewInvalid(
                f"that review is {review.describe_state().lower()} and cannot take a "
                "decision."
            )
        return review

    def _require_human(self, actor: str) -> None:
        if not actor or not actor.startswith(_HUMAN_ACTOR_PREFIX):
            raise ReviewInvalid(
                "a review decision must come from a person. This one did not."
            )

    def _record(self, action: str, review: Review, *, reason: str = "") -> None:
        if self._audit is None:
            return
        detail: dict[str, Any] = {
            "review_id": review.review_id,
            "assignment_key": review.snapshot.assignment_key,
            "task_id": review.snapshot.task_id,
            "fingerprint": review.fingerprint,
            "status": review.status.value,
            "product_count": len(review.snapshot.products),
            "outcome": review.snapshot.outcome,
        }
        if review.decision is not None:
            detail["decision"] = review.decision.value
        if review.decided_by:
            detail["decided_by"] = review.decided_by
        if reason:
            detail["reason"] = reason
        try:
            self._audit.record(
                action=action,
                actor=review.decided_by or "system",
                target=review.snapshot.assignment_key,
                session_id=review.session_id or None,
                detail=detail,
            )
        except Exception:  # pragma: no cover - audit must never break a decision
            log.exception("could not write audit record for %s", action)

    def _publish(self, kind: str, review: Review) -> None:
        if self._on_change is None:
            return
        try:
            self._on_change(kind, review)
        except Exception:  # pragma: no cover - a surface callback must never break a decision
            log.debug("review change callback failed for %s", kind, exc_info=True)


__all__ = ["ReviewService"]
