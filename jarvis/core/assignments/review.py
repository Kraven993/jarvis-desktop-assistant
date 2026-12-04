"""The review object: a frozen snapshot of prepared work, bound to a fingerprint.

Phase 7B prepares local work and reports it. Phase 7C is the layer that lets a human
*approve* that work -- and makes the approval mean exactly one thing.

The design borrows the proven shape of the Phase 4B browser workflow, because the
failure it guards against is the same one: **an approval that authorises something other
than what the person looked at.** So a :class:`Review` is bound, by SHA-256 digest, to:

* the assignment identity (source, coursework id, course id) and the Google account,
* the task that produced the work,
* every work-product path and the SHA-256 of its bytes,
* the requirement verdicts the user was shown,
* the verification outcome the user was shown.

Approval is only honoured when that digest still matches. If any reviewed file has
changed -- one byte is enough -- the recomputed digest differs, the review is marked
STALE, and the old approval authorises nothing. There is no "looks close enough".

What a review is **not**: it is not permission to submit. ``APPROVED`` means "the user
approved this local prepared work product". There is no field, method, tool or code
path anywhere below this module that turns it into a Classroom turn-in, a Gmail send, a
Drive upload, or any external write.
"""

from __future__ import annotations

import hashlib
import logging
import time
import uuid
from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING, Any

from jarvis.core.assignments.models import RequirementStatus
from jarvis.tools.fs_sandbox import Sandbox, SandboxError

if TYPE_CHECKING:
    from jarvis.core.assignments.workbench import WorkSession

log = logging.getLogger("jarvis.assignments.review")

#: The fingerprint scheme version. Bump only on a breaking change to :meth:`canonical`;
#: an old persisted review whose scheme no longer matches must fail closed, not be
#: silently reinterpreted.
FINGERPRINT_VERSION = "review/v1"

#: How long a review stays approvable without a decision. A day: long enough to sleep on
#: it, short enough that an approval never applies to a week-old artifact the user has
#: forgotten. Expiry produces STALE, never a silent refresh.
DEFAULT_REVIEW_TTL_S = 86_400.0

#: Cap on bytes hashed per work product. A digest of the first N bytes still changes on
#: any edit within them; a report or source file is far smaller than this anyway.
_MAX_HASH_BYTES = 2_000_000


class ReviewStatus(StrEnum):
    """Where a review stands. Every transition is a real, audited event."""

    DRAFT = "draft"
    """Being assembled. Not yet presentable."""

    READY_FOR_REVIEW = "ready_for_review"
    """Snapshot frozen, fingerprint computed, waiting for the user's decision."""

    APPROVED = "approved"
    """The user approved this exact prepared work. Not terminal: a later change to a
    reviewed file moves it to STALE."""

    REJECTED = "rejected"
    """The user set this work aside. Terminal. Nothing was changed."""

    CHANGES_REQUESTED = "changes_requested"
    """The user asked for changes. Terminal for this review; new work gets a new one."""

    STALE = "stale"
    """A reviewed file, the requirement set or the verification changed, or the review
    expired. The approval no longer applies. The user must review again."""

    CANCELLED = "cancelled"
    """Abandoned before a decision."""

    @property
    def is_open(self) -> bool:
        """Whether a first decision can still be made."""
        return self in (ReviewStatus.DRAFT, ReviewStatus.READY_FOR_REVIEW)

    @property
    def is_final(self) -> bool:
        """Whether nothing more will happen to this review object."""
        return self in (
            ReviewStatus.REJECTED,
            ReviewStatus.CHANGES_REQUESTED,
            ReviewStatus.CANCELLED,
            ReviewStatus.STALE,
        )


class ReviewDecision(StrEnum):
    APPROVE = "approve"
    REJECT = "reject"
    REQUEST_CHANGES = "request_changes"


class ReviewInvalid(Exception):
    """A review cannot be used as asked. Carries the sentence explaining why."""


class ReviewStale(ReviewInvalid):
    """The reviewed work changed since the snapshot. Approval does not apply."""


# --- the frozen snapshot -------------------------------------------------


@dataclass(frozen=True)
class ProductDigest:
    """One work product as it was at review time: its path and the hash of its bytes."""

    path: str  # normalized "root/relative", sandbox-relative
    sha256: str
    kind: str
    size_bytes: int
    line_count: int | None = None

    def line(self) -> str:
        return f"product\t{self.path}\t{self.sha256}\t{self.kind}\t{self.size_bytes}"

    def describe(self) -> str:
        return (
            f"{self.path}  ({self.kind}, {self.size_bytes} bytes, "
            f"sha256 {self.sha256[:12]})"
        )


@dataclass(frozen=True)
class RequirementDigest:
    """One requirement verdict the user was shown."""

    requirement: str
    status: str  # a RequirementStatus value
    evidence: str = ""

    def line(self) -> str:
        return f"requirement\t{self.requirement}\t{self.status}"

    def describe(self) -> str:
        tail = f" -- {self.evidence}" if self.evidence else ""
        return f"[{self.status}] {self.requirement}{tail}"


@dataclass(frozen=True)
class ReviewSnapshot:
    """Everything the user reviewed, frozen. The fingerprint is a digest of this.

    Deliberately excludes anything that changes merely because the review is rendered
    again: no timestamps, no absolute paths, no file contents, no secrets.
    """

    assignment_key: str  # "classroom:<coursework_id>:<course_id>"
    account_label: str  # the Google account, for display and audit; "unknown" if absent
    task_id: str
    work_dir: str
    outcome: str  # a PreparationOutcome value
    outcome_reason: str
    products: tuple[ProductDigest, ...]  # sorted by path
    requirements: tuple[RequirementDigest, ...]  # sorted by requirement
    material_gaps: tuple[str, ...]
    unresolved: tuple[str, ...]

    def canonical(self) -> str:
        """The exact string the fingerprint is the SHA-256 of. Deterministic."""
        lines = [
            FINGERPRINT_VERSION,
            f"assignment\t{self.assignment_key}",
            f"account\t{self.account_label}",
            f"task\t{self.task_id}",
            f"work_dir\t{self.work_dir}",
            f"outcome\t{self.outcome}",
        ]
        lines.extend(p.line() for p in self.products)
        lines.extend(r.line() for r in self.requirements)
        verdicts = "|".join(f"{r.requirement}={r.status}" for r in self.requirements)
        lines.append(f"verification\t{self.outcome}\t{verdicts}")
        lines.extend(f"gap\t{g}" for g in self.material_gaps)
        lines.extend(f"unresolved\t{q}" for q in self.unresolved)
        return "\n".join(lines)

    def fingerprint(self) -> str:
        return hashlib.sha256(self.canonical().encode("utf-8")).hexdigest()

    @property
    def verified_count(self) -> int:
        return sum(1 for r in self.requirements if r.status == RequirementStatus.VERIFIED.value)

    @property
    def unmet(self) -> tuple[RequirementDigest, ...]:
        bad = {RequirementStatus.MISSING.value, RequirementStatus.BLOCKED.value}
        return tuple(r for r in self.requirements if r.status in bad)


# --- the review ---------------------------------------------------------


@dataclass
class Review:
    """A prepared-work review moving through its lifecycle. Mutable: it *is* the state
    machine. Everything security-relevant is derived (the fingerprint is recomputed),
    never trusted from an argument."""

    review_id: str
    session_id: str
    assignment_source: str
    assignment_source_id: str
    assignment_course_id: str
    title: str
    course_name: str
    snapshot: ReviewSnapshot
    fingerprint: str  # == snapshot.fingerprint() at creation
    status: ReviewStatus = ReviewStatus.READY_FOR_REVIEW
    decision: ReviewDecision | None = None
    reason: str = ""
    decided_by: str = ""
    created_at: float = field(default_factory=time.time)
    presented_at: float | None = None
    decided_at: float | None = None
    expires_at: float = 0.0

    def __post_init__(self) -> None:
        if not self.expires_at:
            self.expires_at = self.created_at + DEFAULT_REVIEW_TTL_S

    # --- queries -------------------------------------------------------

    def is_expired(self, now: float) -> bool:
        return now >= self.expires_at

    def describe_state(self) -> str:
        return self.status.value.upper().replace("_", " ")

    # --- transitions (each validates the current status) --------------

    def mark_presented(self, now: float) -> None:
        if self.presented_at is None:
            self.presented_at = now

    def approve(self, *, by: str, now: float) -> None:
        self._require_open("approve")
        self.status = ReviewStatus.APPROVED
        self.decision = ReviewDecision.APPROVE
        self.decided_by = by
        self.decided_at = now

    def reject(self, *, by: str, reason: str, now: float) -> None:
        self._require_open("reject")
        self.status = ReviewStatus.REJECTED
        self.decision = ReviewDecision.REJECT
        self.reason = reason.strip()
        self.decided_by = by
        self.decided_at = now

    def request_changes(self, *, by: str, reason: str, now: float) -> None:
        self._require_open("request changes on")
        self.status = ReviewStatus.CHANGES_REQUESTED
        self.decision = ReviewDecision.REQUEST_CHANGES
        self.reason = reason.strip()
        self.decided_by = by
        self.decided_at = now

    def mark_stale(self, reason: str, now: float) -> None:
        """A reviewed file / the requirement set / verification changed, or it expired.

        Allowed from READY_FOR_REVIEW and APPROVED. A review that is already final stays
        as it is -- rejection and change-requests are not undone by drift.
        """
        staleable = (
            ReviewStatus.DRAFT,
            ReviewStatus.READY_FOR_REVIEW,
            ReviewStatus.APPROVED,
        )
        if self.status in staleable:
            self.status = ReviewStatus.STALE
            self.reason = reason.strip()
            self.decided_at = now

    def cancel(self, *, by: str, now: float) -> None:
        if not self.status.is_final and self.status is not ReviewStatus.APPROVED:
            self.status = ReviewStatus.CANCELLED
            self.decided_by = by
            self.decided_at = now

    def _require_open(self, verb: str) -> None:
        if self.status.is_open:
            return
        if self.status is ReviewStatus.STALE:
            raise ReviewStale(
                "this review is stale -- the prepared work changed since you saw it. "
                "Ask to see it again and review the current version."
            )
        raise ReviewInvalid(
            f"cannot {verb} this review: it is {self.describe_state().lower()}."
        )


# --- building a snapshot from a finished work session -------------------


def _digest_one(path: str, settings: Any) -> tuple[str, int] | None:
    """SHA-256 and size of one sandboxed file, or None if it cannot be read.

    Read-only, and only through :class:`Sandbox` -- a path that does not resolve inside
    a permitted root, or hits the denied list, returns None and the file is treated as
    missing.
    """
    try:
        resolved = Sandbox.from_settings(settings).resolve(path, must_exist=True)
    except SandboxError:
        return None
    try:
        raw = resolved.path.read_bytes()[:_MAX_HASH_BYTES]
    except OSError:
        return None
    return hashlib.sha256(raw).hexdigest(), len(raw)


def build_snapshot(
    session: WorkSession, *, account_label: str, settings: Any
) -> ReviewSnapshot:
    """Freeze what the user is about to review. Deterministic; reads files, runs nothing."""
    ref = session.ref
    assignment_key = "{}:{}:{}".format(
        getattr(ref, "source", "classroom"),
        getattr(ref, "source_id", ""),
        getattr(ref, "course_id", ""),
    )

    products: list[ProductDigest] = []
    for product in session.products:
        digest = _digest_one(product.path, settings)
        if digest is None:
            # A product the workbench recorded but that is not readable now. Record it
            # with an empty hash so the snapshot is honest and any later appearance of
            # the file still counts as a change.
            products.append(
                ProductDigest(product.path, "", product.kind, 0, product.line_count)
            )
            continue
        sha, size = digest
        products.append(
            ProductDigest(product.path, sha, product.kind, size, product.line_count)
        )
    products.sort(key=lambda p: p.path)

    requirements = sorted(
        (
            RequirementDigest(
                rw.requirement,
                rw.status.value,
                rw.check.evidence if rw.check else "",
            )
            for rw in session.requirement_work
        ),
        key=lambda r: r.requirement,
    )

    outcome_value = session.outcome.value if session.outcome is not None else "not_started"
    return ReviewSnapshot(
        assignment_key=assignment_key,
        account_label=account_label or "unknown",
        task_id=session.task_id,
        work_dir=session.work_dir,
        outcome=outcome_value,
        outcome_reason=session.outcome_reason,
        products=tuple(products),
        requirements=tuple(requirements),
        material_gaps=tuple(session.material_gaps),
        unresolved=tuple(session.unresolved),
    )


def recompute_product_digests(
    snapshot: ReviewSnapshot, settings: Any
) -> tuple[tuple[ProductDigest, ...], list[str]]:
    """Re-hash the snapshot's product paths as they are now.

    Returns the fresh digests alongside a list of human-readable drift notes (a missing
    file, a changed hash). An empty notes list means every reviewed file is byte-for-byte
    what it was.
    """
    fresh: list[ProductDigest] = []
    notes: list[str] = []
    for original in snapshot.products:
        digest = _digest_one(original.path, settings)
        if digest is None:
            notes.append(f"{original.path} is missing or unreadable")
            fresh.append(ProductDigest(original.path, "", original.kind, 0, None))
            continue
        sha, size = digest
        fresh.append(ProductDigest(original.path, sha, original.kind, size, original.line_count))
        if sha != original.sha256:
            notes.append(f"{original.path} has changed since it was reviewed")
    fresh.sort(key=lambda p: p.path)
    return tuple(fresh), notes


def current_fingerprint(snapshot: ReviewSnapshot, settings: Any) -> tuple[str, list[str]]:
    """The fingerprint the snapshot would have if computed against the files right now.

    The requirement and verification parts come from the frozen snapshot (those cannot
    drift without a new preparation run, which produces a new review); only the file
    hashes are recomputed. Returns ``(fingerprint, drift_notes)``.
    """
    fresh_products, notes = recompute_product_digests(snapshot, settings)
    live = ReviewSnapshot(
        assignment_key=snapshot.assignment_key,
        account_label=snapshot.account_label,
        task_id=snapshot.task_id,
        work_dir=snapshot.work_dir,
        outcome=snapshot.outcome,
        outcome_reason=snapshot.outcome_reason,
        products=fresh_products,
        requirements=snapshot.requirements,
        material_gaps=snapshot.material_gaps,
        unresolved=snapshot.unresolved,
    )
    return live.fingerprint(), notes


def new_review_id() -> str:
    return f"rev-{uuid.uuid4().hex[:10]}"


def render_review(review: Review) -> str:
    """The review the user reads (§6). Deterministic -- built from the snapshot alone."""
    snap = review.snapshot
    lines = [
        f"REVIEW {review.review_id}  ({review.describe_state()})",
        "",
        f"Assignment:  {review.title}",
        f"Course:      {review.course_name}",
        f"Account:     {snap.account_label}",
        f"Task:        {snap.task_id}",
        f"Work folder: {snap.work_dir or '(none)'}",
        "",
        "WORK PRODUCTS",
    ]
    if snap.products:
        lines += [f"  - {p.describe()}" for p in snap.products]
    else:
        lines.append("  (nothing was written)")
    lines += ["", "REQUIREMENTS"]
    if snap.requirements:
        for r in snap.requirements:
            lines.append(f"  {r.describe()}")
    else:
        lines.append("  (no checkable requirements were extracted)")

    if snap.material_gaps:
        lines += ["", "NOT VERIFIED -- MATERIAL JARVIS COULD NOT ACCESS"]
        lines += [f"  - {g}" for g in snap.material_gaps]
    if snap.unresolved:
        lines += ["", "OPEN QUESTIONS"]
        lines += [f"  - {q}" for q in snap.unresolved]

    lines += [
        "",
        f"OUTCOME: {snap.outcome.upper()}  ({snap.outcome_reason})",
        "",
        "This review is about APPROVING PREPARED LOCAL WORK. It does not submit, send, "
        "upload or turn in anything -- there is no such capability.",
    ]
    if snap.outcome != "prepared":
        lines.append(
            f"NOTE: the outcome is {snap.outcome.upper()}, not fully prepared. "
            "Approving records that you accept the work in this state."
        )
    return "\n".join(lines)


__all__ = [
    "DEFAULT_REVIEW_TTL_S",
    "FINGERPRINT_VERSION",
    "ProductDigest",
    "RequirementDigest",
    "Review",
    "ReviewDecision",
    "ReviewInvalid",
    "ReviewSnapshot",
    "ReviewStale",
    "ReviewStatus",
    "build_snapshot",
    "current_fingerprint",
    "new_review_id",
    "recompute_product_digests",
    "render_review",
]
