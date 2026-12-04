"""The submission domain: what would be submitted, where, and on whose say-so.

Provider-independent. Nothing here knows about Google, and nothing here performs an
action -- these are the typed facts the gates reason over.

**The distinction the whole phase rests on.** "Prepared", "reviewed", "approved",
"staged", "confirmed", "submitted" and "verified" are seven different states, and
collapsing any two of them is how an assistant ends up reporting a submission that never
happened. So :class:`SubmissionState` names them all, Drive staging is tracked separately
from Classroom submission, and a provider's "success" is not a submission until
verification reads the state back.

**Approval is not authorisation.** A Phase 7C ``APPROVED`` review means the user accepts
the prepared work. It does *not* mean they agreed to submit it. Submission needs a second,
fresh :class:`SubmissionConfirmation` bound by SHA-256 to one exact
:class:`SubmissionIntent` -- single-use, time-limited, and invalidated by any change to
the artifacts, the destination, the account, the review, or the current submission state.

Nothing in this module can submit anything. It has no provider, no client, no network
import and no executor.
"""

from __future__ import annotations

import hashlib
import time
import uuid
from dataclasses import dataclass, field
from enum import StrEnum

#: Version tag on the intent digest. A change to :meth:`SubmissionIntent.canonical`
#: bumps this, so an old persisted confirmation cannot be reinterpreted under new rules.
INTENT_FINGERPRINT_VERSION = "submission-intent/v1"

#: How long a submission confirmation stays usable. Deliberately short -- much shorter
#: than a review's day. A confirmation is "yes, do this now"; if it has been sitting for
#: ten minutes the world may have moved and the user should look again.
DEFAULT_CONFIRMATION_TTL_S = 600.0

#: Cap on artifacts in one submission, so an intent cannot itself become unbounded.
MAX_ARTIFACTS = 25


class SubmissionState(StrEnum):
    """Where an assignment stands on the road to being handed in.

    Seven distinct stages plus the terminal outcomes. ``STAGED`` deliberately sits
    *before* ``INTENT_BUILT``: a file copied to Drive is stored, not submitted, and the
    user-facing summary for a staged-but-unsubmitted assignment is still "not submitted".
    """

    NOT_PREPARED = "not_prepared"
    PREPARED = "prepared"
    """Phase 7B produced work products."""

    REVIEWED = "reviewed"
    """A Phase 7C review exists and is awaiting a decision."""

    APPROVED = "approved"
    """The user approved the prepared work. **Not** permission to submit."""

    STAGED = "staged"
    """Artifacts copied to the personal Drive staging folder. Still not submitted."""

    INTENT_BUILT = "intent_built"
    """An exact submission intent exists, awaiting the second confirmation."""

    CONFIRMED = "confirmed"
    """The user confirmed this exact intent. Execution may be attempted once."""

    SUBMITTING = "submitting"
    """A submission request is in flight. Never a claim that it arrived."""

    SUBMITTED = "submitted"
    """The provider reported success **and** verification read the state back."""

    ALREADY_SUBMITTED = "already_submitted"
    """The assignment was already turned in. Nothing was sent."""

    FAILED = "failed"
    BLOCKED = "blocked"
    USER_DENIED = "user_denied"
    POLICY_REFUSED = "policy_refused"
    INCONCLUSIVE = "inconclusive"
    """The request may or may not have arrived. Never retried automatically."""

    @property
    def is_terminal(self) -> bool:
        return self in (
            SubmissionState.SUBMITTED,
            SubmissionState.ALREADY_SUBMITTED,
            SubmissionState.FAILED,
            SubmissionState.BLOCKED,
            SubmissionState.USER_DENIED,
            SubmissionState.POLICY_REFUSED,
            SubmissionState.INCONCLUSIVE,
        )

    @property
    def counts_as_submitted(self) -> bool:
        """Whether the work is in the teacher's hands. Only two states qualify."""
        return self in (SubmissionState.SUBMITTED, SubmissionState.ALREADY_SUBMITTED)


class SubmissionOperation(StrEnum):
    """The one consequential verb an intent may carry."""

    TURN_IN = "turn_in"
    """Hand the assignment in with the attached artifact set."""


class StagingState(StrEnum):
    """Where an artifact stands in the personal Drive staging area.

    Kept separate from :class:`SubmissionState` on purpose: staging success says a copy
    exists in the user's own Drive and says nothing at all about Classroom.
    """

    NOT_STAGED = "not_staged"
    STAGED = "staged"
    VERIFIED = "verified"
    """Uploaded and read back: the remote size and name match what was sent."""

    FAILED = "failed"
    BLOCKED = "blocked"


# --- artifacts and destination ------------------------------------------


@dataclass(frozen=True)
class SubmissionArtifact:
    """One file that would be submitted. Metadata only -- never the bytes.

    ``path`` is sandbox-relative ("documents/…"), never an absolute machine path: an
    absolute path leaks a username into the audit trail and would make an intent
    fingerprint machine-specific for no security gain.
    """

    path: str
    filename: str
    kind: str  # "code" | "report" | "data" | "other"
    size_bytes: int
    sha256: str
    mime_type: str = ""
    #: Set once the artifact has been copied to personal Drive staging.
    drive_file_id: str = ""
    staging: StagingState = StagingState.NOT_STAGED

    def line(self) -> str:
        """The canonical fingerprint line. Staging id included: a different staged copy
        is a different submission."""
        return (
            f"artifact\t{self.path}\t{self.sha256}\t{self.size_bytes}\t{self.kind}"
            f"\t{self.drive_file_id}"
        )

    def describe(self) -> str:
        size = f"{self.size_bytes} bytes"
        staged = f", Drive {self.drive_file_id[:10]}" if self.drive_file_id else ""
        return f"{self.filename}  ({self.kind}, {size}, sha256 {self.sha256[:12]}{staged})"


@dataclass(frozen=True)
class SubmissionDestination:
    """Exactly where a submission would go. Never inferred from a filename or a title.

    Every field is an identifier read from an authoritative source: the course and
    coursework ids come from the Classroom API, the account role and key from the
    account-role registry. A natural-language assignment reference resolves to one of
    these *before* an intent exists, and the resolution is not part of the intent.
    """

    provider: str  # "classroom-mock" in this phase; never a live Classroom
    account_role: str  # "college" | "personal"
    account_key: str  # a stable, non-secret account identifier
    course_id: str
    coursework_id: str
    destination_id: str
    """The provider's own handle for the target -- a submission id, for Classroom."""

    course_name: str = ""
    coursework_title: str = ""

    def line(self) -> str:
        return (
            f"destination\t{self.provider}\t{self.account_role}\t{self.account_key}"
            f"\t{self.course_id}\t{self.coursework_id}\t{self.destination_id}"
        )

    def describe(self) -> str:
        where = self.coursework_title or self.coursework_id
        course = self.course_name or self.course_id
        return f"{where} in {course} ({self.provider}, {self.account_role} account)"


# --- the intent ---------------------------------------------------------


@dataclass(frozen=True)
class SubmissionIntent:
    """One exact submission, frozen, and the digest a confirmation is bound to.

    Built only from authoritative reads: the destination from Classroom, the artifacts
    from the approved Phase 7C review, the review fingerprint from the review itself.
    Nothing a model produced reaches this object.
    """

    intent_id: str
    assignment_key: str  # "classroom:<coursework_id>:<course_id>"
    review_id: str
    review_fingerprint: str
    destination: SubmissionDestination
    artifacts: tuple[SubmissionArtifact, ...]
    operation: SubmissionOperation
    #: The submission state Classroom reported when this intent was built. If it has
    #: moved since, the intent no longer describes reality.
    observed_submission_state: str
    due_local: str = ""
    would_be_late: bool = False
    created_at: float = field(default_factory=time.time)

    def canonical(self) -> str:
        """The exact string the fingerprint digests. Deterministic, sorted, no clock."""
        lines = [
            INTENT_FINGERPRINT_VERSION,
            f"assignment\t{self.assignment_key}",
            f"review\t{self.review_id}\t{self.review_fingerprint}",
            self.destination.line(),
            f"operation\t{self.operation.value}",
            f"observed_state\t{self.observed_submission_state}",
            f"late\t{'yes' if self.would_be_late else 'no'}",
        ]
        lines.extend(sorted(a.line() for a in self.artifacts))
        lines.append(
            "attachments\t" + "|".join(sorted(a.sha256 for a in self.artifacts))
        )
        return "\n".join(lines)

    def fingerprint(self) -> str:
        return hashlib.sha256(self.canonical().encode("utf-8")).hexdigest()

    def describe(self) -> str:
        """What the user reads before the second confirmation. §8's exact shape."""
        lines = [
            "READY TO SUBMIT",
            "",
            f"Course:      {self.destination.course_name or self.destination.course_id}",
            f"Assignment:  {self.destination.coursework_title or self.destination.coursework_id}",
            f"Account:     {self.destination.account_key} ({self.destination.account_role})",
            f"Destination: {self.destination.provider}",
        ]
        if self.due_local:
            late = "  [LATE]" if self.would_be_late else ""
            lines.append(f"Due:         {self.due_local}{late}")
        lines.append(f"Current state: {self.observed_submission_state}")
        lines.append("")
        lines.append(f"Artifacts ({len(self.artifacts)}):")
        lines.extend(f"  - {a.describe()}" for a in self.artifacts)
        lines.append("")
        lines.append(
            "This would submit these exact artifacts to this assignment. "
            "Nothing else would change."
        )
        lines.append(f"Intent: {self.intent_id}  ({self.fingerprint()[:16]})")
        return "\n".join(lines)

    def audit_detail(self) -> dict[str, object]:
        """Safe metadata for the audit log. Hashes and ids, never contents."""
        return {
            "intent_id": self.intent_id,
            "assignment_key": self.assignment_key,
            "review_id": self.review_id,
            "review_fingerprint": self.review_fingerprint,
            "intent_fingerprint": self.fingerprint(),
            "provider": self.destination.provider,
            "account_role": self.destination.account_role,
            "course_id": self.destination.course_id,
            "coursework_id": self.destination.coursework_id,
            "operation": self.operation.value,
            "artifact_count": len(self.artifacts),
            "artifact_hashes": sorted(a.sha256 for a in self.artifacts),
            "observed_state": self.observed_submission_state,
            "would_be_late": self.would_be_late,
        }


# --- the second gate ----------------------------------------------------


@dataclass
class SubmissionConfirmation:
    """A human saying yes to one exact intent. Single-use and time-limited.

    Created only by a human channel (``human:cli`` / ``human:desktop`` /
    ``human:conversation``) -- the same rule Phase 7C established, for the same reason:
    a model asserting that the user agreed is asserting nothing, because there is no
    parameter through which the claim could arrive.
    """

    confirmation_id: str
    intent_id: str
    intent_fingerprint: str
    actor: str
    created_at: float
    expires_at: float
    consumed: bool = False
    consumed_at: float | None = None

    def is_expired(self, now: float) -> bool:
        return now >= self.expires_at

    def matches(self, intent: SubmissionIntent) -> bool:
        """Whether this confirmation authorises *this* intent, as it is right now."""
        return (
            self.intent_id == intent.intent_id
            and self.intent_fingerprint == intent.fingerprint()
        )

    def why_unusable(self, intent: SubmissionIntent, now: float) -> str | None:
        """The sentence explaining a refusal, or None when the confirmation is good."""
        if self.consumed:
            return (
                "that confirmation has already been used. A confirmation authorises one "
                "submission attempt; confirm again if you want another."
            )
        if self.is_expired(now):
            return (
                "that confirmation has expired. Check the submission again and confirm "
                "the current version."
            )
        if self.intent_id != intent.intent_id:
            return "that confirmation was for a different submission."
        if self.intent_fingerprint != intent.fingerprint():
            return (
                "the submission changed after you confirmed it (different artifacts, "
                "destination, account or Classroom state). The confirmation no longer "
                "applies."
            )
        return None

    def consume(self, now: float) -> None:
        self.consumed = True
        self.consumed_at = now


# --- preflight ----------------------------------------------------------


@dataclass(frozen=True)
class SubmissionPreflight:
    """The read-only report. Produces no side effect and submits nothing.

    ``blockers`` is the field that matters: non-empty means the submission cannot
    proceed, and each entry is a sentence a person can act on. ``warnings`` are things
    worth knowing that do not stop it -- a late submission, say.
    """

    assignment_key: str
    destination: SubmissionDestination | None
    artifacts: tuple[SubmissionArtifact, ...]
    review_id: str = ""
    review_status: str = ""
    review_fingerprint: str = ""
    current_submission_state: str = "unknown"
    due_local: str = ""
    would_be_late: bool = False
    staging: StagingState = StagingState.NOT_STAGED
    staging_folder: str = ""
    account_label: str = ""
    provider: str = ""
    blockers: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    requires_confirmation: bool = True

    @property
    def ok(self) -> bool:
        return not self.blockers and self.destination is not None

    def render(self) -> str:
        """A human-readable report. Deterministic; built from the fields above."""
        dest = self.destination
        lines = [
            "SUBMISSION PREFLIGHT  (read-only -- nothing was submitted)",
            "",
            f"Assignment:  {dest.coursework_title if dest else '(unresolved)'}",
            f"Course:      {dest.course_name if dest else '(unresolved)'}",
            f"Account:     {self.account_label or '(unresolved)'}"
            + (f"  [{dest.account_role}]" if dest else ""),
            f"Provider:    {self.provider or '(none registered)'}",
            "",
            f"Classroom state: {self.current_submission_state}",
        ]
        if self.due_local:
            lines.append(
                f"Due:             {self.due_local}"
                + ("  [would be LATE]" if self.would_be_late else "")
            )
        lines += [
            "",
            f"Review:      {self.review_id or '(none)'}  {self.review_status}",
            f"Drive staging: {self.staging.value}"
            + (f"  ({self.staging_folder})" if self.staging_folder else ""),
            "",
            f"Artifacts ({len(self.artifacts)}):",
        ]
        if self.artifacts:
            lines += [f"  - {a.describe()}" for a in self.artifacts]
        else:
            lines.append("  (none)")

        if self.blockers:
            lines += ["", "BLOCKERS -- submission cannot proceed:"]
            lines += [f"  ! {b}" for b in self.blockers]
        if self.warnings:
            lines += ["", "Warnings:"]
            lines += [f"  - {w}" for w in self.warnings]

        lines += [
            "",
            "READY" if self.ok else "NOT READY",
            "Drive staging is storage, not submission. Nothing has been submitted.",
        ]
        return "\n".join(lines)


# --- results and verification -------------------------------------------


@dataclass(frozen=True)
class SubmissionResult:
    """What a provider reported. A provider's word, not yet a fact."""

    state: SubmissionState
    provider: str
    detail: str = ""
    destination_id: str = ""
    reported_attachments: tuple[str, ...] = ()
    #: Set when the provider could not say whether the request landed.
    inconclusive_reason: str = ""

    @property
    def claims_success(self) -> bool:
        return self.state is SubmissionState.SUBMITTED


@dataclass(frozen=True)
class SubmissionVerification:
    """Whether the submission actually happened, read back from the provider.

    A provider returning success is a claim. This is the check: the destination is the
    one that was intended, the state is turned in, and the attachment set matches the
    artifacts that were confirmed. Anything less is INCONCLUSIVE, never "submitted".
    """

    state: SubmissionState
    destination_matches: bool
    state_matches: bool
    attachments_match: bool
    observed_state: str = ""
    notes: tuple[str, ...] = ()

    @property
    def conclusive_success(self) -> bool:
        return (
            self.state.counts_as_submitted
            and self.destination_matches
            and self.state_matches
            and self.attachments_match
        )

    def headline(self) -> str:
        # ALREADY_SUBMITTED is checked first because it also satisfies
        # `conclusive_success`, and reporting "I submitted it" for work that was already
        # in would claim an action JARVIS did not take.
        if self.state is SubmissionState.ALREADY_SUBMITTED:
            return "Already submitted. Nothing was sent."
        if self.conclusive_success:
            return "Submitted, and verified against the assignment."
        if self.state is SubmissionState.INCONCLUSIVE:
            return "Submission status is INCONCLUSIVE -- it may or may not have arrived."
        return f"Submission did not complete ({self.state.value})."

    def describe(self) -> str:
        lines = [self.headline(), ""]
        for label, ok in (
            ("destination matches the intent", self.destination_matches),
            ("state is turned in", self.state_matches),
            ("attachment set matches", self.attachments_match),
        ):
            lines.append(f"  [{'ok ' if ok else 'no '}] {label}")
        if self.observed_state:
            lines.append(f"  observed state: {self.observed_state}")
        lines.extend(f"  note: {n}" for n in self.notes)
        return "\n".join(lines)


class SubmissionInvalid(Exception):
    """A submission cannot proceed as asked. Carries the sentence explaining why."""


class SubmissionStale(SubmissionInvalid):
    """Something consequential changed. A new preflight and confirmation are required."""


def new_intent_id() -> str:
    return f"int-{uuid.uuid4().hex[:10]}"


def new_confirmation_id() -> str:
    return f"cnf-{uuid.uuid4().hex[:10]}"


__all__ = [
    "DEFAULT_CONFIRMATION_TTL_S",
    "INTENT_FINGERPRINT_VERSION",
    "MAX_ARTIFACTS",
    "StagingState",
    "SubmissionArtifact",
    "SubmissionConfirmation",
    "SubmissionDestination",
    "SubmissionIntent",
    "SubmissionInvalid",
    "SubmissionOperation",
    "SubmissionPreflight",
    "SubmissionResult",
    "SubmissionStale",
    "SubmissionState",
    "SubmissionVerification",
    "new_confirmation_id",
    "new_intent_id",
]
