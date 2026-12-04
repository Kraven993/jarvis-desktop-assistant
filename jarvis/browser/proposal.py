"""A proposed browser action, and the machinery that stops it being a rubber stamp.

The workflow is PROPOSE → DRY RUN → APPROVE → EXECUTE → VERIFY, and almost all of the
value is in what happens *between* approve and execute. A proposal that is merely a
description of intent is decoration: the model writes it, the user reads it, and then
something entirely different runs.

So a proposal is **bound** to the browser state it was written against, by fingerprint:

* the origin and URL of the page,
* the structural shape of the form (fields, types, names, required flags, submit
  controls) -- but *not* their contents, so typing into a box does not invalidate the
  proposal describing that typing,
* every value to be entered,
* the final action's handle and label.

At execute time the page is re-inspected and the fingerprint recomputed. Any difference
is an invalidation, not a warning. That is what makes "an approval for *submit
assignment A* cannot be replayed against *delete account B*" a property of the code
rather than a hope: the two produce different digests, and the second never had one.

**Approval never comes from the model.** There is no tool that marks a proposal
approved, and no argument that carries an approval. Approval is the existing executor
gate: ``browser_action_execute`` is CONFIRM, so the permission broker asks the human,
and :meth:`ActionProposal.approve` is called by the *service* only after that gate has
already been passed. A model asserting "the user said yes" is asserting nothing.

**Approval is consumed.** One approval, one execution. A second attempt finds the
proposal already spent and has to start again.
"""

from __future__ import annotations

import hashlib
import logging
import time
import uuid
from dataclasses import dataclass, field
from enum import StrEnum

from jarvis.browser.forms import Form, FormField, Sensitivity
from jarvis.core.permissions.risk import RiskLevel

log = logging.getLogger("jarvis.browser.proposal")

#: How long a proposal stays live without being acted on. A form left open for an hour
#: has almost certainly moved on -- a session expired, a token rotated -- and a stale
#: approval is worse than no approval.
PROPOSAL_TTL_S = 600.0

#: Bounds on what one proposal may carry, so a proposal cannot itself become the
#: unbounded thing this design exists to avoid.
MAX_CHANGES = 40
MAX_VALUE_CHARS = 2000


class WorkflowState(StrEnum):
    """Where a proposal is. Deliberately small; every transition is a real event.

    The terminal states are distinct because they mean different things to a user:
    ``COMPLETED`` happened and was verified, ``FAILED`` was attempted and did not work,
    ``INVALIDATED`` was never attempted because the page moved underneath it, and
    ``CANCELLED`` was stopped by a person.
    """

    DRAFT = "draft"
    """Being built. Not yet presentable."""

    AWAITING_APPROVAL = "awaiting_approval"
    """Presented to the user. Nothing has touched the page."""

    APPROVED = "approved"
    """A human said yes, through the permission broker. Not yet run."""

    EXECUTING = "executing"
    """The consequential action is in flight."""

    VERIFYING = "verifying"
    """Executed; checking what actually happened."""

    COMPLETED = "completed"
    FAILED = "failed"
    INVALIDATED = "invalidated"
    """The page changed materially. Requires a fresh inspection and proposal."""

    CANCELLED = "cancelled"

    @property
    def is_terminal(self) -> bool:
        return self in (
            WorkflowState.COMPLETED,
            WorkflowState.FAILED,
            WorkflowState.INVALIDATED,
            WorkflowState.CANCELLED,
        )

    @property
    def is_live(self) -> bool:
        """Whether this proposal can still lead to an execution."""
        return self in (
            WorkflowState.AWAITING_APPROVAL,
            WorkflowState.APPROVED,
            WorkflowState.EXECUTING,
            WorkflowState.VERIFYING,
        )


class ChangeKind(StrEnum):
    """What a single proposed change does to a field."""

    FILL = "fill"
    SELECT = "select"
    CHECK = "check"
    UNCHECK = "uncheck"
    UPLOAD = "upload"


@dataclass(frozen=True)
class ProposedChange:
    """One field, and what it is to become.

    ``display_value`` is what a human reads in the approval prompt. It is separate from
    ``value`` so an upload can show a filename while carrying a path, and so a long
    answer can be summarised without the executed value being the summary.
    """

    ref: str
    kind: ChangeKind
    label: str
    value: str = ""
    display_value: str = ""

    def describe(self) -> str:
        shown = self.display_value or self.value
        name = self.label or self.ref
        if self.kind is ChangeKind.CHECK:
            return f"- {name}: tick"
        if self.kind is ChangeKind.UNCHECK:
            return f"- {name}: untick"
        if self.kind is ChangeKind.UPLOAD:
            return f"- {name}: attach {shown}"
        return f"- {name}: {shown!r}"

    def key(self) -> str:
        return f"{self.ref}|{self.kind.value}|{self.value}"


@dataclass(frozen=True)
class FinalAction:
    """The consequential thing at the end -- what the approval is actually for."""

    ref: str
    label: str
    #: Plain English for the user: "This will send the assignment to the website."
    external_effect: str
    risk: RiskLevel = RiskLevel.CONFIRM

    def key(self) -> str:
        return f"{self.ref}|{self.label}|{self.risk.name}"


@dataclass
class ActionProposal:
    """A browser workflow awaiting a decision, bound to the state it was built from.

    Mutable, unlike most models here, because it *is* the state machine: it moves
    through approval and execution and records what happened. Everything security
    relevant about it is derived rather than stored -- the fingerprint is recomputed,
    never trusted from an argument.
    """

    proposal_id: str
    page_id: str
    url: str
    origin: str
    form_id: str
    form_fingerprint: str
    changes: tuple[ProposedChange, ...]
    final_action: FinalAction | None
    summary: str = ""
    created_at: float = field(default_factory=time.monotonic)
    state: WorkflowState = WorkflowState.AWAITING_APPROVAL
    #: Set when the permission broker approved it. Never set by a tool argument.
    approved_at: float | None = None
    #: An approval is spent by the execution it authorised.
    consumed: bool = False
    invalidation_reason: str = ""
    result: str = ""

    # --- identity ---------------------------------------------------------

    def fingerprint(self) -> str:
        """The digest everything is bound to.

        Covers where we are, the shape of the form, every proposed value, and the final
        action. Recomputed at execute time from a fresh inspection; a mismatch means the
        world moved and the approval no longer describes it.
        """
        material = "\n".join(
            [
                self.origin,
                _normalise_url(self.url),
                self.form_id,
                self.form_fingerprint,
                *(change.key() for change in self.changes),
                self.final_action.key() if self.final_action else "no-final-action",
            ]
        )
        return hashlib.sha256(material.encode("utf-8")).hexdigest()[:32]

    @property
    def expired(self) -> bool:
        return (time.monotonic() - self.created_at) > PROPOSAL_TTL_S

    @property
    def executable(self) -> bool:
        """Whether this could be run right now, ignoring whether the page still matches.

        The page check is separate and lives in the service, because it needs the
        browser. This is the half that can be answered from the proposal alone.
        """
        return (
            self.state is WorkflowState.APPROVED
            and not self.consumed
            and not self.expired
        )

    # --- transitions ------------------------------------------------------

    def approve(self) -> None:
        """Record that the permission broker approved this.

        Called by the service *after* the executor's CONFIRM gate has already returned
        a yes. It does not decide anything; it records a decision made elsewhere. That
        separation is why no tool argument can reach it.
        """
        if self.state is not WorkflowState.AWAITING_APPROVAL:
            raise ProposalInvalid(
                f"this proposal is {self.state.value}, not awaiting approval."
            )
        if self.expired:
            self.invalidate("it was prepared too long ago")
            raise ProposalInvalid("that proposal has expired. Inspect the page again.")
        self.state = WorkflowState.APPROVED
        self.approved_at = time.monotonic()

    def begin_execution(self) -> None:
        if not self.executable:
            raise ProposalInvalid(self._why_not_executable())
        # Consumed at the *start*, so a crash mid-execution cannot leave an approval
        # lying around to be picked up by a second attempt.
        self.consumed = True
        self.state = WorkflowState.EXECUTING

    def begin_verification(self) -> None:
        self.state = WorkflowState.VERIFYING

    def complete(self, result: str) -> None:
        self.state = WorkflowState.COMPLETED
        self.result = result

    def fail(self, result: str) -> None:
        self.state = WorkflowState.FAILED
        self.result = result

    def invalidate(self, reason: str) -> None:
        """The page moved. Nothing about this proposal can be trusted any more."""
        if self.state.is_terminal:
            return
        self.state = WorkflowState.INVALIDATED
        self.invalidation_reason = reason
        log.info("browser proposal %s invalidated: %s", self.proposal_id, reason)

    def cancel(self) -> None:
        if self.state.is_terminal:
            return
        self.state = WorkflowState.CANCELLED
        self.invalidation_reason = "cancelled"

    def _why_not_executable(self) -> str:
        if self.consumed:
            return (
                "that approval has already been used. Approvals are good for one "
                "action; propose it again if you want it done twice."
            )
        if self.expired:
            return "that proposal has expired. Inspect the page again."
        if self.state is WorkflowState.AWAITING_APPROVAL:
            return "that proposal has not been approved."
        return f"that proposal is {self.state.value}."

    # --- presentation -----------------------------------------------------

    def describe(self) -> str:
        """What the user reads before deciding. Generated from the page, not written."""
        lines = [
            "PROPOSED BROWSER ACTION",
            "",
            f"Site:    {self.origin}",
            f"Page:    {self.url}",
        ]
        if self.summary:
            lines.append(f"Form:    {self.summary}")
        lines.append("")
        if self.changes:
            lines.append(f"Changes ({len(self.changes)}):")
            lines.extend(f"  {change.describe()}" for change in self.changes)
        else:
            lines.append("Changes: none -- nothing will be typed or attached.")
        lines.append("")
        if self.final_action is not None:
            lines.append(f"Final action:    {self.final_action.label}")
            lines.append(f"External effect: {self.final_action.external_effect}")
        else:
            lines.append("Final action:    none -- fills the form and stops.")
        lines.append("")
        lines.append(f"Status:  {self.state.value.upper().replace('_', ' ')}")
        lines.append(f"Ref:     {self.proposal_id}")
        return "\n".join(lines)

    def audit_detail(self) -> dict[str, object]:
        """Safe metadata for the audit log.

        Values are *counted and hashed*, never recorded. A form field can hold an essay,
        a home address, or something the user would not want in a file that is kept
        forever -- and the audit question is "what did JARVIS do", which the shape
        answers without the contents.
        """
        return {
            "proposal_id": self.proposal_id,
            "origin": self.origin,
            "url": _normalise_url(self.url),
            "form_id": self.form_id,
            "change_count": len(self.changes),
            "changed_fields": [change.ref for change in self.changes],
            "values_digest": self.fingerprint(),
            "final_action": self.final_action.label if self.final_action else None,
            "risk": str(self.final_action.risk) if self.final_action else "low",
            "state": self.state.value,
            "approved": self.approved_at is not None,
        }


class ProposalInvalid(Exception):
    """A proposal cannot be used as asked. Carries the sentence explaining why."""


def _normalise_url(url: str) -> str:
    """A URL without its query string or fragment.

    Query strings carry session tokens and one-time nonces that change between page
    loads, so binding to them would invalidate every proposal for no security gain --
    while *logging* them would put a token in the audit file. Origin and path are the
    parts that identify the page.
    """
    return url.split("?", 1)[0].split("#", 1)[0]


def build_changes(
    form: Form, requested: dict[str, object]
) -> tuple[tuple[ProposedChange, ...], list[str]]:
    """Turn ``{ref: value}`` into changes, refusing anything that must not be filled.

    Returns the changes alongside the refusals, rather than raising on the first
    problem: a form with one password field and six ordinary ones should produce six
    changes and one explanation, not a dead end.
    """
    changes: list[ProposedChange] = []
    refusals: list[str] = []

    for ref, raw_value in list(requested.items())[:MAX_CHANGES]:
        field_model = form.field(str(ref))
        if field_model is None:
            refusals.append(
                f"{ref!r} is not a field on this form. Inspect it again for the "
                "current handles."
            )
            continue
        reason = field_model.refuse_reason()
        if reason is not None:
            refusals.append(reason)
            continue
        change = _change_for(field_model, raw_value)
        if change is None:
            refusals.append(
                f"{field_model.label or ref!r} cannot take that value "
                f"({field_model.kind.value})."
            )
            continue
        changes.append(change)

    if len(requested) > MAX_CHANGES:
        refusals.append(
            f"only the first {MAX_CHANGES} changes were taken; a form needing more than "
            "that should be filled in stages."
        )
    return tuple(changes), refusals


def _change_for(field_model: FormField, raw_value: object) -> ProposedChange | None:
    from jarvis.browser.forms import FieldKind

    label = field_model.label or field_model.name or field_model.ref

    if field_model.kind.is_toggle:
        wanted = _as_bool(raw_value)
        if wanted is None:
            return None
        return ProposedChange(
            ref=field_model.ref,
            kind=ChangeKind.CHECK if wanted else ChangeKind.UNCHECK,
            label=label,
        )

    text = str(raw_value)[:MAX_VALUE_CHARS]

    if field_model.kind is FieldKind.SELECT:
        # The value must be one the page actually offers. A select that accepted
        # arbitrary text would submit something the user could not have chosen by hand.
        if field_model.options and not any(
            option.value == text or option.label == text for option in field_model.options
        ):
            return None
        return ProposedChange(
            ref=field_model.ref, kind=ChangeKind.SELECT, label=label, value=text
        )

    if field_model.kind is FieldKind.FILE:
        return ProposedChange(
            ref=field_model.ref,
            kind=ChangeKind.UPLOAD,
            label=label,
            value=text,
            display_value=text.rsplit("/", 1)[-1].rsplit("\\", 1)[-1],
        )

    return ProposedChange(
        ref=field_model.ref,
        kind=ChangeKind.FILL,
        label=label,
        value=text,
        display_value=_summarise(text),
    )


def _as_bool(value: object) -> bool | None:
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in ("true", "yes", "1", "check", "checked", "on"):
        return True
    if text in ("false", "no", "0", "uncheck", "unchecked", "off"):
        return False
    return None


def _summarise(text: str, limit: int = 160) -> str:
    """A long answer, shortened for the prompt only.

    The executed value is always the full one; this is what a person reads while
    deciding, and a prompt they have to scroll is a prompt they stop reading.
    """
    collapsed = " ".join(text.split())
    if len(collapsed) <= limit:
        return collapsed
    return f"{collapsed[:limit]}... ({len(collapsed)} characters)"


def describe_effect(label: str, origin: str) -> str:
    """Plain English for what a final action will do to the outside world.

    Phrased around the *site*, because "this posts data to example.com" is a thing a
    person can weigh, and "clicking button e14" is not.
    """
    lowered = f" {label.lower()} "
    if any(word in lowered for word in (" buy ", " pay ", " order ", " checkout", " purchase")):
        return f"This may complete a purchase on {origin}."
    if any(word in lowered for word in (" delete ", " remove ", " destroy ")):
        return f"This may permanently delete something on {origin}."
    if any(word in lowered for word in (" send ", " post ", " publish ", " reply ")):
        return f"This will send content to {origin}, visible to whoever receives it."
    if any(word in lowered for word in (" submit ", " turn in ", " hand in ", " apply ")):
        return f"This will submit the form to {origin}. It may not be reversible."
    return f"This will act on {origin} and may not be reversible."


def new_proposal_id() -> str:
    return f"prop-{uuid.uuid4().hex[:10]}"


__all__ = [
    "MAX_CHANGES",
    "PROPOSAL_TTL_S",
    "ActionProposal",
    "ChangeKind",
    "FinalAction",
    "ProposalInvalid",
    "ProposedChange",
    "Sensitivity",
    "WorkflowState",
    "build_changes",
    "describe_effect",
    "new_proposal_id",
]
