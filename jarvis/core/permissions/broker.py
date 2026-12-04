"""The decision point: may this action run?

Everything about the design here follows from one assumption -- **the model cannot be
trusted to police itself.** Not because it is malicious, but because it can be
confused, and because the text it reads (a web page, an assignment brief, a PDF, a
screenshot) is written by people who are not you. A system prompt saying "always ask
before deleting" is a suggestion. This is not.

So the broker is reached from :mod:`jarvis.tools.executor` and nowhere else, it takes
the tool's *declared* risk rather than anything the model said, and there is no
argument the model can produce that turns a FORBIDDEN into an ALLOW.

Every decision, including the boring ones, is audited. The boring ones are what make
the interesting ones legible later.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Protocol

from jarvis.core.audit.log import AuditLog
from jarvis.core.permissions.approvers import Approver
from jarvis.core.permissions.policy import PermissionPolicy
from jarvis.core.permissions.risk import (
    CONFIRMATION_THRESHOLD,
    DENIED,
    GRANTED,
    NOT_REQUIRED,
    ActionRequest,
    PermissionOutcome,
    RiskLevel,
)
from jarvis.runtime.bus import EventBus
from jarvis.runtime.events import PermissionRequested, PermissionResolved

log = logging.getLogger("jarvis.permissions.broker")


class Grant(Protocol):
    """A narrow, temporary yes that JARVIS's own code holds open for one piece of work.

    Created by a domain layer for the duration of something the user asked for -- never by a
    model, which has no way to reach this object -- and consulted only for CONFIRM-level calls.
    ``covers`` decides from the request alone (tool, session, arguments); a grant that cannot
    tell says no.
    """

    approver: str
    reason: str

    def covers(self, request: ActionRequest) -> bool: ...


class PermissionBroker:
    """Decides, records, and announces. Never executes anything itself."""

    def __init__(
        self,
        policy: PermissionPolicy,
        approver: Approver,
        audit: AuditLog,
        bus: EventBus | None = None,
    ) -> None:
        self._policy = policy
        self._approver = approver
        self._audit = audit
        self._bus = bus
        self._grants: list[Grant] = []

    @contextmanager
    def granted(self, grant: Grant) -> Iterator[None]:
        """Hold ``grant`` open for the body of the ``with`` block, and only that."""
        self._grants.append(grant)
        try:
            yield
        finally:
            self._grants.remove(grant)

    async def evaluate(self, request: ActionRequest) -> PermissionOutcome:
        """Decide on ``request``.

        ``request.risk`` must already be the *effective* risk from
        :meth:`PermissionPolicy.resolve`; the executor does that resolution so this
        method has exactly one job.
        """
        outcome = await self._decide(request)

        self._audit.record(
            action="permission_decision",
            target=request.tool,
            risk=str(request.risk),
            allowed=outcome.allowed,
            session_id=request.session_id,
            detail={
                "summary": request.summary,
                "approver": outcome.approver,
                "reason": outcome.reason,
                "arguments": request.arguments,
            },
        )
        if self._bus is not None:
            await self._bus.publish(
                PermissionResolved(
                    tool=request.tool,
                    allowed=outcome.allowed,
                    approver=outcome.approver,
                    reason=outcome.reason,
                )
            )
        return outcome

    async def _decide(self, request: ActionRequest) -> PermissionOutcome:
        # 1. Forbidden is forbidden. No prompt, no override, no exceptions.
        if request.risk >= RiskLevel.FORBIDDEN:
            log.warning("refused a FORBIDDEN action: %s", request.tool)
            return PermissionOutcome(
                allowed=False,
                reason="this action is forbidden by policy and cannot be approved",
                approver="policy:forbidden",
                request=request,
                # Nobody was asked and nobody could have been. The refusal is a policy
                # outcome, not an approval one -- recording it as a denial would put
                # words in the user's mouth.
                verdict=NOT_REQUIRED,
            )

        # 2. Below the confirmation threshold, run without bothering anyone.
        if request.risk < CONFIRMATION_THRESHOLD:
            return PermissionOutcome(
                allowed=True,
                reason=f"risk {request.risk} is below the confirmation threshold",
                approver="policy:below_threshold",
                request=request,
                verdict=NOT_REQUIRED,
            )

        # 3. Explicitly pre-approved by the user's own configuration.
        if self._policy.is_auto_approved(request.tool, request.risk):
            return PermissionOutcome(
                allowed=True,
                reason="listed in permissions.auto_approve",
                approver="policy:auto_approve",
                request=request,
                # A standing decision by the user rather than a per-call one, but still
                # theirs, and still about an action above the threshold. Recording it as
                # "not required" would lose the fact that a confirmation-level action
                # ran at all.
                verdict=GRANTED,
            )

        # 3b. Covered by a scoped grant JARVIS is holding open for work the user asked for
        #     (an assignment preparation's new files in its own folder, for instance). Still
        #     a GRANTED verdict, recorded under the grant's own name, never "not required".
        for grant in self._grants:
            if grant.covers(request):
                return PermissionOutcome(
                    allowed=True,
                    reason=grant.reason,
                    approver=grant.approver,
                    request=request,
                    verdict=GRANTED,
                )

        # 4. Otherwise a human decides.
        if self._bus is not None:
            await self._bus.publish(
                PermissionRequested(
                    tool=request.tool, risk=str(request.risk), summary=request.summary
                )
            )
        try:
            allowed, reason = await self._approver.approve(request)
        except Exception as exc:
            # An approver that raises has failed to obtain consent. Absence of a yes
            # is a no; this is the whole reason the branch exists.
            log.exception("approver %s raised", getattr(self._approver, "name", "?"))
            return PermissionOutcome(
                allowed=False,
                reason=f"the approval step failed ({exc}), so the action was refused",
                approver=getattr(self._approver, "name", "unknown"),
                request=request,
                verdict=DENIED,
            )

        return PermissionOutcome(
            allowed=allowed,
            reason=reason,
            approver=getattr(self._approver, "name", "unknown"),
            request=request,
            # Reached branch 4, so something was genuinely asked -- whatever it was
            # called. This is the branch, not the approver's name, that makes the
            # difference between "the user decided" and "policy did".
            verdict=GRANTED if allowed else DENIED,
        )
