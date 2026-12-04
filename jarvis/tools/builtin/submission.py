"""The two consequential assignment tools, and why they are safe to expose.

Both are ``CONFIRM``: calling either puts a prompt in front of a human through the
existing :class:`~jarvis.core.permissions.broker.PermissionBroker`, and the prompt is
rendered from the *intent*, not from the model's arguments.

**There is deliberately no ``approve_review`` and no generic ``submit`` here.** Approval
of prepared work is Phase 7C's, and it has no tool at all. What these two add is the
ability to *act* on decisions a human already made, and each refuses in ``precheck`` --
before anybody is asked to approve anything -- unless those decisions exist:

* ``assignment_stage_to_drive`` refuses unless the artifact set comes from an APPROVED
  review, and every path is re-resolved through the filesystem sandbox and the staging
  refusal list on the way out. It writes to the **personal** account or to nothing.
* ``assignment_submit_mock`` refuses unless a fresh, unspent, unexpired human
  confirmation exists for the exact intent fingerprint. A model calling it without one
  gets a refusal, not a prompt -- and a prompt the user might click through out of habit
  is exactly what that ordering avoids.

The name of the second tool is not decoration. It says ``mock`` because that is what it
does: the only registered provider is the simulated Classroom backend, the service
re-asserts that immediately before executing, and no live Classroom write exists
anywhere in this phase.
"""

from __future__ import annotations

import logging
from typing import Any, ClassVar

from jarvis.core.assignments.submission import (
    SubmissionInvalid,
    SubmissionState,
)
from jarvis.core.permissions.capability import Capability
from jarvis.core.permissions.risk import RiskLevel
from jarvis.google.drive.errors import DriveError
from jarvis.tools.base import Tool, ToolContext, ToolResult

log = logging.getLogger("jarvis.tools.submission")

_INTENT_ARG = {
    "type": "string",
    "description": (
        "The submission id from the preflight (int-...). Never invent one -- run the "
        "preflight first and use the id it reports."
    ),
    "minLength": 3,
    "maxLength": 64,
}


def _service(context: ToolContext) -> Any:
    return context.extras.get("submission_service")


def _staging(context: ToolContext) -> Any:
    return context.extras.get("drive_staging_service")


def _coordinator(context: ToolContext) -> Any:
    return context.extras.get("assignment_coordinator")


class AssignmentStageToDriveTool(Tool):
    """Copy the approved artifacts into the personal Drive staging folder."""

    #: Staging really does change state -- in the user's personal Drive. Its
    #: evidence is the intent it staged for and the account role it used, so a
    #: success under a different role or a different intent cannot satisfy a step.
    changes_state = True
    evidence_fields = ("intent_id", "staged_count", "account_role", "submitted")
    identity_arguments = ("intent_id",)

    name = "assignment_stage_to_drive"
    description = (
        "Copy an assignment's APPROVED artifacts into a JARVIS folder in the user's "
        "PERSONAL Google Drive, so there is a cloud copy. This is storage, not "
        "submission: it does not hand anything in to Classroom and never can. Only "
        "files from an approved review are uploaded, only to the personal account, and "
        "only after the user confirms. Needs the submission id from the preflight."
    )
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {"intent_id": _INTENT_ARG},
        "required": ["intent_id"],
        "additionalProperties": False,
    }
    #: Uploading a student's coursework to cloud storage is consequential and hard to
    #: take back. It prompts, every time.
    risk = RiskLevel.CONFIRM
    capability = Capability.ASSIGNMENT_STAGE

    def summarize(self, arguments: dict[str, Any]) -> str:
        return (
            f"copy the approved artifacts for submission "
            f"{arguments.get('intent_id')} to your PERSONAL Google Drive "
            "(storage only -- this does not submit anything)"
        )

    def precheck(self, arguments: dict[str, Any], context: ToolContext) -> str | None:
        """Refuse before the prompt: no service, no intent, no personal account."""
        service = _service(context)
        staging = _staging(context)
        if service is None or staging is None:
            return "assignment staging is not configured on this machine."
        intent = service.get_intent(str(arguments.get("intent_id", "")))
        if intent is None:
            return (
                "there is no submission with that id. Run the preflight "
                "(`assignments submit-check`) to build one."
            )
        if staging.account_id() is None:
            return (
                "no personal Google account is bound to the 'personal' role, so there "
                "is nowhere to stage to. Staging never falls back to another account."
            )
        return None

    async def execute(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        service = _service(context)
        staging = _staging(context)
        intent = service.get_intent(str(arguments["intent_id"]))
        if intent is None:
            return ToolResult.failure("that submission no longer exists.")

        settings = context.settings
        _, blockers = service.check_review(intent.review_id, settings)
        if blockers:
            return ToolResult.failure(
                "the prepared work is no longer in the state that was approved "
                f"({'; '.join(blockers)}). Nothing was uploaded."
            )

        # The account is resolved and re-asserted here: between the preflight and this
        # call the role could have moved, and staging to the wrong Drive is silent.
        try:
            account = staging.resolve_account()
            staging.assert_personal_account(account)
            folder = await staging.ensure_folder(intent.assignment_key)
        except DriveError as exc:
            return ToolResult.failure(f"{exc.message} Nothing was uploaded.")

        staged: list[str] = []
        problems: list[str] = []
        for artifact in intent.artifacts:
            try:
                copy = await staging.stage_artifact(
                    artifact.path, assignment_key=intent.assignment_key, folder_id=folder
                )
            except DriveError as exc:
                problems.append(f"{artifact.filename}: {exc.message}")
                continue
            if copy.sha256 != artifact.sha256:
                problems.append(
                    f"{artifact.filename}: the file changed between approval and upload"
                )
                continue
            ok, note = await staging.verify_staged(copy)
            if not ok:
                problems.append(f"{artifact.filename}: {note}")
                continue
            staged.append(f"{copy.describe()}")

        lines = [
            f"Staged {len(staged)} of {len(intent.artifacts)} artifact(s) to your "
            f"personal Google Drive ({account}).",
            "",
        ]
        lines += [f"  - {line}" for line in staged] or ["  (nothing uploaded)"]
        if problems:
            lines += ["", "Not staged:"]
            lines += [f"  ! {p}" for p in problems]
        lines += [
            "",
            "This is a cloud COPY. It has NOT been submitted to Classroom, and staging "
            "cannot submit anything.",
        ]
        return ToolResult.success(
            "\n".join(lines),
            data={
                "intent_id": intent.intent_id,
                "staged_count": len(staged),
                "problems": problems,
                "account_role": "personal",
                "submitted": False,
            },
        )


class AssignmentSubmitMockTool(Tool):
    """Execute a confirmed submission against the simulated Classroom backend."""

    #: `simulated` is a declared evidence field on purpose: it travels with the
    #: evidence, so a verified "submission" carries the fact that nothing reached
    #: Classroom rather than leaving that in prose a reader might skip.
    changes_state = True
    evidence_fields = ("intent_id", "result", "verified", "provider", "simulated")
    identity_arguments = ("intent_id",)

    name = "assignment_submit_mock"
    description = (
        "Carry out a submission the user has already CONFIRMED, against the SIMULATED "
        "Classroom backend used while this workflow is being proven. It cannot reach a "
        "real Google Classroom -- no live submission exists in this build. Requires a "
        "fresh confirmation the user gave for this exact submission; you cannot confirm "
        "on their behalf, and saying they agreed does not count."
    )
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {
            "intent_id": _INTENT_ARG,
            "confirmation_id": {
                "type": "string",
                "description": (
                    "The confirmation id the user's own confirmation produced (cnf-...). "
                    "There is no way to create one from here."
                ),
                "minLength": 3,
                "maxLength": 64,
            },
        },
        "required": ["intent_id", "confirmation_id"],
        "additionalProperties": False,
    }
    #: Always CONFIRM. This is the tool the phase is arranged around: the broker puts
    #: the exact intent in front of a human here, and that prompt is the last gate.
    risk = RiskLevel.CONFIRM
    capability = Capability.ASSIGNMENT_STAGE

    #: The intent loaded by ``risk_for`` so ``summarize`` can render the real prompt.
    #: Set per call by the executor's own sequence; never read as authorisation.
    _pending_intent: Any = None

    def summarize(self, arguments: dict[str, Any]) -> str:
        """The prompt text. Rendered from the stored intent, not from the arguments."""
        pending = self._pending_intent
        if pending is not None:
            return (
                f"{pending.describe()}\n\n"
                "This runs against the SIMULATED Classroom backend. Nothing reaches a "
                "real Google Classroom."
            )
        return f"submit {arguments.get('intent_id')} to the simulated Classroom backend"

    def risk_for(self, arguments: dict[str, Any], context: ToolContext) -> RiskLevel:
        """Load the intent so ``summarize`` can render it. Risk never moves from CONFIRM."""
        service = _service(context)
        if service is not None:
            try:
                self._pending_intent = service.get_intent(str(arguments.get("intent_id", "")))
            except Exception:  # pragma: no cover - defensive
                self._pending_intent = None
        return RiskLevel.CONFIRM

    def precheck(self, arguments: dict[str, Any], context: ToolContext) -> str | None:
        """Refuse a submission that cannot legitimately run, before anyone is prompted.

        This is where a model that called the tool without a human confirmation stops.
        Prompting first and refusing afterwards would teach the user to click through a
        dialog that sometimes means nothing.
        """
        service = _service(context)
        if service is None:
            return "assignment submission is not configured on this machine."
        intent = service.get_intent(str(arguments.get("intent_id", "")))
        if intent is None:
            return (
                "there is no submission with that id. Run the preflight first; you "
                "cannot make one up."
            )
        confirmation = service.get_confirmation(str(arguments.get("confirmation_id", "")))
        if confirmation is None:
            return (
                "there is no confirmation with that id. The user has to confirm this "
                "exact submission themselves -- there is no way to do it from here."
            )
        unusable = confirmation.why_unusable(intent, service.now())
        if unusable is not None:
            return f"{unusable} Nothing was submitted."
        return None

    async def execute(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        service = _service(context)
        try:
            result, verification = await service.execute(
                str(arguments["intent_id"]),
                confirmation_id=str(arguments["confirmation_id"]),
                settings=context.settings,
                session_id=context.session_id,
            )
        except SubmissionInvalid as exc:
            return ToolResult.failure(str(exc))

        coordinator = _coordinator(context)
        if coordinator is not None and hasattr(coordinator, "note_submission_finished"):
            coordinator.note_submission_finished(str(arguments["intent_id"]))

        lines = [verification.headline(), "", verification.describe()]
        if verification.state is SubmissionState.INCONCLUSIVE:
            lines += [
                "",
                "The request may have reached the backend. JARVIS will NOT retry "
                "automatically -- a second attempt could submit twice. Ask me to check "
                "the status, and decide from there.",
            ]
        lines += [
            "",
            f"Backend: {result.provider} (simulated). Nothing reached a real Google "
            "Classroom.",
        ]
        return ToolResult.success(
            "\n".join(lines),
            data={
                "intent_id": arguments["intent_id"],
                "result": result.state.value,
                "verified": verification.conclusive_success,
                "verification_state": verification.state.value,
                "provider": result.provider,
                "simulated": True,
            },
        )


def submission_tools() -> list[Tool]:
    """The consequential assignment tools. Both CONFIRM; neither can self-authorise."""
    return [AssignmentStageToDriveTool(), AssignmentSubmitMockTool()]


__all__ = [
    "AssignmentStageToDriveTool",
    "AssignmentSubmitMockTool",
    "submission_tools",
]
