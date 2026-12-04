"""Assignment intelligence, as thin tools over the layer in :mod:`jarvis.core.assignments`.

Three tools, all reads. None can submit, send or upload -- there is no capability in
JARVIS that could, and this phase deliberately does not add one.

* ``assignment_resolve`` -- SAFE. "Which assignment does 'my compiler lab' mean?" It is
  pure deterministic matching over the Classroom board: no model is asked anything, a
  weak match is never chosen silently, and an ambiguous reference comes back as a list of
  candidates for the user to pick from.
* ``assignment_inspect`` -- LOW. Everything ``assignment_resolve`` does, plus: read the
  full brief, extract structured requirements with **one** routed model call, and list
  the materials JARVIS can find -- marking honestly which it can actually open (local
  files) and which it can only confirm exist (Drive, metadata-only under Phase 3D).
* ``assignment_plan`` -- LOW (Phase 13). Everything ``assignment_inspect`` does, plus a
  second, independent model call proposing an ordered work plan
  (:mod:`jarvis.core.assignments.planning`). Holds no executor and reaches no task
  machinery -- the plan is prose and structure only, never something that could run
  itself. "What does my assignment ask" and "explain it" fit ``assignment_inspect``;
  "break it down into steps" or "make me a plan" fit this one.

"Work on my compiler assignment" is not a tool. Preparation runs as an ordinary Phase 6B
task, seeded with the assignment context and bound by prepare-only constraints -- see
:class:`jarvis.core.assignments.coordinator.AssignmentCoordinator`, which the agent loop
consults before it plans anything. That is a different, later, and much more consequential
step than anything in this file: it actually writes files, through the real executor and
CONFIRM gate. Nothing here does.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from typing import Any, ClassVar, cast

from jarvis.core.assignments.materials import discover_materials, missing_materials
from jarvis.core.assignments.models import AssignmentRef, AssignmentSummary, WorkStatus
from jarvis.core.assignments.planning import AssignmentBriefing, propose_plan
from jarvis.core.assignments.resolve import resolve
from jarvis.core.assignments.understand import understand
from jarvis.core.permissions.capability import Capability
from jarvis.core.permissions.risk import RiskLevel
from jarvis.google.classroom.errors import ClassroomError
from jarvis.google.classroom.models import days_between
from jarvis.google.classroom.service import ClassroomService, build_classroom_service
from jarvis.google.drive.errors import DriveError
from jarvis.google.drive.service import DriveService, build_drive_service
from jarvis.providers.llm.protocol import LLMProvider
from jarvis.tools.base import Tool, ToolContext, ToolResult
from jarvis.tools.fs_sandbox import Sandbox

log = logging.getLogger("jarvis.tools.assignments")

_DISABLED = (
    "Google Classroom is switched off in settings "
    "(set JARVIS_GOOGLE__CLASSROOM__ENABLED=true to use it)."
)

_REFERENCE = {
    "type": "string",
    "description": (
        "How the user referred to the assignment: a course, a topic, a title fragment, "
        "a due day ('the lexer assignment', 'my compiler lab', 'the one due Friday')."
    ),
    "minLength": 2,
    "maxLength": 300,
}

#: How many local files to scan when matching materials by name. Bounded so a large
#: sandbox root cannot turn inspection into a crawl.
_LOCAL_SCAN_CAP = 2000


def _classroom(context: ToolContext) -> ClassroomService:
    existing = context.extras.get("classroom_service")
    if isinstance(existing, ClassroomService):
        return existing
    return build_classroom_service(context.settings)


def _drive(context: ToolContext) -> DriveService | None:
    existing = context.extras.get("drive_service")
    if isinstance(existing, DriveService):
        return existing
    if not (context.settings.google.enabled and context.settings.google.drive.enabled):
        return None
    return build_drive_service(context.settings)


def _llm(context: ToolContext) -> LLMProvider | None:
    existing = context.extras.get("llm")
    if existing is not None and callable(getattr(existing, "complete", None)):
        return cast("LLMProvider", existing)
    return None


def _classroom_enabled(context: ToolContext) -> bool:
    return bool(
        context.settings.google.enabled and context.settings.google.classroom.enabled
    )


def _board_summaries(service: ClassroomService, board: Any) -> list[AssignmentSummary]:
    return [AssignmentSummary.from_classroom(a) for a in board.assignments]


def _local_candidates(context: ToolContext, wanted: set[str]) -> list[str]:
    """Sandbox files whose names share a token with the assignment. Names only."""
    import os

    if not wanted:
        return []
    try:
        sandbox = Sandbox.from_settings(context.settings)
    except Exception:  # pragma: no cover - a sandbox with no roots configured
        return []
    excluded = {name.lower() for name in context.settings.filesystem.find_exclude_dirs}
    hits: list[str] = []
    seen = 0
    for base in sandbox.resolved_roots():
        for dirpath, dirnames, filenames in os.walk(base.path):
            dirnames[:] = [d for d in dirnames if d.lower() not in excluded]
            for filename in filenames:
                seen += 1
                if seen > _LOCAL_SCAN_CAP:
                    return hits
                stem = {t for t in _split(filename) if len(t) > 2}
                if stem & wanted:
                    rel = os.path.relpath(os.path.join(dirpath, filename), base.path)
                    hits.append(f"{base.root_label}/{rel.replace(os.sep, '/')}")
    return hits


def _split(text: str) -> set[str]:
    import re

    return set(re.findall(r"[a-z0-9]+", text.lower()))


def _now() -> datetime:
    return datetime.now(UTC)


class AssignmentResolveTool(Tool):
    name = "assignment_resolve"
    description = (
        "Work out which Google Classroom assignment the user means from a loose "
        "reference like 'my compiler lab' or 'the assignment due Friday'. Returns the "
        "single match, or -- when several fit about equally -- the candidates to ask "
        "the user about. Deterministic: it never guesses a weak match. Read-only."
    )
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {"reference": _REFERENCE},
        "required": ["reference"],
        "additionalProperties": False,
    }
    risk = RiskLevel.SAFE
    capability = Capability.ASSIGNMENT_READ

    def summarize(self, arguments: dict[str, Any]) -> str:
        return f"work out which assignment {arguments.get('reference')!r} means"

    async def execute(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        if not _classroom_enabled(context):
            return ToolResult.failure(_DISABLED)
        service = _classroom(context)
        try:
            board = await service.assignment_board()
        except ClassroomError as exc:
            return ToolResult.failure(
                f"{exc.message} {exc.remediation}" if exc.remediation else exc.message
            )

        summaries = _board_summaries(service, board)
        outcome = resolve(
            arguments["reference"], summaries, now=_now(), zone=service.timezone
        )
        if outcome.resolved and outcome.match is not None:
            m = outcome.match
            return ToolResult.success(
                content=f"Matched: {m.describe()}\n(course {m.ref.course_id}, "
                f"assignment {m.ref.source_id})",
                data={
                    "resolved": True,
                    "course_id": m.ref.course_id,
                    "coursework_id": m.ref.source_id,
                    "title": m.ref.title,
                    "status": m.status.value,
                },
            )
        if outcome.ambiguous:
            return ToolResult.success(
                content=outcome.describe()
                + "\n\nAsk the user which one before doing anything with it.",
                data={
                    "resolved": False,
                    "ambiguous": True,
                    "candidates": [
                        {
                            "course_id": c.ref.course_id,
                            "coursework_id": c.ref.source_id,
                            "title": c.ref.title,
                            "course": c.ref.course_name,
                        }
                        for c in outcome.candidates
                    ],
                },
            )
        return ToolResult.success(
            content=f"No assignment matched: {outcome.reason}. Do not invent one -- "
            "tell the user nothing matched and ask them to name it.",
            data={"resolved": False, "ambiguous": False, "reason": outcome.reason},
        )


class AssignmentInspectTool(Tool):
    name = "assignment_inspect"
    description = (
        "Read one Google Classroom assignment and lay out what it actually asks for: "
        "the objective, the deliverables, stated requirements and constraints, the "
        "rubric, any questions, and the materials -- flagged by whether JARVIS can open "
        "them. Give a loose reference, or an exact course_id + coursework_id. Uses one "
        "model call to structure the brief, which is treated as untrusted text. "
        "Read-only: it cannot submit, change or send anything."
    )
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {
            "reference": _REFERENCE,
            "course_id": {
                "type": "string",
                "description": "Exact course id, if known. Pair with coursework_id.",
                "maxLength": 64,
            },
            "coursework_id": {
                "type": "string",
                "description": "Exact assignment id, if known. Pair with course_id.",
                "maxLength": 64,
            },
        },
        "additionalProperties": False,
    }
    risk = RiskLevel.LOW
    capability = Capability.ASSIGNMENT_READ

    def summarize(self, arguments: dict[str, Any]) -> str:
        ref = arguments.get("reference") or arguments.get("coursework_id") or "an assignment"
        return f"read and analyse {ref!r}"

    async def execute(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        if not _classroom_enabled(context):
            return ToolResult.failure(_DISABLED)
        service = _classroom(context)
        reference = (arguments.get("reference") or "").strip()
        course_id = (arguments.get("course_id") or "").strip()
        coursework_id = (arguments.get("coursework_id") or "").strip()

        if not reference and not (course_id and coursework_id):
            return ToolResult.failure(
                "Give either a reference, or both course_id and coursework_id."
            )

        try:
            if course_id and coursework_id:
                pass
            else:
                board = await service.assignment_board()
                summaries = _board_summaries(service, board)
                if course_id:
                    # A supplied course id is a real constraint, not a hint to discard --
                    # without this, "ASSIGNMENT 2" resolves against all 23 classes even
                    # when the caller already named the one that matters, and a title
                    # that recurs across classes reads as ambiguous when it is not.
                    summaries = [s for s in summaries if s.ref.course_id == course_id]
                outcome = resolve(
                    reference, summaries, now=_now(), zone=service.timezone
                )
                if not (outcome.resolved and outcome.match is not None):
                    if outcome.ambiguous:
                        bullets = "\n".join(
                            f"  - {c.describe()}" for c in outcome.candidates
                        )
                        return ToolResult.success(
                            content=f"Several assignments could be {reference!r}:\n{bullets}"
                            "\n\nAsk the user which one.",
                            data={"resolved": False, "ambiguous": True},
                        )
                    return ToolResult.success(
                        content=f"Nothing matched {reference!r}: {outcome.reason}.",
                        data={"resolved": False, "ambiguous": False},
                    )
                course_id = outcome.match.ref.course_id
                coursework_id = outcome.match.ref.source_id

            coursework = await service.get_coursework(course_id, coursework_id)
            if coursework is None:
                return ToolResult.failure("No such assignment in that class.")
            course = await service.get_course(course_id)
            submission = await service.get_my_submission(course_id, coursework_id)
        except ClassroomError as exc:
            return ToolResult.failure(
                f"{exc.message} {exc.remediation}" if exc.remediation else exc.message
            )

        llm = _llm(context)
        if llm is None:
            return ToolResult.failure(
                "No language model is available to analyse the brief."
            )
        requirements = await understand(coursework.title, coursework.description, llm)

        # Materials: Classroom's own attachments always; Drive metadata by name if Drive
        # is authorised; local sandbox files by name. Nothing is fetched or downloaded.
        wanted = _split(coursework.title) | _split(course.label() if course else "")
        for res in requirements.resources:
            wanted |= _split(res)
        wanted = {t for t in wanted if len(t) > 2}

        drive_files: list[Any] = []
        drive = _drive(context)
        if drive is not None and wanted:
            try:
                listing = await drive.search(coursework.title, limit=10)
                drive_files = list(listing.files)
            except DriveError:
                drive_files = []

        local_paths = _local_candidates(context, wanted)
        materials = discover_materials(
            coursework,
            course_name=course.label() if course else coursework.course_id,
            requirements=requirements,
            drive_files=drive_files,
            local_paths=local_paths,
        )
        gaps = missing_materials(requirements, materials)

        zone = service.timezone
        due = coursework.due.describe(zone)
        status = (
            WorkStatus.from_classroom(_status_of(submission)).value
            if submission is not None
            else "unknown"
        )

        lines = [
            f"{coursework.title} -- {course.label() if course else course_id}",
            f"Due: {due or 'no due date set'}",
            f"Your submission: {status}",
        ]
        if coursework.max_points:
            lines.append(f"Worth: {coursework.max_points:g} points")
        lines.append("")
        lines.append(requirements.render())
        if requirements.analysis_failed:
            lines.append("\n(the brief could not be fully analysed; this is a shallow reading)")
        if materials:
            lines.append("\nMaterials found:")
            lines.extend(f"  - {m.describe()}" for m in materials)
        if gaps:
            lines.append("\nReferenced but NOT accessible to JARVIS (ask the user for these):")
            lines.extend(f"  - {g}" for g in gaps)
        lines.append(
            "\nThis is analysis only. Nothing was prepared, submitted or sent."
        )

        return ToolResult.success(
            content="\n".join(lines),
            data={
                "resolved": True,
                "course_id": course_id,
                "coursework_id": coursework_id,
                "title": coursework.title,
                "due": due,
                "submission_status": status,
                "is_coding": requirements.is_coding,
                "objective": requirements.objective,
                "deliverables": list(requirements.deliverables),
                "explicit_requirements": list(requirements.explicit_requirements),
                "constraints": list(requirements.constraints),
                "questions": list(requirements.questions),
                "required_format": requirements.required_format,
                "language": requirements.language,
                "materials": [
                    {
                        "kind": m.kind,
                        "title": m.title,
                        "accessible": m.accessible,
                        "location": m.location,
                    }
                    for m in materials
                ],
                "material_gaps": gaps,
                "analysis_failed": requirements.analysis_failed,
            },
        )


def _status_of(submission: Any) -> Any:
    """Map a raw submission state to Classroom's ``AssignmentStatus`` without re-fetching.

    Mirrors :meth:`ClassroomService._classify` for the single-assignment case: handed
    in but not returned is SUBMITTED, returned is RETURNED, anything else PENDING. The
    MISSING (overdue) distinction needs the due date and is left to the board tools;
    inspection is about the brief, not the deadline verdict.
    """
    from jarvis.google.classroom.models import AssignmentStatus, SubmissionState

    state = getattr(submission, "state", None)
    if state is SubmissionState.RETURNED:
        return AssignmentStatus.RETURNED
    if state is SubmissionState.TURNED_IN:
        return AssignmentStatus.SUBMITTED
    return AssignmentStatus.PENDING


class AssignmentPlanTool(Tool):
    name = "assignment_plan"
    description = (
        "Read one Google Classroom assignment and propose an ordered, reviewable plan "
        "for approaching it -- what to do first, what depends on what, and what each "
        "step should produce. Give a loose reference, or an exact course_id + "
        "coursework_id. Uses two model calls (structuring the brief, then proposing "
        "steps from that structure), both treated as untrusted. This only reads and "
        "proposes: it holds no executor, and nothing here can write a file, run a "
        "command, or submit anything. Use assignment_inspect instead for 'what does "
        "this ask' without wanting a step-by-step plan."
    )
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {
            "reference": _REFERENCE,
            "course_id": {
                "type": "string",
                "description": "Exact course id, if known. Pair with coursework_id.",
                "maxLength": 64,
            },
            "coursework_id": {
                "type": "string",
                "description": "Exact assignment id, if known. Pair with course_id.",
                "maxLength": 64,
            },
        },
        "additionalProperties": False,
    }
    risk = RiskLevel.LOW
    capability = Capability.ASSIGNMENT_READ

    def summarize(self, arguments: dict[str, Any]) -> str:
        ref = arguments.get("reference") or arguments.get("coursework_id") or "an assignment"
        return f"propose a plan for {ref!r}"

    async def execute(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        if not _classroom_enabled(context):
            return ToolResult.failure(_DISABLED)
        service = _classroom(context)
        reference = (arguments.get("reference") or "").strip()
        course_id = (arguments.get("course_id") or "").strip()
        coursework_id = (arguments.get("coursework_id") or "").strip()

        if not reference and not (course_id and coursework_id):
            return ToolResult.failure(
                "Give either a reference, or both course_id and coursework_id."
            )

        try:
            board = await service.assignment_board()
            if reference:
                summaries = _board_summaries(service, board)
                outcome = resolve(reference, summaries, now=_now(), zone=service.timezone)
                if not (outcome.resolved and outcome.match is not None):
                    if outcome.ambiguous:
                        bullets = "\n".join(f"  - {c.describe()}" for c in outcome.candidates)
                        return ToolResult.success(
                            content=f"Several assignments could be {reference!r}:\n{bullets}"
                            "\n\nAsk the user which one.",
                            data={"resolved": False, "ambiguous": True},
                        )
                    return ToolResult.success(
                        content=f"Nothing matched {reference!r}: {outcome.reason}.",
                        data={"resolved": False, "ambiguous": False},
                    )
                course_id = outcome.match.ref.course_id
                coursework_id = outcome.match.ref.source_id
            found = next(
                (
                    a for a in board.assignments
                    if a.course.course_id == course_id
                    and a.coursework.coursework_id == coursework_id
                ),
                None,
            )

            course: Any
            if found is not None:
                coursework = found.coursework
                course = found.course
                due_local = found.due_local
                days_until_due = found.days_until_due
                status = found.status
                late = found.late
            else:
                # Exact ids that did not appear on the active board -- an archived
                # course, most likely. Same shallow fallback `assignment_inspect`
                # uses: read the coursework directly and classify without the board's
                # full context.
                fetched = await service.get_coursework(course_id, coursework_id)
                if fetched is None:
                    return ToolResult.failure("No such assignment in that class.")
                coursework = fetched
                course = await service.get_course(course_id)
                submission = await service.get_my_submission(course_id, coursework_id)
                zone = service.timezone
                due_local = coursework.due.describe(zone)
                days_until_due = days_between(coursework.due, _now(), zone)
                status = _status_of(submission)
                late = bool(submission and submission.late)
        except ClassroomError as exc:
            return ToolResult.failure(
                f"{exc.message} {exc.remediation}" if exc.remediation else exc.message
            )

        llm = _llm(context)
        if llm is None:
            return ToolResult.failure("No language model is available to analyse the brief.")
        requirements = await understand(coursework.title, coursework.description, llm)

        wanted = _split(coursework.title) | _split(course.label() if course else "")
        for res in requirements.resources:
            wanted |= _split(res)
        wanted = {t for t in wanted if len(t) > 2}

        drive_files: list[Any] = []
        drive = _drive(context)
        if drive is not None and wanted:
            try:
                listing = await drive.search(coursework.title, limit=10)
                drive_files = list(listing.files)
            except DriveError:
                drive_files = []
        local_paths = _local_candidates(context, wanted)
        materials = discover_materials(
            coursework,
            course_name=course.label() if course else coursework.course_id,
            requirements=requirements,
            drive_files=drive_files,
            local_paths=local_paths,
        )

        plan = await propose_plan(requirements, llm)

        briefing = AssignmentBriefing(
            ref=AssignmentRef(
                source="classroom",
                source_id=coursework.coursework_id,
                course_id=course_id,
                title=coursework.title,
                course_name=course.label() if course else coursework.course_id,
                url=coursework.alternate_link,
            ),
            due_local=due_local,
            days_until_due=days_until_due,
            submission_status=WorkStatus.from_classroom(status),
            late=late,
            max_points=coursework.max_points,
            materials=tuple(materials),
            requirements=requirements,
            plan=plan,
        )

        return ToolResult.success(
            content=briefing.render(),
            data={
                "resolved": True,
                "course_id": course_id,
                "coursework_id": coursework_id,
                "title": coursework.title,
                "due": due_local,
                "submission_status": WorkStatus.from_classroom(status).value,
                "steps": [
                    {
                        "step_id": s.step_id,
                        "objective": s.objective,
                        "expected_output": s.expected_output,
                        "is_action": s.is_action,
                        "requirement_ref": s.requirement_ref,
                        "depends_on": list(s.depends_on),
                    }
                    for s in plan.steps
                ],
                "plan_generated": plan.generated,
                "analysis_failed": requirements.analysis_failed,
            },
        )


def assignment_tools() -> list[Tool]:
    """All three assignment tools, in a stable order. Read-only."""
    return [AssignmentResolveTool(), AssignmentInspectTool(), AssignmentPlanTool()]


__all__ = [
    "AssignmentInspectTool",
    "AssignmentPlanTool",
    "AssignmentResolveTool",
    "assignment_tools",
]
