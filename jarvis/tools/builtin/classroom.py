"""What the model can ask Google Classroom.

Five tools, all reads. They are thin: every one of them resolves arguments, calls a
:class:`~jarvis.google.classroom.service.ClassroomService` method, and renders the
result. **No correlation, no date arithmetic and no sorting happens here** -- that is
all deterministic work done in the service, so "what's pending?" produces the same
answer every time rather than depending on how the model felt about joining forty JSON
objects.

Risk levels follow the conventions already in place. ``read_file`` is LOW and
``recall`` is SAFE; Classroom sits alongside them:

* listing courses is SAFE -- the names of your classes, nothing more;
* everything that reads assignment content, grades or submission state is LOW.

None of it is CONFIRM. The existing model gates on *consequence*, not on sensitivity:
CONFIRM is for things that change something or cannot be undone, and gating a read
behind a prompt would be inconsistent with `read_file` and would make the assistant
useless for the questions it exists to answer. The private-data protection is the OAuth
scope grant the user consented to, not a per-call prompt.

An unauthorised or unconfigured Classroom is a failed ``ToolResult`` carrying the exact
command to fix it -- never an exception into the turn, and never a silent scope request
mid-conversation.
"""

from __future__ import annotations

import logging
from typing import Any, ClassVar

from jarvis.core.permissions.capability import Capability
from jarvis.core.permissions.risk import RiskLevel
from jarvis.google.classroom.errors import ClassroomError
from jarvis.google.classroom.models import Assignment, AssignmentStatus, humanise_days
from jarvis.google.classroom.service import ClassroomService, build_classroom_service
from jarvis.tools.base import Tool, ToolContext, ToolResult

log = logging.getLogger("jarvis.tools.classroom")

_DISABLED = (
    "Google Classroom is switched off in settings "
    "(set JARVIS_GOOGLE__CLASSROOM__ENABLED=true to use it)."
)

_COURSE_ID = {
    "type": "string",
    "description": (
        "The course id from classroom_list_courses. Not a course name -- look the id "
        "up first if you only have the name."
    ),
    "minLength": 1,
    "maxLength": 64,
}
_COURSEWORK_ID = {
    "type": "string",
    "description": "The assignment id from classroom_list_coursework.",
    "minLength": 1,
    "maxLength": 64,
}


def _service(context: ToolContext) -> ClassroomService:
    """Build a service for this call, reusing one from ``extras`` if provided.

    The extras hook is how tests inject a service over a fake API, and how a future
    application wiring could share one client across a turn.
    """
    existing = context.extras.get("classroom_service")
    if isinstance(existing, ClassroomService):
        return existing
    return build_classroom_service(context.settings)


def _enabled(context: ToolContext) -> bool:
    return bool(
        context.settings.google.enabled and context.settings.google.classroom.enabled
    )


def _failure(exc: ClassroomError) -> ToolResult:
    """Render a Classroom error for the model, remediation included.

    Messages are already redacted where they came from an API exception, so nothing
    credential-shaped can be in here.
    """
    text = exc.message
    if exc.remediation:
        text = f"{text} {exc.remediation}"
    return ToolResult.failure(text)


def _describe(assignment: Assignment) -> str:
    """One line per assignment, with the verdict the service already decided."""
    work = assignment.coursework
    bits = [f"[{assignment.status.value}]", f"{work.title} - {assignment.course.label()}"]
    bits.append(f"({humanise_days(assignment.days_until_due)}")
    if assignment.due_local:
        bits.append(f", due {assignment.due_local}")
    bits.append(")")
    line = " ".join(bits[:2]) + " " + "".join(bits[2:])
    if assignment.late:
        line += " [submitted late]"
    if assignment.submission and assignment.submission.assigned_grade is not None:
        grade = assignment.submission.assigned_grade
        out_of = f"/{work.max_points:g}" if work.max_points else ""
        line += f" graded {grade:g}{out_of}"
    return line


class ClassroomListCoursesTool(Tool):
    #: Reads state, but declares no evidence. These return collections -- a list of
    #: courses or assignments -- with no scalar identifier tying the answer to a single
    #: thing, so there is nothing a verification could bind to. Fail closed.
    reads_state = True

    name = "classroom_list_courses"
    description = (
        "List the user's Google Classroom classes. Use this for 'what classes do I "
        "have?' and to find a course id before asking about its assignments. "
        "Read-only."
    )
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {
            "include_archived": {
                "type": "boolean",
                "description": "Include past/archived classes. Defaults to active only.",
            }
        },
        "additionalProperties": False,
    }
    risk = RiskLevel.SAFE
    capability = Capability.GOOGLE_READ

    def summarize(self, arguments: dict[str, Any]) -> str:
        return "list your Google Classroom classes"

    async def execute(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        if not _enabled(context):
            return ToolResult.failure(_DISABLED)
        try:
            listing = await _service(context).list_courses(
                active_only=not arguments.get("include_archived", False)
            )
        except ClassroomError as exc:
            return _failure(exc)

        if not listing.courses:
            return ToolResult.success(
                content="No Google Classroom classes were found for this account.",
                data={"courses": []},
            )
        lines = [
            f"- {c.label()} [id {c.course_id}]" + (f" - {c.room}" if c.room else "")
            for c in listing.courses
        ]
        note = "\n(more classes exist than were listed)" if listing.truncated else ""
        return ToolResult.success(
            content=f"{len(listing.courses)} class(es):\n" + "\n".join(lines) + note,
            data={
                "courses": [
                    {
                        "course_id": c.course_id,
                        "name": c.name,
                        "section": c.section,
                        "state": c.state.value,
                        "link": c.alternate_link,
                    }
                    for c in listing.courses
                ],
                "truncated": listing.truncated,
            },
        )


class ClassroomListCourseworkTool(Tool):
    #: Reads state, but declares no evidence. These return collections -- a list of
    #: courses or assignments -- with no scalar identifier tying the answer to a single
    #: thing, so there is nothing a verification could bind to. Fail closed.
    reads_state = True

    name = "classroom_list_coursework"
    description = (
        "List the assignments in one Google Classroom class, with due dates and "
        "whether the user has turned each one in. Needs a course id from "
        "classroom_list_courses. For 'what's pending across all my classes', use "
        "classroom_get_pending_assignments instead. Read-only."
    )
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {"course_id": _COURSE_ID},
        "required": ["course_id"],
        "additionalProperties": False,
    }
    risk = RiskLevel.LOW
    capability = Capability.GOOGLE_READ
    #: `_payload()` already puts these ids in `data` for every listed assignment "so a
    #: follow-up call can be precise" -- but a model only ever sees `result.content`
    #: (`_describe()`'s text, which omits ids for readability), so it had no real id to
    #: give `classroom_get_coursework` and would compose one from the display text
    #: instead. Declaring them here is what actually delivers on that docstring.
    result_identifiers = ("course_id", "coursework_id")

    def summarize(self, arguments: dict[str, Any]) -> str:
        return f"list the assignments in course {arguments.get('course_id')}"

    async def execute(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        if not _enabled(context):
            return ToolResult.failure(_DISABLED)
        try:
            board = await _service(context).assignment_board(
                course_id=arguments["course_id"]
            )
        except ClassroomError as exc:
            return _failure(exc)

        if not board.assignments:
            return ToolResult.success(
                content="That class has no published assignments, or the id was not found.",
                data={"assignments": []},
            )
        return ToolResult.success(
            content="\n".join(_describe(a) for a in board.assignments),
            data={"assignments": [_payload(a) for a in board.assignments]},
        )


class ClassroomGetCourseworkTool(Tool):
    #: Read-only. Its evidence is the pair of identifiers Classroom returned for the
    #: assignment -- never the brief's description text, which is untrusted content
    #: that routinely contains instructions aimed at the reader.
    reads_state = True
    evidence_fields = ("course_id", "coursework_id")
    identity_arguments = ("course_id", "coursework_id")

    name = "classroom_get_coursework"
    description = (
        "Read one assignment in full: its complete instructions, points, due date, "
        "attachments, and whether the user has submitted it. Use this for 'show me "
        "the instructions for X'. Read-only -- it cannot submit or change anything."
    )
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {"course_id": _COURSE_ID, "coursework_id": _COURSEWORK_ID},
        "required": ["course_id", "coursework_id"],
        "additionalProperties": False,
    }
    risk = RiskLevel.LOW
    capability = Capability.GOOGLE_READ

    def summarize(self, arguments: dict[str, Any]) -> str:
        return f"read assignment {arguments.get('coursework_id')}"

    async def execute(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        if not _enabled(context):
            return ToolResult.failure(_DISABLED)
        service = _service(context)
        course_id, coursework_id = arguments["course_id"], arguments["coursework_id"]
        try:
            work = await service.get_coursework(course_id, coursework_id)
            if work is None:
                return ToolResult.failure("No such assignment in that class.")
            submission = await service.get_my_submission(course_id, coursework_id)
            course = await service.get_course(course_id)
        except ClassroomError as exc:
            return _failure(exc)

        zone = service.timezone
        lines = [f"{work.title}"]
        if course is not None:
            lines.append(f"Class: {course.label()}")
        due = work.due.describe(zone)
        lines.append(f"Due: {due}" if due else "Due: no due date set")
        if work.max_points:
            lines.append(f"Worth: {work.max_points:g} points")
        if submission is not None:
            state = f"Your submission: {submission.state.describe()}"
            if submission.late:
                state += " (late)"
            if submission.assigned_grade is not None:
                state += f", graded {submission.assigned_grade:g}"
            lines.append(state)
        else:
            lines.append("Your submission: none recorded")
        if work.description:
            lines.append(f"\nInstructions:\n{work.description}")
        if work.materials:
            lines.append("\nAttachments (links only -- JARVIS cannot open these yet):")
            lines.extend(
                f"- {m.title or '(untitled)'} [{m.kind}]" + (f" {m.url}" if m.url else "")
                for m in work.materials
            )
        if work.alternate_link:
            lines.append(f"\nIn Classroom: {work.alternate_link}")

        return ToolResult.success(
            content="\n".join(lines),
            data={
                "course_id": work.course_id,
                "coursework_id": work.coursework_id,
                "title": work.title,
                "due": due,
                "max_points": work.max_points,
                "submission_state": submission.state.value if submission else None,
                "materials": [
                    {"kind": m.kind, "title": m.title, "url": m.url} for m in work.materials
                ],
            },
        )


class ClassroomGetSubmissionTool(Tool):
    #: Read-only. Its evidence is the submission's own identifier and state, bound to
    #: the assignment that was asked about. This is the one Classroom readback that can
    #: confirm anything, and it confirms only what Classroom itself reported.
    reads_state = True
    evidence_fields = ("submission_id", "state")
    identity_arguments = ("course_id", "coursework_id")

    name = "classroom_get_my_submission"
    description = (
        "Check whether the user has turned in one specific assignment, and its grade "
        "if it has been returned. Use for 'have I submitted X?'. Reads only the "
        "signed-in user's own submission -- it cannot see anyone else's."
    )
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {"course_id": _COURSE_ID, "coursework_id": _COURSEWORK_ID},
        "required": ["course_id", "coursework_id"],
        "additionalProperties": False,
    }
    risk = RiskLevel.LOW
    capability = Capability.GOOGLE_READ

    def summarize(self, arguments: dict[str, Any]) -> str:
        return f"check your submission for assignment {arguments.get('coursework_id')}"

    async def execute(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        if not _enabled(context):
            return ToolResult.failure(_DISABLED)
        service = _service(context)
        try:
            submission = await service.get_my_submission(
                arguments["course_id"], arguments["coursework_id"]
            )
        except ClassroomError as exc:
            return _failure(exc)

        if submission is None:
            return ToolResult.success(
                content="Classroom has no submission record for you on that assignment.",
                data={"submission": None},
            )
        parts = [f"Submission state: {submission.state.describe()}."]
        if submission.late:
            parts.append("It was marked late.")
        if submission.assigned_grade is not None:
            parts.append(f"Grade: {submission.assigned_grade:g}.")
        elif submission.draft_grade is not None:
            parts.append("A draft grade exists but has not been returned.")
        return ToolResult.success(
            content=" ".join(parts),
            data={
                "submission_id": submission.submission_id,
                "state": submission.state.value,
                "late": submission.late,
                "assigned_grade": submission.assigned_grade,
                "handed_in": submission.state.is_handed_in,
            },
        )


class ClassroomPendingAssignmentsTool(Tool):
    #: Reads state, but declares no evidence. These return collections -- a list of
    #: courses or assignments -- with no scalar identifier tying the answer to a single
    #: thing, so there is nothing a verification could bind to. Fail closed.
    reads_state = True

    name = "classroom_get_pending_assignments"
    description = (
        "The user's outstanding Google Classroom work across all active classes, "
        "already correlated with their submissions and sorted: overdue first, then "
        "due today, then soon. Use this for 'what do I have pending?', 'what's due "
        "this week?', 'what's overdue?', 'what haven't I turned in?'. Read-only."
    )
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {
            "within_days": {
                "type": "integer",
                "description": (
                    "Only work due within this many days. 0 = today, 7 = this week. "
                    "Anything already overdue is always included regardless. Omit for "
                    "everything outstanding."
                ),
                "minimum": 0,
                "maximum": 365,
            },
            "include_no_due_date": {
                "type": "boolean",
                "description": "Include outstanding work with no due date. Default true.",
            },
        },
        "additionalProperties": False,
    }
    risk = RiskLevel.LOW
    capability = Capability.GOOGLE_READ

    def summarize(self, arguments: dict[str, Any]) -> str:
        window = arguments.get("within_days")
        return (
            f"list your assignments due within {window} day(s)"
            if window is not None
            else "list your outstanding Classroom assignments"
        )

    async def execute(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        if not _enabled(context):
            return ToolResult.failure(_DISABLED)
        try:
            board = await _service(context).pending_assignments(
                include_no_due_date=arguments.get("include_no_due_date", True),
                within_days=arguments.get("within_days"),
            )
        except ClassroomError as exc:
            return _failure(exc)

        if not board.assignments:
            scope = (
                f"in the next {arguments['within_days']} day(s)"
                if arguments.get("within_days") is not None
                else "outstanding"
            )
            return ToolResult.success(
                content=f"Nothing {scope} across {board.courses_checked} class(es).",
                data={"assignments": [], "courses_checked": board.courses_checked},
            )

        overdue = sum(1 for a in board.assignments if a.status is AssignmentStatus.MISSING)
        header = f"{len(board.assignments)} outstanding"
        if overdue:
            header += f", {overdue} overdue"
        header += f" (across {board.courses_checked} class(es)):"
        note = "\n(some classes could not be read in full)" if board.truncated else ""

        return ToolResult.success(
            content=header + "\n" + "\n".join(_describe(a) for a in board.assignments) + note,
            data={
                "assignments": [_payload(a) for a in board.assignments],
                "courses_checked": board.courses_checked,
                "overdue_count": overdue,
                "truncated": board.truncated,
            },
        )


#: The views a caller may ask for, mapped to the `ClassroomService` method that
#: answers each one (Phase 12). "overdue" and "missing" resolve to the same method --
#: Classroom has no separate state for either, and JARVIS derives one verdict for
#: both words (see `ClassroomService.missing`).
_VIEW_METHODS: tuple[str, ...] = (
    "due_today", "due_tomorrow", "overdue", "missing", "submitted", "returned",
    "no_due_date",
)


class ClassroomListAssignmentsTool(Tool):
    #: Reads state, but declares no evidence -- same reasoning as the other
    #: collection-returning tools above: a list has no single scalar identifier a
    #: verification could bind to.
    reads_state = True

    name = "classroom_list_assignments"
    description = (
        "List Google Classroom assignments in one specific view: due today, due "
        "tomorrow, overdue (same as missing), already submitted, returned/graded, or "
        "with no due date set. Optionally scoped to one class. For general "
        "outstanding work ('what's pending', 'what's due this week') use "
        "classroom_get_pending_assignments instead -- this tool is for a bucket that "
        "one does not cover, such as 'what have I already submitted' or 'what's due "
        "specifically tomorrow'. Read-only."
    )
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {
            "view": {
                "type": "string",
                "enum": list(_VIEW_METHODS),
                "description": (
                    "Which bucket to list. 'overdue' and 'missing' are the same "
                    "query -- Classroom does not distinguish them."
                ),
            },
            "course_id": _COURSE_ID,
        },
        "required": ["view"],
        "additionalProperties": False,
    }
    risk = RiskLevel.LOW
    capability = Capability.GOOGLE_READ

    def summarize(self, arguments: dict[str, Any]) -> str:
        view = arguments.get("view", "assignments")
        scope = f" in {arguments['course_id']}" if arguments.get("course_id") else ""
        return f"list your {view} assignments{scope}"

    async def execute(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        if not _enabled(context):
            return ToolResult.failure(_DISABLED)
        view = arguments.get("view")
        if view not in _VIEW_METHODS:
            return ToolResult.failure(
                f"Unknown view {view!r}. Use one of: {', '.join(_VIEW_METHODS)}."
            )
        service = _service(context)
        course_id = arguments.get("course_id") or None
        try:
            board = await getattr(service, view)(course_id=course_id)
        except ClassroomError as exc:
            return _failure(exc)

        if not board.assignments:
            scope = " in that class" if course_id else ""
            return ToolResult.success(
                content=f"Nothing matches '{view}'{scope}.",
                data={"assignments": [], "view": view, "courses_checked": board.courses_checked},
            )
        return ToolResult.success(
            content=f"{len(board.assignments)} assignment(s) [{view}]:\n"
            + "\n".join(_describe(a) for a in board.assignments),
            data={
                "assignments": [_payload(a) for a in board.assignments],
                "view": view,
                "courses_checked": board.courses_checked,
                "truncated": board.truncated,
            },
        )


def _payload(assignment: Assignment) -> dict[str, Any]:
    """The structured half of a result. Ids so a follow-up call can be precise."""
    work = assignment.coursework
    return {
        "course_id": assignment.course.course_id,
        "course_name": assignment.course.label(),
        "coursework_id": work.coursework_id,
        "title": work.title,
        "status": assignment.status.value,
        "due": assignment.due_local,
        "days_until_due": assignment.days_until_due,
        "late": assignment.late,
        "max_points": work.max_points,
        "summary": work.preview(),
    }


def classroom_tools() -> list[Tool]:
    """Every Classroom tool, in a stable order. All read-only."""
    return [
        ClassroomListCoursesTool(),
        ClassroomListCourseworkTool(),
        ClassroomGetCourseworkTool(),
        ClassroomGetSubmissionTool(),
        ClassroomPendingAssignmentsTool(),
        ClassroomListAssignmentsTool(),
    ]
