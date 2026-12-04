"""Classroom data, reduced to what JARVIS actually needs.

The raw API objects are large, deeply nested, and full of fields nobody here will ever
read -- ``gradeCategory``, ``submissionModificationMode``, ``associatedWithDeveloper``,
a ``submissionHistory`` array that grows without bound. Passing those to a language
model wastes context and quietly hands it more of a student's record than the question
needed. So every response is narrowed to one of the dataclasses below at the boundary,
and nothing above the API layer ever sees a dict from Google.

**The due-date handling is the part worth reading.** Classroom's ``dueDate`` and
``dueTime`` are documented as **UTC**, which is the opposite of the natural assumption,
and getting it wrong shifts every deadline by the size of the user's offset. So:

* ``dueDate`` + ``dueTime``  -> a real instant, built in UTC, converted for display.
* ``dueDate`` alone          -> a *date*, not midnight. Classroom means "that day",
  and inventing 00:00 would make everything due that day look overdue all day.
* neither                    -> no deadline. Not "due now", not "due never" -- absent.

``scheduledTime`` is when a teacher's draft becomes visible. It is not a deadline and
is never treated as one.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, date, datetime, time, timedelta, tzinfo
from enum import StrEnum
from typing import Any

#: Classroom caps assignment descriptions at 30,000 characters. Passing that to a model
#: would blow a turn's budget on one item, so list views carry a summary and the full
#: text is available from the single-item tool.
DESCRIPTION_PREVIEW_CHARS = 400


def _text(value: object, limit: int = 3000) -> str | None:
    if value is None:
        return None
    out = str(value).strip()
    return out[:limit] or None


def _parse_rfc3339(value: object) -> datetime | None:
    """Parse an RFC 3339 timestamp, tolerating the trailing Z and fractional seconds."""
    if not value:
        return None
    text = str(value).strip().replace("Z", "+00:00")
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    return parsed


class CourseState(StrEnum):
    ACTIVE = "ACTIVE"
    ARCHIVED = "ARCHIVED"
    PROVISIONED = "PROVISIONED"
    DECLINED = "DECLINED"
    SUSPENDED = "SUSPENDED"
    UNKNOWN = "UNKNOWN"

    @classmethod
    def coerce(cls, value: object) -> CourseState:
        try:
            return cls(str(value).strip().upper())
        except ValueError:
            return cls.UNKNOWN


class CourseWorkState(StrEnum):
    PUBLISHED = "PUBLISHED"
    DRAFT = "DRAFT"
    DELETED = "DELETED"
    UNKNOWN = "UNKNOWN"

    @classmethod
    def coerce(cls, value: object) -> CourseWorkState:
        try:
            return cls(str(value).strip().upper())
        except ValueError:
            return cls.UNKNOWN


class SubmissionState(StrEnum):
    """The states Google documents for a ``StudentSubmission``.

    ``NEW`` and ``CREATED`` both mean "nothing handed in yet" -- Classroom creates a
    placeholder submission the moment work is assigned, so their existence says
    nothing about whether the student has done anything.
    """

    NEW = "NEW"
    CREATED = "CREATED"
    TURNED_IN = "TURNED_IN"
    RETURNED = "RETURNED"
    RECLAIMED_BY_STUDENT = "RECLAIMED_BY_STUDENT"
    UNKNOWN = "UNKNOWN"

    @classmethod
    def coerce(cls, value: object) -> SubmissionState:
        try:
            return cls(str(value).strip().upper())
        except ValueError:
            return cls.UNKNOWN

    @property
    def is_handed_in(self) -> bool:
        """Whether the student has actually submitted something.

        ``RETURNED`` counts: the teacher has given it back graded, which means it was
        turned in. ``RECLAIMED_BY_STUDENT`` does not -- the student pulled it back and
        it is outstanding again.
        """
        return self in (SubmissionState.TURNED_IN, SubmissionState.RETURNED)

    def describe(self) -> str:
        """Plain English. Google's raw state names read badly to a student.

        "created" in particular means "Classroom made a placeholder the moment this was
        assigned" -- telling a user their submission is "created" sounds like they did
        something, when it means the opposite.
        """
        return {
            SubmissionState.NEW: "not turned in",
            SubmissionState.CREATED: "not turned in",
            SubmissionState.TURNED_IN: "turned in",
            SubmissionState.RETURNED: "returned by the teacher",
            SubmissionState.RECLAIMED_BY_STUDENT: "unsubmitted (you took it back)",
            SubmissionState.UNKNOWN: "unknown",
        }[self]


class AssignmentStatus(StrEnum):
    """JARVIS's own classification. See :mod:`.service` for the exact rules.

    Deliberately not one ambiguous "pending" bucket -- "haven't started it" and
    "handed it in late and it's been graded" are different answers to different
    questions.
    """

    MISSING = "missing"
    """Past its deadline and not handed in. The urgent bucket."""

    PENDING = "pending"
    """Assigned, not handed in, deadline still ahead (or absent)."""

    SUBMITTED = "submitted"
    """Turned in, not yet returned."""

    RETURNED = "returned"
    """Handed back by the teacher, graded or not."""

    UNKNOWN = "unknown"
    """No submission record was visible for this coursework."""


class DueKind(StrEnum):
    NONE = "none"
    DATE_ONLY = "date_only"
    DATE_TIME = "date_time"


@dataclass(frozen=True)
class Material:
    """An attachment on a piece of coursework.

    Reported, never fetched. If it points at a Drive file JARVIS says so and gives the
    link; opening it is a later phase and there is no Drive scope to do it with.
    """

    kind: str  # "drive_file" | "link" | "youtube_video" | "form" | "unknown"
    title: str | None = None
    url: str | None = None
    drive_file_id: str | None = None

    @classmethod
    def from_api(cls, raw: dict[str, Any]) -> Material | None:
        if not isinstance(raw, dict):
            return None
        if (drive := raw.get("driveFile")) and isinstance(drive, dict):
            # Classroom nests this one level deeper than the others: the material is
            # {"driveFile": {"driveFile": {...}, "shareMode": ...}}.
            nested = drive.get("driveFile")
            inner: dict[str, Any] = nested if isinstance(nested, dict) else drive
            return cls(
                kind="drive_file",
                title=_text(inner.get("title"), 300),
                url=_text(inner.get("alternateLink"), 500),
                drive_file_id=_text(inner.get("id"), 200),
            )
        if (link := raw.get("link")) and isinstance(link, dict):
            return cls(
                kind="link",
                title=_text(link.get("title"), 300),
                url=_text(link.get("url"), 500),
            )
        if (video := raw.get("youtubeVideo")) and isinstance(video, dict):
            return cls(
                kind="youtube_video",
                title=_text(video.get("title"), 300),
                url=_text(video.get("alternateLink"), 500),
            )
        if (form := raw.get("form")) and isinstance(form, dict):
            return cls(
                kind="form",
                title=_text(form.get("title"), 300),
                url=_text(form.get("formUrl"), 500),
            )
        return None


@dataclass(frozen=True)
class Due:
    """A Classroom deadline, honest about how much it actually knows."""

    kind: DueKind = DueKind.NONE
    #: The instant, in UTC. Only set when Classroom gave both a date and a time.
    at: datetime | None = None
    #: The day, when Classroom gave a date but no time.
    on: date | None = None

    @classmethod
    def from_api(cls, raw: dict[str, Any]) -> Due:
        """Build from a coursework object's ``dueDate`` / ``dueTime``.

        Both are UTC per Google's reference. A ``dueTime`` of ``{}`` -- which Classroom
        does return -- counts as absent, not as midnight.
        """
        due_date = raw.get("dueDate")
        if not isinstance(due_date, dict):
            return cls()
        try:
            day = date(
                int(due_date["year"]), int(due_date["month"]), int(due_date["day"])
            )
        except (KeyError, TypeError, ValueError):
            return cls()

        due_time = raw.get("dueTime")
        if not isinstance(due_time, dict) or not due_time:
            return cls(kind=DueKind.DATE_ONLY, on=day)
        try:

            moment = time(
                hour=int(due_time.get("hours", 0)),
                minute=int(due_time.get("minutes", 0)),
                second=int(due_time.get("seconds", 0)),
            )
            return cls(
                kind=DueKind.DATE_TIME,
                at=datetime.combine(day, moment, tzinfo=UTC),
                on=day,
            )
        except (TypeError, ValueError):
            return cls(kind=DueKind.DATE_ONLY, on=day)

    def local_day(self, zone: tzinfo) -> date | None:
        """Which calendar day this falls on, in the user's timezone.

        A deadline of 03:00 UTC is the previous evening in the Americas and the same
        morning in Asia. "Due tomorrow" has to mean the user's tomorrow.
        """
        if self.kind is DueKind.DATE_TIME and self.at is not None:
            return self.at.astimezone(zone).date()
        return self.on

    def is_overdue(self, now: datetime, zone: tzinfo) -> bool:
        """Whether the deadline has passed.

        A date-only deadline is not overdue until the user's day is over -- treating
        it as midnight would flag everything due today as late from breakfast.
        """
        if self.kind is DueKind.DATE_TIME and self.at is not None:
            return now >= self.at
        if self.kind is DueKind.DATE_ONLY and self.on is not None:
            return now.astimezone(zone).date() > self.on
        return False

    def describe(self, zone: tzinfo) -> str | None:
        """A short human rendering in the user's timezone, or None if there is no due date."""
        if self.kind is DueKind.DATE_TIME and self.at is not None:
            return self.at.astimezone(zone).strftime("%Y-%m-%d %H:%M")
        if self.kind is DueKind.DATE_ONLY and self.on is not None:
            return self.on.strftime("%Y-%m-%d")
        return None

    def sort_key(self, zone: tzinfo) -> datetime:
        """A comparable instant, so a mixed list orders sensibly.

        A date-only deadline sorts as the end of that day in the user's zone, which is
        when it actually stops being "today".
        """

        if self.kind is DueKind.DATE_TIME and self.at is not None:
            return self.at
        if self.kind is DueKind.DATE_ONLY and self.on is not None:
            end = datetime.combine(self.on, time(23, 59, 59), tzinfo=zone)
            return end.astimezone(UTC)
        return datetime.max.replace(tzinfo=UTC)


@dataclass(frozen=True)
class Course:
    course_id: str
    name: str
    section: str | None = None
    description: str | None = None
    room: str | None = None
    state: CourseState = CourseState.UNKNOWN
    alternate_link: str | None = None

    @classmethod
    def from_api(cls, raw: dict[str, Any]) -> Course | None:
        if not isinstance(raw, dict) or not raw.get("id"):
            return None
        return cls(
            course_id=str(raw["id"]),
            name=_text(raw.get("name"), 300) or "(untitled course)",
            section=_text(raw.get("section"), 200),
            description=_text(raw.get("descriptionHeading"), 500),
            room=_text(raw.get("room"), 100),
            state=CourseState.coerce(raw.get("courseState")),
            alternate_link=_text(raw.get("alternateLink"), 500),
        )

    def label(self) -> str:
        return f"{self.name} ({self.section})" if self.section else self.name


@dataclass(frozen=True)
class CourseWork:
    course_id: str
    coursework_id: str
    title: str
    description: str | None = None
    work_type: str | None = None
    state: CourseWorkState = CourseWorkState.UNKNOWN
    due: Due = field(default_factory=Due)
    max_points: float | None = None
    alternate_link: str | None = None
    creation_time: datetime | None = None
    update_time: datetime | None = None
    #: When a draft becomes visible. **Not** a deadline.
    scheduled_time: datetime | None = None
    materials: tuple[Material, ...] = ()

    @classmethod
    def from_api(cls, raw: dict[str, Any], course_id: str | None = None) -> CourseWork | None:
        if not isinstance(raw, dict) or not raw.get("id"):
            return None
        materials = tuple(
            m
            for m in (Material.from_api(item) for item in raw.get("materials") or [])
            if m is not None
        )
        points = raw.get("maxPoints")
        return cls(
            course_id=str(raw.get("courseId") or course_id or ""),
            coursework_id=str(raw["id"]),
            title=_text(raw.get("title"), 500) or "(untitled)",
            description=_text(raw.get("description"), 30_000),
            work_type=_text(raw.get("workType"), 50),
            state=CourseWorkState.coerce(raw.get("state")),
            due=Due.from_api(raw),
            max_points=float(points) if isinstance(points, int | float) else None,
            alternate_link=_text(raw.get("alternateLink"), 500),
            creation_time=_parse_rfc3339(raw.get("creationTime")),
            update_time=_parse_rfc3339(raw.get("updateTime")),
            scheduled_time=_parse_rfc3339(raw.get("scheduledTime")),
            materials=materials,
        )

    def preview(self) -> str | None:
        """A description short enough for a list view."""
        if not self.description:
            return None
        if len(self.description) <= DESCRIPTION_PREVIEW_CHARS:
            return self.description
        return self.description[:DESCRIPTION_PREVIEW_CHARS].rstrip() + "..."


@dataclass(frozen=True)
class Submission:
    """The signed-in student's own submission. Never anybody else's."""

    course_id: str
    coursework_id: str
    submission_id: str
    state: SubmissionState = SubmissionState.UNKNOWN
    late: bool = False
    assigned_grade: float | None = None
    draft_grade: float | None = None
    creation_time: datetime | None = None
    update_time: datetime | None = None
    alternate_link: str | None = None

    @classmethod
    def from_api(cls, raw: dict[str, Any]) -> Submission | None:
        if not isinstance(raw, dict) or not raw.get("id"):
            return None
        assigned, draft = raw.get("assignedGrade"), raw.get("draftGrade")
        return cls(
            course_id=str(raw.get("courseId") or ""),
            coursework_id=str(raw.get("courseWorkId") or ""),
            submission_id=str(raw["id"]),
            state=SubmissionState.coerce(raw.get("state")),
            late=bool(raw.get("late")),
            assigned_grade=float(assigned) if isinstance(assigned, int | float) else None,
            draft_grade=float(draft) if isinstance(draft, int | float) else None,
            creation_time=_parse_rfc3339(raw.get("creationTime")),
            update_time=_parse_rfc3339(raw.get("updateTime")),
            alternate_link=_text(raw.get("alternateLink"), 500),
        )


@dataclass(frozen=True)
class Assignment:
    """Coursework joined to the student's submission, with a verdict attached.

    This is the shape the "what do I have pending?" question is actually answered in,
    and the correlation behind it is done in Python, not by the model.
    """

    course: Course
    coursework: CourseWork
    submission: Submission | None
    status: AssignmentStatus
    due_local: str | None
    days_until_due: int | None
    late: bool = False

    @property
    def is_outstanding(self) -> bool:
        return self.status in (AssignmentStatus.MISSING, AssignmentStatus.PENDING)


def days_between(due: Due, now: datetime, zone: tzinfo) -> int | None:
    """Whole days from today to the deadline, in the user's timezone.

    Negative when overdue, ``0`` for today. ``None`` when there is no deadline --
    which is not the same as zero and must not be flattened into it.
    """
    day = due.local_day(zone)
    if day is None:
        return None
    return (day - now.astimezone(zone).date()).days


def humanise_days(days: int | None) -> str:
    if days is None:
        return "no due date"
    if days < -1:
        return f"{abs(days)} days overdue"
    if days == -1:
        return "1 day overdue"
    if days == 0:
        return "due today"
    if days == 1:
        return "due tomorrow"
    return f"due in {days} days"


def week_window(now: datetime, zone: tzinfo) -> tuple[date, date]:
    """Today through the end of the sixth day after it, in the user's timezone.

    "This week" from a student's point of view means the next seven days, not a
    calendar week starting Monday -- asked on a Friday, "what's due this week" is
    about the weekend and beyond, not the three days already gone.
    """
    today = now.astimezone(zone).date()
    return today, today + timedelta(days=6)


# --- Phase 12: named, deterministic views over an already-fetched board ------------
#
# Every function here is a pure filter over `list[Assignment]` -- no I/O, no model
# call, nothing that could disagree with the one verdict `ClassroomService._classify`
# already decided. They exist so "what's due tomorrow" and "what have I submitted"
# are each one obviously-correct filter to read and test, rather than the model being
# asked to eyeball a mixed list and work it out itself.


def due_on_day(assignments: list[Assignment], day: date, zone: tzinfo) -> list[Assignment]:
    """Outstanding work whose deadline falls on exactly this local calendar day.

    Deliberately narrower than `days_between`'s "on or before" family used by
    `pending_assignments`: "what's due tomorrow" means tomorrow, not "tomorrow or
    already overdue" -- that second question already has its own name (`overdue`).
    """
    return [
        a for a in assignments
        if a.is_outstanding and a.coursework.due.local_day(zone) == day
    ]


def with_status(assignments: list[Assignment], status: AssignmentStatus) -> list[Assignment]:
    """Assignments JARVIS classified into exactly this verdict. See `AssignmentStatus`."""
    return [a for a in assignments if a.status is status]


def handed_in(assignments: list[Assignment]) -> list[Assignment]:
    """Turned in, whether or not the teacher has returned it yet.

    Mirrors `SubmissionState.is_handed_in`: SUBMITTED and RETURNED both mean the
    student's own work reached the teacher. "What have I submitted?" is naturally
    read this way -- a graded, returned assignment was still submitted.
    """
    handed_in_states = (AssignmentStatus.SUBMITTED, AssignmentStatus.RETURNED)
    return [a for a in assignments if a.status in handed_in_states]


def without_due_date(assignments: list[Assignment]) -> list[Assignment]:
    """Coursework Classroom gave no deadline for at all -- not zero, absent."""
    return [a for a in assignments if a.coursework.due.kind is DueKind.NONE]
