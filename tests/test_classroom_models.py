"""Classroom domain models: parsing, due dates, and the timezone trap.

Run:  .venv\\Scripts\\python.exe -m pytest tests/test_classroom_models.py

The due-date tests are the important ones. Google documents ``dueDate``/``dueTime`` as
**UTC**, and a naive reading of them shifts every deadline by the user's offset -- so
each case is pinned here rather than left to be discovered by a student who missed
something.
"""

from __future__ import annotations

from datetime import UTC, date, datetime
from zoneinfo import ZoneInfo

import pytest

from jarvis.google.classroom.models import (
    Course,
    CourseState,
    CourseWork,
    CourseWorkState,
    Due,
    DueKind,
    Material,
    Submission,
    SubmissionState,
    days_between,
    humanise_days,
    week_window,
)

IST = ZoneInfo("Asia/Kolkata")  # UTC+5:30, no DST -- the user's zone here
NY = ZoneInfo("America/New_York")  # has DST, for the transition cases


# --- courses --------------------------------------------------------------


def test_a_course_parses() -> None:
    course = Course.from_api(
        {
            "id": "778899",
            "name": "Physics",
            "section": "12-B",
            "room": "Lab 3",
            "courseState": "ACTIVE",
            "alternateLink": "https://classroom.google.com/c/abc",
        }
    )
    assert course is not None
    assert course.course_id == "778899"
    assert course.state is CourseState.ACTIVE
    assert course.label() == "Physics (12-B)"


def test_a_course_without_a_section_labels_plainly() -> None:
    course = Course.from_api({"id": "1", "name": "Maths"})
    assert course is not None and course.label() == "Maths"


def test_a_course_without_an_id_is_dropped() -> None:
    assert Course.from_api({"name": "nameless"}) is None
    assert Course.from_api("not a dict") is None  # type: ignore[arg-type]


def test_an_unknown_course_state_does_not_explode() -> None:
    course = Course.from_api({"id": "1", "name": "X", "courseState": "SOMETHING_NEW"})
    assert course is not None and course.state is CourseState.UNKNOWN


# --- coursework -----------------------------------------------------------


def test_coursework_parses_with_a_due_date_and_time() -> None:
    work = CourseWork.from_api(
        {
            "id": "cw1",
            "courseId": "c1",
            "title": "Kinematics problem set",
            "description": "Show your working.",
            "workType": "ASSIGNMENT",
            "state": "PUBLISHED",
            "maxPoints": 20,
            "dueDate": {"year": 2026, "month": 9, "day": 12},
            "dueTime": {"hours": 18, "minutes": 30},
            "creationTime": "2026-09-01T10:00:00Z",
        }
    )
    assert work is not None
    assert work.state is CourseWorkState.PUBLISHED
    assert work.max_points == 20
    assert work.due.kind is DueKind.DATE_TIME
    assert work.due.at == datetime(2026, 9, 12, 18, 30, tzinfo=UTC)
    assert work.creation_time == datetime(2026, 9, 1, 10, 0, tzinfo=UTC)


def test_a_due_date_with_no_time_stays_date_only() -> None:
    """Inventing midnight would make everything due today look overdue all day."""
    work = CourseWork.from_api(
        {"id": "cw", "title": "Essay", "dueDate": {"year": 2026, "month": 9, "day": 12}}
    )
    assert work is not None
    assert work.due.kind is DueKind.DATE_ONLY
    assert work.due.on == date(2026, 9, 12)
    assert work.due.at is None


def test_an_empty_due_time_object_counts_as_absent() -> None:
    """Classroom really does return dueTime: {}."""
    work = CourseWork.from_api(
        {"id": "cw", "title": "X", "dueDate": {"year": 2026, "month": 9, "day": 12},
         "dueTime": {}}
    )
    assert work is not None and work.due.kind is DueKind.DATE_ONLY


def test_no_due_date_at_all() -> None:
    work = CourseWork.from_api({"id": "cw", "title": "Reading"})
    assert work is not None
    assert work.due.kind is DueKind.NONE
    assert work.due.describe(IST) is None


def test_a_malformed_due_date_degrades_to_none() -> None:
    for bad in ({"year": 2026}, {"year": "x", "month": 1, "day": 1}, "nonsense"):
        work = CourseWork.from_api({"id": "cw", "title": "X", "dueDate": bad})
        assert work is not None and work.due.kind is DueKind.NONE


def test_scheduled_time_is_not_a_due_date() -> None:
    """A publication time is not a deadline, and must never be read as one."""
    work = CourseWork.from_api(
        {"id": "cw", "title": "Future", "scheduledTime": "2026-10-01T09:00:00Z"}
    )
    assert work is not None
    assert work.scheduled_time == datetime(2026, 10, 1, 9, 0, tzinfo=UTC)
    assert work.due.kind is DueKind.NONE


def test_a_long_description_is_previewed_not_dumped() -> None:
    work = CourseWork.from_api({"id": "cw", "title": "X", "description": "y" * 5000})
    assert work is not None
    preview = work.preview()
    assert preview is not None and len(preview) < 500 and preview.endswith("...")
    assert work.description is not None and len(work.description) == 5000


def test_coursework_without_an_id_is_dropped() -> None:
    assert CourseWork.from_api({"title": "orphan"}) is None


# --- materials ------------------------------------------------------------


def test_a_drive_material_is_reported_not_fetched() -> None:
    material = Material.from_api(
        {
            "driveFile": {
                "driveFile": {
                    "id": "drive123",
                    "title": "Worksheet.pdf",
                    "alternateLink": "https://drive.google.com/file/d/drive123",
                },
                "shareMode": "VIEW",
            }
        }
    )
    assert material is not None
    assert material.kind == "drive_file"
    assert material.drive_file_id == "drive123"
    assert material.url is not None


@pytest.mark.parametrize(
    ("raw", "kind"),
    [
        ({"link": {"url": "https://example.com", "title": "Notes"}}, "link"),
        ({"youtubeVideo": {"id": "abc", "title": "Lecture"}}, "youtube_video"),
        ({"form": {"formUrl": "https://forms.gle/x", "title": "Quiz"}}, "form"),
    ],
)
def test_other_material_kinds(raw: dict, kind: str) -> None:
    material = Material.from_api(raw)
    assert material is not None and material.kind == kind


def test_an_unrecognised_material_is_skipped() -> None:
    assert Material.from_api({"somethingNew": {}}) is None


# --- submissions ----------------------------------------------------------


def test_a_submission_parses() -> None:
    submission = Submission.from_api(
        {
            "id": "s1",
            "courseId": "c1",
            "courseWorkId": "cw1",
            "state": "TURNED_IN",
            "late": True,
            "assignedGrade": 18.5,
            "updateTime": "2026-09-13T04:00:00Z",
        }
    )
    assert submission is not None
    assert submission.state is SubmissionState.TURNED_IN
    assert submission.late is True
    assert submission.assigned_grade == 18.5


@pytest.mark.parametrize(
    ("state", "handed_in"),
    [
        ("NEW", False),
        ("CREATED", False),
        ("TURNED_IN", True),
        ("RETURNED", True),
        ("RECLAIMED_BY_STUDENT", False),
    ],
)
def test_which_states_mean_handed_in(state: str, handed_in: bool) -> None:
    assert SubmissionState.coerce(state).is_handed_in is handed_in


def test_an_unknown_submission_state_is_not_handed_in() -> None:
    assert SubmissionState.coerce("SOMETHING_NEW") is SubmissionState.UNKNOWN
    assert SubmissionState.UNKNOWN.is_handed_in is False


def test_a_submission_with_missing_optional_fields() -> None:
    submission = Submission.from_api({"id": "s1", "courseWorkId": "cw1"})
    assert submission is not None
    assert submission.assigned_grade is None
    assert submission.late is False
    assert submission.state is SubmissionState.UNKNOWN


# --- due-date semantics ---------------------------------------------------


def test_a_utc_deadline_lands_on_the_right_local_day() -> None:
    """18:30 UTC is midnight in India -- the next day."""
    due = Due.from_api(
        {"dueDate": {"year": 2026, "month": 9, "day": 12}, "dueTime": {"hours": 20, "minutes": 0}}
    )
    assert due.at == datetime(2026, 9, 12, 20, 0, tzinfo=UTC)
    assert due.local_day(IST) == date(2026, 9, 13)  # 01:30 IST the following day
    assert due.local_day(UTC) == date(2026, 9, 12)


def test_a_date_only_deadline_has_no_timezone_shift() -> None:
    """Classroom means "that day"; it does not move with the reader's offset."""
    due = Due.from_api({"dueDate": {"year": 2026, "month": 9, "day": 12}})
    assert due.local_day(IST) == date(2026, 9, 12)
    assert due.local_day(NY) == date(2026, 9, 12)


def test_a_date_only_deadline_is_not_overdue_until_the_day_is_over() -> None:
    due = Due.from_api({"dueDate": {"year": 2026, "month": 9, "day": 12}})
    # Mid-morning in India on the due day: 04:00 UTC.
    morning = datetime(2026, 9, 12, 4, 0, tzinfo=UTC)
    assert due.is_overdue(morning, IST) is False
    # The following day, same time.
    assert due.is_overdue(datetime(2026, 9, 13, 4, 0, tzinfo=UTC), IST) is True


def test_a_timed_deadline_is_overdue_the_moment_it_passes() -> None:
    due = Due.from_api(
        {"dueDate": {"year": 2026, "month": 9, "day": 12}, "dueTime": {"hours": 12, "minutes": 0}}
    )
    assert due.is_overdue(datetime(2026, 9, 12, 11, 59, tzinfo=UTC), IST) is False
    assert due.is_overdue(datetime(2026, 9, 12, 12, 0, tzinfo=UTC), IST) is True


def test_no_due_date_is_never_overdue() -> None:
    assert Due().is_overdue(datetime(2030, 1, 1, tzinfo=UTC), IST) is False


def test_a_date_only_deadline_sorts_at_the_end_of_its_local_day() -> None:
    """So it orders after a timed deadline earlier the same day, which is right."""
    date_only = Due.from_api({"dueDate": {"year": 2026, "month": 9, "day": 12}})
    timed = Due.from_api(
        {"dueDate": {"year": 2026, "month": 9, "day": 12}, "dueTime": {"hours": 9, "minutes": 0}}
    )
    assert timed.sort_key(IST) < date_only.sort_key(IST)


def test_no_due_date_sorts_last() -> None:
    none = Due()
    some = Due.from_api({"dueDate": {"year": 2099, "month": 12, "day": 31}})
    assert some.sort_key(IST) < none.sort_key(IST)


def test_describe_renders_in_the_users_timezone() -> None:
    due = Due.from_api(
        {"dueDate": {"year": 2026, "month": 9, "day": 12}, "dueTime": {"hours": 20, "minutes": 0}}
    )
    assert due.describe(IST) == "2026-09-13 01:30"  # +5:30
    assert due.describe(UTC) == "2026-09-12 20:00"


# --- day arithmetic -------------------------------------------------------


def test_days_between_counts_local_days() -> None:
    now = datetime(2026, 9, 10, 4, 0, tzinfo=UTC)  # 09:30 IST on the 10th
    due = Due.from_api({"dueDate": {"year": 2026, "month": 9, "day": 12}})
    assert days_between(due, now, IST) == 2


def test_days_between_is_negative_when_overdue() -> None:
    now = datetime(2026, 9, 15, 4, 0, tzinfo=UTC)
    due = Due.from_api({"dueDate": {"year": 2026, "month": 9, "day": 12}})
    assert days_between(due, now, IST) == -3


def test_days_between_is_none_without_a_deadline() -> None:
    """None is not zero, and must not be flattened into "due today"."""
    assert days_between(Due(), datetime(2026, 9, 10, tzinfo=UTC), IST) is None


@pytest.mark.parametrize(
    ("days", "text"),
    [
        (None, "no due date"),
        (-3, "3 days overdue"),
        (-1, "1 day overdue"),
        (0, "due today"),
        (1, "due tomorrow"),
        (5, "due in 5 days"),
    ],
)
def test_humanise_days(days: int | None, text: str) -> None:
    assert humanise_days(days) == text


def test_the_week_window_is_the_next_seven_days() -> None:
    """A Friday "what's due this week" is about the weekend, not the days already gone."""
    friday = datetime(2026, 9, 11, 4, 0, tzinfo=UTC)
    start, end = week_window(friday, IST)
    assert start == date(2026, 9, 11)
    assert end == date(2026, 9, 17)


# --- daylight saving ------------------------------------------------------


def test_a_deadline_across_a_dst_transition_lands_correctly() -> None:
    """US clocks go back on 2026-11-01. A 05:00 UTC deadline is 01:00 EDT before it."""
    before = Due.from_api(
        {"dueDate": {"year": 2026, "month": 10, "day": 31}, "dueTime": {"hours": 5, "minutes": 0}}
    )
    assert before.describe(NY) == "2026-10-31 01:00"  # EDT, UTC-4

    after = Due.from_api(
        {"dueDate": {"year": 2026, "month": 11, "day": 5}, "dueTime": {"hours": 5, "minutes": 0}}
    )
    assert after.describe(NY) == "2026-11-05 00:00"  # EST, UTC-5


def test_days_between_is_stable_across_a_dst_boundary() -> None:
    now = datetime(2026, 10, 31, 12, 0, tzinfo=UTC)  # 08:00 EDT
    due = Due.from_api({"dueDate": {"year": 2026, "month": 11, "day": 3}})
    assert days_between(due, now, NY) == 3
