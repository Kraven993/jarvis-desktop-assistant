"""ClassroomService: courses, coursework, submissions, and the pending verdict.

Run:  .venv\\Scripts\\python.exe -m pytest tests/test_classroom_service.py

Everything runs over a fake :class:`ClassroomApi`, so no network, no Google project
and no credentials. The classification tests are the ones that matter: they are the
specification of what "pending" means, and they fail if somebody changes the rules
without meaning to.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any
from zoneinfo import ZoneInfo

import pytest
from pydantic import SecretStr

from jarvis.config.settings import Settings
from jarvis.google.accounts import AccountRepository
from jarvis.google.classroom.errors import (
    ClassroomAuthorizationRequired,
    ClassroomError,
)
from jarvis.google.classroom.models import AssignmentStatus, SubmissionState
from jarvis.google.classroom.pagination import Page
from jarvis.google.classroom.scopes import CLASSROOM_READONLY_SCOPES
from jarvis.google.classroom.service import ClassroomService
from jarvis.google.errors import GoogleNotConfigured, ReauthenticationRequired
from jarvis.google.service import GoogleAuthService
from jarvis.google.tokenstore import InMemoryTokenStore
from jarvis.google.types import AccountIdentity, TokenBundle
from jarvis.memory.store import MemoryStore

IST = ZoneInfo("Asia/Kolkata")
#: 2026-09-10, 09:30 in India. Every "now" in this file.
NOW = datetime(2026, 9, 10, 4, 0, tzinfo=UTC)


# --- fakes ----------------------------------------------------------------


class FakeApi:
    """A Classroom that lives entirely in a dict."""

    def __init__(
        self,
        courses: list[dict[str, Any]] | None = None,
        coursework: dict[str, list[dict[str, Any]]] | None = None,
        submissions: dict[str, list[dict[str, Any]]] | None = None,
        *,
        fail_courses: Exception | None = None,
        fail_coursework_for: str | None = None,
    ) -> None:
        self._courses = courses or []
        self._coursework = coursework or {}
        self._submissions = submissions or {}
        self._fail_courses = fail_courses
        self._fail_coursework_for = fail_coursework_for
        self.calls: list[str] = []

    def list_courses(
        self, *, states: tuple[str, ...], page_token: str | None, page_size: int
    ) -> Page:
        self.calls.append(f"courses:{states}")
        if self._fail_courses:
            raise self._fail_courses
        items = self._courses
        if states:
            items = [c for c in items if c.get("courseState") in states]
        return Page(items=items, next_page_token=None)

    def list_coursework(self, *, course_id: str, page_token: str | None, page_size: int) -> Page:
        self.calls.append(f"coursework:{course_id}")
        if course_id == self._fail_coursework_for:
            raise ClassroomError("that class could not be read")
        return Page(items=self._coursework.get(course_id, []), next_page_token=None)

    def get_coursework(self, *, course_id: str, coursework_id: str) -> dict[str, Any]:
        self.calls.append(f"get_coursework:{course_id}/{coursework_id}")
        for item in self._coursework.get(course_id, []):
            if item.get("id") == coursework_id:
                return item
        raise ClassroomError("no such assignment")

    def list_submissions(
        self, *, course_id: str, coursework_id: str, page_token: str | None, page_size: int
    ) -> Page:
        self.calls.append(f"submissions:{course_id}/{coursework_id}")
        items = self._submissions.get(course_id, [])
        if coursework_id != "-":
            items = [s for s in items if s.get("courseWorkId") == coursework_id]
        return Page(items=items, next_page_token=None)

    def get_submission(
        self, *, course_id: str, coursework_id: str, submission_id: str
    ) -> dict[str, Any]:
        raise NotImplementedError


def _course(cid: str, name: str, state: str = "ACTIVE") -> dict[str, Any]:
    return {"id": cid, "name": name, "courseState": state}


def _work(
    cid: str, wid: str, title: str, *, due: tuple[int, int, int] | None = None,
    time_of_day: tuple[int, int] | None = None,
) -> dict[str, Any]:
    item: dict[str, Any] = {"id": wid, "courseId": cid, "title": title, "state": "PUBLISHED"}
    if due:
        item["dueDate"] = {"year": due[0], "month": due[1], "day": due[2]}
    if time_of_day:
        item["dueTime"] = {"hours": time_of_day[0], "minutes": time_of_day[1]}
    return item


def _sub(cid: str, wid: str, state: str, *, late: bool = False, grade: float | None = None,
         sid: str = "s") -> dict[str, Any]:
    item: dict[str, Any] = {
        "id": f"{sid}-{wid}", "courseId": cid, "courseWorkId": wid, "state": state, "late": late
    }
    if grade is not None:
        item["assignedGrade"] = grade
    return item


@pytest.fixture
def configured(settings: Settings) -> Settings:
    settings.google_client_id = "cid.apps.googleusercontent.com"
    settings.google_client_secret = SecretStr("GOCSPX-test")
    settings.google.classroom.timezone = "Asia/Kolkata"
    settings.google.classroom.cache_ttl_s = 0  # off, so call counts are honest
    return settings


def _service(settings: Settings, api: FakeApi | None = None) -> ClassroomService:
    auth = GoogleAuthService(settings, store=MemoryStore(":memory:"))
    return ClassroomService(auth, settings, api=api or FakeApi(), clock=lambda: NOW)


# --- timezone -------------------------------------------------------------


def test_the_configured_timezone_is_used(configured: Settings) -> None:
    assert str(_service(configured).timezone) == "Asia/Kolkata"


def test_an_unknown_timezone_falls_back_to_local(configured: Settings) -> None:
    configured.google.classroom.timezone = "Mars/Olympus_Mons"
    assert _service(configured).timezone is not None  # did not raise


def test_no_configured_timezone_uses_the_machine(settings: Settings) -> None:
    settings.google.classroom.timezone = ""
    assert _service(settings).timezone is not None


# --- courses --------------------------------------------------------------


async def test_active_courses_are_listed(configured: Settings) -> None:
    api = FakeApi([_course("1", "Physics"), _course("2", "Old Maths", "ARCHIVED")])
    listing = await _service(configured, api).list_courses()
    assert [c.name for c in listing.courses] == ["Physics"]


async def test_archived_courses_can_be_included(configured: Settings) -> None:
    api = FakeApi([_course("1", "Physics"), _course("2", "Old Maths", "ARCHIVED")])
    listing = await _service(configured, api).list_courses(active_only=False)
    assert {c.name for c in listing.courses} == {"Physics", "Old Maths"}


async def test_courses_are_sorted_by_name(configured: Settings) -> None:
    api = FakeApi([_course("1", "Zoology"), _course("2", "Art"), _course("3", "maths")])
    listing = await _service(configured, api).list_courses()
    assert [c.name for c in listing.courses] == ["Art", "maths", "Zoology"]


async def test_no_courses_is_not_an_error(configured: Settings) -> None:
    listing = await _service(configured, FakeApi([])).list_courses()
    assert listing.courses == []


async def test_an_api_failure_listing_courses_surfaces(configured: Settings) -> None:
    api = FakeApi(fail_courses=ClassroomError("Google is down"))
    with pytest.raises(ClassroomError):
        await _service(configured, api).list_courses()


# --- coursework -----------------------------------------------------------


async def test_coursework_is_listed_for_a_course(configured: Settings) -> None:
    api = FakeApi(
        [_course("c1", "Physics")],
        {"c1": [_work("c1", "w1", "Kinematics", due=(2026, 9, 12))]},
    )
    listing = await _service(configured, api).list_coursework("c1")
    assert [w.title for w in listing.coursework] == ["Kinematics"]


async def test_coursework_without_a_due_date_still_appears(configured: Settings) -> None:
    api = FakeApi([_course("c1", "P")], {"c1": [_work("c1", "w1", "Reading")]})
    listing = await _service(configured, api).list_coursework("c1")
    assert listing.coursework[0].due.describe(IST) is None


async def test_get_coursework_returns_one_item(configured: Settings) -> None:
    api = FakeApi([_course("c1", "P")], {"c1": [_work("c1", "w1", "Essay")]})
    work = await _service(configured, api).get_coursework("c1", "w1")
    assert work is not None and work.title == "Essay"


# --- submissions ----------------------------------------------------------


async def test_my_submissions_are_listed_with_the_wildcard(configured: Settings) -> None:
    api = FakeApi(
        [_course("c1", "P")],
        {"c1": [_work("c1", "w1", "A"), _work("c1", "w2", "B")]},
        {"c1": [_sub("c1", "w1", "TURNED_IN"), _sub("c1", "w2", "CREATED")]},
    )
    subs = await _service(configured, api).list_my_submissions("c1", "-")
    assert len(subs) == 2
    assert "submissions:c1/-" in api.calls


async def test_a_submission_for_one_assignment(configured: Settings) -> None:
    api = FakeApi(
        [_course("c1", "P")],
        {"c1": [_work("c1", "w1", "A")]},
        {"c1": [_sub("c1", "w1", "RETURNED", grade=17)]},
    )
    submission = await _service(configured, api).get_my_submission("c1", "w1")
    assert submission is not None
    assert submission.state is SubmissionState.RETURNED
    assert submission.assigned_grade == 17


async def test_no_submission_record_is_none(configured: Settings) -> None:
    api = FakeApi([_course("c1", "P")], {"c1": [_work("c1", "w1", "A")]}, {"c1": []})
    assert await _service(configured, api).get_my_submission("c1", "w1") is None


# --- the classification, which is the point ------------------------------


async def _board(configured: Settings, api: FakeApi) -> Any:
    return await _service(configured, api).assignment_board()


@pytest.mark.parametrize(
    ("state", "due", "expected"),
    [
        # Not handed in, deadline ahead -> pending.
        ("CREATED", (2026, 9, 20), AssignmentStatus.PENDING),
        ("NEW", (2026, 9, 20), AssignmentStatus.PENDING),
        # Not handed in, deadline gone -> missing.
        ("CREATED", (2026, 9, 1), AssignmentStatus.MISSING),
        ("NEW", (2026, 9, 1), AssignmentStatus.MISSING),
        # Pulled back after turning in: outstanding again.
        ("RECLAIMED_BY_STUDENT", (2026, 9, 20), AssignmentStatus.PENDING),
        ("RECLAIMED_BY_STUDENT", (2026, 9, 1), AssignmentStatus.MISSING),
        # Handed in: never missing, whatever the deadline says.
        ("TURNED_IN", (2026, 9, 1), AssignmentStatus.SUBMITTED),
        ("TURNED_IN", (2026, 9, 20), AssignmentStatus.SUBMITTED),
        ("RETURNED", (2026, 9, 1), AssignmentStatus.RETURNED),
        # No deadline and nothing handed in: pending, not missing.
        ("CREATED", None, AssignmentStatus.PENDING),
    ],
)
async def test_the_status_rules(
    configured: Settings, state: str, due: tuple[int, int, int] | None, expected: AssignmentStatus
) -> None:
    api = FakeApi(
        [_course("c1", "P")],
        {"c1": [_work("c1", "w1", "Task", due=due)]},
        {"c1": [_sub("c1", "w1", state)]},
    )
    board = await _board(configured, api)
    assert board.assignments[0].status is expected


async def test_no_submission_record_is_unknown_not_missing(configured: Settings) -> None:
    """Absence of a record is not evidence the student did nothing."""
    api = FakeApi(
        [_course("c1", "P")], {"c1": [_work("c1", "w1", "T", due=(2026, 9, 1))]}, {"c1": []}
    )
    board = await _board(configured, api)
    assert board.assignments[0].status is AssignmentStatus.UNKNOWN


async def test_lateness_is_a_flag_not_a_status(configured: Settings) -> None:
    """"Handed in late" and "not handed in" are different situations."""
    api = FakeApi(
        [_course("c1", "P")],
        {"c1": [_work("c1", "w1", "T", due=(2026, 9, 1))]},
        {"c1": [_sub("c1", "w1", "TURNED_IN", late=True)]},
    )
    board = await _board(configured, api)
    assignment = board.assignments[0]
    assert assignment.status is AssignmentStatus.SUBMITTED
    assert assignment.late is True


async def test_a_date_only_deadline_today_is_pending_not_missing(configured: Settings) -> None:
    """NOW is the morning of the 10th; work due "on the 10th" is not late yet."""
    api = FakeApi(
        [_course("c1", "P")],
        {"c1": [_work("c1", "w1", "T", due=(2026, 9, 10))]},
        {"c1": [_sub("c1", "w1", "CREATED")]},
    )
    board = await _board(configured, api)
    assert board.assignments[0].status is AssignmentStatus.PENDING
    assert board.assignments[0].days_until_due == 0


# --- ordering -------------------------------------------------------------


async def test_the_board_is_sorted_by_urgency_then_date(configured: Settings) -> None:
    api = FakeApi(
        [_course("c1", "P")],
        {
            "c1": [
                _work("c1", "later", "Later", due=(2026, 10, 30)),
                _work("c1", "nodue", "No deadline"),
                _work("c1", "overdue", "Overdue", due=(2026, 9, 1)),
                _work("c1", "today", "Today", due=(2026, 9, 10)),
                _work("c1", "soon", "Soon", due=(2026, 9, 13)),
                _work("c1", "done", "Done", due=(2026, 9, 2)),
            ]
        },
        {
            "c1": [
                _sub("c1", "later", "CREATED"),
                _sub("c1", "nodue", "CREATED"),
                _sub("c1", "overdue", "CREATED"),
                _sub("c1", "today", "CREATED"),
                _sub("c1", "soon", "CREATED"),
                _sub("c1", "done", "TURNED_IN"),
            ]
        },
    )
    board = await _board(configured, api)
    assert [a.coursework.title for a in board.assignments] == [
        "Overdue",      # missing, first
        "Today",        # due today
        "Soon",         # within a week
        "Later",        # further out
        "No deadline",  # real work, nothing forcing it
        "Done",         # finished with
    ]


async def test_two_overdue_items_sort_chronologically(configured: Settings) -> None:
    api = FakeApi(
        [_course("c1", "P")],
        {
            "c1": [
                _work("c1", "b", "Newer", due=(2026, 9, 8)),
                _work("c1", "a", "Older", due=(2026, 9, 2)),
            ]
        },
        {"c1": [_sub("c1", "a", "CREATED"), _sub("c1", "b", "CREATED")]},
    )
    board = await _board(configured, api)
    assert [a.coursework.title for a in board.assignments] == ["Older", "Newer"]


# --- correlation across courses ------------------------------------------


async def test_assignments_from_several_courses_are_merged(configured: Settings) -> None:
    api = FakeApi(
        [_course("c1", "Physics"), _course("c2", "Maths")],
        {
            "c1": [_work("c1", "w1", "Lab report", due=(2026, 9, 11))],
            "c2": [_work("c2", "w2", "Problem set", due=(2026, 9, 12))],
        },
        {
            "c1": [_sub("c1", "w1", "CREATED")],
            "c2": [_sub("c2", "w2", "CREATED")],
        },
    )
    board = await _board(configured, api)
    assert board.courses_checked == 2
    assert [a.course.name for a in board.assignments] == ["Physics", "Maths"]


async def test_one_unreadable_course_does_not_sink_the_rest(configured: Settings) -> None:
    api = FakeApi(
        [_course("c1", "Physics"), _course("c2", "Broken")],
        {"c1": [_work("c1", "w1", "Lab", due=(2026, 9, 11))]},
        {"c1": [_sub("c1", "w1", "CREATED")]},
        fail_coursework_for="c2",
    )
    board = await _board(configured, api)
    assert [a.coursework.title for a in board.assignments] == ["Lab"]
    assert board.truncated is True  # honest about the gap


async def test_the_board_costs_two_calls_per_course(configured: Settings) -> None:
    """One coursework list and one wildcard submission list -- not one per assignment."""
    api = FakeApi(
        [_course("c1", "P")],
        {"c1": [_work("c1", f"w{n}", f"T{n}", due=(2026, 9, 12)) for n in range(10)]},
        {"c1": [_sub("c1", f"w{n}", "CREATED") for n in range(10)]},
    )
    await _board(configured, api)
    per_course = [c for c in api.calls if c.startswith(("coursework:", "submissions:"))]
    assert len(per_course) == 2


async def test_the_most_recent_submission_wins_a_duplicate(configured: Settings) -> None:
    older = _sub("c1", "w1", "CREATED", sid="old")
    older["updateTime"] = "2026-09-01T00:00:00Z"
    newer = _sub("c1", "w1", "TURNED_IN", sid="new")
    newer["updateTime"] = "2026-09-09T00:00:00Z"
    api = FakeApi(
        [_course("c1", "P")], {"c1": [_work("c1", "w1", "T")]}, {"c1": [older, newer]}
    )
    board = await _board(configured, api)
    assert board.assignments[0].status is AssignmentStatus.SUBMITTED


# --- the filtered views ---------------------------------------------------


async def test_pending_excludes_finished_work(configured: Settings) -> None:
    api = FakeApi(
        [_course("c1", "P")],
        {
            "c1": [
                _work("c1", "a", "Outstanding", due=(2026, 9, 12)),
                _work("c1", "b", "Done", due=(2026, 9, 12)),
            ]
        },
        {"c1": [_sub("c1", "a", "CREATED"), _sub("c1", "b", "TURNED_IN")]},
    )
    board = await _service(configured, api).pending_assignments()
    assert [a.coursework.title for a in board.assignments] == ["Outstanding"]


async def test_pending_within_a_window(configured: Settings) -> None:
    api = FakeApi(
        [_course("c1", "P")],
        {
            "c1": [
                _work("c1", "a", "Tomorrow", due=(2026, 9, 11)),
                _work("c1", "b", "Next month", due=(2026, 10, 20)),
            ]
        },
        {"c1": [_sub("c1", "a", "CREATED"), _sub("c1", "b", "CREATED")]},
    )
    board = await _service(configured, api).pending_assignments(within_days=7)
    assert [a.coursework.title for a in board.assignments] == ["Tomorrow"]


async def test_a_window_excludes_undated_work(configured: Settings) -> None:
    """"What's due this week" cannot sensibly include work with no deadline."""
    api = FakeApi(
        [_course("c1", "P")],
        {"c1": [_work("c1", "a", "Someday")]},
        {"c1": [_sub("c1", "a", "CREATED")]},
    )
    board = await _service(configured, api).pending_assignments(within_days=7)
    assert board.assignments == []


async def test_undated_work_can_be_excluded_explicitly(configured: Settings) -> None:
    api = FakeApi(
        [_course("c1", "P")],
        {"c1": [_work("c1", "a", "Someday")]},
        {"c1": [_sub("c1", "a", "CREATED")]},
    )
    board = await _service(configured, api).pending_assignments(include_no_due_date=False)
    assert board.assignments == []


async def test_due_this_week_covers_seven_days(configured: Settings) -> None:
    api = FakeApi(
        [_course("c1", "P")],
        {
            "c1": [
                _work("c1", "a", "In six days", due=(2026, 9, 16)),
                _work("c1", "b", "In eight days", due=(2026, 9, 18)),
            ]
        },
        {"c1": [_sub("c1", "a", "CREATED"), _sub("c1", "b", "CREATED")]},
    )
    board = await _service(configured, api).due_this_week()
    assert [a.coursework.title for a in board.assignments] == ["In six days"]


# --- caching --------------------------------------------------------------


async def test_the_cache_saves_a_repeat_call(settings: Settings) -> None:
    settings.google_client_id = "cid"
    settings.google_client_secret = SecretStr("GOCSPX-x")
    settings.google.classroom.cache_ttl_s = 300
    api = FakeApi([_course("c1", "P")])
    service = _service(settings, api)

    await service.list_courses()
    await service.list_courses()
    assert len([c for c in api.calls if c.startswith("courses:")]) == 1


async def test_invalidating_the_cache_forces_a_refetch(settings: Settings) -> None:
    settings.google_client_id = "cid"
    settings.google_client_secret = SecretStr("GOCSPX-x")
    settings.google.classroom.cache_ttl_s = 300
    api = FakeApi([_course("c1", "P")])
    service = _service(settings, api)

    await service.list_courses()
    service.invalidate_cache()
    await service.list_courses()
    assert len([c for c in api.calls if c.startswith("courses:")]) == 2


# --- authorisation --------------------------------------------------------


def _auth_only_service(settings: Settings, bundle: TokenBundle | None) -> ClassroomService:
    """A service with no injected API, so it has to go through GoogleAuthService.

    The account record is written alongside the token because that is what signing in
    actually does (`GoogleAuthService.authenticate` upserts one every time). Saving only
    a token bundle produces a state production never reaches, and since Phase 8 routes
    Classroom through `account_for_role` -- which reads the account table, not the token
    store -- an unrecorded account would look like "no account connected" and test the
    wrong branch.
    """
    tokens = InMemoryTokenStore()
    store = MemoryStore(":memory:")
    if bundle is not None:
        tokens.save(bundle)
        AccountRepository(store).upsert(
            AccountIdentity(account_id=bundle.account_id, email="student@school.edu"),
            bundle.scopes,
        )
    auth = GoogleAuthService(
        settings,
        store=store,
        token_store=tokens,
        identity_lookup=_Identity(),
        clock=lambda: NOW.timestamp(),
    )
    return ClassroomService(auth, settings, clock=lambda: NOW)


class _Identity:
    def identify(self, bundle: TokenBundle) -> AccountIdentity:
        return AccountIdentity("42", "student@school.edu", "Student")


async def test_no_google_account_asks_for_classroom_login(configured: Settings) -> None:
    service = _auth_only_service(configured, None)
    with pytest.raises(ClassroomAuthorizationRequired) as caught:
        await service.ensure_api()
    assert "classroom login" in (caught.value.remediation or "")


async def test_a_token_without_classroom_scopes_asks_for_an_upgrade(
    configured: Settings,
) -> None:
    """Phase 3A signs in with identity scopes only; this is the upgrade prompt."""
    identity_only = TokenBundle(
        account_id="42",
        refresh_token="1//refresh",
        access_token="ya29.access",
        scopes=("openid", "https://www.googleapis.com/auth/userinfo.email"),
        expiry=NOW.timestamp() + 3600,
    )
    service = _auth_only_service(configured, identity_only)
    with pytest.raises(ClassroomAuthorizationRequired) as caught:
        await service.ensure_api()
    assert "Classroom" in caught.value.message
    assert "classroom login" in (caught.value.remediation or "")


async def test_google_not_configured_reports_the_setup_steps(settings: Settings) -> None:
    settings.google_client_id = None
    settings.google_client_secret = None
    service = _auth_only_service(settings, None)
    with pytest.raises(ClassroomAuthorizationRequired):
        await service.ensure_api()


async def test_status_reports_the_missing_scopes(configured: Settings) -> None:
    service = _auth_only_service(configured, None)
    state = await service.status()
    assert state["authorized"] is False
    assert set(state["scopes_missing"]) == set(CLASSROOM_READONLY_SCOPES)


async def test_status_when_classroom_is_granted(configured: Settings) -> None:
    granted = TokenBundle(
        account_id="42",
        refresh_token="1//refresh",
        access_token="ya29.access",
        scopes=("openid", *CLASSROOM_READONLY_SCOPES),
        expiry=NOW.timestamp() + 3600,
    )
    tokens = InMemoryTokenStore()
    tokens.save(granted)
    auth = GoogleAuthService(
        configured, store=MemoryStore(":memory:"), token_store=tokens,
        identity_lookup=_Identity(), clock=lambda: NOW.timestamp(),
    )
    from jarvis.google.accounts import AccountRepository

    store = MemoryStore(":memory:")
    auth = GoogleAuthService(
        configured, store=store, token_store=tokens,
        identity_lookup=_Identity(), clock=lambda: NOW.timestamp(),
    )
    AccountRepository(store).upsert(
        AccountIdentity("42", "student@school.edu"), ("openid", *CLASSROOM_READONLY_SCOPES)
    )
    service = ClassroomService(auth, configured, clock=lambda: NOW)

    state = await service.status()
    assert state["scopes_missing"] == []
    assert state["authorized"] is True


async def test_authorize_requests_only_classroom_scopes(configured: Settings) -> None:
    """The upgrade must not quietly widen beyond the three read-only scopes."""
    requested: list[tuple[str, ...]] = []

    hints: list[str] = []

    class RecordingAuth(GoogleAuthService):
        async def authenticate(  # type: ignore[override]
            self, scopes: Any = (), *, login_hint: str = ""
        ) -> AccountIdentity:
            requested.append(tuple(scopes))
            hints.append(login_hint)
            return AccountIdentity("42", "student@school.edu")

    auth = RecordingAuth(configured, store=MemoryStore(":memory:"))
    service = ClassroomService(auth, configured, clock=lambda: NOW)

    label = await service.authorize(login_hint="student@school.edu")
    assert label == "student@school.edu"
    assert requested == [CLASSROOM_READONLY_SCOPES]
    assert not any("gmail" in s or "drive" in s or "calendar" in s for s in requested[0])
    # The hint reaches the flow, and reaching it changes nothing about what is asked
    # for -- it selects an account, it cannot widen a scope.
    assert hints == ["student@school.edu"]


async def test_a_transient_auth_error_is_a_classroom_error(configured: Settings) -> None:
    class FailingAuth(GoogleAuthService):
        async def credentials_for(self, scopes: Any = (), *, account_id: Any = None) -> Any:
            raise GoogleNotConfigured("nothing set up", remediation="do the setup")

    auth = FailingAuth(configured, store=MemoryStore(":memory:"))
    service = ClassroomService(auth, configured, clock=lambda: NOW)
    with pytest.raises(ClassroomAuthorizationRequired):
        await service.ensure_api()


async def test_reauth_required_from_a_dead_grant(configured: Settings) -> None:
    class DeadGrantAuth(GoogleAuthService):
        async def credentials_for(self, scopes: Any = (), *, account_id: Any = None) -> Any:
            raise ReauthenticationRequired("revoked", remediation="log in")

    auth = DeadGrantAuth(configured, store=MemoryStore(":memory:"))
    service = ClassroomService(auth, configured, clock=lambda: NOW)
    with pytest.raises(ClassroomAuthorizationRequired):
        await service.ensure_api()


async def test_a_window_still_includes_overdue_work(configured: Settings) -> None:
    """"What's due this week" must not hide the essay that was due last Tuesday.

    within_days bounds the far edge only. Filtering out overdue work would make the
    answer worse the further behind the student is, which is exactly backwards.
    """
    api = FakeApi(
        [_course("c1", "P")],
        {
            "c1": [
                _work("c1", "late", "Overdue essay", due=(2026, 8, 25)),
                _work("c1", "soon", "Due Friday", due=(2026, 9, 11)),
                _work("c1", "far", "Next month", due=(2026, 10, 20)),
            ]
        },
        {
            "c1": [
                _sub("c1", "late", "CREATED"),
                _sub("c1", "soon", "CREATED"),
                _sub("c1", "far", "CREATED"),
            ]
        },
    )
    board = await _service(configured, api).due_this_week()
    assert [a.coursework.title for a in board.assignments] == ["Overdue essay", "Due Friday"]


@pytest.mark.parametrize(
    ("state", "text"),
    [
        ("NEW", "not turned in"),
        ("CREATED", "not turned in"),
        ("TURNED_IN", "turned in"),
        ("RETURNED", "returned by the teacher"),
        ("RECLAIMED_BY_STUDENT", "unsubmitted (you took it back)"),
    ],
)
def test_submission_states_read_in_plain_english(state: str, text: str) -> None:
    """"created" means Classroom made a placeholder, not that the student did anything."""
    assert SubmissionState.coerce(state).describe() == text
