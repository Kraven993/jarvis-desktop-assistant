"""Classroom, as domain operations rather than API calls.

This is where the thinking happens, and it happens in Python. "What have I got
pending?" is not a question a language model should answer by being handed forty raw
JSON objects and asked to join them on ``courseWorkId`` -- it would be slow, expensive,
and wrong in a way nobody could reproduce. So the correlation, the classification and
the ordering are all deterministic here, and the model receives a short list it only
has to phrase.

**What "pending" means.** Google gives a ``SubmissionState``; JARVIS turns the pair
(coursework, submission) into one of five verdicts:

=============  ===========================================================
``missing``    deadline has passed and nothing is handed in
``pending``    not handed in, deadline still ahead -- or there isn't one
``submitted``  ``TURNED_IN``
``returned``   ``RETURNED`` -- the teacher has handed it back
``unknown``    no submission record was visible for this coursework
=============  ===========================================================

``NEW`` and ``CREATED`` both mean "nothing handed in": Classroom creates a placeholder
submission the moment work is assigned, so its existence proves nothing.
``RECLAIMED_BY_STUDENT`` means the student pulled the work back, which makes it
outstanding again -- so it counts as not handed in, and becomes ``missing`` if the
deadline has gone. Lateness is kept as a separate flag rather than a sixth state,
because "handed in late" and "not handed in" are different situations and collapsing
them loses the distinction the student cares about.

Timezone: deadlines come out of Classroom in **UTC** (see :mod:`.models`) and every
comparison here is done against the user's local zone, so "due tomorrow" means their
tomorrow. The zone comes from ``settings.google.classroom.timezone`` if set, otherwise
from the machine -- the same source the agent's "current context" prompt already uses.
"""

from __future__ import annotations

import asyncio
import logging
import time as _time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta, tzinfo
from typing import Any

from jarvis.config.settings import Settings
from jarvis.google.classroom.api import ClassroomApi, GoogleClassroomApi
from jarvis.google.classroom.errors import (
    ClassroomAuthorizationRequired,
    ClassroomError,
    ClassroomUnavailable,
)
from jarvis.google.classroom.models import (
    Assignment,
    AssignmentStatus,
    Course,
    CourseState,
    CourseWork,
    Submission,
    SubmissionState,
    days_between,
    due_on_day,
    handed_in,
    week_window,
    with_status,
    without_due_date,
)
from jarvis.google.classroom.pagination import (
    DEFAULT_MAX_ITEMS,
    DEFAULT_MAX_PAGES,
    DEFAULT_PAGE_SIZE,
    PagedResult,
    collect,
)
from jarvis.google.classroom.scopes import CLASSROOM_READONLY_SCOPES
from jarvis.google.errors import (
    GoogleAuthError,
    GoogleNotConfigured,
    ReauthenticationRequired,
    ScopesMissing,
    reconnect_required,
)
from jarvis.google.roles import AccountRole
from jarvis.google.service import GoogleAuthService
from jarvis.google.timezones import resolve_timezone

#: Which connected account Classroom reads. Coursework is institutional, so this is the
#: college role -- the same mechanism Gmail and Drive already use.
#:
#: Before Phase 8 it resolved through `credentials_for(scopes)` with no account, which
#: falls back to the configured default, then the default-flagged row, then *the first
#: stored account*. With a college and a personal account both connected that silently
#: read whichever happened to be first, and reading the wrong Google account does not
#: raise -- it returns an empty course list, which looks exactly like "no coursework".
CLASSROOM_ROLE = AccountRole.COLLEGE

log = logging.getLogger("jarvis.google.classroom.service")

#: Courses worth looking at by default. A student's ARCHIVED courses are last term's.
ACTIVE_STATES: tuple[str, ...] = (CourseState.ACTIVE.value,)


@dataclass(frozen=True)
class CourseList:
    courses: list[Course]
    truncated: bool = False


@dataclass(frozen=True)
class CourseWorkList:
    coursework: list[CourseWork]
    truncated: bool = False


@dataclass(frozen=True)
class AssignmentBoard:
    """The answer to "what have I got on?", already sorted and classified."""

    assignments: list[Assignment]
    courses_checked: int
    truncated: bool = False
    # default_factory, not datetime.now(UTC): a call in a dataclass default is
    # evaluated once at import, so every board would claim it was built at start-up.
    generated_at: datetime = field(default_factory=lambda: datetime.now(UTC))

    def outstanding(self) -> list[Assignment]:
        return [a for a in self.assignments if a.is_outstanding]


class _Cache:
    """A very small TTL cache.

    Classroom data changes on the scale of days; a student asking three follow-up
    questions in a row should not cost three round trips. Deliberately not persisted
    and deliberately not clever: entries expire, a failure never serves a stale entry
    silently (the caller decides), and it dies with the process.
    """

    def __init__(self, ttl_s: float) -> None:
        self._ttl = ttl_s
        self._entries: dict[str, tuple[float, Any]] = {}

    def get(self, key: str) -> Any | None:
        if self._ttl <= 0:
            return None
        entry = self._entries.get(key)
        if entry is None:
            return None
        stored_at, value = entry
        if _time.monotonic() - stored_at > self._ttl:
            self._entries.pop(key, None)
            return None
        return value

    def put(self, key: str, value: Any) -> None:
        if self._ttl > 0:
            self._entries[key] = (_time.monotonic(), value)

    def clear(self) -> None:
        self._entries.clear()


class ClassroomService:
    """Read-only Google Classroom, in domain terms.

    ``api_factory`` and ``clock`` are injected so the whole class can be driven without
    a network: the tests build it over a fake :class:`~.api.ClassroomApi`.
    """

    def __init__(
        self,
        auth: GoogleAuthService,
        settings: Settings,
        *,
        api: ClassroomApi | None = None,
        clock: Any = None,
    ) -> None:
        self._auth = auth
        self._settings = settings
        self._api = api
        self._now = clock or (lambda: datetime.now(UTC))
        cfg = settings.google.classroom
        self._cache = _Cache(cfg.cache_ttl_s)
        self._max_courses = cfg.max_courses

    # --- timezone --------------------------------------------------------

    @property
    def timezone(self) -> tzinfo:
        """The user's zone, for every date comparison.

        Classroom's own setting first, then the account-level ``google.timezone``,
        then the machine -- see :mod:`jarvis.google.timezones` for why that order.
        """
        return resolve_timezone(
            self._settings.google.classroom.timezone, self._settings.google.timezone
        )

    # --- authorisation ---------------------------------------------------

    def scopes(self) -> tuple[str, ...]:
        return CLASSROOM_READONLY_SCOPES

    async def ensure_api(self) -> ClassroomApi:
        """The authenticated client, or a clean explanation of what is missing.

        Credentials come from Phase 3A -- there is no second OAuth implementation here.
        A missing Classroom scope surfaces as ``ReauthenticationRequired`` from
        :meth:`GoogleAuthService.usable_bundle`, and is re-raised as
        :class:`ClassroomAuthorizationRequired` so the caller can point at the exact
        command rather than a generic "log in again".
        """
        if self._api is not None:
            return self._api
        account = self.account_id()
        if account is None:
            raise self._no_account_error()
        try:
            credentials = await self._auth.credentials_for(
                CLASSROOM_READONLY_SCOPES, account_id=account
            )
        except ReauthenticationRequired as exc:
            raise self._authorization_error(account, exc) from None
        except GoogleNotConfigured as exc:
            raise ClassroomAuthorizationRequired(
                exc.message, remediation=exc.remediation or ""
            ) from None
        except GoogleAuthError as exc:
            raise ClassroomError(exc.message, remediation=exc.remediation or "") from None

        return await asyncio.to_thread(GoogleClassroomApi, credentials)

    def account_id(self) -> str | None:
        """Which account this service reads, or ``None`` if the role is unbound.

        ``account_for_role`` is strict: with two accounts connected and neither labelled
        for this role it returns ``None`` rather than picking one. That is the point --
        an ambiguous answer here is indistinguishable from a correct one downstream.
        """
        return self._auth.account_for_role(CLASSROOM_ROLE)

    def _no_account_error(self) -> ClassroomAuthorizationRequired:
        """No usable account for the college role. Covers both shapes of that.

        Either nothing is connected, or something is connected but nothing is bound to
        the college role while more than one account exists. The second is the case that
        used to be papered over by falling back to the first stored account.
        """
        if not self._auth.status().identity:
            return ClassroomAuthorizationRequired(
                "no Google account is connected, so there is no Classroom to read.",
                remediation="Run `jarvis classroom login` to sign in and grant access.",
            )
        return ClassroomAuthorizationRequired(
            "more than one Google account is connected and none is marked as the "
            "college account, so JARVIS will not guess which Classroom to read.",
            remediation=(
                "Run `jarvis google role college <email>` to say which account holds "
                "your coursework."
            ),
        )

    def _authorization_error(
        self, account: str, cause: ReauthenticationRequired
    ) -> ClassroomAuthorizationRequired:
        """Say which of the three very different problems this actually is.

        ``usable_bundle`` raises the same exception for "nobody is signed in", "the
        signed-in account did not grant these scopes", and "Google rejected the stored
        authorization". Reporting all of them as *"access has not been granted for this
        account"* is actively misleading -- it describes an account that does not exist,
        or (Phase 15's first live run) tells someone with every permission granted to go
        re-tick consent checkboxes when the grant has simply expired.
        """
        auth_status = self._auth.status(account)
        if auth_status.identity is None:
            return self._no_account_error()
        if not isinstance(cause, ScopesMissing):
            # Not a consent-screen problem: the stored authorization is dead or unusable
            # (`cause` says which), so the answer is a reconnect, not a ticked box.
            message, remediation = reconnect_required(
                auth_status.identity.label(), "Classroom", "jarvis classroom login", cause
            )
            return ClassroomAuthorizationRequired(message, remediation=remediation)
        # What the stored credential actually lacks -- not the account row's copy, which
        # can claim more than the credential holds.
        missing = list(cause.missing)
        return ClassroomAuthorizationRequired(
            f"{auth_status.identity.label()} is signed in, but "
            f"{len(missing)} of the 3 read-only Classroom permissions were not "
            "approved:\n  " + "\n  ".join(missing),
            remediation=(
                "Run `jarvis classroom login` again and tick every permission checkbox "
                "on Google's consent screen -- they are not ticked by default. The "
                "account stays connected; this only adds the missing permissions."
            ),
        )

    async def authorize(self, *, login_hint: str = "") -> str:
        """Run the consent flow for the Classroom scopes. Returns the account label.

        The one place scopes are broadened, and it only ever happens because a human
        typed ``jarvis classroom login``. Never called from a tool.

        ``login_hint`` only pre-selects an entry on Google's account chooser. It cannot
        widen what is requested, and the chooser still appears either way -- which
        matters when the Cloud project and the Classroom belong to different accounts.
        """
        identity = await self._auth.authenticate(
            CLASSROOM_READONLY_SCOPES, login_hint=login_hint
        )
        self._cache.clear()
        return identity.label()

    async def status(self) -> dict[str, Any]:
        """A safe summary for the CLI and the doctor. Carries no credential."""
        auth_status = self._auth.status()
        granted = set(auth_status.scopes)
        missing = [s for s in CLASSROOM_READONLY_SCOPES if s not in granted]
        try:
            import googleapiclient  # noqa: F401

            installed = True
        except ImportError:
            installed = False
        return {
            "auth_state": auth_status.state.value,
            "account": auth_status.identity.label() if auth_status.identity else None,
            "client_installed": installed,
            "scopes_granted": [s for s in CLASSROOM_READONLY_SCOPES if s in granted],
            "scopes_missing": missing,
            "authorized": bool(auth_status.connected and not missing and installed),
            "timezone": str(self.timezone),
            # Whether the signed-in account is administered by an organisation. A school
            # account's administrator can refuse this app outright, which is worth
            # surfacing next to a permission failure rather than leaving it to be
            # guessed at.
            "workspace_domain": (
                auth_status.identity.hosted_domain if auth_status.identity else None
            ),
        }

    # --- courses ---------------------------------------------------------

    async def list_courses(self, *, active_only: bool = True) -> CourseList:
        """The courses the signed-in student is enrolled in."""
        key = f"courses:{active_only}"
        if (cached := self._cache.get(key)) is not None:
            return cached

        api = await self.ensure_api()
        states = ACTIVE_STATES if active_only else ()
        result = await asyncio.to_thread(self._collect_courses, api, states)
        courses = [c for c in (Course.from_api(raw) for raw in result.items) if c is not None]
        courses.sort(key=lambda c: c.name.lower())
        listing = CourseList(courses=courses, truncated=result.truncated)
        self._cache.put(key, listing)
        return listing

    def _collect_courses(self, api: ClassroomApi, states: tuple[str, ...]) -> PagedResult:
        return collect(
            lambda token: api.list_courses(
                states=states, page_token=token, page_size=DEFAULT_PAGE_SIZE
            ),
            max_pages=DEFAULT_MAX_PAGES,
            max_items=self._max_courses,
        )

    async def get_course(self, course_id: str) -> Course | None:
        for course in (await self.list_courses(active_only=False)).courses:
            if course.course_id == course_id:
                return course
        return None

    # --- coursework ------------------------------------------------------

    async def list_coursework(self, course_id: str) -> CourseWorkList:
        """Published coursework for one course."""
        key = f"coursework:{course_id}"
        if (cached := self._cache.get(key)) is not None:
            return cached

        api = await self.ensure_api()
        result = await asyncio.to_thread(self._collect_coursework, api, course_id)
        items = [
            cw
            for cw in (CourseWork.from_api(raw, course_id) for raw in result.items)
            if cw is not None
        ]
        listing = CourseWorkList(coursework=items, truncated=result.truncated)
        self._cache.put(key, listing)
        return listing

    def _collect_coursework(self, api: ClassroomApi, course_id: str) -> PagedResult:
        return collect(
            lambda token: api.list_coursework(
                course_id=course_id, page_token=token, page_size=DEFAULT_PAGE_SIZE
            ),
            max_pages=DEFAULT_MAX_PAGES,
            max_items=DEFAULT_MAX_ITEMS,
        )

    async def get_coursework(self, course_id: str, coursework_id: str) -> CourseWork | None:
        api = await self.ensure_api()
        raw = await asyncio.to_thread(
            api.get_coursework, course_id=course_id, coursework_id=coursework_id
        )
        return CourseWork.from_api(raw, course_id)

    # --- submissions -----------------------------------------------------

    async def list_my_submissions(
        self, course_id: str, coursework_id: str = "-"
    ) -> list[Submission]:
        """The student's own submissions.

        ``coursework_id="-"`` is Classroom's literal for "every piece of coursework in
        this course", which is what keeps the assignment board to two requests per
        course rather than one per assignment.
        """
        key = f"submissions:{course_id}:{coursework_id}"
        if (cached := self._cache.get(key)) is not None:
            return cached

        api = await self.ensure_api()
        result = await asyncio.to_thread(
            self._collect_submissions, api, course_id, coursework_id
        )
        subs = [s for s in (Submission.from_api(raw) for raw in result.items) if s is not None]
        # The API omits courseId on submissions in some responses; fill it in so a
        # caller never has to remember which course it asked about.
        subs = [
            s if s.course_id else Submission(**{**s.__dict__, "course_id": course_id})
            for s in subs
        ]
        self._cache.put(key, subs)
        return subs

    def _collect_submissions(
        self, api: ClassroomApi, course_id: str, coursework_id: str
    ) -> PagedResult:
        return collect(
            lambda token: api.list_submissions(
                course_id=course_id,
                coursework_id=coursework_id,
                page_token=token,
                page_size=DEFAULT_PAGE_SIZE,
            ),
            max_pages=DEFAULT_MAX_PAGES,
            max_items=DEFAULT_MAX_ITEMS,
        )

    async def get_my_submission(
        self, course_id: str, coursework_id: str
    ) -> Submission | None:
        """The student's submission for one assignment, if there is one."""
        for submission in await self.list_my_submissions(course_id, coursework_id):
            return submission
        return None

    # --- the joined view -------------------------------------------------

    async def assignment_board(
        self,
        *,
        active_only: bool = True,
        course_id: str | None = None,
    ) -> AssignmentBoard:
        """Every assignment, joined to its submission and classified.

        Two requests per course: the coursework list and the submission list (using the
        ``"-"`` wildcard). Courses are fetched concurrently, because a student with
        eight classes should not wait for eight sequential round trips.
        """
        if course_id:
            course = await self.get_course(course_id)
            courses = [course] if course is not None else []
        else:
            courses = (await self.list_courses(active_only=active_only)).courses

        if not courses:
            return AssignmentBoard(assignments=[], courses_checked=0)

        gathered = await asyncio.gather(
            *(self._board_for_course(course) for course in courses),
            return_exceptions=True,
        )

        assignments: list[Assignment] = []
        truncated = False
        for course, outcome in zip(courses, gathered, strict=True):
            if isinstance(outcome, BaseException):
                # One unreadable course must not sink the whole answer. Say which one
                # in the log and carry on with the rest.
                log.warning(
                    "could not read coursework for %s: %s", course.course_id, outcome
                )
                truncated = True
                continue
            items, was_truncated = outcome
            assignments.extend(items)
            truncated = truncated or was_truncated

        assignments.sort(key=lambda a: self._sort_key(a))
        return AssignmentBoard(
            assignments=assignments,
            courses_checked=len(courses),
            truncated=truncated,
            generated_at=self._now(),
        )

    async def _board_for_course(self, course: Course) -> tuple[list[Assignment], bool]:
        coursework, submissions = await asyncio.gather(
            self.list_coursework(course.course_id),
            self.list_my_submissions(course.course_id, "-"),
        )
        by_coursework: dict[str, Submission] = {}
        for submission in submissions:
            # Keep the most recently updated record if Classroom returns more than one.
            existing = by_coursework.get(submission.coursework_id)
            if existing is None or _newer(submission, existing):
                by_coursework[submission.coursework_id] = submission

        now = self._now()
        zone = self.timezone
        items = [
            self._classify(course, work, by_coursework.get(work.coursework_id), now, zone)
            for work in coursework.coursework
        ]
        return items, coursework.truncated

    def _classify(
        self,
        course: Course,
        work: CourseWork,
        submission: Submission | None,
        now: datetime,
        zone: tzinfo,
    ) -> Assignment:
        """The one place a verdict is decided. See the module docstring."""
        if submission is None:
            status = AssignmentStatus.UNKNOWN
        elif submission.state is SubmissionState.RETURNED:
            status = AssignmentStatus.RETURNED
        elif submission.state is SubmissionState.TURNED_IN:
            status = AssignmentStatus.SUBMITTED
        elif work.due.is_overdue(now, zone):
            # NEW / CREATED / RECLAIMED_BY_STUDENT, past the deadline.
            status = AssignmentStatus.MISSING
        else:
            status = AssignmentStatus.PENDING

        return Assignment(
            course=course,
            coursework=work,
            submission=submission,
            status=status,
            due_local=work.due.describe(zone),
            days_until_due=days_between(work.due, now, zone),
            late=bool(submission and submission.late),
        )

    def _sort_key(self, assignment: Assignment) -> tuple[int, datetime, str]:
        """Deterministic ordering: urgency band first, then chronological.

        Bands rather than a raw date sort, because "overdue" and "due in a fortnight"
        are not the same kind of thing and a student wants the first group at the top
        regardless of the exact dates involved.
        """
        zone = self.timezone
        status = assignment.status
        days = assignment.days_until_due

        if status is AssignmentStatus.MISSING:
            band = 0
        elif status in (AssignmentStatus.PENDING, AssignmentStatus.UNKNOWN):
            if days is None:
                band = 4  # no deadline: real work, but nothing is forcing it
            elif days <= 0:
                band = 1  # due today
            elif days <= 7:
                band = 2
            else:
                band = 3
        else:
            band = 5  # done with: submitted or returned

        return (band, assignment.coursework.due.sort_key(zone), assignment.coursework.title.lower())

    # --- convenience views ----------------------------------------------

    async def pending_assignments(
        self, *, include_no_due_date: bool = True, within_days: int | None = None
    ) -> AssignmentBoard:
        """Only what is still outstanding, optionally inside a window.

        ``within_days`` bounds the *far* edge only: work already overdue is always
        included. "What's due this week" must not quietly hide the essay that was due
        last Tuesday and never went in -- that is the item the student most needs to
        see, and filtering it out would make the answer worse the more behind they are.
        """
        board = await self.assignment_board()
        zone = self.timezone
        now = self._now()
        limit = None if within_days is None else now.astimezone(zone).date() + timedelta(
            days=within_days
        )

        kept: list[Assignment] = []
        for assignment in board.assignments:
            if not assignment.is_outstanding:
                continue
            day = assignment.coursework.due.local_day(zone)
            if day is None:
                if include_no_due_date and limit is None:
                    kept.append(assignment)
                continue
            if limit is not None and day > limit:
                continue
            kept.append(assignment)

        return AssignmentBoard(
            assignments=kept,
            courses_checked=board.courses_checked,
            truncated=board.truncated,
            generated_at=board.generated_at,
        )

    async def due_this_week(self) -> AssignmentBoard:
        """Outstanding work due in the next seven days -- plus anything already overdue."""
        _start, end = week_window(self._now(), self.timezone)
        days = (end - self._now().astimezone(self.timezone).date()).days
        return await self.pending_assignments(include_no_due_date=False, within_days=days)

    # --- named views (Phase 12) -------------------------------------------
    #
    # Each is a thin async wrapper: fetch the board (cached, so asking several of
    # these back to back costs one round trip per course, not one each), then apply
    # one of the pure filters in :mod:`.models`. No new Classroom API calls, no new
    # classification rule -- `_classify` already decided every verdict these read.

    async def due_on(self, day: date, *, course_id: str | None = None) -> AssignmentBoard:
        """Outstanding work due on exactly this local calendar day."""
        zone = self.timezone
        return await self._view(
            lambda items: due_on_day(items, day, zone), course_id=course_id
        )

    async def due_today(self, *, course_id: str | None = None) -> AssignmentBoard:
        return await self.due_on(
            self._now().astimezone(self.timezone).date(), course_id=course_id
        )

    async def due_tomorrow(self, *, course_id: str | None = None) -> AssignmentBoard:
        return await self.due_on(
            self._now().astimezone(self.timezone).date() + timedelta(days=1),
            course_id=course_id,
        )

    async def overdue(self, *, course_id: str | None = None) -> AssignmentBoard:
        """Past its deadline and not handed in. See ``AssignmentStatus.MISSING``."""
        return await self._view(
            lambda items: with_status(items, AssignmentStatus.MISSING), course_id=course_id
        )

    async def missing(self, *, course_id: str | None = None) -> AssignmentBoard:
        """Alias for :meth:`overdue`.

        Classroom's own ``StudentSubmission.state`` has no "missing" value -- MISSING
        is JARVIS's derived verdict for exactly the "past due, not handed in"
        condition (see the module docstring), so the two questions have one answer.
        Kept as a separate method because a user says either word and the agent
        should not have to know they mean the same query.
        """
        return await self.overdue(course_id=course_id)

    async def submitted(self, *, course_id: str | None = None) -> AssignmentBoard:
        """Handed in, whether returned yet or not."""
        return await self._view(handed_in, course_id=course_id)

    async def returned(self, *, course_id: str | None = None) -> AssignmentBoard:
        """Handed back by the teacher, graded or not."""
        return await self._view(
            lambda items: with_status(items, AssignmentStatus.RETURNED), course_id=course_id
        )

    async def no_due_date(self, *, course_id: str | None = None) -> AssignmentBoard:
        return await self._view(without_due_date, course_id=course_id)

    async def _view(
        self,
        select: Callable[[list[Assignment]], list[Assignment]],
        *,
        course_id: str | None = None,
    ) -> AssignmentBoard:
        board = await self.assignment_board(course_id=course_id)
        return AssignmentBoard(
            assignments=select(board.assignments),
            courses_checked=board.courses_checked,
            truncated=board.truncated,
            generated_at=board.generated_at,
        )

    def invalidate_cache(self) -> None:
        self._cache.clear()


def _newer(candidate: Submission, existing: Submission) -> bool:
    left = candidate.update_time or candidate.creation_time
    right = existing.update_time or existing.creation_time
    if left is None:
        return False
    if right is None:
        return True
    return left > right


def build_classroom_service(
    settings: Settings, auth: GoogleAuthService | None = None, **kwargs: Any
) -> ClassroomService:
    """Assemble a service against the real auth stack."""
    if auth is None:
        auth = GoogleAuthService(settings)
    return ClassroomService(auth, settings, **kwargs)


def classroom_client_available() -> bool:
    try:
        import googleapiclient  # noqa: F401
    except ImportError:
        return False
    return True


__all__ = [
    "AssignmentBoard",
    "ClassroomService",
    "ClassroomUnavailable",
    "CourseList",
    "CourseWorkList",
    "build_classroom_service",
    "classroom_client_available",
]
