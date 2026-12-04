r"""Phase 15 regression: the pending assignment-disambiguation state.

    .venv\Scripts\python.exe -m pytest tests/test_assignments_pending_resolution.py -q

`AssignmentCoordinator`'s own "which assignment did you mean?" question -- asked before
any task exists, when its reference resolution comes back ambiguous -- used to be
completely stateless: the very next turn was evaluated from scratch. A short reply like
"assignment 2" has no work verb, so it never matched `wants_preparation`/
`wants_plan_execution`, fell through to the generic tool loop, and reproduced the same
cross-course ambiguity via `assignment_resolve`, having lost the "GenAI and LLM" context
entirely.

`_PendingResolution` is the pre-task counterpart to the existing `_PendingReview`
mechanism: it stores exactly the candidates already fetched, plus whether the original
request wanted plan-execution (since a bare disambiguating reply cannot itself say
"execute the plan"), and the next turn is matched against only those candidates.

These tests exercise it directly against the coordinator. The downstream continuation
(`_continue_from_match` -> Classroom read -> `understand` -> `_prepare_and_review`) is
already covered end to end by `test_assignments_e2e.py`; here it is replaced with a
recorder, so these tests are about the disambiguation mechanism itself, not a second
copy of that pipeline.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from zoneinfo import ZoneInfo

import pytest

from jarvis.config.settings import Settings
from jarvis.core.assignments.context import AssignmentContext
from jarvis.core.assignments.coordinator import (
    AssignmentCoordinator,
    CoordinatorOutcome,
    _PendingResolution,
    _PendingReview,
)
from jarvis.core.assignments.models import AssignmentRef, AssignmentSummary, Requirements
from jarvis.google.classroom.models import Assignment, AssignmentStatus, Course, CourseWork, Due
from jarvis.google.classroom.service import AssignmentBoard
from jarvis.tools.base import ToolContext

ZONE = ZoneInfo("Asia/Kolkata")


def _summary(
    course_id: str, course_name: str, coursework_id: str, title: str,
    status: AssignmentStatus = AssignmentStatus.PENDING,
) -> AssignmentSummary:
    assignment = Assignment(
        course=Course(course_id=course_id, name=course_name),
        coursework=CourseWork(course_id=course_id, coursework_id=coursework_id, title=title),
        submission=None,
        status=status,
        due_local=None,
        days_until_due=None,
    )
    return AssignmentSummary.from_classroom(assignment)


class FakeClassroom:
    """CS4X01 GenAI & LLM has "Assignment 1" and "ASSIGNMENT 2"; CS4203 DBMS also has an
    "Assignment 2" -- the same shape the live Phase 15 trace hit: an ambiguous reference
    resolves within one course, and a bare "assignment 2" alone spans courses."""

    timezone = ZONE

    def __init__(self) -> None:
        self.board_queries = 0
        self._genai = Course(course_id="c1", name="CS4X01 - GenAI & LLM (III CSE COMMON)")
        self._dbms = Course(course_id="c2", name="CS4203 - DBMS (CSE G)")
        self._genai_w1 = CourseWork(
            course_id="c1", coursework_id="w1", title="Assignment 1", due=Due(),
        )
        self._genai_w2 = CourseWork(
            course_id="c1", coursework_id="w2", title="ASSIGNMENT 2", due=Due(),
            description="Explain the Transformer architecture.",
        )
        self._dbms_w = CourseWork(
            course_id="c2", coursework_id="w3", title="Assignment 2", due=Due(),
        )

    async def assignment_board(self) -> AssignmentBoard:
        self.board_queries += 1
        items = [
            Assignment(course=self._genai, coursework=self._genai_w1, submission=None,
                       status=AssignmentStatus.MISSING, due_local=None, days_until_due=None),
            Assignment(course=self._genai, coursework=self._genai_w2, submission=None,
                       status=AssignmentStatus.PENDING, due_local=None, days_until_due=None),
            Assignment(course=self._dbms, coursework=self._dbms_w, submission=None,
                       status=AssignmentStatus.MISSING, due_local=None, days_until_due=None),
        ]
        return AssignmentBoard(assignments=items, courses_checked=2)

    async def get_coursework(self, course_id: str, coursework_id: str) -> CourseWork | None:
        for cw in (self._genai_w1, self._genai_w2, self._dbms_w):
            if cw.course_id == course_id and cw.coursework_id == coursework_id:
                return cw
        return None

    async def get_course(self, course_id: str) -> Course | None:
        return {"c1": self._genai, "c2": self._dbms}.get(course_id)

    async def get_my_submission(self, course_id: str, coursework_id: str) -> Any:
        return None

    async def list_courses(self, *, active_only: bool = True) -> Any:
        # Both courses are active, so the archived look-up finds nothing to search.
        return SimpleNamespace(courses=[self._genai, self._dbms], truncated=False)


class _ContinuationRecorder:
    """Stands in for `_continue_from_match`, already covered end to end elsewhere."""

    def __init__(self) -> None:
        self.calls: list[tuple[Any, bool]] = []

    async def __call__(
        self, match: Any, wants_plan: bool, *_a: Any, **_k: Any
    ) -> CoordinatorOutcome:
        self.calls.append((match, wants_plan))
        return CoordinatorOutcome(message=f"continuing with {match.ref.describe()}")


def _coordinator(
    classroom: FakeClassroom | None = None,
) -> tuple[AssignmentCoordinator, _ContinuationRecorder]:
    coordinator = AssignmentCoordinator(
        classroom or FakeClassroom(), llm=object()  # type: ignore[arg-type]
    )
    recorder = _ContinuationRecorder()
    coordinator._continue_from_match = recorder  # type: ignore[method-assign]
    return coordinator, recorder


def _ctx(session_id: str = "s1") -> ToolContext:
    return ToolContext(session_id=session_id, settings=Settings())


async def _handle(coordinator: AssignmentCoordinator, text: str, session_id: str = "s1") -> Any:
    return await coordinator.handle(
        text, session_id, _ctx(session_id), None, task_service=object()
    )


# --- creating the pending state --------------------------------------------


async def test_ambiguous_reference_creates_pending_resolution() -> None:
    coordinator, recorder = _coordinator()
    # No number in the request, so nothing settles Assignment 1 against ASSIGNMENT 2 yet.
    outcome = await _handle(coordinator, "execute the plan for my GenAI and LLM assignment")
    assert outcome is not None
    assert "Which did you mean?" in outcome.message
    # Both candidates are from the GenAI & LLM course -- exactly what the live trace
    # showed -- not the DBMS "Assignment 2", which scores far lower on course overlap.
    assert "Assignment 1" in outcome.message
    assert "ASSIGNMENT 2" in outcome.message
    assert "DBMS" not in outcome.message

    pending = coordinator._pending_resolution
    assert pending is not None
    assert pending.session_id == "s1"
    assert {c.ref.source_id for c in pending.candidates} == {"w1", "w2"}
    # The original request said "execute the plan" -- that must survive to the
    # follow-up turn, which will not repeat those words.
    assert pending.wants_plan is True
    assert recorder.calls == []  # not resolved yet -- no continuation attempted


# --- the exact live-trace follow-up: scoped, not board-wide -----------------


async def test_follow_up_reply_is_scoped_to_the_pending_candidates_not_the_board() -> None:
    """The exact live Phase 15 trace: "assignment 2" against a pending set that
    already excludes the unrelated DBMS "Assignment 2" resolves cleanly, by title
    number -- and never re-queries the board to do it."""
    classroom = FakeClassroom()
    coordinator, recorder = _coordinator(classroom)
    await _handle(coordinator, "execute the plan for my GenAI and LLM assignment")
    queries_after_first_turn = classroom.board_queries

    outcome = await _handle(coordinator, "assignment 2")

    assert outcome is not None
    # No second board-wide query: the follow-up was judged from the stored candidates.
    assert classroom.board_queries == queries_after_first_turn
    assert coordinator._pending_resolution is None  # resolved -- cleared
    assert len(recorder.calls) == 1
    match, wants_plan = recorder.calls[0]
    assert match.ref.source_id == "w2"  # ASSIGNMENT 2, never the unrelated DBMS one
    assert wants_plan is True


async def test_a_number_in_the_request_itself_settles_it_without_asking() -> None:
    """ "... assignment 2" already says which: exactly one GenAI candidate's title carries the
    number, so the same rule a reply would get decides it now, and nobody is asked."""
    coordinator, recorder = _coordinator()
    outcome = await _handle(coordinator, "execute the plan for my GenAI and LLM assignment 2")

    assert outcome is not None and "Which did you mean?" not in outcome.message
    assert coordinator._pending_resolution is None
    ((match, wants_plan),) = recorder.calls
    assert (match.ref.course_id, match.ref.source_id, wants_plan) == ("c1", "w2", True)


# --- deterministic matching against the stored candidates -------------------


def _seed(
    coordinator: AssignmentCoordinator,
    *candidates: AssignmentSummary,
    wants_plan: bool = False,
    session_id: str = "s1",
) -> None:
    coordinator._pending_resolution = _PendingResolution(
        session_id=session_id, candidates=tuple(candidates), wants_plan=wants_plan,
    )


CROSS_COURSE = (
    _summary("c1", "CS4X01 - GenAI & LLM (III CSE COMMON)", "w2", "ASSIGNMENT 2"),
    _summary("c2", "CS4203 - DBMS (CSE G)", "w3", "Assignment 2"),
)

SAME_COURSE_DIFFERENT_TITLES = (
    _summary("c1", "CS4X01 - GenAI & LLM (III CSE COMMON)", "w4", "Lab Report"),
    _summary("c1", "CS4X01 - GenAI & LLM (III CSE COMMON)", "w5", "Final Project"),
)

SAME_COURSE_NUMBERED = (
    _summary("c1", "CS4X01 - GenAI & LLM (III CSE COMMON)", "w1", "Assignment 1"),
    _summary("c1", "CS4X01 - GenAI & LLM (III CSE COMMON)", "w2", "ASSIGNMENT 2"),
)


async def test_course_name_match_resolves_within_pending_candidates() -> None:
    coordinator, recorder = _coordinator()
    _seed(coordinator, *CROSS_COURSE, wants_plan=True)
    outcome = await _handle(coordinator, "the GenAI and LLM one")
    assert outcome is not None
    assert coordinator._pending_resolution is None  # resolved -- cleared
    assert len(recorder.calls) == 1
    match, wants_plan = recorder.calls[0]
    assert match.ref.source_id == "w2"
    assert wants_plan is True  # carried over from the pending state, not re-derived


async def test_course_code_match_resolves_within_pending_candidates() -> None:
    coordinator, recorder = _coordinator()
    _seed(coordinator, *CROSS_COURSE, wants_plan=False)
    outcome = await _handle(coordinator, "CS4203")
    assert outcome is not None
    assert coordinator._pending_resolution is None
    assert len(recorder.calls) == 1
    match, wants_plan = recorder.calls[0]
    assert match.ref.source_id == "w3"
    assert wants_plan is False


async def test_assignment_title_match_resolves_within_pending_candidates() -> None:
    coordinator, recorder = _coordinator()
    _seed(coordinator, *SAME_COURSE_DIFFERENT_TITLES)
    outcome = await _handle(coordinator, "the lab report")
    assert outcome is not None
    assert coordinator._pending_resolution is None
    assert len(recorder.calls) == 1
    match, _ = recorder.calls[0]
    assert match.ref.source_id == "w4"


@pytest.mark.parametrize("reply", ["2", "second", "the second one"])
async def test_ordinal_selection_resolves_within_pending_candidates(reply: str) -> None:
    coordinator, recorder = _coordinator()
    _seed(coordinator, *SAME_COURSE_NUMBERED)
    outcome = await _handle(coordinator, reply)
    assert outcome is not None
    assert coordinator._pending_resolution is None
    assert len(recorder.calls) == 1
    match, _ = recorder.calls[0]
    assert match.ref.source_id == "w2"  # the second candidate, ASSIGNMENT 2


async def test_ordinal_out_of_range_does_not_guess() -> None:
    coordinator, recorder = _coordinator()
    _seed(coordinator, *SAME_COURSE_NUMBERED)
    outcome = await _handle(coordinator, "5")
    assert outcome is not None
    assert recorder.calls == []


@pytest.mark.parametrize("reply", ["assignment 2", "number 2", "Assignment 2 please"])
async def test_a_bare_number_in_the_reply_matches_the_candidate_titled_with_it(
    reply: str,
) -> None:
    """The exact live Phase 15 failure: "assignment 2" carries no token `resolve()`
    can score ("assignment" is a stop word, "2" is too short), so without this the
    two same-worded candidates stayed ambiguous forever, no matter how many times the
    user repeated the identical reply."""
    coordinator, recorder = _coordinator()
    _seed(coordinator, *SAME_COURSE_NUMBERED)
    outcome = await _handle(coordinator, reply)
    assert outcome is not None
    assert coordinator._pending_resolution is None
    assert len(recorder.calls) == 1
    match, _ = recorder.calls[0]
    assert match.ref.source_id == "w2"


async def test_a_number_shared_by_multiple_titles_does_not_guess() -> None:
    """The number match only acts when it is unique among the pending candidates --
    otherwise it must fall through to the ordinary ambiguity handling, never pick one
    arbitrarily."""
    coordinator, recorder = _coordinator()
    _seed(
        coordinator,
        _summary("c1", "CS4X01 - GenAI & LLM (III CSE COMMON)", "w2", "ASSIGNMENT 2"),
        _summary("c2", "CS4203 - DBMS (CSE G)", "w3", "Assignment 2"),
    )
    outcome = await _handle(coordinator, "assignment 2")
    assert outcome is not None
    assert recorder.calls == []
    assert "which did you mean" in outcome.message.lower()
    assert coordinator._pending_resolution is not None


async def test_a_number_in_a_course_code_is_not_mistaken_for_a_title_number() -> None:
    """"CS4203" has no internal word boundary around its digits (`\\b` never matches
    between two word characters), so the new bare-number matcher does not fire on it
    at all -- this still resolves through `resolve()`'s own course-name matching,
    exactly as it did before this fix, proving the two do not interfere."""
    coordinator, recorder = _coordinator()
    from jarvis.core.assignments.coordinator import _numbered_title_index

    assert _numbered_title_index("CS4203", CROSS_COURSE) is None
    _seed(coordinator, *CROSS_COURSE)
    outcome = await _handle(coordinator, "CS4203")
    assert outcome is not None
    assert coordinator._pending_resolution is None
    match, _ = recorder.calls[0]
    assert match.ref.source_id == "w3"


# --- zero match and continued ambiguity --------------------------------------


async def test_zero_match_reply_does_not_guess_and_stays_pending() -> None:
    coordinator, recorder = _coordinator()
    _seed(coordinator, *CROSS_COURSE)
    outcome = await _handle(coordinator, "the underwater basket weaving one")
    assert outcome is not None
    assert recorder.calls == []
    assert "couldn't match" in outcome.message.lower()
    # Still pending -- a genuine failed disambiguation attempt gets asked again, not
    # dropped or silently resolved.
    pending = coordinator._pending_resolution
    assert pending is not None
    assert {c.ref.source_id for c in pending.candidates} == {"w2", "w3"}


async def test_multiple_matches_remaining_preserve_ambiguity() -> None:
    """Both candidates share the course, so a course-scoped reply still leaves both."""
    coordinator, recorder = _coordinator()
    _seed(coordinator, *SAME_COURSE_DIFFERENT_TITLES)
    outcome = await _handle(coordinator, "the GenAI and LLM one")
    assert outcome is not None
    assert recorder.calls == []
    assert "which did you mean" in outcome.message.lower()
    pending = coordinator._pending_resolution
    assert pending is not None
    assert {c.ref.source_id for c in pending.candidates} == {"w4", "w5"}


async def test_a_fresh_well_formed_request_is_not_trapped_by_stale_pending_state() -> None:
    """The user abandons the disambiguation and asks about something else entirely --
    a request that itself names a work verb and an assignment noun must not be
    misread as a failed answer to the old question."""
    coordinator, recorder = _coordinator()
    _seed(coordinator, *CROSS_COURSE)
    outcome = await _handle(coordinator, "work on my compiler lab instead")
    # Falls through to the ordinary gate (None here, since our fake board/resolve
    # would need a real match) -- the point is it is *not* answered as a disambiguation.
    assert recorder.calls == []
    assert coordinator._pending_resolution is None
    assert outcome is None or "couldn't match" not in (outcome.message or "").lower()


# --- preserving existing behaviour -------------------------------------------


async def test_no_pending_state_leaves_a_bare_reply_unrouted() -> None:
    """Unchanged from before this fix: with nothing pending, "assignment 2" has no
    work verb, so the coordinator is not consulted at all."""
    coordinator, recorder = _coordinator()
    outcome = await _handle(coordinator, "assignment 2")
    assert outcome is None
    assert recorder.calls == []


async def test_pending_resolution_is_session_bound() -> None:
    coordinator, recorder = _coordinator()
    _seed(coordinator, *CROSS_COURSE, session_id="s1")
    outcome = await _handle(coordinator, "CS4203", session_id="s2")
    # A different session's turn must not consume -- or even see -- s1's pending state.
    assert recorder.calls == []
    assert outcome is None
    pending = coordinator._pending_resolution
    assert pending is not None and pending.session_id == "s1"
    assert len(pending.candidates) == 2  # untouched


async def test_pending_resolution_does_not_interfere_with_pending_review() -> None:
    """A pending review answer takes priority and must leave an unrelated pending
    resolution completely untouched."""

    class _FakeReviews:
        def approve(self, review_id: str, *, actor: str, settings: Any) -> Any:
            return SimpleNamespace(
                review_id=review_id,
                title="Some Assignment",
                snapshot=SimpleNamespace(work_dir="documents/some-assignment"),
                status=SimpleNamespace(value="approved"),
            )

    coordinator, recorder = _coordinator()
    coordinator._reviews = _FakeReviews()  # type: ignore[assignment]
    coordinator._pending = _PendingReview(
        review_id="r1", session_id="s1", assignment_key="k1",
        context=AssignmentContext(
            ref=AssignmentRef(
                source="classroom", source_id="w9", course_id="c9",
                title="Unrelated", course_name="Unrelated Course",
            ),
            requirements=Requirements(),
        ),
    )
    _seed(coordinator, *CROSS_COURSE)

    outcome = await _handle(coordinator, "approve")

    assert outcome is not None
    assert "Approved" in outcome.message
    assert coordinator._pending is None  # the review decision cleared it, as before
    assert recorder.calls == []
    pending = coordinator._pending_resolution
    assert pending is not None  # completely untouched by the review reply
    assert len(pending.candidates) == 2
