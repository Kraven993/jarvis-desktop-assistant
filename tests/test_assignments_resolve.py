"""Resolution: deterministic, and a weak match is never chosen silently.

    .venv\\Scripts\\python.exe -m pytest tests/test_assignments_resolve.py -q
"""

from __future__ import annotations

from datetime import UTC, datetime
from zoneinfo import ZoneInfo

from jarvis.core.assignments.models import AssignmentRef, AssignmentSummary, WorkStatus
from jarvis.core.assignments.resolve import resolve

NOW = datetime(2026, 9, 10, 9, 0, tzinfo=UTC)
ZONE = ZoneInfo("Asia/Kolkata")


def _summary(
    title: str,
    course: str,
    *,
    days: int | None = 5,
    status: WorkStatus = WorkStatus.PENDING,
    preview: str | None = None,
) -> AssignmentSummary:
    return AssignmentSummary(
        ref=AssignmentRef(
            source="classroom",
            source_id=title.lower().replace(" ", "-"),
            course_id=course.lower().replace(" ", "-"),
            title=title,
            course_name=course,
        ),
        status=status,
        due_local="soon",
        days_until_due=days,
        late=False,
        max_points=None,
        instructions_preview=preview,
        has_materials=False,
    )


BOARD = [
    _summary("Lexer implementation", "CS302 Compilers"),
    _summary("Parser implementation", "CS302 Compilers"),
    _summary("Newton's method", "MA201 Numerical Methods"),
    _summary("Essay on the Cold War", "HI110 Modern History"),
]


def test_a_clear_title_match_resolves() -> None:
    r = resolve("my lexer assignment", BOARD, now=NOW, zone=ZONE)
    assert r.resolved
    assert r.match is not None and r.match.ref.title == "Lexer implementation"


def test_course_only_reference_is_ambiguous_between_two() -> None:
    r = resolve("work on my compiler design assignment", BOARD, now=NOW, zone=ZONE)
    assert not r.resolved
    assert r.ambiguous
    titles = {c.ref.title for c in r.candidates}
    assert titles == {"Lexer implementation", "Parser implementation"}


def test_no_match_is_honest_not_invented() -> None:
    r = resolve("my organic chemistry lab", BOARD, now=NOW, zone=ZONE)
    assert not r.resolved
    assert not r.ambiguous
    assert r.match is None


def test_latest_preference_breaks_a_tie_by_recency() -> None:
    board = [
        _summary("Lexer implementation", "CS302 Compilers", days=10),
        _summary("Parser implementation", "CS302 Compilers", days=2),
    ]
    r = resolve("the latest compiler assignment", board, now=NOW, zone=ZONE)
    assert r.resolved
    assert r.match is not None and r.match.ref.title == "Parser implementation"


def test_empty_board_resolves_to_nothing() -> None:
    r = resolve("anything", [], now=NOW, zone=ZONE)
    assert not r.resolved and not r.ambiguous


def test_reference_with_no_content_words_asks_the_user() -> None:
    r = resolve("work on my assignment please", BOARD, now=NOW, zone=ZONE)
    assert not r.resolved
    assert r.ambiguous  # surfaced for the user, never a silent pick
