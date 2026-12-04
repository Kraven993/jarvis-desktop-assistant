r"""Phase 12: named, deterministic assignment views.

    .venv\Scripts\python.exe -m pytest tests/test_classroom_views.py -q

Every filter behind these views is pure (see `jarvis.google.classroom.models`), so what
these tests prove is composition: that each `ClassroomService` method reaches the right
filter, over the same fake API and the same classification the rest of the Classroom
suite already specifies. No new API call, no new status rule -- `_classify` still
decides every verdict.

``NOW`` (imported from `test_classroom_service`) is 2026-09-10 09:30 in India: "today"
is the 10th, "tomorrow" the 11th, throughout this file.
"""

from __future__ import annotations

from datetime import date
from typing import Any

import pytest
from pydantic import SecretStr

from jarvis.config.settings import Settings
from jarvis.core.audit.log import AuditLog
from jarvis.google.classroom.service import AssignmentBoard, ClassroomService
from jarvis.google.service import GoogleAuthService
from jarvis.memory.store import MemoryStore
from jarvis.tools.base import ToolCall, ToolContext
from jarvis.tools.builtin.classroom import classroom_tools
from jarvis.tools.registry import ToolRegistry
from tests.conftest import make_executor
from tests.test_classroom_service import NOW, FakeApi, _course, _sub, _work


@pytest.fixture
def configured(settings: Settings) -> Settings:
    settings.google_client_id = "cid.apps.googleusercontent.com"
    settings.google_client_secret = SecretStr("GOCSPX-test")
    settings.google.classroom.timezone = "Asia/Kolkata"
    settings.google.classroom.cache_ttl_s = 0
    return settings


def _service(settings: Settings, api: FakeApi) -> ClassroomService:
    auth = GoogleAuthService(settings, store=MemoryStore(":memory:"))
    return ClassroomService(auth, settings, api=api, clock=lambda: NOW)


def _tool(name: str) -> Any:
    return next(t for t in classroom_tools() if t.name == name)


def _titles(board: AssignmentBoard) -> set[str]:
    return {a.coursework.title for a in board.assignments}


# --- due_today / due_tomorrow ------------------------------------------------------


async def test_due_today_returns_only_todays_deadline(configured: Settings) -> None:
    api = FakeApi(
        [_course("c1", "Physics")],
        {"c1": [
            _work("c1", "w1", "Due today", due=(2026, 9, 10)),
            _work("c1", "w2", "Due tomorrow", due=(2026, 9, 11)),
            _work("c1", "w3", "Already overdue", due=(2026, 9, 1)),
        ]},
        {"c1": [_sub("c1", w, "CREATED") for w in ("w1", "w2", "w3")]},
    )
    board = await _service(configured, api).due_today()
    assert _titles(board) == {"Due today"}


async def test_due_tomorrow_returns_only_tomorrows_deadline(configured: Settings) -> None:
    api = FakeApi(
        [_course("c1", "Physics")],
        {"c1": [
            _work("c1", "w1", "Due today", due=(2026, 9, 10)),
            _work("c1", "w2", "Due tomorrow", due=(2026, 9, 11)),
        ]},
        {"c1": [_sub("c1", w, "CREATED") for w in ("w1", "w2")]},
    )
    board = await _service(configured, api).due_tomorrow()
    assert _titles(board) == {"Due tomorrow"}


async def test_due_today_excludes_already_submitted_work(configured: Settings) -> None:
    """`due_today` is scoped to outstanding work, same as every other pending view."""
    api = FakeApi(
        [_course("c1", "Physics")],
        {"c1": [_work("c1", "w1", "Done already", due=(2026, 9, 10))]},
        {"c1": [_sub("c1", "w1", "TURNED_IN")]},
    )
    board = await _service(configured, api).due_today()
    assert board.assignments == []


async def test_due_on_an_arbitrary_day(configured: Settings) -> None:
    api = FakeApi(
        [_course("c1", "P")],
        {"c1": [_work("c1", "w1", "Next month", due=(2026, 10, 1))]},
        {"c1": [_sub("c1", "w1", "CREATED")]},
    )
    board = await _service(configured, api).due_on(date(2026, 10, 1))
    assert _titles(board) == {"Next month"}


# --- overdue / missing (same query) -------------------------------------------------


async def test_overdue_and_missing_are_the_same_query(configured: Settings) -> None:
    api = FakeApi(
        [_course("c1", "P")],
        {"c1": [
            _work("c1", "w1", "Late one", due=(2026, 9, 1)),
            _work("c1", "w2", "On time", due=(2026, 9, 20)),
        ]},
        {"c1": [_sub("c1", "w1", "CREATED"), _sub("c1", "w2", "CREATED")]},
    )
    service = _service(configured, api)
    overdue = await service.overdue()
    missing = await service.missing()
    assert _titles(overdue) == _titles(missing) == {"Late one"}


async def test_overdue_excludes_work_submitted_late(configured: Settings) -> None:
    """Handed in late is `submitted`, `late=True` -- not `overdue`. See models.py."""
    api = FakeApi(
        [_course("c1", "P")],
        {"c1": [_work("c1", "w1", "Handed in late", due=(2026, 9, 1))]},
        {"c1": [_sub("c1", "w1", "TURNED_IN", late=True)]},
    )
    board = await _service(configured, api).overdue()
    assert board.assignments == []


# --- submitted / returned ------------------------------------------------------------


async def test_submitted_includes_returned_too(configured: Settings) -> None:
    api = FakeApi(
        [_course("c1", "P")],
        {"c1": [
            _work("c1", "w1", "Turned in"),
            _work("c1", "w2", "Graded back"),
            _work("c1", "w3", "Not done"),
        ]},
        {"c1": [
            _sub("c1", "w1", "TURNED_IN"),
            _sub("c1", "w2", "RETURNED", grade=9),
            _sub("c1", "w3", "CREATED"),
        ]},
    )
    board = await _service(configured, api).submitted()
    assert _titles(board) == {"Turned in", "Graded back"}


async def test_returned_excludes_merely_submitted(configured: Settings) -> None:
    api = FakeApi(
        [_course("c1", "P")],
        {"c1": [_work("c1", "w1", "Turned in"), _work("c1", "w2", "Graded back")]},
        {"c1": [_sub("c1", "w1", "TURNED_IN"), _sub("c1", "w2", "RETURNED", grade=9)]},
    )
    board = await _service(configured, api).returned()
    assert _titles(board) == {"Graded back"}


# --- no_due_date ---------------------------------------------------------------------


async def test_no_due_date_excludes_dated_work(configured: Settings) -> None:
    api = FakeApi(
        [_course("c1", "P")],
        {"c1": [
            _work("c1", "w1", "Open ended"),
            _work("c1", "w2", "Has a deadline", due=(2026, 9, 20)),
        ]},
        {"c1": []},
    )
    board = await _service(configured, api).no_due_date()
    assert _titles(board) == {"Open ended"}


# --- course scoping --------------------------------------------------------------


async def test_views_can_be_scoped_to_one_course(configured: Settings) -> None:
    api = FakeApi(
        [_course("c1", "Physics"), _course("c2", "Maths")],
        {
            "c1": [_work("c1", "w1", "Physics HW", due=(2026, 9, 10))],
            "c2": [_work("c2", "w2", "Maths HW", due=(2026, 9, 10))],
        },
        {"c1": [_sub("c1", "w1", "CREATED")], "c2": [_sub("c2", "w2", "CREATED")]},
    )
    board = await _service(configured, api).due_today(course_id="c1")
    assert _titles(board) == {"Physics HW"}


# --- the tool ------------------------------------------------------------------------


def _sample_api() -> FakeApi:
    return FakeApi(
        [_course("c1", "Physics"), _course("c2", "Maths")],
        {
            "c1": [
                _work("c1", "w1", "Due tomorrow", due=(2026, 9, 11)),
                _work("c1", "w2", "Overdue", due=(2026, 9, 1)),
            ],
            "c2": [_work("c2", "w3", "Graded", due=(2026, 9, 1))],
        },
        {
            "c1": [_sub("c1", "w1", "CREATED"), _sub("c1", "w2", "CREATED")],
            "c2": [_sub("c2", "w3", "RETURNED", grade=8)],
        },
    )


async def _run(
    tool_name: str, arguments: dict[str, Any], api: FakeApi, configured: Settings
) -> Any:
    registry = ToolRegistry()
    registry.register(_tool(tool_name))
    audit = AuditLog(store=None, jsonl_path=None)
    executor = make_executor(registry, audit, configured)
    ctx = ToolContext(
        session_id="s", settings=configured, extras={"classroom_service": _service(configured, api)}
    )
    return await executor.execute(ToolCall(id="1", name=tool_name, arguments=arguments), ctx)


async def test_the_tool_lists_due_tomorrow(configured: Settings) -> None:
    result = await _run(
        "classroom_list_assignments", {"view": "due_tomorrow"}, _sample_api(), configured
    )
    assert result.ok
    assert [a["title"] for a in result.data["assignments"]] == ["Due tomorrow"]


async def test_the_tool_lists_returned_work(configured: Settings) -> None:
    result = await _run(
        "classroom_list_assignments", {"view": "returned"}, _sample_api(), configured
    )
    assert result.ok
    assert [a["title"] for a in result.data["assignments"]] == ["Graded"]


async def test_the_tool_can_scope_to_one_course(configured: Settings) -> None:
    result = await _run(
        "classroom_list_assignments",
        {"view": "overdue", "course_id": "c1"},
        _sample_api(),
        configured,
    )
    assert result.ok
    assert [a["title"] for a in result.data["assignments"]] == ["Overdue"]


async def test_the_tool_reports_nothing_found_without_fabricating(configured: Settings) -> None:
    result = await _run(
        "classroom_list_assignments", {"view": "no_due_date"}, _sample_api(), configured
    )
    assert result.ok
    assert result.data["assignments"] == []
    assert "Nothing matches" in result.content


def test_the_schema_only_accepts_known_views() -> None:
    tool = _tool("classroom_list_assignments")
    assert set(tool.parameters["properties"]["view"]["enum"]) == {
        "due_today", "due_tomorrow", "overdue", "missing", "submitted", "returned",
        "no_due_date",
    }


async def test_an_unknown_view_is_rejected_before_it_could_attribute_error(
    configured: Settings,
) -> None:
    """Defence in depth behind the schema's own enum: `getattr(service, view)` must
    never be reached with something that is not a real, safe method name."""
    from jarvis.tools.base import ToolContext as _ToolContext
    from jarvis.tools.builtin.classroom import ClassroomListAssignmentsTool

    tool = ClassroomListAssignmentsTool()
    ctx = _ToolContext(
        session_id="s", settings=configured,
        extras={"classroom_service": _service(configured, _sample_api())},
    )
    result = await tool.execute({"view": "delete_everything"}, ctx)
    assert not result.ok
    assert "Unknown view" in result.content


# --- Q: duplicate-looking titles in different courses (resolve) --------------------


async def test_resolve_disambiguates_identical_titles_by_course(configured: Settings) -> None:
    """Two courses, two assignments both literally named 'Assignment 1'. Naming the
    course in the reference must resolve to the right one, not go ambiguous."""
    from jarvis.core.assignments.models import AssignmentSummary
    from jarvis.core.assignments.resolve import resolve

    api = FakeApi(
        [_course("c1", "Physics"), _course("c2", "Maths")],
        {
            "c1": [_work("c1", "w1", "Assignment 1", due=(2026, 9, 20))],
            "c2": [_work("c2", "w2", "Assignment 1", due=(2026, 9, 20))],
        },
        {"c1": [], "c2": []},
    )
    service = _service(configured, api)
    board = await service.assignment_board()
    summaries = [AssignmentSummary.from_classroom(a) for a in board.assignments]

    outcome = resolve(
        "the assignment 1 in physics", summaries, now=NOW, zone=service.timezone
    )
    assert outcome.resolved and outcome.match is not None
    assert outcome.match.ref.course_id == "c1"


async def test_resolve_is_ambiguous_when_nothing_distinguishes_them(
    configured: Settings,
) -> None:
    """The honest converse of the test above: with no course or other distinguishing
    word in the reference, two identically titled assignments in different courses
    must not be silently guessed at -- they must come back as candidates to ask about."""
    from jarvis.core.assignments.models import AssignmentSummary
    from jarvis.core.assignments.resolve import resolve

    api = FakeApi(
        [_course("c1", "Physics"), _course("c2", "Maths")],
        {
            "c1": [_work("c1", "w1", "Lab Report", due=(2026, 9, 20))],
            "c2": [_work("c2", "w2", "Lab Report", due=(2026, 9, 20))],
        },
        {"c1": [], "c2": []},
    )
    service = _service(configured, api)
    board = await service.assignment_board()
    summaries = [AssignmentSummary.from_classroom(a) for a in board.assignments]

    outcome = resolve("the lab report", summaries, now=NOW, zone=service.timezone)
    assert not outcome.resolved
    assert outcome.ambiguous
    assert len(outcome.candidates) == 2
