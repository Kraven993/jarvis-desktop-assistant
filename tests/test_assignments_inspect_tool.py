r"""Phase 15 regression: `assignment_inspect` course-id scoping.

    .venv\Scripts\python.exe -m pytest tests/test_assignments_inspect_tool.py -q

`assignment_inspect(course_id=..., reference=...)` used to discard `course_id` whenever
`coursework_id` was not also given, resolving `reference` against the whole board. A
title that recurs across courses -- "Hash Table Assignment" in both `c1` and `c2`, the
same duplicate-title fixture Phase 13's `assignment_plan` tests already use -- then read
as ambiguous even when the caller had already named the one course that mattered. The
fix narrows resolution to the named course before matching. These tests prove that
without touching the exact `(course_id, coursework_id)` fast path, the no-course-id
case, or genuine ambiguity handling.

Reuses `test_assignments_plan_tool.py`'s fixture and fake-Classroom wiring rather than
duplicating it: same real `ClassroomService` over a fake API, same scripted `understand`
model, same two-course/duplicate-title board.
"""

from __future__ import annotations

from jarvis.config.settings import Settings
from jarvis.tools.builtin.assignments import AssignmentInspectTool
from tests.test_assignments_plan_tool import FakePlanningLLM, _ctx, _sample_api, configured
from tests.test_classroom_service import FakeApi, _course, _sub, _work

__all__ = ["configured"]  # re-exported pytest fixture


async def test_course_id_alone_scopes_an_otherwise_ambiguous_reference(
    configured: Settings,
) -> None:
    """Without course_id, "hash table assignment" matches both c1/w1 and c2/w3."""
    tool = AssignmentInspectTool()
    ambiguous = await tool.execute(
        {"reference": "the hash table assignment"},
        _ctx(configured, _sample_api(), FakePlanningLLM()),
    )
    assert ambiguous.ok
    assert ambiguous.data is not None
    assert ambiguous.data["resolved"] is False
    assert ambiguous.data.get("ambiguous") is True

    scoped = await tool.execute(
        {"course_id": "c2", "reference": "the hash table assignment"},
        _ctx(configured, _sample_api(), FakePlanningLLM()),
    )
    assert scoped.ok
    assert scoped.data is not None
    assert scoped.data["resolved"] is True
    assert scoped.data["course_id"] == "c2"
    assert scoped.data["coursework_id"] == "w3"


async def test_course_id_alone_still_finds_the_other_course(configured: Settings) -> None:
    """Scoping to c1 instead resolves to c1's own "Hash Table Assignment" (w1), not c2's."""
    tool = AssignmentInspectTool()
    result = await tool.execute(
        {"course_id": "c1", "reference": "the hash table assignment"},
        _ctx(configured, _sample_api(), FakePlanningLLM()),
    )
    assert result.ok
    assert result.data is not None
    assert result.data["resolved"] is True
    assert result.data["course_id"] == "c1"
    assert result.data["coursework_id"] == "w1"


async def test_a_course_id_with_no_matching_assignment_is_an_honest_miss(
    configured: Settings,
) -> None:
    """c2 has nothing about basket weaving -- scoping must not fall back to the whole
    board and must not fabricate a match."""
    tool = AssignmentInspectTool()
    result = await tool.execute(
        {"course_id": "c2", "reference": "the underwater basket weaving project"},
        _ctx(configured, _sample_api(), FakePlanningLLM()),
    )
    assert result.ok
    assert result.data is not None
    assert result.data["resolved"] is False
    assert not result.data.get("ambiguous")


async def test_two_matches_within_the_same_course_are_still_ambiguous(
    configured: Settings,
) -> None:
    """Scoping narrows candidates; it must never suppress a genuine remaining tie."""
    api = FakeApi(
        [_course("c1", "Data Structures"), _course("c2", "Algorithms")],
        {
            "c1": [_work("c1", "w1", "Hash Table Assignment")],
            "c2": [
                _work("c2", "w3", "Hash Table Assignment"),
                _work("c2", "w4", "Hash Table Assignment"),
            ],
        },
        {
            "c1": [_sub("c1", "w1", "CREATED")],
            "c2": [_sub("c2", "w3", "CREATED"), _sub("c2", "w4", "CREATED")],
        },
    )
    tool = AssignmentInspectTool()
    result = await tool.execute(
        {"course_id": "c2", "reference": "the hash table assignment"},
        _ctx(configured, api, FakePlanningLLM()),
    )
    assert result.ok
    assert result.data is not None
    assert result.data["resolved"] is False
    assert result.data.get("ambiguous") is True


async def test_exact_course_and_coursework_ids_are_unaffected(configured: Settings) -> None:
    """The fast path this fix must not touch."""
    tool = AssignmentInspectTool()
    result = await tool.execute(
        {"course_id": "c1", "coursework_id": "w1"},
        _ctx(configured, _sample_api(), FakePlanningLLM()),
    )
    assert result.ok
    assert result.data is not None
    assert result.data["course_id"] == "c1"
    assert result.data["coursework_id"] == "w1"


async def test_no_course_id_behaves_exactly_as_before(configured: Settings) -> None:
    """The unscoped path -- reference alone -- is untouched by this fix."""
    tool = AssignmentInspectTool()
    result = await tool.execute(
        {"reference": "the sorting assignment"},
        _ctx(configured, _sample_api(), FakePlanningLLM()),
    )
    assert result.ok
    assert result.data is not None
    assert result.data["resolved"] is True
    assert result.data["coursework_id"] == "w2"
