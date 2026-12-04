"""The assignment domain model: status maps 1:1 from Classroom, nothing is inferred.

    .venv\\Scripts\\python.exe -m pytest tests/test_assignments_models.py -q
"""

from __future__ import annotations

from jarvis.core.assignments.models import (
    MAX_ITEM_CHARS,
    MAX_ITEMS,
    AssignmentSummary,
    Requirements,
    WorkStatus,
)
from jarvis.google.classroom.models import (
    Assignment,
    AssignmentStatus,
    Course,
    CourseWork,
    Material,
)


def _assignment(status: AssignmentStatus, *, materials: tuple[Material, ...] = ()) -> Assignment:
    return Assignment(
        course=Course(course_id="c1", name="CS302 Compilers", section="A"),
        coursework=CourseWork(
            course_id="c1",
            coursework_id="w1",
            title="Lexer implementation",
            description="Write a lexer. Include tests.",
            max_points=100.0,
            alternate_link="https://classroom.google.com/w1",
            materials=materials,
        ),
        submission=None,
        status=status,
        due_local="19 Sep 2026",
        days_until_due=5,
    )


def test_workstatus_maps_one_to_one_from_classroom() -> None:
    for cls_status in AssignmentStatus:
        mapped = WorkStatus.from_classroom(cls_status)
        assert mapped.value == cls_status.value


def test_only_pending_and_missing_are_outstanding() -> None:
    assert WorkStatus.PENDING.is_outstanding
    assert WorkStatus.MISSING.is_outstanding
    assert not WorkStatus.SUBMITTED.is_outstanding
    assert not WorkStatus.RETURNED.is_outstanding
    assert not WorkStatus.UNKNOWN.is_outstanding


def test_summary_from_classroom_copies_no_raw_json() -> None:
    summary = AssignmentSummary.from_classroom(_assignment(AssignmentStatus.PENDING))
    assert summary.ref.source == "classroom"
    assert summary.ref.source_id == "w1"
    assert summary.ref.course_id == "c1"
    assert summary.ref.course_name == "CS302 Compilers (A)"
    assert summary.ref.url == "https://classroom.google.com/w1"
    assert summary.status is WorkStatus.PENDING
    assert summary.max_points == 100.0
    assert summary.has_materials is False


def test_unknown_status_is_preserved_not_guessed() -> None:
    summary = AssignmentSummary.from_classroom(_assignment(AssignmentStatus.UNKNOWN))
    assert summary.status is WorkStatus.UNKNOWN


def test_requirements_is_coding_detects_language_and_verbs() -> None:
    assert Requirements(language="C++").is_coding
    assert Requirements(objective="Implement a function that parses tokens").is_coding
    assert not Requirements(objective="Write a 1000 word essay on the Cold War").is_coding


def test_requirements_render_is_a_readable_fragment() -> None:
    reqs = Requirements(
        objective="Build a lexer",
        deliverables=("source file", "test file"),
        explicit_requirements=("handle comments",),
        language="Python",
    )
    rendered = reqs.render()
    assert "Objective: Build a lexer" in rendered
    assert "- source file" in rendered
    assert "Language / framework: Python" in rendered


def test_requirements_render_never_empty() -> None:
    assert Requirements().render()  # a shallow reading still renders something


def test_list_bounds_are_defined_and_sane() -> None:
    assert 0 < MAX_ITEMS <= 50
    assert 0 < MAX_ITEM_CHARS <= 1000
