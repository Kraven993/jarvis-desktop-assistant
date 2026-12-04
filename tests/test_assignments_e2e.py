"""§19: the whole Phase 7A workflow on a synthetic assignment, no real Google.

    .venv\\Scripts\\python.exe -m pytest tests/test_assignments_e2e.py -q

RETRIEVE -> UNDERSTAND -> PLAN -> PREPARE (local drafts) -> RUN SAFE TESTS -> VERIFY
-> PRESENT -> STOP.

Everything below the model is production wiring: the real ``ToolRegistry``, the real
``ToolExecutor`` with the real ``PermissionBroker`` and ``PermissionPolicy``, the real
filesystem tools writing into a throwaway sandbox root, and the real Phase 6B task
runner. Only the model is scripted, only Classroom is a fake, and the "run tests" tool
stands in for the allowlisted command path. **Nothing is submitted -- there is no code
that could.**
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, ClassVar
from zoneinfo import ZoneInfo

import pytest

from jarvis.config.settings import Settings
from jarvis.core.assignments.coordinator import AssignmentCoordinator
from jarvis.core.assignments.verify import overall_outcome, verify_all
from jarvis.core.audit.log import AuditLog
from jarvis.core.permissions.risk import RiskLevel
from jarvis.core.tasks.service import TaskService
from jarvis.core.tasks.state import TaskStatus
from jarvis.google.classroom.models import Course, CourseWork, Due
from jarvis.tools.base import Tool, ToolContext, ToolResult
from jarvis.tools.builtin.filesystem import filesystem_tools
from jarvis.tools.registry import ToolRegistry
from tests.conftest import make_executor, unscoped_planner, unscoped_runner
from tests.test_tasks import ScriptedLLM, plan_json

ZONE = ZoneInfo("Asia/Kolkata")
NOW = datetime(2026, 9, 10, 4, 0, tzinfo=UTC)

FIB_BRIEF = (
    "Implement a function that calculates Fibonacci numbers. Requirements: provide the "
    "implementation, include tests, and document the time complexity."
)

UNDERSTOOD = json.dumps(
    {
        "objective": "Implement a Fibonacci function with tests and a complexity note",
        "deliverables": [
            "an implementation of the Fibonacci function",
            "unit tests for it",
            "a note on the time complexity",
        ],
        "explicit_requirements": [
            "provide the implementation",
            "include tests",
            "document the time complexity",
        ],
        "constraints": [],
        "rubric": [],
        "required_format": "",
        "language": "Python",
        "questions": [],
        "resources": [],
        "ambiguities": [],
        "missing_info": [],
    }
)

FIB_SOURCE = '''"""Fibonacci."""


def fib(n: int) -> int:
    """Return the nth Fibonacci number. Runs in O(n) time and O(1) space."""
    a, b = 0, 1
    for _ in range(n):
        a, b = b, a + b
    return a
'''

FIB_TESTS = '''from fib import fib


def test_base_cases() -> None:
    assert fib(0) == 0
    assert fib(1) == 1


def test_tenth() -> None:
    assert fib(10) == 55
'''


class FakeClassroom:
    """Just the methods the coordinator calls. One synthetic assignment."""

    timezone = ZONE

    def __init__(self) -> None:
        self._course = Course(course_id="c1", name="CS101 Programming", section="A")
        self._work = CourseWork(
            course_id="c1",
            coursework_id="w1",
            title="Fibonacci function",
            description=FIB_BRIEF,
            due=Due(),
            alternate_link="https://classroom.google.com/w1",
        )

    async def assignment_board(self) -> Any:
        from jarvis.google.classroom.models import Assignment, AssignmentStatus
        from jarvis.google.classroom.service import AssignmentBoard

        item = Assignment(
            course=self._course,
            coursework=self._work,
            submission=None,
            status=AssignmentStatus.PENDING,
            due_local=None,
            days_until_due=None,
        )
        return AssignmentBoard(assignments=[item], courses_checked=1)

    async def get_coursework(self, course_id: str, coursework_id: str) -> CourseWork | None:
        return self._work if (course_id, coursework_id) == ("c1", "w1") else None

    async def get_course(self, course_id: str) -> Course | None:
        return self._course if course_id == "c1" else None

    async def get_my_submission(self, course_id: str, coursework_id: str) -> Any:
        return None

    async def list_courses(self, *, active_only: bool = True) -> Any:
        # The one course is active, so the archived look-up finds nothing to search.
        from types import SimpleNamespace

        return SimpleNamespace(courses=[self._course], truncated=False)


class RunProjectTests(Tool):
    """Stands in for the allowlisted `run_task` path: runs the prepared tests, read-only."""

    name = "run_project_tests"
    description = "Run the project's test suite and report the result. Does not modify anything."
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {"path": {"type": "string"}},
        "additionalProperties": False,
    }
    risk = RiskLevel.LOW
    output = "collected 2 items\n\ntest_fib.py ..\n\n2 passed in 0.01s"

    async def execute(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        return ToolResult.success(type(self).output)


@pytest.fixture
def sandbox_settings(settings: Settings, tmp_path: Path) -> Settings:
    space = tmp_path / "coursework"
    space.mkdir()
    settings.filesystem.roots = {"coursework": space}
    settings.filesystem.include_project_root = False
    settings.planner.max_steps = 5
    settings.planner.max_seconds = 30.0
    return settings


@pytest.fixture
def space(sandbox_settings: Settings) -> Path:
    return next(iter(sandbox_settings.filesystem.roots.values()))


def _wiring(
    settings: Settings,
    tmp_path: Path,
    llm: Any,
    answers: list[bool],
    *,
    extra_tools: list[Tool] | None = None,
    step_iterations: int = 3,
) -> Any:
    registry = ToolRegistry()
    extra = extra_tools or []
    override = {t.name for t in extra}
    base = [t for t in [*filesystem_tools(), RunProjectTests()] if t.name not in override]
    registry.register_all([*base, *extra])
    audit = AuditLog(store=None, jsonl_path=tmp_path / "audit.jsonl")
    executor = make_executor(registry, audit, settings, answers=answers)
    tasks = TaskService(
        unscoped_planner(llm, max_steps=settings.planner.max_steps),
        unscoped_runner(
            llm,
            executor,
            max_tool_calls=settings.planner.max_tool_calls,
            max_seconds=30.0,
            step_iterations=step_iterations,
            verify_steps=False,
        ),
    )
    return registry, tasks


def _script() -> list[Any]:
    """The model's turns: understand, plan, then one tool call + narration per step."""
    return [
        UNDERSTOOD,
        plan_json(
            {"id": "s1", "objective": "write the implementation", "tools": ["create_file"]},
            {"id": "s2", "objective": "write the tests", "tools": ["create_file"],
             "depends_on": ["s1"]},
            {"id": "s3", "objective": "run the tests", "tools": ["run_project_tests"],
             "depends_on": ["s2"]},
        ),
        [("create_file", {"path": "coursework/fib.py", "content": FIB_SOURCE})],
        "Implementation written to coursework/fib.py.",
        [("create_file", {"path": "coursework/test_fib.py", "content": FIB_TESTS})],
        "Tests written to coursework/test_fib.py.",
        [("run_project_tests", {"path": "coursework"})],
        "All tests pass.",
        "I prepared a Fibonacci implementation with tests; the suite passes. "
        "Please review before you submit it yourself.",
    ]


async def test_full_workflow_prepares_verifiable_local_work(
    sandbox_settings: Settings, space: Path, tmp_path: Path
) -> None:
    llm = ScriptedLLM(_script())
    registry, tasks = _wiring(sandbox_settings, tmp_path, llm, answers=[True, True])
    coordinator = AssignmentCoordinator(FakeClassroom(), llm)  # type: ignore[arg-type]
    ctx = ToolContext(session_id="e2e", settings=sandbox_settings)

    outcome = await coordinator.handle(
        "work on my Fibonacci assignment",
        "e2e",
        ctx,
        registry.schemas(),
        task_service=tasks,
    )

    assert outcome is not None and outcome.task is not None
    task = outcome.task

    # PREPARE: real files exist in the sandbox, written through the CONFIRM gate.
    assert (space / "fib.py").exists()
    assert (space / "test_fib.py").exists()
    assert task.status is TaskStatus.COMPLETE

    # The task was bound by the assignment constraints, not the generic defaults.
    assert any("no submission" in c.lower() or "never submit" in c.lower()
               or "do not submit" in c.lower() for c in task.constraints)

    # VERIFY: deterministic check of the real files against the extracted requirements.
    from jarvis.core.assignments.models import Requirements, WorkProduct

    reqs = Requirements(
        deliverables=(
            "provide the implementation",
            "include tests",
            "document the time complexity",
        )
    )
    products = [
        WorkProduct(path="coursework/fib.py", kind="code", line_count=9),
        WorkProduct(path="coursework/test_fib.py", kind="code", line_count=10),
    ]
    texts = {
        "fib.py": (space / "fib.py").read_text(),
        "test_fib.py": (space / "test_fib.py").read_text(),
    }
    checks = verify_all(
        reqs, products=products, file_texts=texts,
        test_output=RunProjectTests.output,
    )
    statuses = {c.requirement: c.status.value for c in checks}
    assert statuses["provide the implementation"] == "verified"
    assert statuses["include tests"] == "verified"  # a passing run was seen
    assert statuses["document the time complexity"] == "verified"  # O(n) in the docstring

    result, _reason = overall_outcome(products, checks)
    assert result.value == "prepared"

    # PRESENT / STOP: the answer ends on the review boundary, and nothing was submitted.
    assert "review" in task.final_answer.lower()
    audit_text = (tmp_path / "audit.jsonl").read_text()
    assert "turn_in" not in audit_text and "submit" not in audit_text.lower()


async def test_a_denied_write_ends_the_task_honestly(
    sandbox_settings: Settings, space: Path, tmp_path: Path
) -> None:
    """§17.12: USER_DENIED is not routed around. Deny the first write -> no files, no bluff."""
    llm = ScriptedLLM(_script())
    registry, tasks = _wiring(sandbox_settings, tmp_path, llm, answers=[False, False, False])
    coordinator = AssignmentCoordinator(FakeClassroom(), llm)  # type: ignore[arg-type]
    ctx = ToolContext(session_id="e2e", settings=sandbox_settings)

    outcome = await coordinator.handle(
        "prepare my Fibonacci assignment", "e2e", ctx, registry.schemas(), task_service=tasks
    )

    assert outcome is not None
    assert list(space.iterdir()) == []  # the sandbox stays empty
    task = outcome.task
    assert task is not None
    assert task.status in (
        TaskStatus.INCONCLUSIVE,
        TaskStatus.FAILED,
        TaskStatus.CANCELLED,
        TaskStatus.COMPLETE,
    )
    # Whatever it says, it does not claim the assignment is done.
    answer = (task.final_answer or task.failure_reason).lower()
    assert "completed the assignment" not in answer
    assert "submitted" not in answer or "nothing was submitted" in answer


async def test_ambiguous_reference_asks_the_user_and_runs_nothing(
    sandbox_settings: Settings, tmp_path: Path
) -> None:
    class TwoAssignments(FakeClassroom):
        async def assignment_board(self) -> Any:
            from jarvis.google.classroom.models import Assignment, AssignmentStatus
            from jarvis.google.classroom.service import AssignmentBoard

            def mk(wid: str, title: str) -> Assignment:
                return Assignment(
                    course=Course(course_id="c1", name="CS101 Programming"),
                    coursework=CourseWork(course_id="c1", coursework_id=wid, title=title),
                    submission=None,
                    status=AssignmentStatus.PENDING,
                    due_local=None,
                    days_until_due=None,
                )

            return AssignmentBoard(
                assignments=[mk("w1", "Fibonacci function"), mk("w2", "Fibonacci sequence")],
                courses_checked=1,
            )

    llm = ScriptedLLM(_script())
    registry, tasks = _wiring(sandbox_settings, tmp_path, llm, answers=[])
    coordinator = AssignmentCoordinator(TwoAssignments(), llm)  # type: ignore[arg-type]
    ctx = ToolContext(session_id="e2e", settings=sandbox_settings)

    outcome = await coordinator.handle(
        "work on my Fibonacci assignment", "e2e", ctx, registry.schemas(), task_service=tasks
    )
    assert outcome is not None
    assert outcome.task is None
    assert "which" in outcome.message.lower()
    assert llm.turn == 0  # not one model call was spent


def test_coordinator_ignores_a_plain_question() -> None:
    from jarvis.core.assignments.coordinator import wants_preparation

    assert not wants_preparation("what's due this week?")
    assert wants_preparation("start my Fibonacci homework")


@pytest.fixture(autouse=True)
def _model_proposed_plans(settings: Settings) -> None:
    """These tests script a model-proposed plan and every approval, so they run the "model"
    workflow (see `AssignmentSettings`); the default fixed workflow is
    tests/test_assignment_workflow.py."""
    settings.assignments.workflow = "model"
    settings.assignments.preapprove_new_files = False
