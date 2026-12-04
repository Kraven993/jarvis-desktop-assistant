"""The assignment workbench: work-product discovery, requirement mapping, the report.

    .venv\\Scripts\\python.exe -m pytest tests/test_assignments_workbench.py -q

The workbench holds no executor and calls no tool. These tests drive it with a real
:class:`~jarvis.core.tasks.state.Task` (facts and steps added by hand) and a fake task
service, and check that what it *reports* matches what actually happened.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from jarvis.config.settings import Settings
from jarvis.core.assignments.context import AssignmentContext
from jarvis.core.assignments.models import (
    AssignmentRef,
    PreparationOutcome,
    RequirementCheck,
    Requirements,
    RequirementStatus,
    WorkProduct,
)
from jarvis.core.assignments.workbench import (
    AssignmentWorkbench,
    PreparationState,
    RequirementWork,
    WorkSession,
    _apply_material_gaps,
    _discover_products,
    _map_requirements,
    _state_for,
)
from jarvis.core.tasks.state import Step, StepStatus, Task, TaskStatus
from jarvis.tools.base import ToolContext

_V, _M, _B = (
    RequirementStatus.VERIFIED,
    RequirementStatus.MISSING,
    RequirementStatus.BLOCKED,
)


def _ref() -> AssignmentRef:
    return AssignmentRef(
        source="classroom",
        source_id="w1",
        course_id="c1",
        title="Lexer implementation",
        course_name="CS302 Compilers",
    )


def _task(facts: list[tuple[str, str, str]], steps: list[Step]) -> Task:
    task = Task(objective="prepare the lexer assignment", session_id="s")
    for key, value, source in facts:
        task.learn(key, value, source)
    task.steps = steps
    task.status = TaskStatus.COMPLETE
    return task


def _wrote(path: str) -> tuple[str, str, str]:
    return ("create_file result", f"Created {path} (200 characters).", "create_file")


# --- work-product discovery ----------------------------------------------


def test_discovers_products_from_write_tool_facts() -> None:
    task = _task(
        [
            _wrote("documents/a/lexer.py"),
            _wrote("documents/a/test_lexer.py"),
            ("read_file result", "documents/a/lexer.py:\n\ndef tok(): ...", "read_file"),
        ],
        [],
    )
    products = _discover_products(task, work_dir="", settings=None)
    assert {p.path for p in products} == {
        "documents/a/lexer.py",
        "documents/a/test_lexer.py",
    }
    assert all(p.kind == "code" for p in products)


def test_discovers_products_from_edit_tool_facts() -> None:
    msg = "Edited documents/proj/parser.py (2 replacement(s), 40 -> 45 lines)."
    task = _task([("edit_file result", msg, "edit_file")], [])
    products = _discover_products(task, work_dir="", settings=None)
    assert [p.path for p in products] == ["documents/proj/parser.py"]


def test_read_tool_output_is_not_mistaken_for_a_write() -> None:
    task = _task(
        [("read_file result", "Created a plan earlier (see notes).", "read_file")],
        [],
    )
    assert _discover_products(task, work_dir="", settings=None) == []


def test_work_dir_walk_finds_files_written_there(
    settings: Settings, tmp_path: Path
) -> None:
    root = tmp_path / "space"
    (root / "essay").mkdir(parents=True)
    (root / "essay" / "draft.md").write_text("# Title\n\nSome words here for the count.")
    settings.filesystem.roots = {"space": root}
    settings.filesystem.include_project_root = False

    products = _discover_products(_task([], []), work_dir="space/essay", settings=settings)
    assert [p.path for p in products] == ["space/essay/draft.md"]
    assert products[0].kind == "report"
    assert products[0].word_count and products[0].word_count > 5


# --- requirement -> work mapping ---------------------------------------


def test_maps_requirements_to_the_steps_that_addressed_them() -> None:
    reqs = Requirements(
        deliverables=("implement the lexer", "add unit tests for the lexer"),
    )
    steps = [
        Step(step_id="s1", objective="implement the lexer in lexer.py"),
        Step(step_id="s2", objective="add unit tests for the lexer"),
        Step(step_id="s3", objective="run the tests"),
    ]
    for step in steps:
        step.status = StepStatus.DONE
        step.tools_called = ["create_file"]

    mapping = {rw.requirement: rw for rw in _map_requirements(reqs, _task([], steps), [])}
    assert "implement the lexer in lexer.py" in mapping["implement the lexer"].steps
    assert "run the tests" not in mapping["implement the lexer"].steps
    assert "create_file" in mapping["implement the lexer"].tools


# --- material gaps -> BLOCKED ----------------------------------------


def test_a_requirement_needing_missing_material_becomes_blocked() -> None:
    checks = [
        RequirementCheck("use the provided grammar.txt dataset", _M, "not found"),
        RequirementCheck("write a summary", _V, "draft present"),
    ]
    out = _apply_material_gaps(checks, gaps=["grammar.txt (in Drive, metadata only)"])
    status = {c.requirement: c.status for c in out}
    assert status["use the provided grammar.txt dataset"] is _B
    assert status["write a summary"] is _V  # verified is never downgraded


# --- terminal state -------------------------------------------------


@pytest.mark.parametrize(
    ("task_status", "outcome_value", "expected"),
    [
        (TaskStatus.CANCELLED, "prepared", PreparationState.CANCELLED),
        (TaskStatus.COMPLETE, "prepared", PreparationState.PREPARED),
        (TaskStatus.COMPLETE, "partially_prepared", PreparationState.PARTIAL),
        (TaskStatus.COMPLETE, "inconclusive", PreparationState.INCONCLUSIVE),
        (TaskStatus.BLOCKED, "not_started", PreparationState.BLOCKED),
    ],
)
def test_state_for(
    task_status: TaskStatus, outcome_value: str, expected: PreparationState
) -> None:
    task = Task(objective="x", session_id="s")
    task.status = task_status
    assert _state_for(task, PreparationOutcome(outcome_value)) is expected


# --- the report ---------------------------------------------------


def test_report_is_honest_and_names_the_boundary() -> None:
    check = RequirementCheck("implement the lexer", _V, "an implementation is present")
    session = WorkSession(
        ref=_ref(),
        objective="prepare the lexer",
        requirements=Requirements(deliverables=("implement the lexer",)),
        work_dir="documents/jarvis-assignments/cs302-lexer",
        state=PreparationState.PARTIAL,
        products=[WorkProduct(path="documents/x/lexer.py", kind="code", line_count=40)],
        material_gaps=["the starter repo"],
    )
    session.requirement_work = [
        RequirementWork(
            requirement="implement the lexer",
            steps=["implement the lexer in lexer.py"],
            check=check,
        )
    ]
    report = session.render_report()

    assert "Lexer implementation" in report
    assert "documents/x/lexer.py" in report
    assert "[verified]" in report
    assert "the starter repo" in report
    assert "Nothing was submitted, sent, uploaded, emailed or turned in." in report
    assert "Status: PARTIAL" in report
    assert "completed" not in report.lower()


# --- prepare() orchestration ---------------------------------------


class _FakeTasks:
    """Returns a prepared task; records that constraints and seed facts came through."""

    def __init__(self, task: Task) -> None:
        self._task = task
        self.seen: dict[str, Any] = {}

    async def run(
        self,
        objective: str,
        session_id: str,
        tool_context: Any,
        schemas: Any,
        *,
        history: Any = None,
        constraints: Any = None,
        seed_facts: Any = None,
        origin: str = "planner",
        route_kind: str = "",
        contract: Any = None,
    ) -> Task:
        self.seen = {"constraints": constraints, "seed_facts": seed_facts,
                     "origin": origin, "contract": contract}
        self._task.objective = objective
        return self._task


_FIB = (
    'def fib(n):\n    """O(n) time."""\n    a, b = 0, 1\n'
    "    for _ in range(n):\n        a, b = b, a + b\n    return a\n"
)
_FIB_TEST = "from fib import fib\n\n\ndef test_zero():\n    assert fib(0) == 0\n"


async def test_prepare_runs_the_task_then_verifies_deterministically(
    settings: Settings, tmp_path: Path
) -> None:
    work = tmp_path / "space" / "jarvis-assignments" / "fib"
    work.mkdir(parents=True)
    (work / "fib.py").write_text(_FIB)
    (work / "test_fib.py").write_text(_FIB_TEST)
    settings.filesystem.roots = {"space": tmp_path / "space"}
    settings.filesystem.include_project_root = False

    reqs = Requirements(
        deliverables=(
            "provide the implementation",
            "include tests",
            "document the time complexity",
        ),
    )
    context = AssignmentContext(
        ref=_ref(), requirements=reqs, work_dir="space/jarvis-assignments/fib"
    )
    pytest_out = (
        "run_project_tests result",
        "collected 1 item\n\n1 passed in 0.01s",
        "run_project_tests",
    )
    task = _task(
        [_wrote("space/jarvis-assignments/fib/fib.py"), pytest_out],
        [Step(step_id="s1", objective="write the implementation and its tests")],
    )
    fake = _FakeTasks(task)

    session = await AssignmentWorkbench().prepare(
        context,
        task_service=fake,
        tool_context=ToolContext(session_id="wb", settings=settings),
        schemas=None,
        session_id="wb",
    )

    assert session.state is PreparationState.PREPARED
    status = {c.requirement: c.status for c in session.checks}
    assert status["provide the implementation"] is _V
    assert status["include tests"] is _V  # a passing run was captured
    assert status["document the time complexity"] is _V
    assert {p.path for p in session.products} == {
        "space/jarvis-assignments/fib/fib.py",
        "space/jarvis-assignments/fib/test_fib.py",
    }
    # the workbench passed the prepare-only constraints straight through
    assert any("no submission" in c.lower() for c in fake.seen["constraints"])
    assert "Status: PREPARED" in session.render_report()
