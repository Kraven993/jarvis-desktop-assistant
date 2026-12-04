r"""When a command exiting non-zero is a finding, and when it is a failed step.

    .venv\Scripts\python.exe -m pytest tests/test_command_failure_semantics.py -q

Before the Phase 15 final-gate review, *any* failed command that reported its exit code was a
"finding": the step that ran it was not a failure, because "run the tests, they fail" is an honest
answer. A failed install reports its exit code exactly as faithfully, so it was excused too -- and
the task completed although the install had not worked.

Neither the plan nor the step records which commands were diagnostic (the assignment planner's
`is_action` is model-proposed and is reduced to `expected_tools` before the task runs). So the
distinction is declared where it can be relied on: configuration. `TaskRule.check` marks a
`run_task` task whose purpose is to report -- the defaults `tests`, `lint`, `typecheck`, `doctor`
-- and the real `run_task` copies that flag into its structured result. Anything else that fails
is a failed step. `run_command` runs an arbitrary allowlisted program, so nothing can say it was a
check: its failures are never findings.

These tests use the real `run_task`/`run_command` tools running real subprocesses, through the
real runner, executor and broker. Only the model is scripted.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from jarvis.config.settings import ProgramRule, Settings, TaskRule
from jarvis.core.audit.log import AuditLog
from jarvis.core.permissions.risk import RiskLevel
from jarvis.core.tasks.criteria import criteria_for_request
from jarvis.core.tasks.evidence import ToolVerification
from jarvis.core.tasks.state import Step, StepStatus, Task, TaskStatus
from jarvis.tools.base import ToolContext
from jarvis.tools.builtin.commands import RunCommandTool, RunTaskTool
from jarvis.tools.registry import ToolRegistry
from tests.conftest import make_executor, unscoped_runner
from tests.test_terminal_truth import Script


def _exits(code: int) -> list[str]:
    return ["python", "-c", f"import sys; sys.exit({code})"]


@pytest.fixture
def cmd_settings(settings: Settings, tmp_path: Path) -> Settings:
    work = tmp_path / "work"
    work.mkdir()
    settings.filesystem.roots = {"project": work, "work": work}
    settings.filesystem.include_project_root = False
    settings.commands.tasks = {
        # Diagnostic: its failure is the answer.
        "tests": TaskRule(command=_exits(1), risk=RiskLevel.LOW, check=True),
        # Not diagnostic: its failure is a failed job.
        "install": TaskRule(command=_exits(2), risk=RiskLevel.LOW),
        "build": TaskRule(command=_exits(1), risk=RiskLevel.LOW),
        "build_ok": TaskRule(command=_exits(0), risk=RiskLevel.LOW),
    }
    settings.commands.programs = {
        "py": ProgramRule(executable="python", risk=RiskLevel.LOW, allow_any_args=True),
    }
    settings.commands.default_timeout_s = 20.0
    return settings


async def run(settings: Settings, tmp_path: Path, task: Task, *turns: Any) -> Task:
    registry = ToolRegistry()
    registry.register_all([RunTaskTool(), RunCommandTool()])
    audit = AuditLog(store=None, jsonl_path=tmp_path / "audit.jsonl")
    runner = unscoped_runner(
        Script(*turns),
        make_executor(registry, audit, settings),
        verify_steps=True,
        risky_tools=frozenset(),
        tool_verification={t.name: ToolVerification.of(t) for t in registry.all()},
        audit=audit,
        max_seconds=60.0,
        step_iterations=3,
        max_recovery_attempts=0,
        max_replans=0,
    )
    await runner.run(task, ToolContext(session_id="t", settings=settings), registry.schemas())
    return task


def one_step(objective: str, tool: str, request: str | None = None) -> Task:
    task = Task(objective=request or objective, criteria=criteria_for_request(request or ""))
    task.steps = [Step("s1", objective, expected_tools=(tool,))]
    return task


def said(task: Task) -> str:
    return task.final_answer or task.failure_reason


async def test_a_test_command_that_reports_failing_tests_completes_the_task(
    cmd_settings: Settings, tmp_path: Path
) -> None:
    task = one_step("run the tests and report the result", "run_task")

    await run(cmd_settings, tmp_path, task,
              ("run_task", {"task": "tests"}), "1 test fails", "One test fails.")

    assert task.steps[0].status is StepStatus.FAILED, "the command really did exit non-zero"
    assert any(f.key == "check" and f.value == "true"
               for f in task.steps[0].evidence[0].facts), "the real tool reported it is a check"
    assert task.status is TaskStatus.COMPLETE, said(task)
    assert task.final_answer.startswith("One test fails.")
    assert "the 'tests' check ran and reported failure (exit code 1)" in task.final_answer


async def test_a_required_install_that_exits_unsuccessfully_is_not_complete(
    cmd_settings: Settings, tmp_path: Path
) -> None:
    """Reported with perfect accuracy -- exit code 2, faithfully relayed -- and still a failed
    step: the install was the job, and it did not happen."""
    task = one_step("install the dependencies", "run_task")

    await run(cmd_settings, tmp_path, task,
              ("run_task", {"task": "install"}), "install exited 2", "The install exited 2.")

    assert task.steps[0].status is StepStatus.FAILED
    assert task.status is TaskStatus.INCONCLUSIVE, said(task)
    assert said(task).startswith("Not complete: step [s1] failed")


async def test_a_build_the_user_explicitly_required_to_succeed_is_not_complete_when_it_fails(
    cmd_settings: Settings, tmp_path: Path
) -> None:
    request = "build the project and make sure the build passes"
    task = one_step("build the project", "run_task", request=request)
    assert [c.target for c in task.criteria] == ["build"], "the user's own words set a criterion"

    await run(cmd_settings, tmp_path, task,
              ("run_task", {"task": "build"}), "the build failed", "The build failed.")

    assert not task.criteria[0].satisfied
    assert task.status is TaskStatus.INCONCLUSIVE, said(task)


async def test_the_same_explicit_build_requirement_completes_when_the_build_succeeds(
    cmd_settings: Settings, tmp_path: Path
) -> None:
    cmd_settings.commands.tasks["build"] = TaskRule(command=_exits(0), risk=RiskLevel.LOW)
    request = "build the project and make sure the build passes"
    task = one_step("build the project", "run_task", request=request)

    await run(cmd_settings, tmp_path, task,
              ("run_task", {"task": "build"}), "built", "The build passed.")

    assert task.criteria[0].satisfied
    assert task.status is TaskStatus.COMPLETE, said(task)


async def test_a_failed_ad_hoc_command_is_never_a_finding(
    cmd_settings: Settings, tmp_path: Path
) -> None:
    """`run_command` runs a program with arguments; nothing declares it diagnostic."""
    task = one_step("run the script", "run_command")

    await run(cmd_settings, tmp_path, task,
              ("run_command", {"program": "py", "args": ["-c", "import sys; sys.exit(1)"]}),
              "it exited 1", "It exited 1.")

    assert task.steps[0].status is StepStatus.FAILED
    assert task.status is TaskStatus.INCONCLUSIVE, said(task)


async def test_a_task_rule_is_not_a_check_unless_configuration_says_so() -> None:
    assert TaskRule(command=["x"]).check is False
    defaults = Settings(_env_file=None).commands.tasks  # type: ignore[call-arg]
    assert {name for name, rule in defaults.items() if rule.check} == {
        "tests", "lint", "typecheck", "doctor",
    }
