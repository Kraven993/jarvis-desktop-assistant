r"""Final pre-run safety review: four rules found missing, each pinned through the real runner.

    .venv\Scripts\python.exe -m pytest tests/test_final_review_safety.py -q

1. **A failed read is repaired only by a read that worked.** A recovery (or revision step) that
   called nothing and answered in prose -- "the note is unavailable" -- used to count as the
   repair, and the task completed on an invented answer.
2. **A revision may not drop planned changes without planning one in their place.** Replaced
   steps are removed from the plan outright, so swapping "write the answer" for "tell the user
   the brief could not be read" made the write vanish and the task complete with nothing written.
3. **A configured check that fails *after* the task changed something is a failed step, not a
   finding** -- it is evidence the change does not work. A check that fails first is still the
   finding the rest of the plan works from. Either way, a task that completes on a failed check
   says so in JARVIS's own words.
4. **A consequential call that ran out of time has an unknown outcome.** It is recorded as
   TIMED_OUT, never described as "failed", and never retried by recovery or a revision.

Only the model is scripted; the runner, executor, broker, verification, recovery and revision
validation, and (for section 3) the real `run_task` running real subprocesses are production code.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, ClassVar

import pytest

from jarvis.config.settings import Settings, TaskRule
from jarvis.core.audit.log import AuditLog
from jarvis.core.permissions.approvers import QueuedApprover
from jarvis.core.permissions.broker import PermissionBroker
from jarvis.core.permissions.policy import PermissionPolicy
from jarvis.core.permissions.risk import RiskLevel
from jarvis.core.tasks.evidence import ToolVerification
from jarvis.core.tasks.state import Outcome, Step, StepStatus, Task, TaskStatus
from jarvis.providers.llm.protocol import LLMResponse, Message
from jarvis.tools.base import Tool, ToolCall, ToolContext, ToolResult
from jarvis.tools.builtin.commands import RunTaskTool
from jarvis.tools.executor import ToolExecutor
from jarvis.tools.registry import ToolRegistry
from tests.conftest import unscoped_runner

TARGET = "notes/b.txt"
_PATH: dict[str, Any] = {
    "type": "object",
    "properties": {"path": {"type": "string"}},
    "additionalProperties": False,
}


class World:
    written: ClassVar[list[str]] = []
    read_calls: ClassVar[int] = 0
    fail_read_call: ClassVar[int] = 0  # which read call (1-based) fails; 0 = none
    slow_calls: ClassVar[int] = 0


@pytest.fixture(autouse=True)
def _reset() -> Any:
    World.written = []
    World.read_calls = 0
    World.fail_read_call = 0
    World.slow_calls = 0
    yield


class ReadNote(Tool):
    name = "read_note"
    description = "Read a note."
    reads_state = True
    identity_arguments = ("path",)
    risk = RiskLevel.SAFE
    evidence_fields: ClassVar[tuple[str, ...]] = ("path", "count")
    parameters: ClassVar[dict[str, Any]] = _PATH

    async def execute(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        World.read_calls += 1
        if World.read_calls == World.fail_read_call:
            return ToolResult.failure("the note could not be read")
        return ToolResult.success("a note", data={"path": arguments.get("path", ""), "count": 1})


class WriteNote(Tool):
    name = "write_note"
    description = "Write a note."
    changes_state = True
    identity_arguments = ("path",)
    risk = RiskLevel.LOW
    evidence_fields: ClassVar[tuple[str, ...]] = ("path", "exists")
    parameters: ClassVar[dict[str, Any]] = _PATH

    async def execute(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        path = str(arguments.get("path", ""))
        World.written.append(path)
        return ToolResult.success("wrote it", data={"path": path, "exists": True})


class SlowWrite(WriteNote):
    """A write that never answers in time (the executor here waits 0.3 s)."""

    name = "slow_write"

    async def execute(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        World.slow_calls += 1
        await asyncio.sleep(5)
        return await super().execute(arguments, context)


class SlowRead(ReadNote):
    name = "slow_read"

    async def execute(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        World.slow_calls += 1
        await asyncio.sleep(5)
        return await super().execute(arguments, context)


class Script:
    supports_tools = True
    supports_vision = False
    name = model = "script"

    def __init__(self, *turns: Any) -> None:
        self._turns = list(turns)
        self.calls = 0

    async def complete(self, messages: list[Message], tools: Any = None) -> LLMResponse:
        self.calls += 1
        turn = self._turns[min(self.calls - 1, len(self._turns) - 1)]
        if isinstance(turn, str):
            return LLMResponse(text=turn)
        name, args = turn
        return LLMResponse(
            text="", tool_calls=(ToolCall(id=f"c{self.calls}", name=name, arguments=args),)
        )


def _executor(registry: ToolRegistry, settings: Settings, audit: AuditLog) -> ToolExecutor:
    policy = PermissionPolicy(settings.permissions)
    broker = PermissionBroker(policy, QueuedApprover([]), audit, None)
    return ToolExecutor(registry, broker, policy, audit, None, timeout_s=0.3)


async def run(settings: Settings, tmp_path: Path, task: Task, model: Script, *,
              tools: list[Tool], recoveries: int = 0, replans: int = 0) -> Task:
    registry = ToolRegistry()
    registry.register_all(tools)
    audit = AuditLog(store=None, jsonl_path=tmp_path / "audit.jsonl")
    runner = unscoped_runner(
        model,
        _executor(registry, settings, audit),
        verify_steps=True,
        risky_tools=frozenset(),
        tool_verification={t.name: ToolVerification.of(t) for t in registry.all()},
        audit=audit,
        max_seconds=60.0,
        step_iterations=3,
        max_recovery_attempts=recoveries,
        max_replans=replans,
    )
    await runner.run(task, ToolContext(session_id="t", settings=settings), registry.schemas())
    return task


def said(task: Task) -> str:
    return task.final_answer or task.failure_reason


def proposal(objective: str, *tools: str) -> str:
    return json.dumps({"objective": objective, "tools": list(tools)})


def revision(*steps: tuple[str, str, tuple[str, ...]]) -> str:
    return json.dumps({"why": "re-plan", "steps": [
        {"id": sid, "objective": objective, "tools": list(tools), "depends_on": []}
        for sid, objective, tools in steps
    ]})


# =============================================================================================
# 1. A failed read is repaired only by a read that worked
# =============================================================================================


def read_plan() -> Task:
    task = Task(objective="tell me what the note says")
    task.steps = [
        Step("s0", "list what is there", expected_tools=("read_note",)),
        Step("s1", "read the note", expected_tools=("read_note",)),
    ]
    return task


async def test_1_a_failed_read_is_not_repaired_by_a_recovery_that_only_talked(
    settings: Settings, tmp_path: Path
) -> None:
    World.fail_read_call = 2
    model = Script(
        ("read_note", {"path": "index"}), "listed",
        ("read_note", {"path": TARGET}), "it could not be read",
        proposal("explain to the user that the note is unavailable"),
        "The note is unavailable right now.",
        "The note says hello.",  # the model's summary invents an answer
    )

    task = await run(settings, tmp_path, read_plan(), model, tools=[ReadNote()], recoveries=1)

    (recovery,) = [s for s in task.steps if s.recovers]
    assert recovery.status is StepStatus.DONE and recovery.tools_called == []
    assert task.status is TaskStatus.INCONCLUSIVE, said(task)
    assert said(task).startswith("Not complete: step [s1] failed")


async def test_1b_a_failed_read_is_still_repaired_by_a_recovery_that_read_it(
    settings: Settings, tmp_path: Path
) -> None:
    World.fail_read_call = 2
    model = Script(
        ("read_note", {"path": "index"}), "listed",
        ("read_note", {"path": TARGET}), "it could not be read",
        proposal("read it again", "read_note"),
        ("read_note", {"path": TARGET}), "it says hello",
        "The note says hello.",
    )

    task = await run(settings, tmp_path, read_plan(), model, tools=[ReadNote()], recoveries=1)

    assert task.status is TaskStatus.COMPLETE, said(task)


# =============================================================================================
# 2. A revision may not drop planned changes without planning one
# =============================================================================================


def brief_then_answer() -> Task:
    task = Task(objective=f"read the brief and write the answer to {TARGET}")
    task.steps = [
        Step("s0", "list what is there", expected_tools=("read_note",)),
        Step("s1", "read the brief", expected_tools=("read_note",)),
        Step("s2", f"write the answer to {TARGET}", expected_tools=("write_note",),
             depends_on=("s1",)),
    ]
    return task


async def test_2_a_revision_that_would_drop_the_write_for_a_conversation_is_refused(
    settings: Settings, tmp_path: Path
) -> None:
    World.fail_read_call = 2
    model = Script(
        ("read_note", {"path": "index"}), "listed",
        ("read_note", {"path": "brief"}), "the brief could not be read",
        revision(("r1", "tell the user the brief is unavailable", ())),
        "The brief is unavailable.",
        "Done.",
    )

    task = await run(settings, tmp_path, brief_then_answer(), model,
                     tools=[ReadNote(), WriteNote()], replans=1)

    assert [r.accepted for r in task.revisions] == [False]
    assert "would drop planned changes (s2)" in task.revisions[0].rejection
    s2 = task.step("s2")
    assert s2 is not None and s2.status is StepStatus.SKIPPED, "the write is still on the record"
    assert World.written == []
    assert task.status is TaskStatus.INCONCLUSIVE, said(task)


async def test_2b_a_revision_that_re_plans_the_write_is_accepted_and_can_complete(
    settings: Settings, tmp_path: Path
) -> None:
    World.fail_read_call = 2
    model = Script(
        ("read_note", {"path": "index"}), "listed",
        ("read_note", {"path": "brief"}), "the brief could not be read",
        revision(("r1", "read the backup copy of the brief", ("read_note",)),
                 ("r2", f"write the answer to {TARGET}", ("write_note",))),
        ("read_note", {"path": "brief-copy"}), "read the copy",
        ("write_note", {"path": TARGET}), "wrote the answer",
        "The answer is written.",
    )

    task = await run(settings, tmp_path, brief_then_answer(), model,
                     tools=[ReadNote(), WriteNote()], replans=1)

    assert [r.accepted for r in task.revisions] == [True]
    assert World.written == [TARGET]
    assert task.status is TaskStatus.COMPLETE, said(task)


async def test_2c_a_revision_may_still_drop_steps_that_only_read(
    settings: Settings, tmp_path: Path
) -> None:
    task = Task(objective="look things up")
    task.steps = [
        Step("s0", "list what is there", expected_tools=("read_note",)),
        Step("s1", "read the brief", expected_tools=("read_note",)),
        Step("s2", "read the appendix the brief points to", expected_tools=("read_note",),
             depends_on=("s1",)),
    ]
    World.fail_read_call = 2
    model = Script(
        ("read_note", {"path": "index"}), "listed",
        ("read_note", {"path": "brief"}), "could not be read",
        revision(("r1", "read the appendix directly", ("read_note",))),
        ("read_note", {"path": "appendix"}), "read it",
        "Here is the appendix.",
    )

    await run(settings, tmp_path, task, model, tools=[ReadNote()], replans=1)

    assert [r.accepted for r in task.revisions] == [True]


# =============================================================================================
# 3. When a failing configured check is a finding, and when it is a failed step
# =============================================================================================


@pytest.fixture
def cmd_settings(settings: Settings, tmp_path: Path) -> Settings:
    work = tmp_path / "work"
    work.mkdir()
    settings.filesystem.roots = {"project": work, "work": work}
    settings.filesystem.include_project_root = False
    settings.commands.tasks = {
        "tests": TaskRule(command=["python", "-c", "import sys; sys.exit(1)"], check=True),
        "tests_pass": TaskRule(command=["python", "-c", "pass"], check=True),
        "build": TaskRule(command=["python", "-c", "pass"]),
    }
    return settings


def plan(*steps: tuple[str, str, str]) -> Task:
    task = Task(objective="do the work")
    task.steps = [Step(sid, objective, expected_tools=(tool,)) for sid, objective, tool in steps]
    return task


async def test_3_a_check_that_fails_after_a_change_is_a_failed_step_not_a_finding(
    cmd_settings: Settings, tmp_path: Path
) -> None:
    task = plan(("s1", "fix the code", "write_note"), ("s2", "run the tests", "run_task"))
    model = Script(
        ("write_note", {"path": TARGET}), "fixed it",
        ("run_task", {"task": "tests"}), "one test still fails",
        "I fixed the code; one test still fails.",
    )

    await run(cmd_settings, tmp_path, task, model, tools=[WriteNote(), RunTaskTool()])

    assert task.steps[1].status is StepStatus.FAILED
    assert task.status is TaskStatus.INCONCLUSIVE, said(task)
    assert said(task).startswith("Not complete: step [s2] failed")


async def test_3b_a_check_that_fails_after_a_build_is_a_failed_step_too(
    cmd_settings: Settings, tmp_path: Path
) -> None:
    """A non-check command that succeeded (a build) is a change; the tests then judge it."""
    task = plan(("s1", "build", "run_task"), ("s2", "run the tests", "run_task"))
    model = Script(
        ("run_task", {"task": "build"}), "built",
        ("run_task", {"task": "tests"}), "one test fails",
        "Built; one test fails.",
    )

    await run(cmd_settings, tmp_path, task, model, tools=[RunTaskTool()])

    assert task.status is TaskStatus.INCONCLUSIVE, said(task)


async def test_3c_a_check_that_fails_first_is_still_the_finding_the_rest_of_the_plan_uses(
    cmd_settings: Settings, tmp_path: Path
) -> None:
    """'Run the tests, then patch what fails': the failure is the input, not a verdict."""
    task = plan(("s1", "run the tests", "run_task"), ("s2", "patch what failed", "write_note"))
    model = Script(
        ("run_task", {"task": "tests"}), "one test fails",
        ("write_note", {"path": TARGET}), "patched",
        "One test failed; I patched it.",
    )

    await run(cmd_settings, tmp_path, task, model, tools=[WriteNote(), RunTaskTool()])

    assert task.status is TaskStatus.COMPLETE, said(task)
    assert "the 'tests' check ran and reported failure (exit code 1)" in task.final_answer


async def test_3d_a_change_proven_by_the_users_own_passing_check_completes_without_a_note(
    cmd_settings: Settings, tmp_path: Path
) -> None:
    """The positive counterpart. A passing `run_task` cannot verify itself (it names no target),
    so without a criterion such a task was already INCONCLUSIVE before this review; with the
    user's own "make sure the tests pass" it completes -- and there is no failed check to note."""
    from jarvis.core.tasks.criteria import criteria_for_request

    cmd_settings.commands.tasks["tests"] = TaskRule(command=["python", "-c", "pass"], check=True)
    request = "fix the code and make sure the tests pass"
    task = plan(("s1", "fix the code", "write_note"), ("s2", "run the tests", "run_task"))
    task.objective, task.criteria = request, criteria_for_request(request)
    model = Script(
        ("write_note", {"path": TARGET}), "fixed it",
        ("run_task", {"task": "tests"}), "all pass",
        "Fixed; all tests pass.",
    )

    await run(cmd_settings, tmp_path, task, model, tools=[WriteNote(), RunTaskTool()])

    assert task.criteria and task.criteria[0].satisfied
    assert task.status is TaskStatus.COMPLETE, said(task)
    assert task.final_answer == "Fixed; all tests pass."


# =============================================================================================
# 4. A consequential call that timed out: outcome unknown, never retried
# =============================================================================================


async def test_4_a_timed_out_write_is_unknown_not_failed_and_is_never_retried(
    settings: Settings, tmp_path: Path
) -> None:
    task = plan(("s0", "look first", "read_note"), ("s1", "save the note", "slow_write"))
    model = Script(
        ("read_note", {"path": "index"}), "looked",
        ("slow_write", {"path": TARGET}), "it did not answer",
        proposal("save it again", "slow_write"),  # offered, and must never be asked for
        ("slow_write", {"path": TARGET}), "saved",
        "Saved.",
    )

    await run(settings, tmp_path, task, model, tools=[ReadNote(), SlowWrite()], recoveries=2)

    s1 = task.step("s1")
    assert s1 is not None and (s1.status, s1.outcome) == (StepStatus.FAILED, Outcome.TIMED_OUT)
    assert World.slow_calls == 1, "the action whose outcome is unknown was attempted again"
    assert task.recoveries == [] or not task.recoveries[0].accepted
    assert task.status is TaskStatus.INCONCLUSIVE
    text = said(task)
    assert "whether it took effect is unknown" in text
    assert "step [s1] failed" not in text


async def test_4b_a_timed_out_write_is_not_re_planned_by_a_revision(
    settings: Settings, tmp_path: Path
) -> None:
    task = Task(objective="save and report")
    task.steps = [
        Step("s0", "look first", expected_tools=("read_note",)),
        Step("s1", "save the note", expected_tools=("slow_write",)),
        Step("s2", "report it", expected_tools=("read_note",), depends_on=("s1",)),
    ]
    model = Script(
        ("read_note", {"path": "index"}), "looked",
        ("slow_write", {"path": TARGET}), "no answer",
        revision(("r1", "save it again", ("slow_write",))),
        ("slow_write", {"path": TARGET}), "saved",
        "Saved.",
    )

    await run(settings, tmp_path, task, model, tools=[ReadNote(), SlowWrite()], replans=1)

    assert task.revisions == [], "no revision may even be proposed over an unknown outcome"
    assert World.slow_calls == 1
    assert task.status is TaskStatus.INCONCLUSIVE


async def test_4c_a_timed_out_read_is_still_an_ordinary_retriable_error(
    settings: Settings, tmp_path: Path
) -> None:
    """A read changed nothing, so trying it again is harmless and recovery is still offered."""
    task = plan(("s0", "look first", "read_note"), ("s1", "read the slow note", "slow_read"))
    model = Script(
        ("read_note", {"path": "index"}), "looked",
        ("slow_read", {"path": TARGET}), "no answer",
        proposal("read it from the fast store", "read_note"),
        ("read_note", {"path": TARGET}), "read it",
        "Here it is.",
    )

    await run(settings, tmp_path, task, model, tools=[ReadNote(), SlowRead()], recoveries=1)

    s1 = task.step("s1")
    assert s1 is not None and s1.outcome is Outcome.TOOL_ERROR
    assert task.recoveries and task.recoveries[0].accepted
    assert task.status is TaskStatus.COMPLETE, said(task)


async def test_4d_a_later_error_in_the_same_step_does_not_wash_out_the_timeout(
    settings: Settings, tmp_path: Path
) -> None:
    class Failing(WriteNote):
        name = "write_note"

        async def execute(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
            return ToolResult.failure("the disk is full")

    task = plan(("s0", "look", "read_note"), ("s1", "save it two ways", "slow_write"))
    model = Script(
        ("read_note", {"path": "index"}), "looked",
        ("slow_write", {"path": TARGET}), ("write_note", {"path": TARGET}), "neither worked",
        proposal("save it again", "write_note"),
        "Saved.",
    )

    await run(settings, tmp_path, task, model, tools=[ReadNote(), SlowWrite(), Failing()],
              recoveries=1)

    s1 = task.step("s1")
    assert s1 is not None and s1.outcome is Outcome.TIMED_OUT
    assert task.recoveries == [] or not task.recoveries[0].accepted


async def test_4e_the_executor_reports_a_timeout_structurally_and_without_claiming_failure(
    settings: Settings, tmp_path: Path
) -> None:
    registry = ToolRegistry()
    registry.register(SlowWrite())
    audit = AuditLog(store=None, jsonl_path=tmp_path / "audit.jsonl")

    result = await _executor(registry, settings, audit).execute(
        ToolCall(id="1", name="slow_write", arguments={"path": TARGET}),
        ToolContext(session_id="t", settings=settings),
    )

    assert not result.ok and result.data == {"executor_timeout": True}
    assert "Whether it took effect is unknown" in result.content
    assert "was cancelled" not in result.content
    assert result.approval, "a timed-out call passed the gate and ran"


async def test_3e_a_check_that_fails_and_is_patched_within_one_step_is_still_a_finding(
    cmd_settings: Settings, tmp_path: Path
) -> None:
    """Order inside a step counts too: the patch came *after* the failing check."""
    task = plan(("s1", "run the tests and patch what fails", "run_task"))
    model = Script(
        ("run_task", {"task": "tests"}), ("write_note", {"path": TARGET}), "patched it",
        "One test failed; I patched it.",
    )

    await run(cmd_settings, tmp_path, task, model, tools=[WriteNote(), RunTaskTool()])

    assert task.steps[0].status is StepStatus.FAILED, "the step's only failure is the check"
    assert task.status is TaskStatus.COMPLETE, said(task)


def test_3f_a_passing_check_is_not_a_change_so_a_later_failing_check_is_a_finding() -> None:
    """Hand-built on purpose: through the runner a passing `run_task` step cannot verify itself
    and ends a criterion-less task first (pre-existing). Here only `_changed_before` decides."""
    from jarvis.core.tasks.completion import blocks_completion
    from jarvis.core.tasks.evidence import EvidenceGrade, StateFact
    from jarvis.core.tasks.state import EvidenceItem, VerificationState

    check = StateFact(tool="run_task", key="check", value="true")
    passing = Step("s1", "run the quick checks", status=StepStatus.DONE, outcome=Outcome.OK)
    passing.verification = VerificationState.VERIFIED
    passing.evidence = [EvidenceItem(
        tool="run_task", ok=True, signal="exit 0", changes_state=True,
        facts=(StateFact(tool="run_task", key="exit_code", value="0"), check),
        grade=EvidenceGrade.STRUCTURED,
    )]
    failing = Step("s2", "run the tests", status=StepStatus.FAILED, outcome=Outcome.TOOL_ERROR)
    failing.verification = VerificationState.FAILED
    failing.evidence = [EvidenceItem(
        tool="run_task", ok=False, signal="exit 1", changes_state=True,
        facts=(StateFact(tool="run_task", key="exit_code", value="1"), check),
        grade=EvidenceGrade.OBSERVATION,
    )]
    task = Task(objective="run the checks")
    task.steps = [passing, failing]
    task.status = TaskStatus.EXECUTING

    assert blocks_completion(task) == ""

    # The same, with a real change (a passing *non-check* command) first: no longer a finding.
    passing.evidence[0] = EvidenceItem(
        tool="run_task", ok=True, signal="exit 0", changes_state=True,
        facts=(StateFact(tool="run_task", key="exit_code", value="0"),),
        grade=EvidenceGrade.STRUCTURED,
    )
    assert "step [s2] failed" in blocks_completion(task)
