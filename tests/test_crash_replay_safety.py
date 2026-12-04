"""F-2: a consequential action that may have run is never silently run again.

    .venv\\Scripts\\python.exe -m pytest tests/test_crash_replay_safety.py -q

Phase 8B claimed "consequential in-flight steps are never repeated". The final audit
found the claim narrower than the sentence, in two independent ways:

1. **The record came after the act.** `step.tools_called` was appended *after*
   ``executor.execute`` returned, so a process that died in between left a step whose
   record said it had called nothing -- identical, on disk, to a step that never ran --
   and a resume re-ran it. A file already deleted, a command already executed.

2. **The guard read the wrong risk.** It asked whether a called tool's *class-level*
   risk was CONFIRM-or-above. Nine state-changing tools are below that line, and four of
   them (`browser_click`, `browser_press`, `run_command`, `manage_process`) reach CONFIRM
   only through `risk_for` escalation -- which is exactly the path on which a human was
   asked and said yes. So the single most dangerous case, "the user approved a Submit
   click and the process died", was outside the guard.

The model of a crash used throughout is the honest one: **a process that dies is a
process whose later writes never reach the disk.** `DyingStore` accepts a fixed number
of saves and silently drops the rest, then the test opens a *new* `TaskStore` on the same
file, hands it to a *new* `TaskRunner`, and asks what that runner does -- which is what a
restart actually is. One test goes further and uses a genuinely separate interpreter.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any, ClassVar

import pytest

from jarvis.config.settings import Settings
from jarvis.core.audit.log import AuditLog
from jarvis.core.tasks.runner import TaskRunner
from jarvis.core.tasks.state import Step, StepStatus, Task, TaskStatus
from jarvis.core.tasks.store import TaskStore
from jarvis.memory.store import MemoryStore
from jarvis.providers.llm.protocol import LLMResponse, Message
from jarvis.tools.base import Tool, ToolCall, ToolContext, ToolResult
from jarvis.tools.builtin import builtin_tools
from jarvis.tools.registry import ToolRegistry
from tests.conftest import make_executor

# --- the crash model ------------------------------------------------------------


class DyingStore:
    """A `TaskStore` that stops writing the moment `die_after` first holds.

    That is what process death looks like from the database's point of view: the writes
    that had already committed are there, and nothing after them ever arrives. Naming
    the moment with a predicate rather than a save count means a test says *where* the
    process died -- "right after the executor returned" -- instead of counting commits
    and hoping the count still matches after some later edit adds one.
    """

    def __init__(self, inner: TaskStore, die_after: Any) -> None:
        self._inner = inner
        self._die_after = die_after
        self._dead = False
        self.dropped = 0

    def save(self, task: Task) -> None:
        if self._dead:
            self.dropped += 1
            return
        self._inner.save(task)
        if self._die_after(task):
            self._dead = True

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def after_the_side_effect(task: Task) -> bool:
    """Injection point A: a call is on disk as in-flight, so the tool is about to run.

    The next thing to reach the store would be its result. Dying here is the window the
    whole finding is about.
    """
    return any(step.pending_call for step in task.steps)


def after_the_result(task: Task) -> bool:
    """Injection point B: the call and its result are committed, verification is not."""
    return any(step.tools_called and not step.pending_call for step in task.steps)


# --- doubles ---------------------------------------------------------------------


class DeletingTool(Tool):
    """Really removes a file, so "did it replay?" is a question about the filesystem."""

    name = "wipe_file"
    description = "Delete a file."
    risk = __import__(
        "jarvis.core.permissions.risk", fromlist=["RiskLevel"]
    ).RiskLevel.CONFIRM
    changes_state = True
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {"path": {"type": "string"}},
        "required": ["path"],
        "additionalProperties": False,
    }

    def __init__(self) -> None:
        self.calls = 0

    async def execute(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        self.calls += 1
        Path(arguments["path"]).unlink(missing_ok=True)
        return ToolResult.success("deleted")


class ReadingTool(Tool):
    """Read-only. Must stay retryable, or a resume becomes useless rather than safe."""

    name = "peek_file"
    description = "Read a file."
    # Explicit, because `Tool.risk` defaults to CONFIRM -- a fail-safe default that would
    # otherwise put this tool inside the guard and make the test assert the opposite of
    # what it is named for.
    risk = __import__(
        "jarvis.core.permissions.risk", fromlist=["RiskLevel"]
    ).RiskLevel.SAFE
    reads_state = True
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {"path": {"type": "string"}},
        "required": ["path"],
        "additionalProperties": False,
    }

    def __init__(self) -> None:
        self.calls = 0

    async def execute(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        self.calls += 1
        return ToolResult.success("contents")


class StepLLM:
    """Calls the named tool once, then answers."""

    supports_tools = True
    supports_vision = False
    name = model = "step"

    def __init__(self, tool: str, arguments: dict[str, Any]) -> None:
        self._tool = tool
        self._args = arguments
        self._turn = 0

    async def complete(self, messages: list[Message], tools: Any = None) -> LLMResponse:
        system = messages[0].content if messages else ""
        if "Summarise what the task" in system:
            return LLMResponse(text="Done.")
        if "recovery component" in system or "checking whether a step" in system:
            return LLMResponse(text="Nothing further.")
        self._turn += 1
        if self._turn == 1:
            return LLMResponse(
                text="",
                tool_calls=(ToolCall(id="c1", name=self._tool, arguments=self._args),),
            )
        return LLMResponse(text="did it")


# --- wiring ----------------------------------------------------------------------


@pytest.fixture
def db(tmp_path: Path) -> MemoryStore:
    return MemoryStore(tmp_path / "tasks.db")


def runner_for(
    tools: list[Tool],
    settings: Settings,
    store: Any,
    llm: Any,
    *,
    answers: list[bool] | None = None,
) -> tuple[TaskRunner, ToolRegistry]:
    """Production wiring, with only the approver and the store swapped."""
    from jarvis.core.tasks.service import _risky_tool_names
    from jarvis.tools.registry import ToolRegistry as R

    registry = R()
    registry.register_all(tools)
    audit = AuditLog(store=None, jsonl_path=None)
    executor = make_executor(registry, audit, settings, answers=answers or [True] * 4)
    verification = {
        t.name: __import__(
            "jarvis.core.tasks.evidence", fromlist=["ToolVerification"]
        ).ToolVerification(
            changes_state=getattr(t, "changes_state", False),
            reads_state=getattr(t, "reads_state", False),
        )
        for t in tools
    }
    capabilities = {t.name: t.capability for t in tools if getattr(t, "capability", None)}
    runner = TaskRunner(
        llm,
        executor,
        risky_tools=_risky_tool_names(registry),
        contract_enforcement=__import__(
            "jarvis.core.tasks.contract", fromlist=["Enforcement"]
        ).Enforcement.UNSCOPED,
        tool_capabilities=capabilities,
        tool_write_paths={},
        tool_verification=verification,
        store=store,
        verify_steps=False,
    )
    return runner, registry


def one_step_task(tool: str) -> Task:
    task = Task(objective="do the thing", session_id="s1")
    task.steps = [Step(step_id="s1", objective="do it", expected_tools=(tool,))]
    return task


# --- the crash window itself -------------------------------------------------------


async def test_a_crash_between_the_side_effect_and_the_record_is_still_visible(
    db: MemoryStore, settings: Settings, tmp_path: Path
) -> None:
    """Injection point A: the tool acted, and nothing after it reached disk.

    Before F-2 this left `tools_called == []`, which a resume read as "never started".
    """
    victim = tmp_path / "victim.txt"
    victim.write_text("important")
    store = TaskStore(db)
    tool = DeletingTool()
    dying = DyingStore(store, after_the_side_effect)
    runner, _ = runner_for(
        [tool], settings, dying, StepLLM("wipe_file", {"path": str(victim)})
    )
    task = one_step_task("wipe_file")

    await runner.run(task, ToolContext(session_id="s1", settings=settings), None)

    assert tool.calls == 1
    assert not victim.exists(), "the side effect really happened"
    assert dying.dropped > 0, "this test is only meaningful if writes were lost"

    reloaded = TaskStore(db).get_task(task.task_id)
    assert reloaded is not None
    step = reloaded.steps[0]
    assert step.tools_called == [], "the record of the call was lost, as designed"
    assert step.pending_call == "wipe_file", (
        "but the *intent* survived -- this is the whole fix"
    )


async def test_a_resume_does_not_repeat_an_action_lost_in_the_crash_window(
    db: MemoryStore, settings: Settings, tmp_path: Path
) -> None:
    victim = tmp_path / "victim.txt"
    victim.write_text("important")
    tool = DeletingTool()
    dying = DyingStore(TaskStore(db), after_the_side_effect)
    runner, _ = runner_for(
        [tool], settings, dying, StepLLM("wipe_file", {"path": str(victim)})
    )
    task = one_step_task("wipe_file")
    await runner.run(task, ToolContext(session_id="s1", settings=settings), None)
    assert tool.calls == 1

    # A fresh process: new store, new runner, new tool instance.
    fresh_tool = DeletingTool()
    fresh_store = TaskStore(db)
    resumed_task = fresh_store.get_task(task.task_id)
    assert resumed_task is not None
    fresh_runner, _ = runner_for(
        [fresh_tool], settings, fresh_store, StepLLM("wipe_file", {"path": str(victim)})
    )

    out = await fresh_runner.run(
        resumed_task, ToolContext(session_id="s1", settings=settings), None, resuming=True
    )

    assert fresh_tool.calls == 0, "the deletion must not be attempted a second time"
    assert out.status is TaskStatus.INCONCLUSIVE
    assert "wipe_file" in out.steps[0].error
    assert "will not repeat it" in out.steps[0].error


async def test_a_read_only_step_lost_in_the_crash_window_still_retries(
    db: MemoryStore, settings: Settings, tmp_path: Path
) -> None:
    """Safety must not cost usefulness: a read has nothing to undo, so it re-runs."""
    tool = ReadingTool()
    dying = DyingStore(TaskStore(db), after_the_side_effect)
    runner, _ = runner_for(
        [tool], settings, dying, StepLLM("peek_file", {"path": "x"})
    )
    task = one_step_task("peek_file")
    await runner.run(task, ToolContext(session_id="s1", settings=settings), None)

    fresh_tool = ReadingTool()
    fresh_store = TaskStore(db)
    resumed = fresh_store.get_task(task.task_id)
    assert resumed is not None
    assert resumed.steps[0].pending_call == "peek_file"
    fresh_runner, _ = runner_for(
        [fresh_tool], settings, fresh_store, StepLLM("peek_file", {"path": "x"})
    )

    out = await fresh_runner.run(
        resumed, ToolContext(session_id="s1", settings=settings), None, resuming=True
    )

    assert fresh_tool.calls == 1, "a read is idempotent and must stay retryable"
    assert out.status is not TaskStatus.INCONCLUSIVE


# --- the escalation case: approval consumed by attempt 1 ---------------------------


@pytest.mark.parametrize(
    "tool_name",
    ["browser_click", "browser_press", "run_command", "run_task", "manage_process"],
)
def test_tools_that_escalate_are_inside_the_guard(tool_name: str) -> None:
    """The four tools whose class risk is below CONFIRM but whose *effective* risk can
    reach it through `risk_for`. Escalation is what makes a human approve the call, so
    these are precisely the ones a replay must never touch -- and the old class-risk test
    excluded every one of them.
    """
    registry = ToolRegistry()
    registry.register_all(builtin_tools(include_memory=True))
    from jarvis.core.permissions.risk import CONFIRMATION_THRESHOLD
    from jarvis.core.tasks.service import _risky_tool_names, _tool_verification

    tool = registry.get(tool_name)
    assert int(tool.risk) < int(CONFIRMATION_THRESHOLD), (
        "this test is about tools the old class-level check let through"
    )

    runner = TaskRunner(
        object(),  # type: ignore[arg-type]
        object(),  # type: ignore[arg-type]
        risky_tools=_risky_tool_names(registry),
        contract_enforcement=__import__(
            "jarvis.core.tasks.contract", fromlist=["Enforcement"]
        ).Enforcement.UNSCOPED,
        tool_verification=_tool_verification(registry),
    )
    step = Step(step_id="s1", objective="x", tools_called=[tool_name])
    assert runner._may_have_changed_something(step), (
        f"{tool_name} must be treated as potentially consequential"
    )


@pytest.mark.parametrize("tool_name", ["browser_fill", "browser_select"])
def test_low_risk_state_changers_are_inside_the_guard(tool_name: str) -> None:
    registry = ToolRegistry()
    registry.register_all(builtin_tools(include_memory=True))
    from jarvis.core.tasks.service import _risky_tool_names, _tool_verification

    runner = TaskRunner(
        object(),  # type: ignore[arg-type]
        object(),  # type: ignore[arg-type]
        risky_tools=_risky_tool_names(registry),
        contract_enforcement=__import__(
            "jarvis.core.tasks.contract", fromlist=["Enforcement"]
        ).Enforcement.UNSCOPED,
        tool_verification=_tool_verification(registry),
    )
    step = Step(step_id="s1", objective="x", tools_called=[tool_name])
    assert runner._may_have_changed_something(step)


def test_every_state_changing_tool_in_the_registry_is_inside_the_guard() -> None:
    """The structural version: no tool that declares `changes_state` may be replayable.

    Written against the registry rather than a list, so a state-changing tool added in a
    later phase is covered the day it is registered instead of the day someone remembers
    to extend a test.
    """
    registry = ToolRegistry()
    registry.register_all(builtin_tools(include_memory=True))
    from jarvis.core.tasks.service import _risky_tool_names, _tool_verification

    runner = TaskRunner(
        object(),  # type: ignore[arg-type]
        object(),  # type: ignore[arg-type]
        risky_tools=_risky_tool_names(registry),
        contract_enforcement=__import__(
            "jarvis.core.tasks.contract", fromlist=["Enforcement"]
        ).Enforcement.UNSCOPED,
        tool_verification=_tool_verification(registry),
    )
    changers = [
        name for name in registry.names() if getattr(registry.get(name), "changes_state", False)
    ]
    assert changers, "the registry must contain state-changing tools for this to mean anything"
    unguarded = [
        name
        for name in changers
        if not runner._may_have_changed_something(
            Step(step_id="s", objective="x", tools_called=[name])
        )
    ]
    assert unguarded == [], f"replayable state-changing tools: {unguarded}"


def test_a_read_only_tool_is_not_dragged_into_the_guard() -> None:
    registry = ToolRegistry()
    registry.register_all(builtin_tools(include_memory=True))
    from jarvis.core.tasks.service import _risky_tool_names, _tool_verification

    runner = TaskRunner(
        object(),  # type: ignore[arg-type]
        object(),  # type: ignore[arg-type]
        risky_tools=_risky_tool_names(registry),
        contract_enforcement=__import__(
            "jarvis.core.tasks.contract", fromlist=["Enforcement"]
        ).Enforcement.UNSCOPED,
        tool_verification=_tool_verification(registry),
    )
    step = Step(step_id="s1", objective="x", tools_called=["read_file"])
    assert not runner._may_have_changed_something(step)


# --- the other injection points ------------------------------------------------------


async def test_death_after_the_result_but_before_verification_does_not_replay(
    db: MemoryStore, settings: Settings, tmp_path: Path
) -> None:
    """Injection point B: the call and its result are on disk, verification is not."""
    victim = tmp_path / "v.txt"
    victim.write_text("x")
    tool = DeletingTool()
    dying = DyingStore(TaskStore(db), after_the_result)
    runner, _ = runner_for(
        [tool], settings, dying, StepLLM("wipe_file", {"path": str(victim)})
    )
    task = one_step_task("wipe_file")
    await runner.run(task, ToolContext(session_id="s1", settings=settings), None)

    fresh_tool = DeletingTool()
    fresh_store = TaskStore(db)
    resumed = fresh_store.get_task(task.task_id)
    assert resumed is not None
    fresh_runner, _ = runner_for(
        [fresh_tool], settings, fresh_store, StepLLM("wipe_file", {"path": str(victim)})
    )
    await fresh_runner.run(
        resumed, ToolContext(session_id="s1", settings=settings), None, resuming=True
    )

    assert fresh_tool.calls == 0


def test_an_interrupted_step_with_only_a_pending_call_is_never_reset() -> None:
    """Injection point A, at the unit the resume decision is actually made in.

    The state on disk is the hardest one: nothing in `tools_called`, no evidence, and a
    single `pending_call`. Before F-2 that state did not exist and the step was reset.
    """
    registry = ToolRegistry()
    registry.register_all(builtin_tools(include_memory=True))
    from jarvis.core.tasks.service import _risky_tool_names, _tool_verification

    runner = TaskRunner(
        object(),  # type: ignore[arg-type]
        object(),  # type: ignore[arg-type]
        risky_tools=_risky_tool_names(registry),
        contract_enforcement=__import__(
            "jarvis.core.tasks.contract", fromlist=["Enforcement"]
        ).Enforcement.UNSCOPED,
        tool_verification=_tool_verification(registry),
    )
    task = Task(objective="x")
    step = Step(
        step_id="s1",
        objective="delete it",
        status=StepStatus.INTERRUPTED,
        pending_call="delete_file",
    )
    task.steps = [step]

    runner._prepare_resume(task)

    assert step.status is not StepStatus.PENDING, "must not become runnable again"
    assert task.status is TaskStatus.INCONCLUSIVE
    assert "delete_file" in step.error


def test_the_in_flight_marker_is_cleared_once_resolved() -> None:
    """It describes one attempt. Left set, it would make every later resume refuse."""
    registry = ToolRegistry()
    registry.register_all(builtin_tools(include_memory=True))
    from jarvis.core.tasks.service import _risky_tool_names, _tool_verification

    runner = TaskRunner(
        object(),  # type: ignore[arg-type]
        object(),  # type: ignore[arg-type]
        risky_tools=_risky_tool_names(registry),
        contract_enforcement=__import__(
            "jarvis.core.tasks.contract", fromlist=["Enforcement"]
        ).Enforcement.UNSCOPED,
        tool_verification=_tool_verification(registry),
    )
    for pending, expect_reset in (("read_file", True), ("delete_file", False)):
        task = Task(objective="x")
        step = Step(
            step_id="s1", objective="o", status=StepStatus.INTERRUPTED, pending_call=pending
        )
        task.steps = [step]
        runner._prepare_resume(task)
        assert step.pending_call == ""
        assert (step.status is StepStatus.PENDING) is expect_reset


# --- persistence and a genuinely separate process ---------------------------------


def test_the_marker_survives_a_round_trip_through_sqlite(db: MemoryStore) -> None:
    store = TaskStore(db)
    task = Task(objective="x", session_id="s")
    task.steps = [
        Step(step_id="s1", objective="o", status=StepStatus.RUNNING, pending_call="delete_file")
    ]
    store.save(task)

    back = TaskStore(db).get_task(task.task_id)

    assert back is not None
    assert back.steps[0].pending_call == "delete_file"
    assert back.steps[0].status is StepStatus.INTERRUPTED, (
        "a RUNNING row means the process ended mid-step"
    )


def test_a_genuinely_fresh_interpreter_refuses_to_replay(tmp_path: Path) -> None:
    """The same conclusion, reached by a second Python process reading the same file.

    Everything above runs in one interpreter with objects it built itself. This one
    writes the database, exits, and starts `python` again -- so the resume decision is
    made from bytes on disk and nothing else.
    """
    db_path = tmp_path / "restart.db"
    write = f"""
import sys
sys.path.insert(0, {str(Path.cwd())!r})
from jarvis.core.tasks.state import Step, StepStatus, Task
from jarvis.core.tasks.store import TaskStore
from jarvis.memory.store import MemoryStore

store = TaskStore(MemoryStore({str(db_path)!r}))
task = Task(objective="delete the archive", session_id="s1")
task.steps = [Step(step_id="s1", objective="delete it", status=StepStatus.RUNNING,
                   pending_call="browser_click")]
store.save(task)
print(task.task_id)
"""
    task_id = subprocess.run(
        [sys.executable, "-c", write], capture_output=True, text=True, check=True
    ).stdout.strip()

    read = f"""
import json, sys
sys.path.insert(0, {str(Path.cwd())!r})
from jarvis.core.tasks.contract import Enforcement
from jarvis.core.tasks.runner import TaskRunner
from jarvis.core.tasks.service import _risky_tool_names, _tool_verification
from jarvis.core.tasks.store import TaskStore
from jarvis.memory.store import MemoryStore
from jarvis.tools.builtin import builtin_tools
from jarvis.tools.registry import ToolRegistry

registry = ToolRegistry()
registry.register_all(builtin_tools(include_memory=True))
runner = TaskRunner(object(), object(), risky_tools=_risky_tool_names(registry),
                    contract_enforcement=Enforcement.UNSCOPED,
                    tool_verification=_tool_verification(registry))
task = TaskStore(MemoryStore({str(db_path)!r})).get_task({task_id!r})
step = task.steps[0]
runner._prepare_resume(task)
print(json.dumps({{"status": step.status.value, "task": task.status.value,
                   "error": step.error}}))
"""
    out = subprocess.run(
        [sys.executable, "-c", read], capture_output=True, text=True, check=True
    )
    verdict = json.loads(out.stdout.strip().splitlines()[-1])

    assert verdict["status"] != "pending", "a fresh process must not make it runnable"
    assert verdict["task"] == "inconclusive"
    assert "browser_click" in verdict["error"]


# --- the marker never carries anything sensitive -------------------------------------


async def test_the_marker_records_a_tool_name_and_nothing_else(
    db: MemoryStore, settings: Settings, tmp_path: Path
) -> None:
    """It is read back by a later process and rendered into an error the user sees, so
    it must never hold arguments -- a path, a recipient, a typed value."""
    victim = tmp_path / "secret-folder" / "private.txt"
    victim.parent.mkdir()
    victim.write_text("x")
    tool = DeletingTool()
    dying = DyingStore(TaskStore(db), after_the_side_effect)
    runner, _ = runner_for(
        [tool], settings, dying, StepLLM("wipe_file", {"path": str(victim)})
    )
    task = one_step_task("wipe_file")
    await runner.run(task, ToolContext(session_id="s1", settings=settings), None)

    step = TaskStore(db).get_task(task.task_id).steps[0]  # type: ignore[union-attr]

    assert step.pending_call == "wipe_file"
    assert "private" not in step.pending_call
    assert "secret-folder" not in step.pending_call
