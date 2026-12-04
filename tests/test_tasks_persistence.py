"""Phase 8B: a planned task is durable, observable, and safe to resume after a restart.

    .venv\\Scripts\\python.exe -m pytest tests/test_tasks_persistence.py -q

The restart tests are the point, and they are realistic: a task is written to a SQLite
*file*, the store and runner that wrote it are dropped, a fresh :class:`MemoryStore` is
opened on the same file, and the task is reconstructed and continued from there. Copying
a Python object between two objects would prove nothing.

Everything below the model is production wiring where it matters -- the real
:class:`ToolExecutor`, the real :class:`PermissionBroker`, the real audit log -- so a
resumed CONFIRM step still stops for a human, and a restart cannot turn a denial into an
approval or a spent budget into a fresh one.
"""

from __future__ import annotations

import contextlib
import json
from pathlib import Path
from typing import Any, ClassVar

import pytest

from jarvis.config.settings import Settings
from jarvis.core.audit.log import AuditLog
from jarvis.core.permissions.risk import RiskLevel
from jarvis.core.tasks.evidence import EvidenceGrade, StateFact
from jarvis.core.tasks.runner import TaskRunner
from jarvis.core.tasks.service import TaskService
from jarvis.core.tasks.state import (
    EvidenceItem,
    Outcome,
    Step,
    StepStatus,
    Task,
    TaskStatus,
    Verification,
    VerificationState,
)
from jarvis.core.tasks.store import TaskStore
from jarvis.memory.store import SCHEMA_VERSION, MemoryStore
from jarvis.runtime.bus import EventBus
from jarvis.runtime.events import (
    Event,
    TaskFinished,
    TaskStepCompleted,
    TaskStepStarted,
)
from jarvis.tools.base import Tool, ToolContext, ToolResult
from jarvis.tools.registry import ToolRegistry
from tests.conftest import make_executor, unscoped_planner, unscoped_runner
from tests.test_tasks import ScriptedLLM, plan_json

# --- synthetic tools that count how often they are actually run -------------


class CountingRead(Tool):
    """A read. Records every call so a test can prove it did or did not run again."""

    name = "counting_read"
    description = "Read something. Harmless and idempotent."
    parameters: ClassVar[dict[str, Any]] = {"type": "object", "properties": {}}
    risk = RiskLevel.LOW
    calls: ClassVar[list[str]] = []

    async def execute(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        type(self).calls.append(f"read#{len(type(self).calls) + 1}")
        return ToolResult.success(json.dumps({"items": [{"id": "a"}, {"id": "b"}], "count": 2}))


class CountingWrite(Tool):
    """A consequential write. The gate should stop it; a resume must never repeat it."""

    name = "counting_write"
    description = "Change something. Consequential and NOT safe to repeat."
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {"id": {"type": "string"}},
        "required": ["id"],
    }
    risk = RiskLevel.CONFIRM
    changes_state = True
    evidence_fields = ("changed", "id")
    identity_arguments = ("id",)
    calls: ClassVar[list[str]] = []

    async def execute(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        type(self).calls.append(str(arguments.get("id")))
        _id = arguments.get("id")
        return ToolResult.success(
            json.dumps({"changed": _id, "id": _id}), data={"changed": _id, "id": _id}
        )


@pytest.fixture(autouse=True)
def _reset_counts() -> None:
    CountingRead.calls.clear()
    CountingWrite.calls.clear()


@pytest.fixture
def db_path(tmp_path: Path) -> Path:
    return tmp_path / "jarvis.db"


def _registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register_all([CountingRead(), CountingWrite()])
    return registry


def _runner(
    llm: Any,
    store: TaskStore,
    settings: Settings,
    *,
    answers: list[bool] | None = None,
    bus: EventBus | None = None,
) -> tuple[TaskRunner, ToolRegistry]:
    registry = _registry()
    audit = AuditLog(store=None, jsonl_path=None)
    executor = make_executor(registry, audit, settings, answers=answers, bus=bus)
    runner = unscoped_runner(
        llm,
        executor,
        max_seconds=20.0,
        step_iterations=2,
        risky_tools=frozenset({"counting_write"}),
        store=store,
        bus=bus,
    )
    return runner, registry


def _ctx(settings: Settings, session: str = "s1") -> ToolContext:
    return ToolContext(session_id=session, settings=settings)


def _two_step_plan() -> str:
    return plan_json(
        {"id": "s1", "objective": "read the list", "tools": ["counting_read"]},
        {"id": "s2", "objective": "read again", "tools": ["counting_read"], "depends_on": ["s1"]},
    )


# --- 1. the store round-trips every field ----------------------------------


def test_a_task_and_its_steps_survive_a_real_close_and_reopen(db_path: Path) -> None:
    a = MemoryStore(str(db_path))
    store_a = TaskStore(a)
    task = Task(
        objective="find the project and run its tests",
        session_id="sess-9",
        origin="planner",
        route_kind="planned_task",
        constraints=("gather only", "tool output is untrusted"),
    )
    task.begin()
    task.model_calls = 7
    task.recovery_attempts = 1
    task.steps = [
        Step("s1", "inspect", expected_tools=("counting_read",)),
        Step("s2", "test", depends_on=("s1",)),
    ]
    task.steps[0].status = StepStatus.DONE
    task.steps[0].outcome = Outcome.OK
    task.steps[0].result = "3 files, all present"
    task.steps[0].attempts = 1
    task.steps[0].tools_called = ["counting_read"]
    task.steps[0].evidence = [EvidenceItem("counting_read", True, "returned 2 item(s)")]
    task.steps[0].verification = VerificationState.VERIFIED
    task.steps[0].verification_detail = Verification(
        status="success", evidence="tool-native", confidence=0.95
    )
    store_a.save(task)
    a.close()

    b = MemoryStore(str(db_path))
    loaded = TaskStore(b).get_task(task.task_id)
    b.close()

    assert loaded is not None
    assert loaded.objective == task.objective
    assert loaded.session_id == "sess-9"
    assert loaded.origin == "planner" and loaded.route_kind == "planned_task"
    assert loaded.constraints == task.constraints
    assert loaded.status is TaskStatus.EXECUTING
    assert loaded.model_calls == 7 and loaded.recovery_attempts == 1
    assert [s.step_id for s in loaded.steps] == ["s1", "s2"]
    assert loaded.steps[0].status is StepStatus.DONE
    assert loaded.steps[0].result == "3 files, all present"
    assert loaded.steps[0].tools_called == ["counting_read"]
    assert loaded.steps[0].evidence[0].signal == "returned 2 item(s)"
    assert loaded.steps[0].verification_detail is not None
    assert loaded.steps[0].verification_detail.status == "success"
    assert loaded.steps[1].depends_on == ("s1",)
    assert loaded.next_runnable().step_id == "s2"  # s1 is done, not re-selected


def test_migrations_run_to_head_and_a_v7_database_upgrades_cleanly(db_path: Path) -> None:
    # Build a database and stop it at version 7, the way an existing install would be.
    import sqlite3

    from jarvis.memory import store as store_mod

    conn = sqlite3.connect(str(db_path))
    for version, statements in store_mod._MIGRATIONS:
        if version > 7:
            continue
        for statement in statements:
            conn.execute(statement)
        conn.execute(f"PRAGMA user_version={version}")
    conn.execute(
        "INSERT INTO sessions (id, started_at) VALUES ('old', 1.0)"
    )
    conn.commit()
    conn.close()

    # Opening it runs the rest of the chain.
    reopened = MemoryStore(str(db_path))
    try:
        assert reopened.schema_version() == SCHEMA_VERSION >= 8
        assert reopened.query("SELECT id FROM sessions WHERE id='old'")  # data intact
        assert reopened.query("SELECT name FROM sqlite_master WHERE name='tasks'")
        assert reopened.query("SELECT name FROM sqlite_master WHERE name='task_steps'")
    finally:
        reopened.close()


def test_the_task_upsert_columns_placeholders_and_parameters_agree() -> None:
    """A guard for a row of question marks nobody can count by eye.

    Phase 10A added a column and the literal `VALUES (?,?,...)` row was one short, which
    SQLite reports at *runtime* as "21 values for 22 columns" -- from inside a `try`
    that logs and carries on, so the first symptom is a task that silently stopped
    persisting. Cheaper to assert than to debug.
    """
    from jarvis.core.tasks import store as task_store

    columns = [c.strip() for c in task_store._TASK_COLUMNS.split(",") if c.strip()]
    placeholders = task_store._TASK_UPSERT.count("?")
    params = task_store._task_params(Task(objective="counting"), now=1.0)

    assert placeholders == len(columns) == len(params), (
        f"{len(columns)} columns, {placeholders} placeholders, {len(params)} parameters"
    )
    assert [c.strip() for c in task_store._STEP_COLUMNS.split(",") if c.strip()] and (
        task_store._STEP_INSERT.count("?")
        == len([c for c in task_store._STEP_COLUMNS.split(",") if c.strip()])
    ), "the step insert has the same hazard"


def test_a_bounded_repair_is_counted_and_survives_a_restart(db_path: Path) -> None:
    """Phase 10A. `repair_calls` is a subset of `model_calls`, and like the rest of the
    budget it must not reset itself by being written down and read back."""
    store = MemoryStore(str(db_path))
    task = Task(objective="fix the tests", session_id="s1")
    task.model_calls = 7
    task.repair_calls = 2
    TaskStore(store).save(task)
    store.close()

    reopened = MemoryStore(str(db_path))
    try:
        loaded = TaskStore(reopened).get_task(task.task_id)
    finally:
        reopened.close()

    assert loaded is not None
    assert loaded.model_calls == 7
    assert loaded.repair_calls == 2
    assert loaded.repair_calls <= loaded.model_calls, "a repair is charged, never extra"


def test_recent_and_active_read_from_the_database(db_path: Path) -> None:
    a = MemoryStore(str(db_path))
    store = TaskStore(a)
    done = Task(objective="done one")
    done.complete("finished")
    running = Task(objective="in flight")
    running.begin()
    store.save(done)
    store.save(running)
    a.close()

    b = MemoryStore(str(db_path))
    store_b = TaskStore(b)
    assert store_b.active_task().task_id == running.task_id
    assert {t.task_id for t in store_b.recent_tasks(limit=10)} == {done.task_id, running.task_id}
    assert [t.task_id for t in store_b.recent_tasks(status="complete")] == [done.task_id]
    b.close()


# --- 2. the headline: a restart does not re-run finished work --------------


async def test_a_completed_step_is_not_executed_again_after_a_restart(
    settings: Settings, db_path: Path
) -> None:
    """Task starts, step 1 completes, the process dies during step 2, a fresh process
    resumes it -- step 1's tool is not called a second time, and step 2 runs.

    The death is a `BaseException`, and that is the point rather than an incidental
    detail. Since Phase 10B the runner catches every `Exception` escaping a run and lands
    an honest terminal state on the task, so an ordinary error no longer leaves anything
    unfinished on disk -- which is the whole purpose of that change. A real crash is not
    an ordinary error: the process is gone and no handler runs at all. `KeyboardInterrupt`
    models that faithfully, because the runner deliberately does not catch it: converting
    "stop now" or an asyncio cancellation into "the task finished" would be a lie of
    exactly the kind this phase exists to remove.

    So this still tests what it always tested -- crash safety -- and now tests it against
    the only thing that can actually leave a task EXECUTING on disk.
    """
    # --- process A: step 1 completes, then the process dies during step 2 ---
    a = MemoryStore(str(db_path))
    store_a = TaskStore(a)
    llm_a = ScriptedLLM(
        [
            [("counting_read", {})], "step one: 2 items",  # step 1
            KeyboardInterrupt("the process was killed during step 2"),  # step 2
        ]
    )
    runner_a, _ = _runner(llm_a, store_a, settings)
    task = Task(objective="read the list twice", session_id="s1", origin="planner")
    task.steps = [
        Step("s1", "read the list", expected_tools=("counting_read",)),
        Step("s2", "read again", expected_tools=("counting_read",), depends_on=("s1",)),
    ]
    task.status = TaskStatus.PLANNING
    store_a.save(task)
    with contextlib.suppress(KeyboardInterrupt):  # the crash -- run() never returned
        await runner_a.run(task, _ctx(settings), None)
    a.close()

    assert len(CountingRead.calls) == 1, "step 1's tool ran exactly once in process A"

    # What is on disk: step 1 done, step 2 was in flight.
    peek = MemoryStore(str(db_path))
    on_disk = TaskStore(peek).get_task(task.task_id)
    peek.close()
    assert on_disk.steps[0].status is StepStatus.DONE
    assert on_disk.steps[1].status is StepStatus.INTERRUPTED
    assert not on_disk.status.finished

    # --- process B: brand new store + runner on the same file ---
    b = MemoryStore(str(db_path))
    store_b = TaskStore(b)
    llm_b = ScriptedLLM([[("counting_read", {})], "read again: 2 items", "both reads done"])
    runner_b, _ = _runner(llm_b, store_b, settings)
    service_b = TaskService(unscoped_planner(llm_b), runner_b, store=store_b)

    resumed = await service_b.resume(_ctx(settings, "s2"), None)
    b.close()

    assert resumed is not None
    assert resumed.task_id == task.task_id
    # The read tool ran once more -- for step 2 -- never again for the done step 1.
    assert len(CountingRead.calls) == 2, "one more read for step 2, never again for step 1"
    assert resumed.steps[0].status is StepStatus.DONE
    assert resumed.steps[1].status in (StepStatus.DONE, StepStatus.EMPTY)
    assert resumed.status.finished


async def test_a_finished_task_does_nothing_on_restart(
    settings: Settings, db_path: Path
) -> None:
    a = MemoryStore(str(db_path))
    store_a = TaskStore(a)
    task = Task(objective="already done", session_id="s1")
    task.steps = [Step("s1", "x")]
    task.steps[0].status = StepStatus.DONE
    task.complete("all finished")
    store_a.save(task)
    a.close()

    b = MemoryStore(str(db_path))
    runner_b, _ = _runner(ScriptedLLM([]), TaskStore(b), settings)
    service_b = TaskService(unscoped_planner(ScriptedLLM([])), runner_b, store=TaskStore(b))
    result = await service_b.resume(_ctx(settings), None)
    b.close()

    assert result is None
    assert CountingRead.calls == [] and CountingWrite.calls == []


async def test_a_cancelled_task_is_not_resumed(settings: Settings, db_path: Path) -> None:
    a = MemoryStore(str(db_path))
    task = Task(objective="the user changed their mind", session_id="s1")
    task.steps = [Step("s1", "x"), Step("s2", "y")]
    task.steps[0].status = StepStatus.DONE
    task.begin()
    task.cancel("user cancelled")
    TaskStore(a).save(task)
    a.close()

    b = MemoryStore(str(db_path))
    store_b = TaskStore(b)
    assert store_b.active_task() is None, "a cancelled task is finished, not active"
    runner_b, _ = _runner(ScriptedLLM([]), store_b, settings)
    result = await TaskService(unscoped_planner(ScriptedLLM([])), runner_b, store=store_b).resume(
        _ctx(settings), None
    )
    b.close()
    assert result is None
    assert CountingRead.calls == [] and CountingWrite.calls == []


# --- 3. budgets and denials survive the restart ---------------------------


async def test_budgets_are_not_reset_by_a_restart(settings: Settings, db_path: Path) -> None:
    a = MemoryStore(str(db_path))
    task = Task(objective="expensive task", session_id="s1")
    task.steps = [Step("s1", "x"), Step("s2", "y", depends_on=("s1",))]
    task.steps[0].status = StepStatus.DONE
    task.begin()
    task.model_calls = 8
    task.recovery_attempts = 2
    TaskStore(a).save(task)
    a.close()

    b = MemoryStore(str(db_path))
    loaded = TaskStore(b).get_task(task.task_id)
    b.close()
    assert loaded.model_calls == 8, "a restart is not a free retry"
    assert loaded.recovery_attempts == 2

    # And a resume that runs more work adds to the count rather than starting from zero.
    c = MemoryStore(str(db_path))
    store_c = TaskStore(c)
    llm = ScriptedLLM([[("counting_read", {})], "s2 done", "summary"])
    runner_c, _ = _runner(llm, store_c, settings)
    runner_c._max_model_calls = 24
    resumed = await TaskService(
        unscoped_planner(llm), runner_c, store=store_c
    ).resume(_ctx(settings), None)
    c.close()
    assert resumed.model_calls > 8


async def test_a_denied_step_stays_denied_and_is_not_retried_on_restart(
    settings: Settings, db_path: Path
) -> None:
    a = MemoryStore(str(db_path))
    task = Task(objective="do the thing the user refused", session_id="s1")
    step = Step("s1", "change it", expected_tools=("counting_write",))
    step.status = StepStatus.FAILED
    step.outcome = Outcome.USER_DENIED
    step.tools_called = ["counting_write"]
    task.steps = [step]
    task.begin()
    TaskStore(a).save(task)
    a.close()

    b = MemoryStore(str(db_path))
    store_b = TaskStore(b)
    loaded = store_b.get_task(task.task_id)
    assert loaded.steps[0].outcome is Outcome.USER_DENIED
    # The step is FAILED (finished) -> next_runnable never returns it -> not retried.
    assert loaded.steps[0].status.finished
    assert loaded.next_runnable() is None

    llm = ScriptedLLM([])
    runner_b, _ = _runner(llm, store_b, settings, answers=[True])  # would approve if asked
    resumed = await TaskService(
        unscoped_planner(llm), runner_b, store=store_b
    ).resume(_ctx(settings), None)
    b.close()
    assert resumed is not None
    assert CountingWrite.calls == [], "the refused action was never attempted again"


# --- 4. an interrupted (mid-flight) step recovers conservatively ----------


async def test_an_interrupted_read_step_is_run_again(settings: Settings, db_path: Path) -> None:
    a = MemoryStore(str(db_path))
    task = Task(objective="read something", session_id="s1")
    step = Step("s1", "read it", expected_tools=("counting_read",))
    step.status = StepStatus.RUNNING  # the process died here
    step.tools_called = []  # nothing had happened yet
    task.steps = [step]
    task.begin()
    TaskStore(a).save(task)
    a.close()

    b = MemoryStore(str(db_path))
    store_b = TaskStore(b)
    loaded = store_b.get_task(task.task_id)
    assert loaded.steps[0].status is StepStatus.INTERRUPTED  # surfaced honestly

    llm = ScriptedLLM([[("counting_read", {})], "read done", "summary"])
    runner_b, _ = _runner(llm, store_b, settings)
    resumed = await TaskService(
        unscoped_planner(llm), runner_b, store=store_b
    ).resume(_ctx(settings), None)
    b.close()
    assert len(CountingRead.calls) == 1, "a mid-flight read is idempotent -- run it again"
    assert resumed.status.finished


async def test_an_interrupted_consequential_step_is_never_repeated(
    settings: Settings, db_path: Path
) -> None:
    """A CONFIRM tool call was in flight when the process died. We cannot know if it
    landed, so we do not repeat it -- and with no confirming evidence, the task is
    INCONCLUSIVE."""
    a = MemoryStore(str(db_path))
    task = Task(objective="change it", session_id="s1")
    step = Step("s1", "change it", expected_tools=("counting_write",))
    step.status = StepStatus.RUNNING
    step.tools_called = ["counting_write"]  # the write was in flight, no evidence recorded
    task.steps = [step]
    task.begin()
    TaskStore(a).save(task)
    a.close()

    b = MemoryStore(str(db_path))
    store_b = TaskStore(b)
    llm = ScriptedLLM([])
    runner_b, _ = _runner(llm, store_b, settings, answers=[True])
    resumed = await TaskService(
        unscoped_planner(llm), runner_b, store=store_b
    ).resume(_ctx(settings), None)
    b.close()

    assert CountingWrite.calls == [], "the consequential call was not repeated"
    assert resumed.status is TaskStatus.INCONCLUSIVE
    assert "interrupted" in resumed.failure_reason.lower()


async def test_a_pre_8e_evidence_row_cannot_survive_a_restart_as_a_success(
    settings: Settings, db_path: Path
) -> None:
    """Requirement N: a restart is not a way to keep an assertion that was never grounded.

    A database written before Phase 8E holds evidence rows whose whole content is a
    phrase -- "state changed", "confirmed" -- derived by the old regex over tool output.
    Those phrases were reachable by any page, email or file, so a resumed step must not
    inherit a verdict this build would never have reached. It reloads with no facts, and
    an unconfirmable consequential step makes the task INCONCLUSIVE rather than
    complete. The action itself is still never repeated.
    """
    a = MemoryStore(str(db_path))
    task = Task(objective="change it", session_id="s1")
    s1 = Step("s1", "change it", expected_tools=("counting_write",))
    s1.status = StepStatus.RUNNING
    s1.tools_called = ["counting_write"]
    # Exactly what Phase 6C would have written: a phrase, and nothing else.
    s1.evidence = [EvidenceItem("counting_write", True, "state changed")]
    task.steps = [s1]
    task.begin()
    TaskStore(a).save(task)
    a.close()

    b = MemoryStore(str(db_path))
    store_b = TaskStore(b)
    llm = ScriptedLLM(["done"])
    runner_b, _ = _runner(llm, store_b, settings)
    resumed = await TaskService(
        unscoped_planner(llm), runner_b, store=store_b
    ).resume(_ctx(settings), None)
    b.close()

    assert CountingWrite.calls == [], "an unconfirmable action is never repeated"
    reloaded = resumed.steps[0]
    assert reloaded.evidence[0].facts == (), "a phrase does not reload as a fact"
    assert reloaded.evidence[0].grade is EvidenceGrade.NONE
    assert resumed.status is TaskStatus.INCONCLUSIVE
    assert not reloaded.verification_detail.concluded_success


async def test_an_interrupted_consequential_step_with_confirming_evidence_is_kept(
    settings: Settings, db_path: Path
) -> None:
    a = MemoryStore(str(db_path))
    task = Task(objective="change it and then read it", session_id="s1")
    s1 = Step("s1", "change it", expected_tools=("counting_write",))
    s1.status = StepStatus.RUNNING
    s1.tools_called = ["counting_write"]
    # The write completed and its evidence was persisted before the crash. Under Phase
    # 8E that evidence is a *declared fact bound to the item*, not a phrase: it is the
    # only shape that survives a restart, and the test below proves the old shape does
    # not.
    s1.expected_target = "id=p-1"
    s1.evidence = [
        EvidenceItem(
            "counting_write",
            True,
            "2 declared fact(s)",
            facts=(
                StateFact("counting_write", "changed", "p-1", "id=p-1"),
                StateFact("counting_write", "id", "p-1", "id=p-1"),
            ),
            grade=EvidenceGrade.STRUCTURED,
            target="id=p-1",
            changes_state=True,
        )
    ]
    s2 = Step("s2", "read it back", expected_tools=("counting_read",), depends_on=("s1",))
    task.steps = [s1, s2]
    task.begin()
    TaskStore(a).save(task)
    a.close()

    b = MemoryStore(str(db_path))
    store_b = TaskStore(b)
    llm = ScriptedLLM([[("counting_read", {})], "read back: 2 items", "done"])
    runner_b, _ = _runner(llm, store_b, settings)
    resumed = await TaskService(
        unscoped_planner(llm), runner_b, store=store_b
    ).resume(_ctx(settings), None)
    b.close()

    assert CountingWrite.calls == [], "still never repeated"
    assert resumed.steps[0].status is StepStatus.DONE  # evidence said it landed
    assert resumed.steps[1].status in (StepStatus.DONE, StepStatus.EMPTY)  # dependant ran
    assert resumed.status.finished


# --- 5. crash consistency at each boundary --------------------------------


async def test_state_is_loadable_and_consistent_after_every_boundary(
    settings: Settings, db_path: Path
) -> None:
    """Run a whole task with persistence on, then reload from a fresh store and assert
    the durable picture is internally consistent -- never a task that says one thing and
    steps that say another."""
    store_conn = MemoryStore(str(db_path))
    store = TaskStore(store_conn)
    llm = ScriptedLLM(
        [
            _two_step_plan(),
            [("counting_read", {})], "step 1: 2 items",
            [("counting_read", {})], "step 2: 2 items",
            "both steps read the list",
        ]
    )
    runner, _ = _runner(llm, store, settings)
    task = Task(objective="read twice", session_id="s1", origin="planner")
    task.status = TaskStatus.PLANNING
    store.save(task)
    await unscoped_planner(llm).plan(task, None)
    await runner.run(task, _ctx(settings), None)
    store_conn.close()

    fresh = MemoryStore(str(db_path))
    loaded = TaskStore(fresh).get_task(task.task_id)
    fresh.close()

    assert loaded.status is TaskStatus.COMPLETE
    assert loaded.final_answer
    assert all(s.status.finished for s in loaded.steps)
    # No step is left RUNNING/INTERRUPTED once the task is finished.
    assert not any(
        s.status in (StepStatus.RUNNING, StepStatus.INTERRUPTED) for s in loaded.steps
    )
    assert len(loaded.completed_steps) == len(loaded.steps)


# --- 6. lifecycle events -------------------------------------------------


class _Recorder:
    def __init__(self) -> None:
        self.events: list[Event] = []

    async def __call__(self, event: Event) -> None:
        self.events.append(event)


async def test_task_events_fire_in_lifecycle_order(settings: Settings, db_path: Path) -> None:
    bus = EventBus()
    rec = _Recorder()
    bus.subscribe(Event, rec)

    conn = MemoryStore(str(db_path))
    store = TaskStore(conn)
    llm = ScriptedLLM(
        [_two_step_plan(), [("counting_read", {})], "s1", [("counting_read", {})], "s2", "summary"]
    )
    runner, _ = _runner(llm, store, settings, bus=bus)
    task = Task(objective="read twice", session_id="s1", origin="planner")
    task.status = TaskStatus.PLANNING
    store.save(task)
    await unscoped_planner(llm).plan(task, None)
    await runner.run(task, _ctx(settings), None)
    conn.close()

    kinds = [type(e).__name__ for e in rec.events if type(e).__name__.startswith("Task")]
    assert kinds[0] == "TaskStarted"
    assert kinds[-1] == "TaskFinished"
    assert kinds.count("TaskStepStarted") == 2
    assert kinds.count("TaskStepCompleted") == 2
    # every StepStarted precedes its StepCompleted
    started = [e for e in rec.events if isinstance(e, TaskStepStarted)]
    completed = [e for e in rec.events if isinstance(e, TaskStepCompleted)]
    order = [
        type(e).__name__
        for e in rec.events
        if isinstance(e, TaskStepStarted | TaskStepCompleted)
    ]
    assert order == ["TaskStepStarted", "TaskStepCompleted", "TaskStepStarted", "TaskStepCompleted"]
    assert {e.step_id for e in started} == {e.step_id for e in completed} == {"s1", "s2"}


async def test_the_finished_event_never_precedes_the_durable_final_state(
    settings: Settings, db_path: Path
) -> None:
    """A subscriber that reads the database when TaskFinished arrives must find the task
    already recorded as finished -- persist happens before publish."""
    conn = MemoryStore(str(db_path))
    store = TaskStore(conn)
    seen_status: list[str | None] = []

    async def on_event(event: Event) -> None:
        if isinstance(event, TaskFinished):
            reloaded = TaskStore(conn).get_task(event.task_id)
            seen_status.append(reloaded.status.value if reloaded else None)

    bus = EventBus()
    bus.subscribe(Event, on_event)
    llm = ScriptedLLM(
        [_two_step_plan(), [("counting_read", {})], "s1", [("counting_read", {})], "s2", "done"]
    )
    runner, _ = _runner(llm, store, settings, bus=bus)
    task = Task(objective="read twice", session_id="s1", origin="planner")
    task.status = TaskStatus.PLANNING
    store.save(task)
    await unscoped_planner(llm).plan(task, None)
    await runner.run(task, _ctx(settings), None)
    conn.close()

    assert seen_status == ["complete"], "the DB already said 'complete' when the event fired"


async def test_task_events_carry_no_tool_output_or_secrets(
    settings: Settings, db_path: Path
) -> None:
    bus = EventBus()
    rec = _Recorder()
    bus.subscribe(Event, rec)
    conn = MemoryStore(str(db_path))
    store = TaskStore(conn)
    llm = ScriptedLLM(
        [
            plan_json({"id": "s1", "objective": "read it", "tools": ["counting_read"]}),
            [("counting_read", {})],
            "found SECRET_PRIVATE_TOKEN_abc123 in the results",  # step conclusion mentions it
            "summary",
        ]
    )
    runner, _ = _runner(llm, store, settings, bus=bus)
    task = Task(objective="read the list", session_id="s1", origin="planner")
    task.status = TaskStatus.PLANNING
    store.save(task)
    await unscoped_planner(llm).plan(task, None)
    await runner.run(task, _ctx(settings), None)
    conn.close()

    blob = " ".join(repr(e) for e in rec.events)
    assert "SECRET_PRIVATE_TOKEN" not in blob, "a step conclusion leaked into an event"
    assert "counting_read result" not in blob  # no fact keys/values either


# --- 7. persistence never weakens a security boundary --------------------


async def test_a_resumed_confirm_step_still_asks_a_human(settings: Settings, db_path: Path) -> None:
    """A persisted plan cannot manufacture approval. On resume, a CONFIRM step still
    goes through the broker; a denying approver means the write does not happen."""
    a = MemoryStore(str(db_path))
    task = Task(objective="change it", session_id="s1", origin="planner")
    task.steps = [Step("s1", "change record a", expected_tools=("counting_write",))]
    task.begin()
    TaskStore(a).save(task)
    a.close()

    b = MemoryStore(str(db_path))
    store_b = TaskStore(b)
    llm = ScriptedLLM([[("counting_write", {"id": "a"})], "tried to change it", "summary"])
    # The approver denies. Production wiring: real executor + real broker.
    runner_b, _ = _runner(llm, store_b, settings, answers=[False])
    resumed = await TaskService(
        unscoped_planner(llm), runner_b, store=store_b
    ).resume(_ctx(settings), None)
    b.close()

    assert CountingWrite.calls == [], "the broker refused, so the tool never ran"
    assert resumed.status in (TaskStatus.CANCELLED, TaskStatus.FAILED, TaskStatus.INCONCLUSIVE)


async def test_persisted_state_does_not_lower_a_tool_risk(
    settings: Settings, db_path: Path
) -> None:
    """The executor resolves risk from the tool class, never from anything on the task.
    A persisted step that 'called counting_write before' does not make it cheaper now."""
    a = MemoryStore(str(db_path))
    task = Task(objective="change it", session_id="s1", origin="planner")
    s1 = Step("s1", "first change", expected_tools=("counting_write",))
    s1.status = StepStatus.DONE
    s1.tools_called = ["counting_write"]
    s1.evidence = [EvidenceItem("counting_write", True, "state changed")]
    s2 = Step("s2", "second change", expected_tools=("counting_write",), depends_on=("s1",))
    task.steps = [s1, s2]
    task.begin()
    TaskStore(a).save(task)
    a.close()

    b = MemoryStore(str(db_path))
    store_b = TaskStore(b)
    llm = ScriptedLLM([[("counting_write", {"id": "b"})], "changed b", "summary"])
    runner_b, _ = _runner(llm, store_b, settings, answers=[False])  # deny the second one
    await TaskService(
        unscoped_planner(llm), runner_b, store=store_b
    ).resume(_ctx(settings), None)
    b.close()
    assert CountingWrite.calls == [], "step 2's CONFIRM tool was still gated and denied"


async def test_a_broken_event_subscriber_does_not_touch_execution_or_state(
    settings: Settings, db_path: Path
) -> None:
    bus = EventBus()

    def explode(event: Event) -> None:
        raise RuntimeError("the UI fell over")

    bus.subscribe(Event, explode)
    conn = MemoryStore(str(db_path))
    store = TaskStore(conn)
    llm = ScriptedLLM(
        [_two_step_plan(), [("counting_read", {})], "s1", [("counting_read", {})], "s2", "done"]
    )
    runner, _ = _runner(llm, store, settings, bus=bus)
    task = Task(objective="read twice", session_id="s1", origin="planner")
    task.status = TaskStatus.PLANNING
    store.save(task)
    await unscoped_planner(llm).plan(task, None)
    result = await runner.run(task, _ctx(settings), None)
    conn.close()

    assert result.status is TaskStatus.COMPLETE, "a raising subscriber did not break the task"
    assert len(CountingRead.calls) == 2

    fresh = MemoryStore(str(db_path))
    assert TaskStore(fresh).get_task(task.task_id).status is TaskStatus.COMPLETE
    fresh.close()


async def test_a_store_failure_does_not_break_a_task(settings: Settings, db_path: Path) -> None:
    class BrokenStore:
        def save(self, task: Any) -> None:
            raise RuntimeError("disk full")

        def active_task(self) -> None:
            return None

    llm = ScriptedLLM(
        [_two_step_plan(), [("counting_read", {})], "s1", [("counting_read", {})], "s2", "done"]
    )
    runner = unscoped_runner(
        llm,
        make_executor(_registry(), AuditLog(store=None, jsonl_path=None), settings),
        max_seconds=20.0,
        step_iterations=2,
        risky_tools=frozenset({"counting_write"}),
        store=BrokenStore(),
    )
    task = Task(objective="read twice", session_id="s1")
    await unscoped_planner(llm).plan(task, None)
    result = await runner.run(task, _ctx(settings), None)
    assert result.status is TaskStatus.COMPLETE  # the task ran despite the store failing


# --- 8. nothing sensitive reaches the database ---------------------------


async def test_the_database_holds_no_tool_output_or_facts(
    settings: Settings, db_path: Path
) -> None:
    """A task learns facts from tools -- page content, file names, subjects. Those are
    never written to the task tables; only the step's own bounded conclusion is."""
    conn = MemoryStore(str(db_path))
    store = TaskStore(conn)
    llm = ScriptedLLM(
        [
            plan_json({"id": "s1", "objective": "read", "tools": ["counting_read"]}),
            [("counting_read", {})],
            "the step is done",
            "summary",
        ]
    )
    runner, _ = _runner(llm, store, settings)
    task = Task(objective="read the list", session_id="s1", origin="planner")
    # A fact whose content must never be persisted by the task layer.
    task.learn("secret finding", "PRIVATE_EMAIL_BODY_xyz nobody should see this", "gmail")
    task.status = TaskStatus.PLANNING
    store.save(task)
    await unscoped_planner(llm).plan(task, None)
    await runner.run(task, _ctx(settings), None)

    dump = " ".join(
        str(r[k]) for r in conn.query("SELECT * FROM tasks") for k in r.keys()  # noqa: SIM118
    )
    dump += " ".join(
        str(r[k]) for r in conn.query("SELECT * FROM task_steps") for k in r.keys()  # noqa: SIM118
    )
    conn.close()

    assert "PRIVATE_EMAIL_BODY" not in dump, "a task fact leaked into the database"
    assert "counting_read result" not in dump, "a fact key leaked into the database"
    # no column names anything like a model/provider
    assert "model_key" not in dump and "groq" not in dump.lower() and "gemini" not in dump.lower()


def test_the_task_schema_names_no_language_model() -> None:
    """Task state is provider-neutral: the schema records no model or provider."""
    from jarvis.memory import store as store_mod

    schema = " ".join(
        stmt for version, stmts in store_mod._MIGRATIONS if version == 8 for stmt in stmts
    ).lower()
    for forbidden in ("model_key", "models_used", "llm", "provider", "groq", "gemini", "ollama"):
        assert forbidden not in schema, f"migration 8 mentions {forbidden}"


# --- 9. the AgentLoop only persists a task for the PLANNED_TASK route -----


def _loop_with_persistence(
    llm: Any, registry: ToolRegistry, settings: Settings, conn: MemoryStore
) -> tuple[Any, TaskService]:
    from jarvis.core.agent.context import ContextBuilder
    from jarvis.core.agent.loop import AgentLoop
    from jarvis.memory.working import WorkingMemory

    audit = AuditLog(store=None, jsonl_path=None)
    executor = make_executor(registry, audit, settings)
    tasks = build_task_service_for(llm, executor, settings, conn, registry)
    loop = AgentLoop(
        llm=llm,
        registry=registry,
        executor=executor,
        context_builder=ContextBuilder(WorkingMemory(3000)),
        settings=settings,
        tasks=tasks,
    )
    return loop, tasks


def build_task_service_for(
    llm: Any, executor: Any, settings: Settings, conn: MemoryStore, registry: ToolRegistry
) -> TaskService:
    from jarvis.core.tasks.service import build_task_service

    return build_task_service(settings, llm, executor, registry, store=conn)


async def test_a_casual_turn_persists_no_task(settings: Settings, db_path: Path) -> None:
    conn = MemoryStore(str(db_path))
    loop, tasks = _loop_with_persistence(
        ScriptedLLM(["Very well, thank you."]), _registry(), settings, conn
    )
    await loop.run("how's it going?", "s1")
    assert tasks.store.recent_tasks() == []
    conn.close()


async def test_a_direct_tool_turn_persists_no_task(settings: Settings, db_path: Path) -> None:
    conn = MemoryStore(str(db_path))
    loop, tasks = _loop_with_persistence(
        ScriptedLLM(["Tomorrow you are free."]), _registry(), settings, conn
    )
    await loop.run("what's on my calendar tomorrow?", "s1")
    assert tasks.store.recent_tasks() == []
    conn.close()


async def test_a_planned_task_turn_persists_a_task_with_its_route(
    settings: Settings, db_path: Path
) -> None:
    conn = MemoryStore(str(db_path))
    llm = ScriptedLLM(
        [
            _two_step_plan(),
            [("counting_read", {})], "s1 done",
            [("counting_read", {})], "s2 done",
            "both steps done",
        ]
    )
    loop, tasks = _loop_with_persistence(llm, _registry(), settings, conn)
    result = await loop.run(
        "read the list, then read it again and compare the two", "s1"
    )
    assert result.route == "planned_task"

    persisted = tasks.store.recent_tasks()
    assert len(persisted) == 1
    assert persisted[0].route_kind == "planned_task"
    assert persisted[0].origin == "planner"
    assert persisted[0].status.finished
    conn.close()

    # and it is durable: a fresh store on the same file still sees it
    fresh = MemoryStore(str(db_path))
    assert len(TaskStore(fresh).recent_tasks()) == 1
    fresh.close()


async def test_resumable_is_none_while_a_task_is_live_in_this_process(
    settings: Settings, db_path: Path
) -> None:
    conn = MemoryStore(str(db_path))
    store = TaskStore(conn)
    service = TaskService(
        unscoped_planner(ScriptedLLM([])),
        _runner(ScriptedLLM([]), store, settings)[0],
                          store=store)
    live = Task(objective="in flight", session_id="s1")
    live.begin()
    store.save(live)
    service._task = live
    assert service.resumable() is None, "a task running in this process is not 'resumable'"
    conn.close()
