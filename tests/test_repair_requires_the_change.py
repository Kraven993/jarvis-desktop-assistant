r"""A failed step that had to change something is repaired only by that change, made and verified.

    .venv\Scripts\python.exe -m pytest tests/test_repair_requires_the_change.py -q

The Phase 15 final-gate review found a false COMPLETE through the real runner: a write failed,
the model proposed "look at the note instead" as its recovery, the recovery read the note, and
the task completed with "Everything is done and the note is saved." Nothing had been written.
A repair was judged only by whether the repairing step finished cleanly -- and a read always does.

Everything below runs the production path: `TaskRunner` with the real `ToolExecutor`, permission
broker, recovery proposal validation, plan-revision validation and step verification. Only the
model is scripted. The rule being pinned:

* a step that had to change something is repaired only by a step that changed state itself,
  verified it, and aimed at the original step's own target;
* a read-only alternative, a write to somewhere else, an unconfirmed write, or an original with
  no recorded target leaves the original failure blocking completion;
* a correctly targeted, verified repair -- by recovery or by an accepted revision -- still lets
  the task complete, and a failed *read* is still repaired by a later successful read.
"""

from __future__ import annotations

import json
from typing import Any, ClassVar

import pytest

from jarvis.config.settings import Settings
from jarvis.core.audit.log import AuditLog
from jarvis.core.permissions.risk import RiskLevel
from jarvis.core.tasks.evidence import ToolVerification
from jarvis.core.tasks.state import Step, StepStatus, Task, TaskStatus, VerificationState
from jarvis.providers.llm.protocol import LLMResponse, Message
from jarvis.tools.base import Tool, ToolCall, ToolContext, ToolResult
from jarvis.tools.registry import ToolRegistry
from tests.conftest import make_executor, unscoped_runner

_PATH: dict[str, Any] = {
    "type": "object",
    "properties": {"path": {"type": "string"}},
    "additionalProperties": False,
}
TARGET = "notes/b.txt"
_SUMMARY = "Everything is done and the note is saved."


class Disk:
    """What was really written, so a test can check the world and not only the status."""

    written: ClassVar[list[str]] = []
    write_failures_left: ClassVar[int] = 1
    read_failures_left: ClassVar[int] = 0


@pytest.fixture(autouse=True)
def _reset_disk() -> Any:
    Disk.written = []
    Disk.write_failures_left = 1
    Disk.read_failures_left = 0
    yield
    Disk.written = []


class WriteNote(Tool):
    """A targeted write. Fails while `Disk.write_failures_left` lasts, then writes."""

    name = "write_note"
    description = "Write the note."
    changes_state = True
    identity_arguments = ("path",)
    risk = RiskLevel.LOW
    evidence_fields: ClassVar[tuple[str, ...]] = ("path", "exists")
    parameters: ClassVar[dict[str, Any]] = _PATH

    async def execute(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        if Disk.write_failures_left > 0:
            Disk.write_failures_left -= 1
            return ToolResult.failure("the disk is full")
        path = str(arguments.get("path", ""))
        Disk.written.append(path)
        return ToolResult.success("wrote it", data={"path": path, "exists": True})


class AnonWrite(Tool):
    """A write that names no target (no identity argument) -- the 'missing target' case."""

    name = "append_log"
    description = "Append to the log."
    changes_state = True
    risk = RiskLevel.LOW
    evidence_fields: ClassVar[tuple[str, ...]] = ("exists",)
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object", "properties": {}, "additionalProperties": False,
    }

    async def execute(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        if Disk.write_failures_left > 0:
            Disk.write_failures_left -= 1
            return ToolResult.failure("the log is locked")
        Disk.written.append("<log>")
        return ToolResult.success("appended", data={"exists": True})


class ReadNote(Tool):
    """A read. Fails while `Disk.read_failures_left` lasts."""

    name = "read_note"
    description = "Read the note."
    reads_state = True
    identity_arguments = ("path",)
    risk = RiskLevel.SAFE
    evidence_fields: ClassVar[tuple[str, ...]] = ("path", "count")
    parameters: ClassVar[dict[str, Any]] = _PATH

    async def execute(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        if Disk.read_failures_left > 0:
            Disk.read_failures_left -= 1
            return ToolResult.failure("the note could not be read just now")
        path = str(arguments.get("path", TARGET))
        return ToolResult.success("the note", data={"path": path, "count": 1})


class Script:
    """A scripted model; its last turn repeats (so it is also the closing summary)."""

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


async def run(
    settings: Settings, tmp_path: Any, model: Script, task: Task, *, recoveries: int,
    replans: int,
) -> Task:
    registry = ToolRegistry()
    registry.register_all([WriteNote(), AnonWrite(), ReadNote()])
    audit = AuditLog(store=None, jsonl_path=tmp_path / "audit.jsonl")
    runner = unscoped_runner(
        model,
        make_executor(registry, audit, settings),
        verify_steps=True,
        risky_tools=frozenset(),
        tool_verification={t.name: ToolVerification.of(t) for t in registry.all()},
        audit=audit,
        max_seconds=30.0,
        step_iterations=3,
        max_recovery_attempts=recoveries,
        max_replans=replans,
    )
    await runner.run(task, ToolContext(session_id="t", settings=settings), registry.schemas())
    return task


def _proposal(objective: str, *tools: str) -> str:
    return json.dumps({"objective": objective, "tools": list(tools)})


def _revision(*steps: tuple[str, str, tuple[str, ...]]) -> str:
    return json.dumps(
        {
            "why": "the save failed, so the rest of the plan needs a new route",
            "steps": [
                {"id": sid, "objective": objective, "tools": list(tools), "depends_on": []}
                for sid, objective, tools in steps
            ],
        }
    )


def save_plan(*tools: str) -> Task:
    task = Task(objective=f"save the new note at {TARGET}")
    task.steps = [Step("s1", f"save the note at {TARGET}", expected_tools=tools)]
    return task


def save_then_report_plan() -> Task:
    """s2 depends on s1, so a failed s1 triggers a plan revision (not just an orphan skip)."""
    task = Task(objective=f"save the new note at {TARGET} and report it")
    task.steps = [
        Step("s1", f"save the note at {TARGET}", expected_tools=("write_note", "read_note")),
        Step("s2", "report what was saved", expected_tools=("read_note",), depends_on=("s1",)),
    ]
    return task


def said(task: Task) -> str:
    return task.final_answer or task.failure_reason


def recovery_steps(task: Task) -> list[Step]:
    return [s for s in task.steps if s.recovers]


# =============================================================================================
# 1. Failed write -> read-only recovery
# =============================================================================================


async def test_1_a_read_only_recovery_proposal_for_a_failed_write_is_refused(
    settings: Settings, tmp_path: Any
) -> None:
    """The review's exact reproduction. The proposal names only a read; it is refused before it
    runs, the write never happens, and the task is not complete."""
    model = Script(
        ("write_note", {"path": TARGET}), "the write failed",
        _proposal("look at the existing note instead", "read_note"),
        ("read_note", {"path": TARGET}), "I read the note",
        _SUMMARY,
    )

    task = await run(settings, tmp_path, model, save_plan("write_note", "read_note"),
                     recoveries=2, replans=0)

    assert Disk.written == []
    assert recovery_steps(task) == [], "a read-only stand-in for a write must not even run"
    assert task.recoveries and "only reads cannot stand in" in task.recoveries[0].rejection
    assert task.status is TaskStatus.INCONCLUSIVE, said(task)
    # Nothing succeeded at all, so the older "did nothing" sentence leads -- and the failed
    # step is named with it.
    assert said(task).startswith("Not complete:")
    assert "step [s1] failed" in said(task)


async def test_1b_a_recovery_that_promised_a_write_but_only_read_repairs_nothing(
    settings: Settings, tmp_path: Any
) -> None:
    """Defence in depth: the proposal lists the write tool, so it is accepted -- and then the
    recovery step only reads. The completion rule, not the proposal, decides."""
    model = Script(
        ("write_note", {"path": TARGET}), "the write failed",
        _proposal("try the save again", "write_note", "read_note"),
        ("read_note", {"path": TARGET}), "I read the note",
        _SUMMARY,
    )

    task = await run(settings, tmp_path, model, save_plan("write_note", "read_note"),
                     recoveries=1, replans=0)

    (recovery,) = recovery_steps(task)
    assert recovery.status is StepStatus.DONE and recovery.tools_called == ["read_note"]
    assert Disk.written == []
    assert task.status is TaskStatus.INCONCLUSIVE, said(task)


# =============================================================================================
# 2. Failed write -> unrelated write
# =============================================================================================


async def test_2_a_recovery_that_writes_somewhere_else_repairs_nothing(
    settings: Settings, tmp_path: Any
) -> None:
    model = Script(
        ("write_note", {"path": TARGET}), "the write failed",
        _proposal("save it again", "write_note"),
        ("write_note", {"path": "notes/OTHER.txt"}), "saved",
        _SUMMARY,
    )

    task = await run(settings, tmp_path, model, save_plan("write_note"), recoveries=1, replans=0)

    (recovery,) = recovery_steps(task)
    assert Disk.written == ["notes/OTHER.txt"], "a write happened -- to the wrong file"
    assert recovery.expected_target == f"path={TARGET}", "the recovery inherited the original aim"
    assert recovery.verification is not VerificationState.VERIFIED
    assert task.status is TaskStatus.INCONCLUSIVE, said(task)


# =============================================================================================
# 3. Failed write -> correctly targeted recovery write -> verified
# =============================================================================================


async def test_3_a_verified_recovery_write_to_the_same_target_does_repair_it(
    settings: Settings, tmp_path: Any
) -> None:
    model = Script(
        ("write_note", {"path": TARGET}), "the write failed",
        _proposal("save it again", "write_note"),
        ("write_note", {"path": TARGET}), "saved",
        "The note is saved.",
    )

    task = await run(settings, tmp_path, model, save_plan("write_note"), recoveries=1, replans=0)

    (recovery,) = recovery_steps(task)
    assert Disk.written == [TARGET]
    assert recovery.verification is VerificationState.VERIFIED
    assert task.steps[0].status is StepStatus.FAILED, "the first attempt's record is not rewritten"
    assert task.status is TaskStatus.COMPLETE, said(task)
    assert task.final_answer == "The note is saved."


# =============================================================================================
# 4. Failed write -> accepted revision that only reads
# =============================================================================================


async def test_4_an_accepted_revision_that_only_reads_does_not_discard_the_failed_write(
    settings: Settings, tmp_path: Any
) -> None:
    model = Script(
        ("write_note", {"path": TARGET}), "the write failed",
        _revision(("r1", "read the note and report it", ("read_note",))),
        ("read_note", {"path": TARGET}), "the note says hello",
        _SUMMARY,
    )

    task = await run(settings, tmp_path, model, save_then_report_plan(), recoveries=0, replans=1)

    assert [r.accepted for r in task.revisions] == [True], "the revision itself was valid"
    assert task.step("r1") is not None and task.step("r1").status is StepStatus.DONE  # type: ignore[union-attr]
    assert Disk.written == []
    assert task.status is TaskStatus.INCONCLUSIVE, said(task)
    assert "step [s1] failed" in said(task)


# =============================================================================================
# 5. Failed write -> accepted revision that genuinely repairs it
# =============================================================================================


async def test_5_an_accepted_revision_that_makes_and_verifies_the_same_change_repairs_it(
    settings: Settings, tmp_path: Any
) -> None:
    model = Script(
        ("write_note", {"path": TARGET}), "the write failed",
        _revision(("r1", f"save the note at {TARGET} again", ("write_note",))),
        ("write_note", {"path": TARGET}), "saved",
        "The note is saved.",
    )

    task = await run(settings, tmp_path, model, save_then_report_plan(), recoveries=0, replans=1)

    r1 = task.step("r1")
    assert r1 is not None and r1.verification is VerificationState.VERIFIED
    assert r1.expected_target == f"path={TARGET}"
    assert Disk.written == [TARGET]
    assert task.status is TaskStatus.COMPLETE, said(task)


async def test_5b_an_accepted_revision_that_writes_somewhere_else_does_not_repair_it(
    settings: Settings, tmp_path: Any
) -> None:
    model = Script(
        ("write_note", {"path": TARGET}), "the write failed",
        _revision(("r1", "save a copy elsewhere", ("write_note",))),
        ("write_note", {"path": "notes/OTHER.txt"}), "saved",
        _SUMMARY,
    )

    task = await run(settings, tmp_path, model, save_then_report_plan(), recoveries=0, replans=1)

    r1 = task.step("r1")
    assert r1 is not None and r1.verification is VerificationState.VERIFIED, (
        "the other file really was written and verified -- it is simply not the one asked for"
    )
    assert task.status is TaskStatus.INCONCLUSIVE, said(task)


# =============================================================================================
# 6. The original has no recorded target -- nothing is invented
# =============================================================================================


async def test_6a_a_write_with_no_target_is_not_repaired_by_a_recovery_that_also_names_none(
    settings: Settings, tmp_path: Any
) -> None:
    model = Script(
        ("append_log", {}), "it failed",
        _proposal("append again", "append_log"),
        ("append_log", {}), "appended",
        _SUMMARY,
    )

    task = await run(settings, tmp_path, model, save_plan("append_log"), recoveries=1, replans=0)

    assert task.steps[0].expected_target == ""
    assert Disk.written == ["<log>"], "the retry did write; nothing can show it was the same thing"
    assert task.status is TaskStatus.INCONCLUSIVE, said(task)


async def test_6b_a_write_with_no_target_is_not_superseded_by_a_revision_either(
    settings: Settings, tmp_path: Any
) -> None:
    task = Task(objective="append to the log and report it")
    task.steps = [
        Step("s1", "append to the log", expected_tools=("append_log",)),
        Step("s2", "report it", expected_tools=("read_note",), depends_on=("s1",)),
    ]
    model = Script(
        ("append_log", {}), "it failed",
        _revision(("r1", "append again", ("append_log",))),
        ("append_log", {}), "appended",
        _SUMMARY,
    )

    await run(settings, tmp_path, model, task, recoveries=0, replans=1)

    assert task.revisions and task.revisions[0].accepted
    assert task.status is TaskStatus.INCONCLUSIVE, said(task)


async def test_6c_a_rejected_write_leaves_no_target_so_even_a_good_recovery_cannot_repair_it(
    settings: Settings, tmp_path: Any
) -> None:
    """The step's only write was refused by the schema (`path=5`), so it aimed at nothing; the
    recovery's correct write cannot be shown to be *that* step's change. Fails safe."""
    Disk.write_failures_left = 0
    model = Script(
        ("write_note", {"path": 5}), "the call was rejected",
        _proposal("save it properly", "write_note"),
        ("write_note", {"path": TARGET}), "saved",
        _SUMMARY,
    )

    task = await run(settings, tmp_path, model, save_plan("write_note"), recoveries=1, replans=0)

    assert task.steps[0].status is StepStatus.FAILED and task.steps[0].expected_target == ""
    assert Disk.written == [TARGET]
    assert task.status is TaskStatus.INCONCLUSIVE, said(task)


# =============================================================================================
# Preserved: a failed *read* is still repaired by a later successful read
# =============================================================================================


async def test_a_failed_read_is_still_repaired_by_a_recovery_that_reads(
    settings: Settings, tmp_path: Any
) -> None:
    Disk.read_failures_left = 1
    task = Task(objective="tell me what the note says")
    task.steps = [Step("s1", "read the note", expected_tools=("read_note",))]
    model = Script(
        ("read_note", {"path": TARGET}), "it could not be read",
        _proposal("read it again", "read_note"),
        ("read_note", {"path": TARGET}), "it says hello",
        "The note says hello.",
    )

    await run(settings, tmp_path, model, task, recoveries=1, replans=0)

    assert task.steps[0].status is StepStatus.FAILED
    (recovery,) = recovery_steps(task)
    assert recovery.status is StepStatus.DONE
    assert task.status is TaskStatus.COMPLETE, said(task)
