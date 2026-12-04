r"""A step that fumbles one call and then does its work is not a failed step.

    .venv\Scripts\python.exe -m pytest tests/test_terminal_truth_fumbled_calls.py -q

Tightening completion (`tests/test_terminal_truth.py`) made a FAILED step matter, and exposed that a
step was FAILED if *any* call in it failed and was not a repaired read -- including a call the
executor stopped before it ran, because the model sent an argument of the wrong type. Models do
this routinely (the live Phase 15 trace has a `list_directory path=""` rejected by schema
validation). A task whose step corrected that and carried on was reported INCONCLUSIVE, which is
honest but wrong: nothing was left undone.

What is excused is narrow. Only a call that *never ran* (`ToolResult.approval` empty -- the
executor's own stamp, never a tool's), and only when a later call to the *same tool* succeeded. A
call that ran and failed is never excused this way.
"""

from __future__ import annotations

from typing import Any, ClassVar

import pytest

from jarvis.config.settings import Settings
from jarvis.core.tasks.runner import _failed_reads_were_made_good
from jarvis.core.tasks.state import EvidenceItem, Outcome, StepStatus, TaskStatus
from jarvis.tools.base import ToolContext, ToolResult
from tests.test_terminal_truth import (
    _SUMMARY,
    Script,
    WriteNote,
    execute,
    plan,
)


@pytest.fixture(autouse=True)
def _reset_tool_state() -> Any:
    """Tool behaviour lives on the classes; nothing may leak in from, or out to, other modules."""
    WriteNote.works = False
    yield
    WriteNote.works = False


BAD = {"path": 5}  # fails the tool's schema: never reaches the gate
GOOD_ARGS: dict[str, Any] = {"path": "notes/b.txt"}


class _RanAndFailedOnce(WriteNote):
    """Accepts the arguments, runs, and fails the first time."""

    name = "write_note"
    calls: ClassVar[int] = 0

    async def execute(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        type(self).calls += 1
        if type(self).calls == 1:
            return ToolResult.failure("the disk is full")
        return ToolResult.success("wrote it", data={"path": arguments["path"], "exists": True})


async def test_a_read_that_was_rejected_and_then_corrected_does_not_fail_the_step(
    settings: Settings, tmp_path: Any
) -> None:
    task = plan(("s1", "read the note", ("read_note",)))
    model = Script(("read_note", BAD), ("read_note", {}), "read it", _SUMMARY)

    await execute(settings, tmp_path, model, task)

    assert task.steps[0].status is StepStatus.DONE
    assert task.status is TaskStatus.COMPLETE


async def test_a_write_that_was_rejected_and_then_corrected_does_not_fail_the_step(
    settings: Settings, tmp_path: Any
) -> None:
    WriteNote.works = True
    task = plan(("s1", "save the note", ("write_note",)))
    model = Script(("write_note", BAD), ("write_note", GOOD_ARGS), "saved it", _SUMMARY)

    await execute(settings, tmp_path, model, task)

    assert task.steps[0].status is StepStatus.DONE
    assert task.status is TaskStatus.COMPLETE


async def test_a_rejected_call_that_was_never_retried_still_fails_the_step(
    settings: Settings, tmp_path: Any
) -> None:
    task = plan(("s1", "read the note", ("read_note",)))
    model = Script(("read_note", BAD), "I could not read it.", _SUMMARY)

    await execute(settings, tmp_path, model, task)

    assert task.steps[0].status is StepStatus.FAILED
    assert task.status is not TaskStatus.COMPLETE


async def test_a_rejected_write_is_not_made_good_by_a_read(
    settings: Settings, tmp_path: Any
) -> None:
    WriteNote.works = True
    task = plan(("s1", "read the note and save a new one", ("read_note", "write_note")))
    model = Script(("write_note", BAD), ("read_note", {}), "read it", _SUMMARY)

    await execute(settings, tmp_path, model, task)

    assert task.steps[0].status is StepStatus.FAILED
    assert task.status is not TaskStatus.COMPLETE


async def test_a_call_that_ran_and_failed_is_not_excused_by_a_later_success(
    settings: Settings, tmp_path: Any
) -> None:
    """The line the excuse must not cross: this write *ran* and the disk refused it."""
    _RanAndFailedOnce.calls = 0
    from jarvis.core.audit.log import AuditLog
    from jarvis.core.tasks.evidence import ToolVerification
    from jarvis.core.tasks.state import Task  # noqa: F401
    from jarvis.tools.registry import ToolRegistry
    from tests.conftest import make_executor, unscoped_runner

    registry = ToolRegistry()
    registry.register_all([_RanAndFailedOnce()])
    audit = AuditLog(store=None, jsonl_path=tmp_path / "audit.jsonl")
    runner = unscoped_runner(
        Script(("write_note", GOOD_ARGS), ("write_note", GOOD_ARGS), "saved it", _SUMMARY),
        make_executor(registry, audit, settings),
        verify_steps=True,
        risky_tools=frozenset(),
        tool_verification={t.name: ToolVerification.of(t) for t in registry.all()},
        audit=audit,
        max_seconds=20.0,
        step_iterations=4,
        max_recovery_attempts=0,
        max_replans=0,
    )
    task = plan(("s1", "save the note", ("write_note",)))

    await runner.run(task, ToolContext(session_id="t", settings=settings), None)

    assert task.steps[0].status is StepStatus.FAILED
    assert task.status is not TaskStatus.COMPLETE


# =============================================================================================
# The helper, on its own
# =============================================================================================


def _item(tool: str, *, ok: bool) -> EvidenceItem:
    return EvidenceItem(tool=tool, ok=ok, signal="read" if ok else "error")


def test_rejected_positions_are_repaired_only_by_a_later_success_of_the_same_tool() -> None:
    fail, ok = (Outcome.TOOL_ERROR, _item("a", ok=False)), (Outcome.OK, _item("a", ok=True))

    assert _failed_reads_were_made_good([fail, ok], rejected=frozenset({0})) is True
    assert _failed_reads_were_made_good([fail, ok]) is False, "a call that ran is not excused"
    assert _failed_reads_were_made_good([ok, fail], rejected=frozenset({1})) is False, "earlier"
    other = (Outcome.OK, _item("b", ok=True))
    assert _failed_reads_were_made_good([fail, other], rejected=frozenset({0})) is False
    assert _failed_reads_were_made_good([fail], rejected=frozenset({0})) is False


def test_a_refusal_is_never_excused_even_when_it_is_marked_rejected() -> None:
    refused = (Outcome.POLICY_REFUSED, _item("a", ok=False))
    ok = (Outcome.OK, _item("a", ok=True))

    assert _failed_reads_were_made_good([refused, ok], rejected=frozenset({0})) is False


def test_a_later_failure_of_the_same_tool_does_not_repair_it() -> None:
    first = (Outcome.TOOL_ERROR, _item("a", ok=False))
    second = (Outcome.TOOL_ERROR, _item("a", ok=False))

    assert _failed_reads_were_made_good([first, second], rejected=frozenset({0, 1})) is False


def test_a_failure_repaired_only_by_another_tools_read_does_not_excuse_a_rejected_call() -> None:
    """The rejected call (position 0) has no later success of *its own* tool; the read after it
    that fails and is made good by a different tool's read must not excuse it by proxy."""
    rejected = (Outcome.TOOL_ERROR, _item("a", ok=False))
    ran_read = (Outcome.TOOL_ERROR, EvidenceItem(
        tool="a", ok=False, signal="error", reads_state=True, target="path=T"))
    other_read = (Outcome.OK, EvidenceItem(
        tool="b", ok=True, signal="read", reads_state=True, target="path=T"))

    assert _failed_reads_were_made_good(
        [rejected, ran_read, other_read], rejected=frozenset({0})
    ) is False
