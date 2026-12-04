r"""Revision supersession and the direct route -- the other two shapes of the same invariant.

    .venv\Scripts\python.exe -m pytest tests/test_terminal_truth_revision_and_direct.py -q

`tests/test_terminal_truth.py` pins the plan-step rule. Two things sit beside it:

* A plan revised *around* a failed step (Phase 9B's adaptation) is one finished task when the
  revision's steps delivered -- and only then, and only for the step that triggered it.
* The direct route has no plan, so it had its own copy of the defect: one flag, "did any call
  establish a fact?", which a read early in the turn answered for a write that failed later.
"""

from __future__ import annotations

from typing import Any, ClassVar

import pytest

from jarvis.config.settings import Settings
from jarvis.core.agent.outcome import TurnOutcome
from jarvis.core.audit.log import AuditLog
from jarvis.core.tasks.completion import blocks_completion, incomplete_reason
from jarvis.core.tasks.state import (
    Outcome,
    PlanRevision,
    Step,
    StepStatus,
    TaskStatus,
    VerificationState,
)
from jarvis.tools.base import ToolContext, ToolResult
from jarvis.tools.builtin.clarify import AskUserTool
from jarvis.tools.registry import ToolRegistry
from tests.conftest import make_executor
from tests.test_terminal_truth import (
    GOOD,
    ReadNote,
    RunSuite,
    Script,
    WriteNote,
    _step,
    _task,
)

# =============================================================================================
# A failed step that the plan was revised around
# =============================================================================================


def _revision(trigger: str, introduced: tuple[str, ...], *, accepted: bool = True) -> PlanRevision:
    return PlanRevision(
        step_id=trigger, trigger="step did not succeed", accepted=accepted, introduced=introduced
    )


def _failed(sid: str = "s1") -> Step:
    return _step(sid, StepStatus.FAILED, Outcome.TOOL_ERROR, ok=False,
                 verification=VerificationState.FAILED)


def test_a_failure_the_plan_was_revised_around_is_history_once_the_revision_delivered() -> None:
    """Phase 9B: the tests ran at an assumed path and failed, the real path was found, and they
    ran there. One finished task, not a failed one."""
    task = _task(
        GOOD("s0", StepStatus.DONE), _failed(), GOOD("r1", StepStatus.DONE),
        GOOD("r2", StepStatus.DONE),
    )
    task.revisions = [_revision("s1", ("r1", "r2"))]

    assert blocks_completion(task) == ""


def test_a_failed_write_the_plan_was_revised_around_still_blocks_unless_the_revision_wrote_it(
) -> None:
    """Phase 15 final-gate review. A revision triggered by a failed *write* supersedes it only
    when one of its steps made that change -- state-changing, verified, same target."""
    failed = _step("s1", StepStatus.FAILED, Outcome.TOOL_ERROR, ok=False, verify_required=True,
                   expected_target="path=a", verification=VerificationState.FAILED)
    reads_only = _task(GOOD("s0", StepStatus.DONE), failed, GOOD("r1", StepStatus.DONE))
    reads_only.revisions = [_revision("s1", ("r1",))]
    assert "step [s1] failed" in blocks_completion(reads_only)

    rewrote = _step("r1", StepStatus.DONE, verify_required=True, expected_target="path=a")
    repaired = _task(GOOD("s0", StepStatus.DONE), failed, rewrote)
    repaired.revisions = [_revision("s1", ("r1",))]
    assert blocks_completion(repaired) == ""


@pytest.mark.parametrize(
    ("label", "second"),
    [
        (
            "the revision's own step failed",
            lambda: _step("r2", StepStatus.FAILED, Outcome.TOOL_ERROR, ok=False,
                          verification=VerificationState.FAILED),
        ),
        ("the revision's own step is unfinished", lambda: _step("r2", StepStatus.PENDING)),
        (
            "the revision's own change was never confirmed",
            lambda: _step("r2", StepStatus.DONE, verify_required=True,
                          verification=VerificationState.INCONCLUSIVE),
        ),
    ],
)
def test_a_revision_that_did_not_itself_deliver_repairs_nothing(label: str, second: Any) -> None:
    task = _task(GOOD("s0", StepStatus.DONE), _failed(), GOOD("r1", StepStatus.DONE), second())
    task.revisions = [_revision("s1", ("r1", "r2"))]

    assert blocks_completion(task), label


def test_a_revision_triggered_by_a_different_step_repairs_nothing() -> None:
    task = _task(
        GOOD("s0", StepStatus.DONE), _failed(), GOOD("s2", StepStatus.DONE),
        GOOD("r1", StepStatus.DONE),
    )
    task.revisions = [_revision("s2", ("r1",))]

    assert "step [s1]" in blocks_completion(task)


def test_a_rejected_revision_repairs_nothing() -> None:
    task = _task(GOOD("s0", StepStatus.DONE), _failed(), GOOD("r1", StepStatus.DONE))
    task.revisions = [_revision("s1", ("r1",), accepted=False)]

    assert blocks_completion(task)


def test_a_revision_that_introduced_only_skipped_steps_repairs_nothing() -> None:
    skipped = _step("r1", StepStatus.SKIPPED, Outcome.EMPTY, ok=False,
                    verification=VerificationState.NOT_REQUIRED)
    task = _task(GOOD("s0", StepStatus.DONE), _failed(), skipped)
    task.revisions = [_revision("s1", ("r1",))]

    assert blocks_completion(task)


def test_a_self_referencing_revision_chain_terminates() -> None:
    """A malformed record must not recurse forever: each step 'revised' by the next."""
    task = _task(GOOD("s0", StepStatus.DONE), _failed("a"), _failed("b"))
    task.revisions = [_revision("a", ("b",)), _revision("b", ("a",))]

    assert blocks_completion(task)


def test_both_reasons_are_given_when_a_step_failed_and_another_never_ran() -> None:
    task = _task(GOOD("s0", StepStatus.DONE), _failed(), _step("s2", StepStatus.PENDING))

    block = blocks_completion(task)

    assert "step [s1] failed" in block and "step s2 never ran" in block


def test_why_a_finished_task_is_not_complete_can_be_asked_after_the_fact() -> None:
    """The report path: the task is already INCONCLUSIVE, and the reason is the work's."""
    task = _task(GOOD("s0", StepStatus.DONE), _failed())
    task.status = TaskStatus.INCONCLUSIVE

    assert "already ended" in blocks_completion(task)
    assert incomplete_reason(task) == "step [s1] failed"


# =============================================================================================
# G. The direct route
# =============================================================================================


def _direct_loop(llm: Any, registry: ToolRegistry, audit: AuditLog, settings: Settings) -> Any:
    from jarvis.core.agent.context import ContextBuilder
    from jarvis.core.agent.loop import AgentLoop
    from jarvis.memory.working import WorkingMemory

    return AgentLoop(
        llm=llm,
        registry=registry,
        executor=make_executor(registry, audit, settings),
        context_builder=ContextBuilder(WorkingMemory(3000)),
        settings=settings,
    )


async def _run(settings: Settings, tmp_path: Any, tools: list[Any], turns: list[Any]) -> Any:
    registry = ToolRegistry()
    registry.register_all(tools)
    audit = AuditLog(store=None, jsonl_path=tmp_path / "audit.jsonl")
    return await _direct_loop(Script(*turns), registry, audit, settings).run("do it", "s1")


def _call(name: str, **arguments: Any) -> tuple[str, dict[str, Any]]:
    return (name, arguments)


class _Undeclared(WriteNote):
    """A write that succeeds and declares no post-state, so nothing it returns is a fact."""

    name = "write_note"
    evidence_fields: ClassVar[tuple[str, ...]] = ()

    async def execute(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        return ToolResult.success("wrote it")


class _Flaky(WriteNote):
    """Fails the first time it is called, then works."""

    name = "write_note"
    calls: ClassVar[int] = 0

    async def execute(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        type(self).calls += 1
        if type(self).calls == 1:
            return ToolResult.failure("try again")
        return ToolResult.success("wrote it", data={"path": arguments["path"], "exists": True})


@pytest.fixture(autouse=True)
def _reset_flaky() -> Any:
    _Flaky.calls = 0
    WriteNote.works = False
    yield


async def test_g_a_successful_read_then_a_failed_write_is_not_a_success(
    settings: Settings, tmp_path: Any
) -> None:
    result = await _run(
        settings, tmp_path, [ReadNote(), WriteNote()],
        [_call("read_note"), _call("write_note", path="notes/b.txt"), "All saved."],
    )

    assert result.outcome is TurnOutcome.INCONCLUSIVE


async def test_g_the_same_turn_with_a_working_write_is_a_success(
    settings: Settings, tmp_path: Any
) -> None:
    WriteNote.works = True

    result = await _run(
        settings, tmp_path, [ReadNote(), WriteNote()],
        [_call("read_note"), _call("write_note", path="notes/b.txt"), "Saved."],
    )

    assert result.outcome is TurnOutcome.SUCCESS


async def test_g_an_earlier_read_does_not_vouch_for_a_later_unconfirmed_write(
    settings: Settings, tmp_path: Any
) -> None:
    result = await _run(
        settings, tmp_path, [ReadNote(), _Undeclared()],
        [_call("read_note"), _call("write_note", path="notes/b.txt"), "Saved."],
    )

    assert result.outcome is TurnOutcome.INCONCLUSIVE


async def test_g_a_later_read_that_is_not_about_the_written_target_does_not_vouch_for_it(
    settings: Settings, tmp_path: Any
) -> None:
    """Corrected in the Phase 15 final-gate review. This test used to assert SUCCESS: any fact
    declared after a write was taken as its read-back. `read_note` names no target, so its fact
    is about no particular file -- it cannot confirm that `n` was written. Read-backs bound to
    the written target are pinned in `tests/test_direct_route_binding.py`."""
    result = await _run(
        settings, tmp_path, [ReadNote(), _Undeclared()],
        [_call("write_note", path="n"), _call("read_note"), "Saved and checked."],
    )

    assert result.outcome is TurnOutcome.INCONCLUSIVE


async def test_g_a_failed_write_that_was_retried_successfully_is_a_success(
    settings: Settings, tmp_path: Any
) -> None:
    result = await _run(
        settings, tmp_path, [_Flaky()],
        [_call("write_note", path="notes/b.txt"), _call("write_note", path="notes/b.txt"), "Ok."],
    )

    assert result.outcome is TurnOutcome.SUCCESS


async def test_g_a_retry_of_a_different_target_does_not_repair_the_failed_one(
    settings: Settings, tmp_path: Any
) -> None:
    result = await _run(
        settings, tmp_path, [_Flaky()],
        [_call("write_note", path="notes/a.txt"), _call("write_note", path="notes/z.txt"), "Ok."],
    )

    assert result.outcome is TurnOutcome.INCONCLUSIVE


async def test_g_a_failed_write_is_not_repaired_by_a_read_of_the_same_thing(
    settings: Settings, tmp_path: Any
) -> None:
    result = await _run(
        settings, tmp_path, [ReadNote(), WriteNote()],
        [_call("write_note", path="notes/b.txt"), _call("read_note"), "Ok."],
    )

    assert result.outcome is TurnOutcome.INCONCLUSIVE


async def test_g_an_honest_failing_command_after_a_read_is_still_a_success(
    settings: Settings, tmp_path: Any
) -> None:
    result = await _run(
        settings, tmp_path, [ReadNote(), RunSuite()],
        [_call("read_note"), _call("run_task", task="tests"), "Two tests fail."],
    )

    assert result.outcome is TurnOutcome.SUCCESS


async def test_g_a_question_for_the_user_is_blocked_whatever_else_the_turn_did(
    settings: Settings, tmp_path: Any
) -> None:
    result = await _run(
        settings, tmp_path, [ReadNote(), AskUserTool()],
        [_call("read_note"), _call("ask_user", question="Which note?"), "Which note?"],
    )

    assert result.outcome is TurnOutcome.BLOCKED


async def test_g_a_turn_that_only_read_things_is_a_success(
    settings: Settings, tmp_path: Any
) -> None:
    result = await _run(
        settings, tmp_path, [ReadNote()], [_call("read_note"), "It says hello."]
    )

    assert result.outcome is TurnOutcome.SUCCESS
