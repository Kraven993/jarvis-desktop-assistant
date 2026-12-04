r"""Gaps found by mutation testing of the terminal-state logic, each pinned by name.

    .venv\Scripts\python.exe -m pytest tests/test_terminal_truth_gaps.py -q

Every test here was written because a deliberate break of `completion.py`, `loop.py`, `runner.py` or
`workbench.py` went unnoticed by the first set. Two lessons recur. A unit test that builds a task
with no successful step is judged by the older "did anything happen?" rule before it reaches the
rule under test, so each of these starts with one real success. And "something blocks completion"
is a weak assertion when several things might: these name *which* step.
"""

from __future__ import annotations

from typing import Any, ClassVar

import pytest

from jarvis.config.settings import Settings
from jarvis.core.agent.outcome import TurnOutcome
from jarvis.core.tasks.completion import (
    _unresolved_step,
    blocks_completion,
    unfinished_plan,
)
from jarvis.core.tasks.criteria import CriterionKind, SuccessCriterion
from jarvis.core.tasks.state import (
    Outcome,
    PlanRevision,
    StepStatus,
    TaskStatus,
    VerificationState,
)
from jarvis.tools.base import ToolContext, ToolResult
from tests.test_terminal_truth import (
    GOOD,
    Script,
    WriteNote,
    _recovery,
    _step,
    _task,
    execute,
    plan,
)
from tests.test_terminal_truth_fumbled_calls import BAD, GOOD_ARGS
from tests.test_terminal_truth_revision_and_direct import _failed, _revision, _run


@pytest.fixture(autouse=True)
def _reset_tool_state() -> Any:
    """Tool behaviour lives on the classes; nothing may leak in from, or out to, other modules."""
    WriteNote.works = False
    yield
    WriteNote.works = False


def _with_success(*steps: Any) -> Any:
    return _task(GOOD("s0", StepStatus.DONE), *steps)


# =============================================================================================
# Recovery chains
# =============================================================================================


def test_a_recovery_that_failed_does_not_count_against_the_step_a_later_one_repaired() -> None:
    task = _with_success(
        _failed(),
        _recovery("s1-r1", "s1", StepStatus.FAILED, outcome=Outcome.TOOL_ERROR, ok=False,
                  verification=VerificationState.FAILED),
        _recovery("s1-r2", "s1", StepStatus.DONE),
    )

    assert blocks_completion(task) == ""


def test_a_failed_step_with_no_failed_call_on_record_is_not_a_finding() -> None:
    bare = _failed()
    bare.evidence = []

    assert "step [s1] failed" in blocks_completion(_with_success(bare))


def test_a_provider_failure_is_worded_as_one() -> None:
    cut = _step("s1", StepStatus.FAILED, Outcome.TRANSIENT, ok=False,
                verification=VerificationState.FAILED)

    assert "provider error" in blocks_completion(_with_success(cut))


def test_a_recovery_that_did_not_finish_does_not_repair_even_when_unverified() -> None:
    """With verification off a FAILED recovery carries NOT_REQUIRED; its status still says no."""
    task = _with_success(
        _failed(),
        _recovery("s1-r1", "s1", StepStatus.FAILED, outcome=Outcome.TOOL_ERROR, ok=False,
                  verification=VerificationState.NOT_REQUIRED),
    )

    assert "step [s1]" in blocks_completion(task)


def test_a_recovery_whose_verification_failed_does_not_repair() -> None:
    task = _with_success(
        _failed(), _recovery("s1-r1", "s1", StepStatus.DONE,
                             verification=VerificationState.FAILED),
    )

    assert "step [s1]" in blocks_completion(task)


# =============================================================================================
# Revisions -- the sentence names the step that did not deliver, not merely 'something'
# =============================================================================================


def _revised(*steps: Any, revisions: list[PlanRevision]) -> Any:
    task = _with_success(*steps)
    task.revisions = revisions
    return task


def test_a_revision_whose_own_step_failed_still_names_the_original() -> None:
    failed_again = _step("r2", StepStatus.FAILED, Outcome.TOOL_ERROR, ok=False,
                         verification=VerificationState.FAILED)
    task = _revised(_failed(), GOOD("r1", StepStatus.DONE), failed_again,
                    revisions=[_revision("s1", ("r1", "r2"))])

    assert "step [s1]" in blocks_completion(task)


def test_a_revision_with_an_unfinished_step_still_names_the_original() -> None:
    task = _revised(_failed(), GOOD("r1", StepStatus.DONE), _step("r2", StepStatus.PENDING),
                    revisions=[_revision("s1", ("r1", "r2"))])

    assert "step [s1]" in blocks_completion(task)


def test_a_revision_that_only_skipped_things_names_the_original() -> None:
    skipped = _step("r1", StepStatus.SKIPPED, Outcome.EMPTY, ok=False,
                    verification=VerificationState.NOT_REQUIRED)
    task = _revised(_failed(), skipped, revisions=[_revision("s1", ("r1",))])

    assert "step [s1]" in blocks_completion(task)


def test_a_chain_of_revisions_is_followed_to_its_end() -> None:
    """s1 failed; the plan was revised into r1 (which also failed) and r3; r1 was itself revised
    into r2, which delivered. Every step is accounted for."""
    task = _revised(
        _failed(), _failed("r1"), GOOD("r2", StepStatus.DONE), GOOD("r3", StepStatus.DONE),
        revisions=[_revision("s1", ("r1", "r3")), _revision("r1", ("r2",))],
    )

    assert blocks_completion(task) == ""


def test_a_malformed_revision_loop_terminates_and_blocks() -> None:
    task = _revised(
        _failed("a"), _failed("b"), GOOD("c", StepStatus.DONE),
        revisions=[_revision("a", ("b", "c")), _revision("b", ("a", "c"))],
    )

    assert "step [a]" in blocks_completion(task)


# =============================================================================================
# The unfinished-plan question, asked directly
# =============================================================================================


def test_a_proven_objective_excuses_an_unfinished_plan_when_asked_directly() -> None:
    task = _with_success(_step("s2", StepStatus.PENDING))
    assert "never ran" in unfinished_plan(task)

    task.criteria = [
        SuccessCriterion(
            criterion_id="c1", description="the tests pass",
            kind=CriterionKind.COMMAND_SUCCEEDED, target="tests",
            status=VerificationState.VERIFIED, evidence="run_task: tests exited 0",
        )
    ]
    assert unfinished_plan(task) == ""


def test_the_failed_step_is_named_before_the_unfinished_one() -> None:
    task = _with_success(_failed(), _step("s2", StepStatus.PENDING))

    assert _unresolved_step(task) == "step [s1] failed"
    assert blocks_completion(task).startswith("step [s1] failed; also the plan did not finish")


# =============================================================================================
# The direct route: a retry must be of the same tool, and must have worked
# =============================================================================================


class _OtherWrite(WriteNote):
    """A different tool that writes to the same path and works."""

    name = "write_other"
    works: ClassVar[bool] = True

    async def execute(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        return ToolResult.success("wrote it", data={"path": arguments["path"], "exists": True})


async def test_g_a_different_tool_writing_the_same_path_does_not_repair_a_failed_write(
    settings: Settings, tmp_path: Any
) -> None:
    result = await _run(
        settings, tmp_path, [WriteNote(), _OtherWrite()],
        [("write_note", GOOD_ARGS), ("write_other", GOOD_ARGS), "Saved."],
    )

    assert result.outcome is TurnOutcome.INCONCLUSIVE


async def test_g_a_retry_that_also_failed_repairs_nothing(
    settings: Settings, tmp_path: Any
) -> None:
    result = await _run(
        settings, tmp_path, [WriteNote()],
        [("write_note", GOOD_ARGS), ("write_note", GOOD_ARGS), "Saved."],
    )

    assert result.outcome is TurnOutcome.INCONCLUSIVE


# =============================================================================================
# A rejected call does not disturb what a step already expected
# =============================================================================================


async def test_a_rejected_call_leaves_an_expectation_set_by_an_earlier_real_one(
    settings: Settings, tmp_path: Any
) -> None:
    WriteNote.works = True
    task = plan(("s1", "save the note", ("write_note",)))
    other = {"path": "notes/c.txt"}
    model = Script(
        ("write_note", GOOD_ARGS), ("write_note", BAD), ("write_note", other), "saved", "Done."
    )

    await execute(settings, tmp_path, model, task, step_iterations=5)

    step = task.steps[0]
    assert step.status is StepStatus.DONE
    assert step.expected_target == "path=notes/b.txt", "the first, real call's aim stands"
    assert task.status is TaskStatus.COMPLETE
