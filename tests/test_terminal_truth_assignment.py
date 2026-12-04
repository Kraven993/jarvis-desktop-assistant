r"""The assignment path may not call a run prepared that its own task does not call complete.

    .venv\Scripts\python.exe -m pytest tests/test_terminal_truth_assignment.py -q

`tests/test_terminal_truth.py` pins the shared completion boundary. This is the same invariant
where it ends up in front of the user for the one workflow that matters most: an assignment run
through the production composition (`build_application` -> registry -> executor -> runner ->
agent loop -> coordinator -> workbench). Two things are checked from the outside, against a
SHA-256 walk of the real directory rather than against JARVIS's own account of itself:

* a run whose last required step failed after two real writes is INCONCLUSIVE end to end, and what
  the person reads says so -- never "complete", never "PREPARED";
* the workbench cannot be talked into PREPARED by a draft that happens to pass its file checks when
  the run that wrote it did not finish.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from jarvis.config.settings import Settings
from jarvis.core.agent.outcome import TurnOutcome
from jarvis.core.assignments.models import PreparationOutcome
from jarvis.core.assignments.workbench import (
    PreparationState,
    _outcome_the_run_earned,
    _state_for,
)
from jarvis.core.tasks.state import StepStatus, TaskStatus
from tests.phase15_harness import RoleLLM, create, fs_oracle, read
from tests.test_console_stdin import Keyboard
from tests.test_phase15_production_stack import (
    _ANSWER,
    _OUTLINE,
    FOUR_STEPS,
    _stack,
    keys,  # noqa: F401  (the fixture)
    live_flow,
)


def _run_steps(final: Any) -> RoleLLM:
    return RoleLLM(
        plan=FOUR_STEPS,
        steps=[
            "Read the brief.",
            [create("outline.md", _OUTLINE)], "Created it.",
            [create("answer.md", _ANSWER)], "Wrote it.",
            final, "Checked it.",
        ],
    )


async def test_two_real_writes_then_a_failed_final_step_is_inconclusive_end_to_end(
    monkeypatch: pytest.MonkeyPatch, settings: Settings, tmp_path: Path, keys: Keyboard,  # noqa: F811
) -> None:
    stack = _stack(monkeypatch, settings, tmp_path, keys, _run_steps([read("missing.md")]))
    buf = stack.attach_console()
    try:
        result = await live_flow(stack, ["y", "y"])

        by_id = {s.step_id: s for s in stack.task.steps}
        s2, s3, s4 = by_id["s2"], by_id["s3"], by_id["s4"]
        assert (s2.status, s3.status, s4.status) == (
            StepStatus.DONE, StepStatus.DONE, StepStatus.FAILED,
        )
        assert len(fs_oracle(stack.documents)) == 2, "the two approved writes really happened"

        assert stack.task.status is TaskStatus.INCONCLUSIVE, stack.describe(result)
        assert result.outcome is TurnOutcome.INCONCLUSIVE
        shown = buf.getvalue()
        assert "task complete" not in shown
        text = result.text
        assert "Status: PREPARED" not in text
        assert "Status: INCONCLUSIVE" in text, text
        # The files look fine; the report must not let that be the whole story.
        assert "The run did not finish: step [s4] failed." in text, text
        assert text.index("The run did not finish") < text.index("Status:")
        assert "finished" not in text.replace("did not finish", "")
    finally:
        stack.close()


async def test_the_same_run_with_a_working_final_step_completes(
    monkeypatch: pytest.MonkeyPatch, settings: Settings, tmp_path: Path, keys: Keyboard,  # noqa: F811
) -> None:
    """The control: nothing above is simply 'every assignment run is incomplete'."""
    stack = _stack(monkeypatch, settings, tmp_path, keys, _run_steps([read("answer.md")]))
    try:
        result = await live_flow(stack, ["y", "y"])

        assert all(s.status is StepStatus.DONE for s in stack.task.steps), stack.describe(result)
        assert stack.task.status is TaskStatus.COMPLETE
        assert result.outcome is TurnOutcome.SUCCESS
        assert "did not finish" not in result.text, result.text
    finally:
        stack.close()


# =============================================================================================
# The workbench's own gate
# =============================================================================================


class _Task:
    def __init__(self, status: TaskStatus) -> None:
        self.status = status


@pytest.mark.parametrize(
    "status", [TaskStatus.FAILED, TaskStatus.INCONCLUSIVE, TaskStatus.EXECUTING]
)
def test_passing_file_checks_cannot_make_an_unfinished_run_prepared(status: TaskStatus) -> None:
    outcome, reason = _outcome_the_run_earned(
        _Task(status), PreparationOutcome.PREPARED, "a draft exists and 2/2 requirement(s) verified"
    )

    assert outcome is PreparationOutcome.INCONCLUSIVE
    assert "2/2 requirement(s) verified" in reason, "what did pass is still reported"
    assert "did not finish cleanly" in reason and "not reported as prepared" in reason
    assert _state_for(_Task(status), PreparationOutcome.PREPARED) is PreparationState.INCONCLUSIVE


def test_a_complete_run_with_passing_checks_is_prepared() -> None:
    task = _Task(TaskStatus.COMPLETE)

    assert _outcome_the_run_earned(task, PreparationOutcome.PREPARED, "r") == (
        PreparationOutcome.PREPARED, "r",
    )
    assert _state_for(task, PreparationOutcome.PREPARED) is PreparationState.PREPARED


@pytest.mark.parametrize(
    "outcome",
    [
        PreparationOutcome.PARTIALLY_PREPARED,
        PreparationOutcome.INCONCLUSIVE,
        PreparationOutcome.BLOCKED,
        PreparationOutcome.NOT_STARTED,
    ],
)
def test_only_prepared_is_ever_lowered(outcome: PreparationOutcome) -> None:
    assert _outcome_the_run_earned(_Task(TaskStatus.FAILED), outcome, "r") == (outcome, "r")
