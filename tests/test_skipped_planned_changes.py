r"""A planned change that was skipped is work that did not happen -- not "nothing left to do".

    .venv\Scripts\python.exe -m pytest tests/test_skipped_planned_changes.py -q

Found by the Phase 15 isolated offline check. Through the production composition, the first step
searched the brief and found nothing; recovery and plan revision were both rejected; the outline,
the answer and the check were skipped because they had nothing to work from -- and the task
reported "task complete (4/4 steps)" with turn outcome SUCCESS, while the same reply's assignment
report said "INCONCLUSIVE -- nothing to review". Skipping was right; calling it complete was not.

The rule now: a skipped step whose *plan* was to change something (the registry's declarations,
`TaskRunner._plans_a_change`) stays outstanding unless the user's own criterion proves the
objective, or a recovery / accepted revision actually delivers the change. A skipped *read* is
still nothing owed, and a search that found nothing is still a true answer.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, ClassVar

import pytest

from jarvis.config.settings import Settings
from jarvis.core.agent.outcome import TurnOutcome
from jarvis.core.tasks.criteria import criteria_for_request
from jarvis.core.tasks.state import Step, StepStatus, Task, TaskStatus
from jarvis.tools.base import Tool, ToolContext, ToolResult
from tests.test_final_review_safety import (
    TARGET,
    ReadNote,
    Script,
    World,
    WriteNote,
    proposal,
    revision,
    run,
    said,
)

_QUERY: dict[str, Any] = {
    "type": "object",
    "properties": {"query": {"type": "string"}},
    "additionalProperties": False,
}


class FindItem(Tool):
    """A search. Finds nothing for its first `misses` calls, then finds the item."""

    name = "find_item"
    description = "Search for the item."
    reads_state = True
    risk = 0  # SAFE
    evidence_fields: ClassVar[tuple[str, ...]] = ("count",)
    parameters: ClassVar[dict[str, Any]] = _QUERY
    misses: ClassVar[int] = 99
    calls: ClassVar[int] = 0

    async def execute(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        type(self).calls += 1
        if type(self).calls <= type(self).misses:
            return ToolResult.success("nothing matched", data={"count": 0, "empty": True})
        return ToolResult.success("found one item", data={"count": 1})


class Tests(Tool):
    """Like `run_task` on the diagnostic `tests` task (it reports `check`)."""

    name = "run_task"
    description = "Run the tests."
    changes_state = True
    risk = 0  # SAFE
    evidence_fields: ClassVar[tuple[str, ...]] = ("command", "exit_code", "timed_out", "check")
    evidence_fields_on_failure: ClassVar[tuple[str, ...]] = (
        "command", "exit_code", "timed_out", "check",
    )
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {"task": {"type": "string"}},
        "additionalProperties": False,
    }
    exit_code: ClassVar[int] = 0

    async def execute(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        code = type(self).exit_code
        data = {"command": "tests", "exit_code": code, "timed_out": False, "check": True}
        return ToolResult(ok=code == 0, content=f"tests exited {code}", data=data)


@pytest.fixture(autouse=True)
def _reset_tools() -> Any:
    FindItem.misses, FindItem.calls = 99, 0
    Tests.exit_code = 0
    World.written, World.read_calls, World.fail_read_call, World.slow_calls = [], 0, 0, 0
    yield
    World.written = []


def find_then_write(*, then_read: bool = False) -> Task:
    task = Task(objective=f"find the item and record it in {TARGET}")
    task.steps = [
        Step("s0", "look around", expected_tools=("read_note",)),
        Step("s1", "find the item", expected_tools=("find_item",)),
        Step("s2", f"record it in {TARGET}", expected_tools=("write_note",), depends_on=("s1",)),
    ]
    if then_read:
        task.steps.append(
            Step("s3", "read the record back", expected_tools=("read_note",), depends_on=("s2",))
        )
    return task


NO_RECOVERY = json.dumps({"objective": "", "tools": []})
NO_REVISION = json.dumps({"why": "nothing to do", "steps": []})


# =============================================================================================
# The defect: an EMPTY dependency, recovery and revision both rejected
# =============================================================================================


async def test_a_planned_change_skipped_after_an_empty_dependency_is_not_complete(
    settings: Settings, tmp_path: Path
) -> None:
    model = Script(
        ("read_note", {"path": "index"}), "looked",
        ("find_item", {"query": "the item"}), "nothing matched",
        NO_RECOVERY,   # recovery: no alternative
        NO_REVISION,   # revision: no steps -> rejected by validation (no repair retry)
        "I looked for the item.",
    )

    task = await run(settings, tmp_path, find_then_write(then_read=True), model,
                     tools=[ReadNote(), WriteNote(), FindItem()], recoveries=1, replans=1)

    s1, s2, s3 = task.step("s1"), task.step("s2"), task.step("s3")
    assert s1 is not None and s1.status is StepStatus.EMPTY
    assert s2 is not None and s2.status is StepStatus.SKIPPED and s2.verify_required
    assert s3 is not None and s3.status is StepStatus.SKIPPED and not s3.verify_required, (
        "a skipped read is not a planned change"
    )
    assert task.recoveries and not any(r.accepted for r in task.recoveries)
    assert not any(r.accepted for r in task.revisions)
    assert World.written == []
    assert task.status is TaskStatus.INCONCLUSIVE, said(task)
    text = said(task)
    assert text.startswith("Not complete: step [s2] was never run (s1 produced no result")
    assert "so the change it planned was not made" in text


async def test_a_skipped_step_that_only_read_leaves_nothing_owed(
    settings: Settings, tmp_path: Path
) -> None:
    """A search that found nothing is a true answer; the read that would have followed it is
    not work left undone."""
    task = Task(objective="find the item and show it")
    task.steps = [
        Step("s0", "look around", expected_tools=("read_note",)),
        Step("s1", "find the item", expected_tools=("find_item",)),
        Step("s2", "show what was found", expected_tools=("read_note",), depends_on=("s1",)),
    ]
    model = Script(
        ("read_note", {"path": "index"}), "looked",
        ("find_item", {"query": "the item"}), "nothing matched",
        NO_RECOVERY, NO_REVISION,
        "There is no such item.",
    )

    await run(settings, tmp_path, task, model, tools=[ReadNote(), FindItem()],
              recoveries=1, replans=1)

    assert task.step("s2").status is StepStatus.SKIPPED  # type: ignore[union-attr]
    assert task.status is TaskStatus.COMPLETE, said(task)


# =============================================================================================
# A recovery or revision that genuinely delivers the change
# =============================================================================================


async def test_a_recovery_that_finds_the_item_lets_the_planned_change_run_and_complete(
    settings: Settings, tmp_path: Path
) -> None:
    FindItem.misses = 1
    model = Script(
        ("read_note", {"path": "index"}), "looked",
        ("find_item", {"query": "the item"}), "nothing matched",
        proposal("search more broadly", "find_item"),
        ("find_item", {"query": "item"}), "found it",
        ("write_note", {"path": TARGET}), "recorded it",
        "Found and recorded the item.",
    )

    task = await run(settings, tmp_path, find_then_write(), model,
                     tools=[ReadNote(), WriteNote(), FindItem()], recoveries=1)

    assert task.step("s2").status is StepStatus.DONE  # type: ignore[union-attr]
    assert World.written == [TARGET]
    assert task.status is TaskStatus.COMPLETE, said(task)


async def test_an_accepted_revision_that_makes_the_change_completes(
    settings: Settings, tmp_path: Path
) -> None:
    FindItem.misses = 1
    model = Script(
        ("read_note", {"path": "index"}), "looked",
        ("find_item", {"query": "the item"}), "nothing matched",
        revision(("r1", "search the archive", ("find_item",)),
                 ("r2", f"record it in {TARGET}", ("write_note",))),
        ("find_item", {"query": "archive"}), "found it",
        ("write_note", {"path": TARGET}), "recorded it",
        "Found it in the archive and recorded it.",
    )

    task = await run(settings, tmp_path, find_then_write(), model,
                     tools=[ReadNote(), WriteNote(), FindItem()], recoveries=0, replans=1)

    assert [r.accepted for r in task.revisions] == [True]
    assert task.step("s2") is None, "the revision replaced the pending step"
    assert World.written == [TARGET]
    assert task.status is TaskStatus.COMPLETE, said(task)


# =============================================================================================
# Preserved: legitimate negative information, and the user's own criterion
# =============================================================================================


async def test_reporting_failing_tests_is_still_a_complete_task(
    settings: Settings, tmp_path: Path
) -> None:
    Tests.exit_code = 1
    task = Task(objective="run the tests and tell me what fails")
    task.steps = [Step("s1", "run the tests", expected_tools=("run_task",))]
    model = Script(("run_task", {"task": "tests"}), "two fail", "Two tests fail.")

    await run(settings, tmp_path, task, model, tools=[Tests()])

    assert task.status is TaskStatus.COMPLETE, said(task)
    assert "check ran and reported failure" in task.final_answer


async def test_the_users_criterion_proves_a_skipped_conditional_fix_was_unnecessary(
    settings: Settings, tmp_path: Path
) -> None:
    """"Make sure the tests pass": nothing was found to fix, the fix was skipped, and the tests
    pass -- the objective is proven, so the skipped change was optional."""
    request = "fix anything broken and make sure the tests pass"
    task = Task(objective=request, criteria=criteria_for_request(request))
    task.steps = [
        Step("s1", "find what is broken", expected_tools=("find_item",)),
        Step("s2", "fix it", expected_tools=("write_note",), depends_on=("s1",)),
        Step("s3", "run the tests", expected_tools=("run_task",)),
    ]
    model = Script(
        ("find_item", {"query": "broken"}), "nothing is broken",
        NO_RECOVERY, NO_REVISION,
        ("run_task", {"task": "tests"}), "all pass",
        "Nothing was broken; the tests pass.",
    )

    await run(settings, tmp_path, task, model, tools=[FindItem(), WriteNote(), Tests()],
              recoveries=1, replans=1)

    assert task.step("s2").status is StepStatus.SKIPPED  # type: ignore[union-attr]
    assert task.criteria and task.criteria[0].satisfied
    assert task.status is TaskStatus.COMPLETE, said(task)


async def test_without_that_criterion_the_same_skipped_fix_stays_outstanding(
    settings: Settings, tmp_path: Path
) -> None:
    task = Task(objective="fix anything broken")
    task.steps = [
        Step("s1", "find what is broken", expected_tools=("find_item",)),
        Step("s2", "fix it", expected_tools=("write_note",), depends_on=("s1",)),
    ]
    model = Script(
        ("find_item", {"query": "broken"}), "nothing is broken",
        NO_RECOVERY, NO_REVISION,
        "Nothing was broken.",
    )

    await run(settings, tmp_path, task, model, tools=[FindItem(), WriteNote()],
              recoveries=1, replans=1)

    assert task.status is TaskStatus.INCONCLUSIVE
    assert "step [s2] was never run" in said(task)


# =============================================================================================
# The assignment path, through the production composition
# =============================================================================================


async def test_the_isolated_check_shape_is_inconclusive_everywhere_the_user_looks(
    monkeypatch: pytest.MonkeyPatch, settings: Settings, tmp_path: Path,
) -> None:
    """The exact shape the isolated check found: a search of the synthetic brief that matches
    nothing, recovery and revision rejected, the writes skipped. The task, the turn outcome, the
    console line and the report must all say the same thing -- and none of them 'complete'."""
    import asyncio

    from tests.document_fixtures import text_layer_pdf
    from tests.phase15_harness import RoleLLM, build_stack, create, fs_oracle, plan_of
    from tests.test_console_stdin import Keyboard
    from tests.test_phase15_production_stack import live_flow

    keys = Keyboard()
    llm = RoleLLM(
        plan=plan_of(
            ("Read the brief and list what must be produced", False, []),
            ("Create a structured outline of the answer", True, [1]),
            ("Write the full answer using the outline", True, [2]),
            ("Check the answer covers the requirement", False, [3]),
        ),
        steps=[
            [("search_document", {"path": "documents/brief.pdf",
                                  "query": "qwxzvq plokmjn"})],
            "Nothing in the brief matched.",
            [create("outline.md", "# Outline\n")], "Created it.",
        ],
        recovery=[NO_RECOVERY],
    )
    stack = build_stack(monkeypatch, settings, tmp_path, keys, llm)
    try:
        (stack.documents / "brief.pdf").write_bytes(text_layer_pdf())
        before = fs_oracle(stack.documents)
        buf = stack.attach_console()
        result = await live_flow(stack, [])

        task = stack.task
        assert task.step("s1").status is StepStatus.EMPTY, stack.describe(result)
        assert task.status is TaskStatus.INCONCLUSIVE, stack.describe(result)
        assert result.outcome is TurnOutcome.INCONCLUSIVE
        shown = buf.getvalue()
        assert "task complete" not in shown and "task inconclusive" in shown
        assert "Status: INCONCLUSIVE" in result.text and "Status: PREPARED" not in result.text
        assert "The run did not finish: step [s2] was never run" in result.text, result.text
        assert stack.keys.prompts == [], "no write was ever proposed"
        assert fs_oracle(stack.documents) == before
        assert stack.classroom.writes == []
    finally:
        keys.release_all()  # what the production-stack `keys` fixture does at teardown
        await asyncio.sleep(0.05)
        stack.close()
