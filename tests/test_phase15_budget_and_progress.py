r"""Phase 15 live trace 2, part 2: the budget exits, the progress line, the failed read, recovery.

    .venv\Scripts\python.exe -m pytest tests/test_phase15_budget_and_progress.py -q

* **Budget exits (D).** The tool-call and model-call exits in the run loop only ``ask()`` and
  ``break``; the ordinary settlement then decides. These pin that a run cut short by either
  is INCONCLUSIVE when a step never ran and nothing is proven -- and, as guards, that a proven
  objective, an unmet criterion, and a plan that finishes exactly on its budget are all
  unchanged.
* **Progress (J/K).** ``task inconclusive (6/7 steps)`` is compared with the *stored* task:
  the status word, the numerator (``Task.completed_steps`` = finished in any state, so failed
  and skipped steps count; a step that never ran does not) and the per-step lines.
* **The failed read (Q7).** Four different ways a read can fail are distinguishable by the
  message the tool gives -- so the live cause (a real, present, in-sandbox PDF that a text-only
  tool refuses) is identified from evidence, not assumed.
* **Recovery (I).** What the architecture does and does not allow after a failed read.
"""

from __future__ import annotations

import asyncio
import re
import sqlite3
from pathlib import Path
from typing import Any

import pytest

from jarvis.config.settings import Settings
from jarvis.core.audit.log import AuditLog
from jarvis.core.tasks.service import _risky_tool_names, _tool_capabilities, _tool_verification
from jarvis.core.tasks.state import Outcome, Step, StepStatus, Task, TaskStatus
from jarvis.tools.base import ToolContext
from jarvis.tools.builtin.filesystem import filesystem_tools
from jarvis.tools.registry import ToolRegistry
from tests.conftest import make_executor, unscoped_runner
from tests.phase15_harness import WORK_FOLDER, RoleLLM, build_stack, fs_oracle, plan_of
from tests.test_completion_contract import (  # noqa: F401 - _reset is an autouse fixture
    Script,
    _reset,
    build_runner,
    criteria_task,
)
from tests.test_console_stdin import Keyboard
from tests.test_phase15_production_stack import live_flow
from tests.test_phase15_unfinished_plan_trace import (
    SEVEN_STEPS,
    _call,
    _seed_pdfs,
    _trace_script,
)


@pytest.fixture
async def keys() -> Any:
    board = Keyboard()
    yield board
    board.release_all()
    await asyncio.sleep(0.05)


# =================================================================================
# D. The budget exits
# =================================================================================

_READ = ("read_file", {"path": "work/notes.md"})


async def _two_reads(
    settings: Settings, tmp_path: Path, llm: RoleLLM, **runner_kw: Any
) -> Task:
    work = tmp_path / "work"
    work.mkdir()
    (work / "notes.md").write_text("the notes\n", encoding="utf-8")
    settings.filesystem.roots = {"work": work}
    settings.filesystem.include_project_root = False
    registry = ToolRegistry()
    registry.register_all(filesystem_tools())
    executor = make_executor(registry, AuditLog(store=None, jsonl_path=None), settings, answers=[])
    runner = unscoped_runner(
        llm,
        executor,
        risky_tools=_risky_tool_names(registry),
        tool_capabilities=_tool_capabilities(registry),
        tool_write_paths={},
        tool_verification=_tool_verification(registry),
        verify_steps=True,
        **runner_kw,
    )
    task = Task(objective="read the notes twice", session_id="s")  # states no criteria
    task.steps = [
        Step("s1", "Read the notes", expected_tools=("read_file",)),
        Step("s2", "Read the notes again", expected_tools=("read_file",)),  # independent
    ]
    context = ToolContext(session_id="s", settings=settings)
    return await runner.run(task, context, registry.schemas())


async def test_the_tool_call_budget_exit_is_not_a_completion_when_a_step_never_ran(
    settings: Settings, tmp_path: Path
) -> None:
    llm = RoleLLM(plan="", steps=[[_READ], "I read them.", [_READ], "Again."])

    task = await _two_reads(settings, tmp_path, llm, max_tool_calls=1)

    assert task.step("s1").status is StepStatus.DONE  # type: ignore[union-attr]
    assert task.step("s2").status is StepStatus.PENDING  # type: ignore[union-attr]
    assert task.status is TaskStatus.INCONCLUSIVE
    assert "step s2 never ran" in task.failure_reason
    assert "stopped after 1 tool calls" in task.unresolved


async def test_the_model_call_budget_exit_is_not_a_completion_when_a_step_never_ran(
    settings: Settings, tmp_path: Path
) -> None:
    llm = RoleLLM(plan="", steps=[[_READ], "I read them.", [_READ], "Again."])

    task = await _two_reads(settings, tmp_path, llm, max_model_calls=2)

    assert task.step("s2").status is StepStatus.PENDING  # type: ignore[union-attr]
    assert task.status is TaskStatus.INCONCLUSIVE
    assert "step s2 never ran" in task.failure_reason


async def test_a_plan_that_finishes_exactly_on_its_budget_still_completes(
    settings: Settings, tmp_path: Path
) -> None:
    """The guard: hitting the budget is not the problem; leaving a step unrun is."""
    llm = RoleLLM(plan="", steps=[[_READ], "I read them.", [_READ], "Again."])

    task = await _two_reads(settings, tmp_path, llm, max_tool_calls=2)

    assert [s.status for s in task.steps] == [StepStatus.DONE, StepStatus.DONE]
    assert task.status is TaskStatus.COMPLETE


async def test_a_proven_objective_still_completes_when_a_budget_ends_the_run(
    settings: Settings, tmp_path: Any
) -> None:
    """The user's own criterion was satisfied by trusted evidence before the budget ran out;
    a later speculative step never running does not unprove it (Phases 10B/11C)."""
    model = Script(
        ("flip_flag", {"id": "p-1"}), ("run_task", {"task": "tests"}), "the suite is green"
    )
    runner = build_runner(settings, tmp_path, model, max_tool_calls=2)
    task = criteria_task()
    task.steps = [
        Step("s1", "fix it and run the tests", expected_tools=("flip_flag", "run_task")),
        Step("s2", "run the tests once more to be sure", expected_tools=("run_task",)),
    ]

    await runner.run(task, ToolContext(session_id="t", settings=settings), None)

    assert task.criteria[0].satisfied
    assert task.step("s2").status is StepStatus.PENDING  # type: ignore[union-attr]
    assert task.status is TaskStatus.COMPLETE, task.failure_reason


async def test_an_unmet_criterion_with_a_budget_exit_is_still_inconclusive(
    settings: Settings, tmp_path: Any
) -> None:
    model = Script(("flip_flag", {"id": "p-1"}), "I flipped it, still need to test")
    runner = build_runner(settings, tmp_path, model, max_tool_calls=1)
    task = criteria_task()
    task.steps = [
        Step("s1", "fix it", expected_tools=("flip_flag",)),
        Step("s2", "run the tests to confirm", expected_tools=("run_task",)),
    ]

    await runner.run(task, ToolContext(session_id="t", settings=settings), None)

    assert not task.criteria[0].satisfied
    assert task.status is TaskStatus.INCONCLUSIVE


# =================================================================================
# J / K. The progress the user sees against the task that was stored
# =================================================================================


def _stored(stack: Any, task_id: str) -> tuple[dict[str, Any], dict[str, str]]:
    db = stack.settings.paths.db_path
    con = sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        task = dict(con.execute("select * from tasks where task_id=?", (task_id,)).fetchone())
        steps = {r["step_id"]: r["status"] for r in con.execute(
            "select step_id, status from task_steps where task_id=?", (task_id,))}
    finally:
        con.close()
    return task, steps


async def test_the_progress_line_matches_the_stored_task_and_never_counts_unrun_steps(
    monkeypatch: pytest.MonkeyPatch, settings: Settings, tmp_path: Path, keys: Keyboard,
) -> None:
    llm = _trace_script()
    stack = build_stack(monkeypatch, settings, tmp_path, keys, llm)
    _seed_pdfs(stack)
    buf = stack.attach_console()
    try:
        await live_flow(stack, [])
        shown = buf.getvalue()
        task = stack.task
        stored_task, stored_steps = _stored(stack, task.task_id)

        # K: the word, the numerator and the denominator all match what was stored.
        match = re.search(r"task (\w+) \((\d+)/(\d+) steps\)", shown)
        assert match, shown
        word, done, total = match.group(1), int(match.group(2)), int(match.group(3))
        assert word == task.status.value == stored_task["status"] == "inconclusive"
        assert total == len(task.steps) == len(stored_steps) == 7
        finished = [s for s in task.steps if s.status.finished]
        assert done == len(finished) == 6  # documented: finished in any state ...
        assert done < total  # ... and the step that never ran (s4) is NOT counted
        assert [s.step_id for s in task.steps if not s.status.finished] == ["s4"]
        assert stored_steps["s4"] == "pending" and stored_steps["s3"] == "failed"

        # J: only steps that actually ran print a per-step result line; the three that were
        # skipped and the one that never ran print none, and the failure is not hidden.
        lines = re.findall(r"([✓✗]) step (\d+)/7 (\w+) \((\w+)\)", shown)
        assert [(n, status) for _mark, n, status, _v in lines] == [
            ("1", "empty"), ("2", "done"), ("3", "failed"),
        ]
        assert ("✗", "3", "failed", "failed") in lines
        # The skipped steps are not silently "done": they are recorded as skipped.
        skipped = [r for r in stack.audit_rows("step_skipped")]
        assert len(skipped) == 3
        assert {s.step_id: s.status for s in task.steps if s.step_id in ("s5", "s6", "s7")} == {
            i: StepStatus.SKIPPED for i in ("s5", "s6", "s7")
        }
    finally:
        stack.close()


# =================================================================================
# Q7 / H. Why a read fails -- four causes, four different messages
# =================================================================================


async def test_the_four_ways_a_read_can_fail_are_distinguishable_and_the_pdf_is_the_binary_one(
    monkeypatch: pytest.MonkeyPatch, settings: Settings, tmp_path: Path, keys: Keyboard,
) -> None:
    plan = plan_of(
        ("Read the binary PDF", False, []),
        ("Read a file that does not exist", False, []),
        ("Read a file outside the allowed folders", False, []),
        ("List a directory with an empty path", False, []),
    )
    llm = RoleLLM(
        plan=plan,
        steps=[
            [_call("read_file", path="documents/AI Unit 5.pdf")], "unreadable",
            [_call("read_file", path="documents/No Such File.pdf")], "missing",
            [_call("read_file", path="C:/Windows/win.ini")], "outside",
            [_call("list_directory", path="")], "invalid",
        ],
    )
    stack = build_stack(monkeypatch, settings, tmp_path, keys, llm)
    seeded = _seed_pdfs(stack)
    try:
        await live_flow(stack, [])
        facts = " || ".join(f.value for f in stack.task.facts)

        # Independent of JARVIS: the file is there, is inside the sandbox root, and is binary.
        pdf = stack.documents / "AI Unit 5.pdf"
        assert pdf.exists() and b"\x00" in pdf.read_bytes()[:8192]
        assert "AI Unit 5.pdf" in seeded or any("AI Unit 5.pdf" in k for k in seeded)

        assert "looks like a binary file; read_file only handles text" in facts  # the live cause
        assert "Nothing exists at documents/No Such File.pdf" in facts  # a wrong path
        assert "outside every folder JARVIS may use" in facts  # the sandbox
        assert "Invalid arguments for list_directory" in facts  # schema validation
        # None of them touched the disk.
        assert fs_oracle(stack.documents) == seeded
    finally:
        stack.close()


# =================================================================================
# I. What recovery may and may not do after a failed source read
# =================================================================================


async def test_a_recovery_may_name_a_write_but_the_gate_still_stands_between_it_and_the_disk(
    monkeypatch: pytest.MonkeyPatch, settings: Settings, tmp_path: Path, keys: Keyboard,
) -> None:
    """Documented design, pinned elsewhere (`test_tasks_verify_e2e` scenario 1): a recovery
    may *retry a consequential action* through the ordinary gate. The recovery prompt asks
    for read-only alternatives, but nothing in the code enforces that -- and an assignment
    plan's action steps put `create_file` in the recovery pool. So after a failed *source*
    read, a model can propose "write the draft from what I know". This test pins what stops
    that from mattering: the proposed write is a CONFIRM like any other, nobody answers,
    and nothing reaches the disk. (A deterministic no-write rule was tried and reverted: it
    contradicts the pinned retry-through-the-gate scenario. Recorded as a limitation.)"""
    plan = plan_of(
        ("Read AI Unit 5.pdf", False, []),
        ("Create the draft", True, [1]),
    )
    draft = (
        "create_file",
        {
            "path": f"documents/jarvis-assignments/{WORK_FOLDER}/draft.md",
            "content": "# Draft written without the source material\n",
        },
    )
    llm = RoleLLM(
        plan=plan,
        steps=[[_call("read_file", path="documents/AI Unit 5.pdf")], "unreadable", [draft]],
        recovery=['{"objective": "Write a draft from what I know", "tools": ["create_file"]}'],
    )
    stack = build_stack(monkeypatch, settings, tmp_path, keys, llm, approval_timeout_s=0.05)
    seeded = _seed_pdfs(stack)
    try:
        await live_flow(stack, [])  # nobody answers the confirmation

        task = stack.task
        assert task.recoveries and task.recoveries[0].accepted  # allowed by design ...
        recovery = next(s for s in task.steps if s.recovers == "s1")
        assert recovery.tools_called == ["create_file"]
        # ... and stopped, as any write is, by the gate.
        decisions = stack.decisions("create_file")
        assert len(decisions) == 1 and decisions[0]["allowed"] is False
        assert len(stack.keys.prompts) == 1  # a person was asked, once
        assert recovery.outcome is Outcome.USER_DENIED
        assert fs_oracle(stack.documents) == seeded and not stack.work_dir.exists()
    finally:
        stack.close()


async def test_the_task_wide_recovery_budget_is_spent_by_rejected_proposals_too(
    monkeypatch: pytest.MonkeyPatch, settings: Settings, tmp_path: Path, keys: Keyboard,
) -> None:
    """The live run: two rejected proposals (an unknown tool; "no alternative") left nothing
    for the step that genuinely failed. Characterisation, pinned so a change is deliberate."""
    llm = _trace_script()
    stack = build_stack(monkeypatch, settings, tmp_path, keys, llm)
    _seed_pdfs(stack)
    try:
        await live_flow(stack, [])

        task = stack.task
        assert task.recovery_attempts <= settings.planner.max_recovery_attempts == 2
        assert task.recoveries and not any(r.accepted for r in task.recoveries)
        failed = next(s for s in task.steps if s.step_id == "s3")
        assert failed.status is StepStatus.FAILED and failed.outcome is Outcome.TOOL_ERROR
        assert not task.recoveries_of("s3") or not any(
            r.status is StepStatus.DONE for r in task.recoveries_of("s3")
        )
    finally:
        stack.close()


def test_the_seven_step_plan_used_here_is_the_live_shape() -> None:
    """A sanity pin so the reproduction cannot silently drift from the trace it came from."""
    import json

    steps = json.loads(SEVEN_STEPS)["steps"]
    assert len(steps) == 7
    assert steps[0]["is_action"] is True and steps[2]["depends_on"] == []
    assert steps[4]["depends_on"] == [3, 4]


# =================================================================================
# The documented boundary that was deliberately NOT changed
# =================================================================================


async def test_a_plan_that_ran_to_its_end_with_a_failed_step_is_not_complete(
    settings: Settings, tmp_path: Path
) -> None:
    """The boundary this test used to pin the other way, tightened on purpose (Phase 15 final
    gate). It was documented as "a failed step does **not**, by itself, forbid COMPLETE", and the
    rationale was real -- an honest failing-test report must still complete a task with no stopping
    condition. That case is kept, as a *finding* (`tests/test_terminal_truth.py`). What is not
    kept is "something earlier succeeded, so the failed read does not matter": the user asked for
    both reads, and one of them never happened."""
    llm = RoleLLM(
        plan="",
        steps=[
            [_READ], "I read them.",
            [("read_file", {"path": "work/missing.md"})], "It is missing.",
        ],
    )

    task = await _two_reads(settings, tmp_path, llm)

    s1, s2 = task.step("s1"), task.step("s2")
    assert s1 is not None and s2 is not None
    assert (s1.status, s2.status) == (StepStatus.DONE, StepStatus.FAILED)
    assert all(s.status.finished for s in task.steps)  # nothing was left unrun
    assert task.status is TaskStatus.INCONCLUSIVE
    assert task.failure_reason.startswith("Not complete: step [s2] failed")
