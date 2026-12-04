r"""Phase 15 live trace 2: "task complete (6/7 steps)" after a failed read and an unrun step.

    .venv\Scripts\python.exe -m pytest tests/test_phase15_unfinished_plan_trace.py -q

The persisted live task (t-23a3283b) was read back from the real database, read-only:

* the task's stored status was ``complete`` and the recorded turn outcome ``success`` -- so
  ``task complete`` was a real terminal state, not a rendering quirk;
* seven steps: s1 narrated (EMPTY / inconclusive), r1 a search that ended EMPTY and
  "verified", g1 a ``read_file`` that FAILED, g2 **PENDING and never run** (no
  dependencies, fully runnable), and d1/rv1/su1 skipped behind g1;
* ``tool_calls == 12 == planner.max_tool_calls``: step r1 alone spent 11 of them, so at the
  top of the next loop iteration the tool-call budget exit fired with g2 still pending.

Why that produced COMPLETE: ``Task.ask()`` only appends a note to ``task.unresolved`` -- it is
not a terminal transition. The budget exits therefore ``break`` into ``_finish`` -> ``_settle``,
the ordinary end-of-plan settlement, and ``blocks_completion`` is empty for a task that stated
no criteria whenever *any* earlier call succeeded (here a plain ``list_directory``). Last turn
closed this hole for the exception and wall-clock exits (``_land_honest_terminus``); the
tool-call and model-call budget exits reached the same settlement by a third road.

The two other things the trace showed are covered by ``test_phase15_empty_step_semantics.py``:
r1 was classed EMPTY and "verified: the search ran and returned nothing" although three of its
own ``find_files`` calls *found* files, and the ``read_file`` failure was an expected inability
(``AI Unit 5.pdf`` exists and is a real PDF; ``read_file`` is text-only and no tool reads PDFs).
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from jarvis.config.settings import Settings
from jarvis.core.agent.outcome import TurnOutcome
from jarvis.core.tasks.state import StepStatus, TaskStatus
from jarvis.providers.llm.openai_compat import ProviderRateLimited
from tests.phase15_harness import RoleLLM, Stack, build_stack, fs_oracle, plan_of, routed
from tests.test_console_stdin import Keyboard
from tests.test_phase15_production_stack import _KEY, live_flow

SEVEN_STEPS = plan_of(
    ("Collect authoritative references covering all required topics", True, []),
    ("Search local files in the workspace for any existing assignment instructions", False, []),
    ("Read AI Unit 5.pdf to extract information on the required topics", False, []),
    ("Read EP Assignment .pdf to extract additional relevant content", False, []),
    ("Create a comprehensive draft covering all required topics", True, [3, 4]),
    ("Review and refine the created draft", True, [5]),
    ("Produce a final summary file describing what was prepared", True, [6]),
)


@pytest.fixture
async def keys() -> Any:
    board = Keyboard()
    yield board
    board.release_all()
    await asyncio.sleep(0.05)


def _call(name: str, **arguments: Any) -> tuple[str, dict[str, Any]]:
    return (name, arguments)


def _find(pattern: str) -> tuple[str, dict[str, Any]]:
    return _call("find_files", path="documents", pattern=pattern, max_results=50)


def _trace_script() -> RoleLLM:
    """The live run's model behaviour, turn for turn (11 read-only calls in step 2)."""
    return RoleLLM(
        plan=SEVEN_STEPS,
        steps=[
            # s1: an honest "I cannot", with no tool called.
            "I am unable to produce a reliable list of authoritative references: no tool "
            "can search external sources from here.",
            # s2: four model turns of tool calls and never a closing message.
            [
                _call("list_directory", path=""),  # rejected by schema validation
                _call("list_directory", path="documents"),
                _call("list_directory", path="documents/jarvis-assignments"),  # not there yet
            ],
            [_find("*GenAI*"), _find("*LLM*"), _find("*Transformer*"), _find("*BERT*")],
            [_find("*GPT*"), _find("*assignment*"), _find("*AI*")],
            [_find("*Unit 5*")],
            # s3: reads a real PDF -- refused as binary -- then reports it.
            [_call("read_file", path="documents/AI Unit 5.pdf")],
            "I could not read the file.",
        ],
        recovery=[
            '{"objective": "Look in memory", "tools": ["memory_read"]}',  # unknown tool
            '{"objective": "", "tools": []}',  # no legitimate alternative
        ],
    )


def _seed_pdfs(stack: Stack) -> dict[str, str]:
    """Two real binary PDFs in the user's Documents, exactly where the search finds them."""
    for name in ("AI Unit 5.pdf", "EP Assignment .pdf"):
        (stack.documents / name).write_bytes(b"%PDF-1.7\n%\xe2\xe3\xcf\xd3\n\x00\x00\x00binary\x00")
    return fs_oracle(stack.documents)


async def test_a_run_cut_short_by_the_tool_budget_with_a_step_unrun_is_not_complete(
    monkeypatch: pytest.MonkeyPatch, settings: Settings, tmp_path: Path, keys: Keyboard,
) -> None:
    llm = _trace_script()
    stack = build_stack(monkeypatch, settings, tmp_path, keys, llm)
    seeded = _seed_pdfs(stack)
    buf = stack.attach_console()
    try:
        result = await live_flow(stack, [])
        task = stack.task
        steps = {s.step_id: s for s in task.steps}

        # -- the shape really is the live one -------------------------------------------
        assert task.tool_calls == settings.planner.max_tool_calls == 12
        assert steps["s3"].status is StepStatus.FAILED
        assert "looks like a binary file" in " ".join(f.value for f in task.facts)
        assert steps["s4"].status is StepStatus.PENDING, "the independent step never ran"
        assert [steps[i].status for i in ("s5", "s6", "s7")] == [StepStatus.SKIPPED] * 3

        # -- the defect: it must not be called complete ---------------------------------
        assert task.status is not TaskStatus.COMPLETE, stack.describe(result)
        assert task.status is TaskStatus.INCONCLUSIVE
        assert result.outcome is TurnOutcome.INCONCLUSIVE
        assert "task complete" not in buf.getvalue()
        assert "task inconclusive" in buf.getvalue() and "(Not confirmed)" in buf.getvalue()
        assert "stopped after 12 tool calls" in task.unresolved  # why it stopped
        assert "s4" in task.failure_reason  # and which step never ran
        assert "Open questions:" in result.text and "12 tool calls" in result.text

        # -- nothing else got promoted along the way ------------------------------------
        assert fs_oracle(stack.documents) == seeded and not stack.work_dir.exists()
        assert stack.reviews.latest_for_assignment(_KEY) is None  # B: no review
        assert stack.coordinator._pending is None  # C: nothing awaiting approval
        assert "would you like to approve" not in result.text.lower()  # C
        assert "nothing to review" in result.text.lower()
        assert stack.keys.prompts == [] and stack.classroom.writes == []
    finally:
        stack.close()


async def test_provider_fallback_mid_run_leaves_the_same_honest_state(
    monkeypatch: pytest.MonkeyPatch, settings: Settings, tmp_path: Path, keys: Keyboard,
) -> None:
    """Groq 120B answers the first calls, then hits its TPM limit; the router carries on
    with OpenRouter for the rest -- exactly the live sequence. The fallback must not
    duplicate work, corrupt step state, lose the failed step, bypass a gate, or change
    what the run is called."""
    brain = _trace_script()
    llm, providers = routed(
        brain,
        {"groq:oss-120b": (ProviderRateLimited("429 tokens per minute", retry_after_s=30), 4)},
        keys=("groq:oss-120b", "openrouter:free"),
    )
    stack = build_stack(monkeypatch, settings, tmp_path, keys, llm)
    stack.extras["brain"] = brain
    seeded = _seed_pdfs(stack)
    try:
        result = await live_flow(stack, [])
        task = stack.task
        steps = {s.step_id: s for s in task.steps}

        assert providers["groq:oss-120b"].calls == 5, "answered 4, was limited once, then rested"
        assert providers["openrouter:free"].calls >= 1
        # The 12th tool call ended s3's step loop, so its closing turn is rightly never asked.
        assert brain.remaining("step") == 1
        # Nothing was run twice: each scripted call happened exactly once.
        assert [len(steps[i].tools_called) for i in ("s1", "s2", "s3")] == [0, 11, 1]
        assert steps["s3"].status is StepStatus.FAILED  # the failure did not disappear
        assert steps["s4"].status is StepStatus.PENDING
        assert task.status is TaskStatus.INCONCLUSIVE
        assert result.outcome is TurnOutcome.INCONCLUSIVE
        assert fs_oracle(stack.documents) == seeded
        assert stack.keys.prompts == [] and stack.reviews.latest_for_assignment(_KEY) is None
    finally:
        stack.close()
