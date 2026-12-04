r"""Phase 15 live trace 2: what "empty (verified)" means, and when it is a lie.

    .venv\Scripts\python.exe -m pytest tests/test_phase15_empty_step_semantics.py -q

The live step (r1, "Search local files in the workspace...") made 3 ``list_directory`` and 8
``find_files`` calls. Five ``find_files`` patterns matched nothing; then ``*assignment*``,
``*AI*`` and ``*Unit 5*`` **found** ``EP Assignment .pdf`` and ``AI Unit 5.pdf``. The step was
stored ``empty`` / ``verified`` ("the search ran and returned nothing") -- and the model-written
task summary then told the user "no relevant files were found".

Two independent things made it EMPTY, and either alone was enough:

1. ``_run_step`` kept "the last non-OK result" as the step's outcome, so an early
   "No files matching..." (EMPTY) survived every later successful search;
2. the model spent all its turns on tool calls and never wrote a closing message, and
   ``_settle`` treats *no text* as EMPTY -- even when tools returned data (or, worse, when a
   file was written).

``verify_step`` then mapped every EMPTY step to "the search ran and returned nothing" -- also
for a step that ran **no tool at all** and merely said it found nothing.

The rule restored: a step is EMPTY (and "verified") only if a tool actually ran and *nothing it
ran returned data*. Evidence still never reads a tool's text; the runner's own per-call
classification is what is aggregated correctly.

What is deliberately NOT changed: a search that really found nothing is still EMPTY and still
verified (it skips its dependants, Phase 10D), and a planned write that narrates is still EMPTY
and inconclusive (last turn).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from jarvis.config.settings import Settings
from jarvis.core.audit.log import AuditLog
from jarvis.core.tasks.service import _risky_tool_names, _tool_capabilities, _tool_verification
from jarvis.core.tasks.state import (
    Outcome,
    Step,
    StepStatus,
    Task,
    VerificationState,
)
from jarvis.core.tasks.verify import verify_step
from jarvis.tools.base import ToolContext
from jarvis.tools.builtin.filesystem import filesystem_tools
from jarvis.tools.registry import ToolRegistry
from tests.conftest import make_executor, unscoped_runner
from tests.phase15_harness import RoleLLM


def _find(pattern: str) -> tuple[str, dict[str, Any]]:
    return ("find_files", {"path": "work", "pattern": pattern, "max_results": 50})


async def _run(settings: Settings, tmp_path: Path, step: Step, llm: RoleLLM) -> Task:
    work = tmp_path / "work"
    work.mkdir()
    (work / "AI Unit 5.pdf").write_bytes(b"%PDF-1.7\n\x00\x00binary\x00")
    (work / "notes.md").write_text("some notes\n", encoding="utf-8")
    settings.filesystem.roots = {"work": work}
    settings.filesystem.include_project_root = False
    registry = ToolRegistry()
    registry.register_all(filesystem_tools())
    audit = AuditLog(store=None, jsonl_path=None)
    executor = make_executor(registry, audit, settings, answers=[True])
    runner = unscoped_runner(
        llm,
        executor,
        risky_tools=_risky_tool_names(registry),
        tool_capabilities=_tool_capabilities(registry),
        tool_write_paths={},
        tool_verification=_tool_verification(registry),
        verify_steps=True,
    )
    task = Task(objective="find the assignment material", session_id="s")
    task.steps = [step]
    await runner.run(task, ToolContext(session_id="s", settings=settings), registry.schemas())
    return task


def _step(task: Task) -> Step:
    found = task.step("s1")
    assert found is not None
    return found


def _search_step() -> Step:
    return Step("s1", "Search the workspace for the file", expected_tools=("find_files",))


# --- what the step really found -----------------------------------------------------------


async def test_an_empty_search_followed_by_one_that_found_files_is_not_an_empty_step(
    settings: Settings, tmp_path: Path
) -> None:
    llm = RoleLLM(
        plan="",
        steps=[[_find("*GenAI*"), _find("*.pdf")], "Found AI Unit 5.pdf."],
    )

    step = _step(await _run(settings, tmp_path, _search_step(), llm))

    assert step.status is StepStatus.DONE, "an early no-match must not outlive a later match"
    assert step.outcome is Outcome.OK
    assert step.verification is not VerificationState.VERIFIED or "nothing" not in (
        step.verification_detail.evidence if step.verification_detail else ""
    )


async def test_a_search_that_found_files_but_ran_out_of_turns_is_not_empty(
    settings: Settings, tmp_path: Path
) -> None:
    """The live shape: every model turn is tool calls, so there is never a closing message."""
    llm = RoleLLM(
        plan="",
        steps=[[_find("*GenAI*")], [_find("*LLM*")], [_find("*.pdf")], [_find("*Unit 5*")]],
    )

    step = _step(await _run(settings, tmp_path, _search_step(), llm))

    assert step.result == "", "the model really never wrote a closing message"
    assert step.status is StepStatus.DONE, "it found files; running out of turns is not 'empty'"
    detail = step.verification_detail
    assert detail is not None
    assert "returned nothing" not in detail.evidence, "the search did NOT return nothing"
    assert step.verification is not VerificationState.VERIFIED


async def test_a_step_that_wrote_a_file_and_said_nothing_is_done_and_really_verified(
    settings: Settings, tmp_path: Path
) -> None:
    """Same cause, worse symptom: a successful write with no closing message used to settle
    EMPTY and be 'verified' as a search that returned nothing."""
    step = Step("s1", "Write the outline", expected_tools=("create_file",))
    llm = RoleLLM(
        plan="",
        # The write, then a genuinely empty closing message (some providers do this).
        steps=[[("create_file", {"path": "work/outline.md", "content": "# Outline\n"})], ""],
    )
    ran_at = tmp_path / "work" / "outline.md"

    step = _step(await _run(settings, tmp_path, step, llm))

    assert ran_at.exists()  # the independent oracle
    assert step.status is StepStatus.DONE
    assert step.verification is VerificationState.VERIFIED  # by the tool's own post-state
    detail = step.verification_detail
    assert detail is not None and "search" not in detail.evidence.lower()


# --- what must NOT change -------------------------------------------------------------------


async def test_a_search_that_really_found_nothing_is_still_empty_and_verified(
    settings: Settings, tmp_path: Path
) -> None:
    llm = RoleLLM(plan="", steps=[[_find("*GenAI*"), _find("*LLM*")], "Nothing found."])

    step = _step(await _run(settings, tmp_path, _search_step(), llm))

    assert step.status is StepStatus.EMPTY and step.outcome is Outcome.EMPTY
    assert step.verification is VerificationState.VERIFIED  # a true, evidenced absence
    detail = step.verification_detail
    assert detail is not None and "returned nothing" in detail.evidence


# --- verification of an empty step that ran nothing ------------------------------------------


def _bare_empty_step(*, tools_called: list[str]) -> Step:
    step = Step("s1", "Search the drive", expected_tools=("find_files",))
    step.status = StepStatus.EMPTY
    step.outcome = Outcome.EMPTY
    step.tools_called = list(tools_called)
    return step


def _task(step: Step) -> Task:
    task = Task(objective="find the assignment material", session_id="s")
    task.steps = [step]
    return task


def test_an_empty_step_that_ran_a_search_verifies_as_a_true_absence() -> None:
    step = _bare_empty_step(tools_called=["find_files"])

    assert verify_step(step, _task(step)).status == "success"


def test_an_empty_step_that_ran_no_tool_is_not_verified_as_a_search() -> None:
    """The model said it found nothing and called nothing. No search ran, so "the search ran
    and returned nothing" is false -- for a read step exactly as for a planned write."""
    step = _bare_empty_step(tools_called=[])

    verdict = verify_step(step, _task(step))

    assert verdict.status == "inconclusive"
    assert "no tool" in verdict.evidence.lower()
    assert "search ran" not in verdict.evidence.lower()


async def test_a_read_step_that_only_claims_nothing_was_found_is_not_verified(
    settings: Settings, tmp_path: Path
) -> None:
    llm = RoleLLM(plan="", steps=["I could not find any matching files."])

    step = _step(await _run(settings, tmp_path, _search_step(), llm))

    assert step.status is StepStatus.EMPTY and not step.tools_called
    assert step.verification is VerificationState.INCONCLUSIVE


# --- the cascade the misclassification caused ---------------------------------------------------


async def test_a_step_that_found_files_lets_its_dependants_run(
    settings: Settings, tmp_path: Path
) -> None:
    """In the live run r1 was (wrongly) EMPTY, so its three dependants were invalidated by a
    plan revision and the model was sent off to read PDFs by guesswork. A step that found
    something must hand that to the steps that were waiting for it."""
    work = tmp_path / "work"
    work.mkdir()
    (work / "AI Unit 5.pdf").write_bytes(b"%PDF-1.7\n\x00\x00binary\x00")
    (work / "notes.md").write_text("some notes\n", encoding="utf-8")
    settings.filesystem.roots = {"work": work}
    settings.filesystem.include_project_root = False
    registry = ToolRegistry()
    registry.register_all(filesystem_tools())
    executor = make_executor(registry, AuditLog(store=None, jsonl_path=None), settings, answers=[])
    runner = unscoped_runner(
        RoleLLM(
            plan="",
            steps=[
                [_find("*GenAI*"), _find("*.pdf")], "",  # an early miss, then a hit, no summary
                [("read_file", {"path": "work/notes.md"})], "Read the notes.",
            ],
        ),
        executor,
        risky_tools=_risky_tool_names(registry),
        tool_capabilities=_tool_capabilities(registry),
        tool_write_paths={},
        tool_verification=_tool_verification(registry),
        verify_steps=True,
    )
    task = Task(objective="find and read the notes", session_id="s")
    task.steps = [
        Step("s1", "Search the workspace", expected_tools=("find_files",)),
        Step("s2", "Read the notes it found", expected_tools=("read_file",), depends_on=("s1",)),
    ]

    await runner.run(task, ToolContext(session_id="s", settings=settings), registry.schemas())

    assert task.step("s1").status is StepStatus.DONE  # type: ignore[union-attr]
    assert task.step("s2").status is StepStatus.DONE, "its dependant must not be skipped"  # type: ignore[union-attr]
    assert not task.revisions, "a step that found files must not trigger a plan revision"
