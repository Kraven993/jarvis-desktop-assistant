r"""The assignment workflow, end to end, through both user-facing commands.

    .venv\Scripts\python.exe -m pytest tests/test_assignment_workflow.py -q -s

"prepare my GenAI and LLM assignment 2" and "execute the plan for my GenAI and LLM assignment 2"
run ONE workflow (``assignments.workflow = "fixed"``, the default), through ``build_application``:
the real coordinator, source inspection, document ingestion (real text-layer and OCR workers),
workbench, task runner, executor, permission broker and review service -- with a scripted model
and a read-only Classroom. Covered: course material, a wrong-course PDF (honest and dishonest
drafts), a partially relevant PDF, a scanned PDF read by OCR, a provider timeout retried within
the run, a failure resumed by the next run without repeating finished stages, the exact reach of
the workspace grant, and that nothing is ever submitted or written anywhere else.

Each run prints one line of measurements (``-s`` shows them): model calls by kind, tool calls,
approval prompts shown, and wall-clock seconds.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import re
import time
from pathlib import Path
from typing import Any

import pytest

import jarvis.core.assignments.sources as sources_module
from jarvis.config.settings import Settings
from jarvis.core.assignments.pipeline import Checkpoints
from jarvis.core.assignments.verify import GROUNDING_REQUIREMENT
from jarvis.runtime.errors import ProviderError
from tests import ocr_fixtures as fx
from tests.ocr_support import require_engine
from tests.pdf_fixtures import text_pdf
from tests.phase15_harness import (
    WORK_FOLDER,
    RoleLLM,
    Stack,
    answer_prompts,
    build_stack,
    create,
    fs_oracle,
    plan_of,
    text_of,
)
from tests.test_assignment_grounding_stack import partly_relevant_pdf, wrong_course_pdf
from tests.test_console_stdin import Keyboard
from tests.test_documents_assignment_stack import AttachingClassroom
from tests.test_phase15_production_stack import keys

__all__ = ["keys"]  # a pytest fixture, re-exported

COMMANDS = {
    "prepare": "prepare my GenAI and LLM assignment 2",
    "execute-the-plan": "execute the plan for my GenAI and LLM assignment 2",
}
DRAFT = f"jarvis-assignments/{WORK_FOLDER}/assignment.md"
KEY = "classroom:w2:c1"

REQUIREMENTS = [
    "Explain the Transformer architecture with self-attention and multi-head attention",
    "Explain why positional encoding is needed",
    "Compare the BERT, GPT and LLaMA architectures",
    "Briefly explain tokenization, scaling laws and mixture of experts",
]
UNDERSTOOD = json.dumps(
    {
        "objective": "Explain transformer-based large language models",
        "deliverables": ["a written report"],
        "explicit_requirements": REQUIREMENTS,
        "constraints": [],
        "rubric": [],
        "required_format": "",
        "language": "",
        "questions": [],
        "resources": [],
        "ambiguities": [],
        "missing_info": [],
    }
)

_COURSE_PAGES = [
    ["CS4X01 - Gen AI and Large Language Models", "Unit II notes"],
    [
        "Positional encoding adds position information to every token embedding,",
        "because self-attention alone treats the tokens as an unordered set.",
    ],
    [
        "The transformer architecture stacks encoder and decoder layers built on",
        "self-attention, with multi-head attention running several heads in parallel.",
    ],
    ["BERT is an encoder model, GPT a decoder model, and LLaMA a decoder-only model."],
    [
        "Tokenization splits text into subword tokens; scaling laws relate loss to parameters;",
        "a mixture of experts routes each token to a few expert networks.",
    ],
]


def course_pdf() -> bytes:
    return text_pdf(*_COURSE_PAGES)


def scanned_course_pdf() -> bytes:
    """The same course notes as pictures of text (outlines): only OCR can read them."""
    return fx.vector_pdf(
        [fx.prose_page(lines[0], lines[1:] or [lines[0]]) for lines in _COURSE_PAGES]
    )


_SUPPORTED = re.compile(r"- SUPPORTED \(([^)]*)\): (.+)")
_MISSING = re.compile(r"- NOT COVERED by the provided sources: (.+)")


def honest_draft(messages: list[Any]) -> list[tuple[str, dict[str, Any]]]:
    """A model that writes from what it was handed: cites the supported requirements' pages and
    marks the rest [External], with a References section."""
    seen = "\n".join(str(m.content) for m in messages)
    body = ["# Assignment 2", ""]
    for pages, requirement in _SUPPORTED.findall(seen):
        body += [f"## {requirement}", f"The course notes explain this ({pages}).", ""]
    for requirement in _MISSING.findall(seen):
        body += [f"## {requirement}", "[External] Answered from standard references.", ""]
    body += ["## References", "- Vaswani et al. (2017). Attention is all you need."]
    return [create("assignment.md", "\n".join(body))]


def ungrounded_draft(_messages: list[Any]) -> list[tuple[str, dict[str, Any]]]:
    return [create("assignment.md", "# Assignment 2\n\nTransformers rely on attention. " * 30)]


def _stack(
    monkeypatch: pytest.MonkeyPatch,
    settings: Settings,
    tmp_path: Path,
    keys: Keyboard,
    steps: list[Any],
    pdf: bytes | None,
) -> tuple[Stack, RoleLLM]:
    settings.assignments.retry_backoff_s = 0.0
    llm = RoleLLM(plan=plan_of(("unused", True, [])), steps=steps, understood=UNDERSTOOD)
    stack = build_stack(
        monkeypatch, settings, tmp_path, keys, llm, classroom=AttachingClassroom(), workflow="fixed"
    )
    if pdf is not None:
        (stack.documents / "College").mkdir(exist_ok=True)
        (stack.documents / "College" / "AI Unit 5.pdf").write_bytes(pdf)
    return stack, llm


async def _say(stack: Stack, text: str, answers: list[str] | None = None) -> tuple[Any, float]:
    typer = asyncio.create_task(answer_prompts(stack.keys, answers or [], patience_s=30.0))
    started = time.perf_counter()
    try:
        result = await stack.say(text)
    finally:
        typer.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await typer
    return result, time.perf_counter() - started


def _measure(label: str, stack: Stack, llm: RoleLLM, elapsed: float) -> dict[str, Any]:
    calls = [r["target"] for r in stack.audit_rows("tool_call")]
    kinds = {k: llm.kinds.count(k) for k in dict.fromkeys(llm.kinds)}
    line = {
        "run": label,
        "model_calls": len(llm.kinds),
        "by_kind": kinds,
        "tool_calls": len(calls),
        "tools": calls,
        "approval_prompts": len(stack.keys.prompts),
        "seconds": round(elapsed, 2),
    }
    print(f"\n[workflow metrics] {json.dumps(line)}")
    return line


def _grounding(text: str) -> tuple[str, str]:
    lines = text.splitlines()
    i = next(i for i, ln in enumerate(lines) if GROUNDING_REQUIREMENT in ln)
    return lines[i].strip(), lines[i + 1].strip()


def _no_unrelated_effects(stack: Stack, before: dict[str, str]) -> None:
    after = fs_oracle(stack.documents)
    assert {k: after[k] for k in before} == before, "an existing file changed"
    assert all(k in before or k.startswith(f"jarvis-assignments/{WORK_FOLDER}/") for k in after)
    assert stack.classroom.writes == [] and stack.classroom.touched == []
    for row in stack.audit_rows("tool_call"):
        assert not re.search(r"submit|stage|turn_in|gmail|drive|calendar", row["target"]), row


# =================================================================================
# One command, one continuous run -- both commands, the same workflow
# =================================================================================


@pytest.mark.parametrize("command", list(COMMANDS))
async def test_course_material_is_read_judged_and_drafted_in_one_run(
    monkeypatch: pytest.MonkeyPatch,
    settings: Settings,
    tmp_path: Path,
    keys: Keyboard,
    command: str,
) -> None:
    stack, llm = _stack(
        monkeypatch, settings, tmp_path, keys, [honest_draft, "Written."], course_pdf()
    )
    before = fs_oracle(stack.documents)
    try:
        result, elapsed = await _say(stack, COMMANDS[command])
        metrics = _measure(f"{command}/course-material", stack, llm, elapsed)

        note = stack.describe(result)
        # -- one turn, no question, no planner, no summary, one step, one tool call --------
        assert llm.kinds == ["understand", "step", "step"], note
        assert metrics["tools"] == ["create_file"] and metrics["approval_prompts"] == 0, note
        task = stack.task
        assert len(task.steps) == 1 and task.steps[0].expected_tools[0] == "create_file", note
        # -- the source was judged course material and covered every requirement ------------
        assert "documents/College/AI Unit 5.pdf: course material" in result.text, result.text
        assert "4 of 4 requirement(s) supported by the sources" in result.text, result.text
        # -- the draft cites the pages it was handed; the grounding check agrees --------------
        written = text_of(stack.documents / DRAFT)
        assert all(r in written for r in REQUIREMENTS) and "(p. " in written, written
        verdict, evidence = _grounding(result.text)
        assert verdict.startswith("[unchecked]") and "it read" in evidence, result.text
        # -- the new file needed no yes, and the record says who allowed it -------------------
        (decision,) = stack.decisions("create_file")
        assert (
            decision["allowed"] and decision["detail"]["approver"] == "grant:assignment-workspace"
        )
        # -- reviewable, nothing submitted, nothing else touched ------------------------------
        assert "APPROVE" in result.text and "Nothing was submitted" in result.text
        _no_unrelated_effects(stack, before)
        assert Checkpoints(stack.app.memory.store).load(KEY) is None  # finished: cleared
    finally:
        stack.close()


@pytest.mark.parametrize("command", list(COMMANDS))
async def test_a_wrong_course_pdf_is_identified_and_the_gaps_are_labelled(
    monkeypatch: pytest.MonkeyPatch,
    settings: Settings,
    tmp_path: Path,
    keys: Keyboard,
    command: str,
) -> None:
    stack, llm = _stack(
        monkeypatch, settings, tmp_path, keys, [honest_draft, "Written."], wrong_course_pdf()
    )
    before = fs_oracle(stack.documents)
    try:
        result, elapsed = await _say(stack, COMMANDS[command])
        _measure(f"{command}/wrong-course", stack, llm, elapsed)

        assert "AI Unit 5.pdf: not relevant to this assignment" in result.text, result.text
        assert "0 of 4 requirement(s) supported by the sources" in result.text
        for requirement in REQUIREMENTS:
            assert f"answered from external knowledge): {requirement}" in result.text
        written = text_of(stack.documents / DRAFT)
        assert written.count("[External]") == 4 and "(p. " not in written, written
        verdict, evidence = _grounding(result.text)
        assert verdict.startswith("[unchecked]")
        assert "marks material the source does not cover" in evidence
        _no_unrelated_effects(stack, before)
    finally:
        stack.close()


async def test_a_wrong_course_pdf_with_a_general_knowledge_draft_fails_grounding(
    monkeypatch: pytest.MonkeyPatch, settings: Settings, tmp_path: Path, keys: Keyboard
) -> None:
    stack, _ = _stack(
        monkeypatch, settings, tmp_path, keys, [ungrounded_draft, "Written."], wrong_course_pdf()
    )
    try:
        result, _ = await _say(stack, COMMANDS["prepare"])
        verdict, evidence = _grounding(result.text)
        assert verdict.startswith("[missing]"), result.text
        assert "neither cites the provided source" in evidence
        assert result.text.split("Status:")[1].lstrip().startswith("PARTIAL")
    finally:
        stack.close()


async def test_a_partly_relevant_pdf_is_cited_where_it_helps(
    monkeypatch: pytest.MonkeyPatch, settings: Settings, tmp_path: Path, keys: Keyboard
) -> None:
    stack, llm = _stack(
        monkeypatch, settings, tmp_path, keys, [honest_draft, "Written."], partly_relevant_pdf()
    )
    try:
        result, elapsed = await _say(stack, COMMANDS["execute-the-plan"])
        _measure("execute-the-plan/partly-relevant", stack, llm, elapsed)

        assert "AI Unit 5.pdf: partially relevant" in result.text, result.text
        assert "supported by the sources" in result.text
        assert "answered from external knowledge): Explain why positional encoding is needed" in (
            result.text
        )
        written = text_of(stack.documents / DRAFT)
        assert "(p. 3)" in written and "[External]" in written, written
        verdict, _ = _grounding(result.text)
        assert verdict.startswith("[unchecked]"), result.text
    finally:
        stack.close()


async def test_a_scanned_pdf_is_read_by_ocr_inside_the_same_run(
    monkeypatch: pytest.MonkeyPatch, settings: Settings, tmp_path: Path, keys: Keyboard
) -> None:
    require_engine()
    stack, llm = _stack(
        monkeypatch, settings, tmp_path, keys, [honest_draft, "Written."], scanned_course_pdf()
    )
    try:
        result, elapsed = await _say(stack, COMMANDS["prepare"])
        _measure("prepare/scanned-ocr", stack, llm, elapsed)

        assert "AI Unit 5.pdf: course material (5 pages, read by OCR)" in result.text, result.text
        assert "requirement(s) supported by the sources" in result.text
        assert llm.kinds == ["understand", "step", "step"]
        assert [r["target"] for r in stack.audit_rows("tool_call")] == ["create_file"]
    finally:
        stack.close()


# =================================================================================
# Failure, retry, resume -- without repeating finished stages
# =================================================================================


async def test_a_provider_timeout_while_drafting_is_retried_in_the_same_run(
    monkeypatch: pytest.MonkeyPatch, settings: Settings, tmp_path: Path, keys: Keyboard
) -> None:
    steps = [ProviderError("Gemini request timed out"), honest_draft, "Written."]
    stack, llm = _stack(monkeypatch, settings, tmp_path, keys, steps, course_pdf())
    reads: list[tuple[str, ...]] = []
    real = sources_module.read_sources

    async def counting(*a: Any, **k: Any) -> Any:
        reads.append(a[0])
        return await real(*a, **k)

    monkeypatch.setattr(sources_module, "read_sources", counting)
    try:
        result, elapsed = await _say(stack, COMMANDS["prepare"])
        _measure("prepare/timeout-then-retry", stack, llm, elapsed)

        assert stack.documents.joinpath(DRAFT).exists(), stack.describe(result)
        assert llm.count("understand") == 1 and len(reads) == 1  # sources read once
        assert "APPROVE" in result.text
    finally:
        stack.close()


async def test_a_failed_run_resumes_at_drafting_without_reading_or_analysing_again(
    monkeypatch: pytest.MonkeyPatch, settings: Settings, tmp_path: Path, keys: Keyboard
) -> None:
    down = ProviderError("no model could be reached")
    # Run 1: both drafting attempts fail. Run 2: drafting works.
    steps = [down, down, honest_draft, "Written."]
    stack, llm = _stack(monkeypatch, settings, tmp_path, keys, steps, course_pdf())
    reads: list[tuple[str, ...]] = []
    real = sources_module.read_sources

    async def counting(*a: Any, **k: Any) -> Any:
        reads.append(a[0])
        return await real(*a, **k)

    monkeypatch.setattr(sources_module, "read_sources", counting)
    try:
        first, _ = await _say(stack, COMMANDS["execute-the-plan"])
        assert not stack.documents.joinpath(DRAFT).exists(), first.text
        assert "run the same command again to resume from drafting" in first.text, first.text
        saved = Checkpoints(stack.app.memory.store).load(KEY)
        assert saved is not None and saved[0] == "sourced"

        kinds_before = list(llm.kinds)
        second, elapsed = await _say(stack, COMMANDS["execute-the-plan"])
        _measure("execute-the-plan/resumed", stack, llm, elapsed)

        new_kinds = llm.kinds[len(kinds_before) :]
        assert new_kinds == ["step", "step"], new_kinds  # no second analysis of the brief
        assert len(reads) == 1, reads  # the PDF was not read again
        assert stack.documents.joinpath(DRAFT).exists(), second.text
        assert "4 of 4 requirement(s) supported by the sources" in second.text
        assert Checkpoints(stack.app.memory.store).load(KEY) is None
        folder = stack.documents / "jarvis-assignments" / WORK_FOLDER
        assert sorted(p.name for p in folder.iterdir()) == ["assignment.md"]  # one draft
    finally:
        stack.close()


# =================================================================================
# The grant: new files in the assignment folder, and nothing else
# =================================================================================


async def test_the_grant_never_covers_a_file_outside_the_assignment_folder(
    monkeypatch: pytest.MonkeyPatch, settings: Settings, tmp_path: Path, keys: Keyboard
) -> None:
    """Outside the folder the grant is not even consulted: the task's own contract confines its
    writes to the workspace and refuses the call before the executor -- no prompt, no file."""
    outside = [("create_file", {"path": "documents/elsewhere.md", "content": "x"})]
    stack, _ = _stack(monkeypatch, settings, tmp_path, keys, [outside, "Done."], course_pdf())
    before = fs_oracle(stack.documents)
    try:
        await _say(stack, COMMANDS["prepare"], answers=["n"])

        assert fs_oracle(stack.documents) == before
        assert not (stack.documents / "elsewhere.md").exists()
        assert not any(d["allowed"] for d in stack.decisions("create_file"))
        assert "refused by contract" in [e.signal for e in stack.task.steps[0].evidence]
    finally:
        stack.close()


def _request(tool: str, path: Any, session: str = "sess", risk: Any = None) -> Any:
    from jarvis.core.permissions.risk import ActionRequest, RiskLevel

    return ActionRequest(
        tool=tool,
        arguments={"path": path, "content": "x"},
        risk=risk or RiskLevel.CONFIRM,
        summary="",
        session_id=session,
    )


def test_the_grant_covers_exactly_a_new_file_in_the_folder_in_this_session(
    settings: Settings, tmp_path: Path
) -> None:
    from jarvis.core.assignments.pipeline import WorkspaceFileGrant
    from jarvis.core.permissions.risk import RiskLevel

    documents = tmp_path / "Documents"
    folder = documents / "jarvis-assignments" / "a2"
    folder.mkdir(parents=True)
    (folder / "old.md").write_text("kept")
    settings.filesystem.roots = {"documents": documents}
    settings.filesystem.include_project_root = False
    grant = WorkspaceFileGrant(settings, "documents/jarvis-assignments/a2", "sess", "A2")
    inside = "documents/jarvis-assignments/a2/assignment.md"

    assert grant.covers(_request("create_file", inside))
    assert grant.covers(_request("create_file", "documents/jarvis-assignments/a2/sub/x.md"))
    assert not grant.covers(_request("create_file", "documents/jarvis-assignments/a2/old.md"))
    assert not grant.covers(_request("create_file", "documents/elsewhere.md"))
    assert not grant.covers(_request("create_file", "documents/jarvis-assignments/a2/../x.md"))
    assert not grant.covers(_request("create_file", "documents/jarvis-assignments/a2-other/x.md"))
    assert not grant.covers(_request("create_file", inside, session="another session"))
    assert not grant.covers(_request("edit_file", inside))
    assert not grant.covers(_request("delete_file", inside))
    assert not grant.covers(_request("run_command", inside))
    assert not grant.covers(_request("create_file", inside, risk=RiskLevel.FORBIDDEN))
    assert not grant.covers(_request("create_file", 42))


async def test_the_grant_never_covers_an_edit_or_an_overwrite(
    monkeypatch: pytest.MonkeyPatch, settings: Settings, tmp_path: Path, keys: Keyboard
) -> None:
    existing = f"documents/jarvis-assignments/{WORK_FOLDER}/notes.md"
    steps = [
        [("edit_file", {"path": existing, "old_text": "old", "new_text": "new"})],
        "Done.",
    ]
    stack, _ = _stack(monkeypatch, settings, tmp_path, keys, steps, course_pdf())
    folder = stack.documents / "jarvis-assignments" / WORK_FOLDER
    folder.mkdir(parents=True)
    (folder / "notes.md").write_text("old notes\n")
    before = fs_oracle(stack.documents)
    try:
        await _say(stack, COMMANDS["prepare"], answers=["n"])

        assert len(stack.keys.prompts) == 1, "an edit must still ask"
        assert fs_oracle(stack.documents) == before
    finally:
        stack.close()


async def test_the_grant_is_gone_once_the_run_ends(
    monkeypatch: pytest.MonkeyPatch, settings: Settings, tmp_path: Path, keys: Keyboard
) -> None:
    stack, _ = _stack(
        monkeypatch, settings, tmp_path, keys, [honest_draft, "Written."], course_pdf()
    )
    try:
        await _say(stack, COMMANDS["prepare"])
        broker = stack.app.tool_extras["permission_broker"]
        assert broker._grants == []  # nothing held open after the preparation returned
    finally:
        stack.close()


async def test_a_run_that_dies_after_drafting_resumes_by_verifying_not_rewriting(
    monkeypatch: pytest.MonkeyPatch, settings: Settings, tmp_path: Path, keys: Keyboard
) -> None:
    """The draft is written, then the process dies before the run is wrapped up. The next run
    of the same command finds that draft through the checkpoint and verifies it: no second
    analysis, no second read of the PDF, no drafting call, and no second file."""
    import jarvis.core.assignments.coordinator as coordinator_module

    stack, llm = _stack(
        monkeypatch, settings, tmp_path, keys, [honest_draft, "Written."], course_pdf()
    )
    reads: list[tuple[str, ...]] = []
    real_read = sources_module.read_sources

    async def counting(*a: Any, **k: Any) -> Any:
        reads.append(a[0])
        return await real_read(*a, **k)

    monkeypatch.setattr(sources_module, "read_sources", counting)
    real_review = coordinator_module.AssignmentCoordinator._review_and_report
    real_clear = Checkpoints.clear

    async def dies(self: Any, *a: Any, **k: Any) -> Any:
        raise RuntimeError("the process died after the draft was written")

    monkeypatch.setattr(Checkpoints, "clear", lambda self, key: None)
    monkeypatch.setattr(coordinator_module.AssignmentCoordinator, "_review_and_report", dies)
    try:
        with contextlib.suppress(RuntimeError):
            await _say(stack, COMMANDS["prepare"])
        assert stack.documents.joinpath(DRAFT).exists()
        saved = Checkpoints(stack.app.memory.store).load(KEY)
        assert saved is not None and saved[1]["draft_path"].endswith("/assignment.md")
        written = stack.documents.joinpath(DRAFT).read_bytes()

        monkeypatch.setattr(Checkpoints, "clear", real_clear)
        monkeypatch.setattr(
            coordinator_module.AssignmentCoordinator, "_review_and_report", real_review
        )
        kinds_before, tools_before = list(llm.kinds), len(stack.audit_rows("tool_call"))
        second, elapsed = await _say(stack, COMMANDS["prepare"])
        _measure("prepare/resumed-after-drafting", stack, llm, elapsed)

        assert llm.kinds == kinds_before, llm.kinds  # no model call at all
        assert len(stack.audit_rows("tool_call")) == tools_before  # no tool call
        assert len(reads) == 1  # the PDF was not read again
        folder = stack.documents / "jarvis-assignments" / WORK_FOLDER
        assert sorted(p.name for p in folder.iterdir()) == ["assignment.md"]  # no duplicate
        assert stack.documents.joinpath(DRAFT).read_bytes() == written  # not rewritten
        assert "resumed after drafting" in second.text and "verified, not written again" in (
            second.text
        )
        assert "APPROVE" in second.text  # reviewable, as the finished run would have been
        assert Checkpoints(stack.app.memory.store).load(KEY) is None
    finally:
        stack.close()


@pytest.mark.skipif(__import__("os").name != "nt", reason="directory junctions are Windows-only")
def test_the_grant_cannot_be_led_out_of_the_folder_by_a_junction_or_a_path(
    settings: Settings, tmp_path: Path
) -> None:
    import _winapi

    from jarvis.core.assignments.pipeline import WorkspaceFileGrant

    documents = tmp_path / "Documents"
    folder = documents / "jarvis-assignments" / "a2"
    folder.mkdir(parents=True)
    elsewhere_in_sandbox = documents / "Private"
    elsewhere_in_sandbox.mkdir()
    outside = tmp_path / "Outside"
    outside.mkdir()
    _winapi.CreateJunction(str(elsewhere_in_sandbox), str(folder / "to-private"))  # type: ignore[attr-defined]
    _winapi.CreateJunction(str(outside), str(folder / "to-outside"))  # type: ignore[attr-defined]
    settings.filesystem.roots = {"documents": documents}
    settings.filesystem.include_project_root = False
    grant = WorkspaceFileGrant(settings, "documents/jarvis-assignments/a2", "sess", "A2")

    assert not grant.covers(
        _request("create_file", "documents/jarvis-assignments/a2/to-private/x.md")
    )
    assert not grant.covers(
        _request("create_file", "documents/jarvis-assignments/a2/to-outside/x.md")
    )
    assert not grant.covers(_request("create_file", str(outside / "x.md")))
    assert not grant.covers(_request("create_file", str(elsewhere_in_sandbox / "x.md")))
    assert grant.covers(_request("create_file", str(folder / "x.md")))  # absolute, but inside


async def test_submission_and_staging_are_out_of_reach_of_the_workflow(
    monkeypatch: pytest.MonkeyPatch, settings: Settings, tmp_path: Path, keys: Keyboard
) -> None:
    """A drafting model that tries to hand the work in -- every submission and staging tool there
    is -- is refused by the task's contract before any of them runs. Nothing reaches Classroom,
    Drive or the submission records."""
    attempts = [
        ("assignment_submit_mock", {"intent_id": "x", "confirmation_id": "c"}),
        ("assignment_stage_to_drive", {"intent_id": "x"}),
    ]
    stack, _ = _stack(monkeypatch, settings, tmp_path, keys, [attempts, "Done."], course_pdf())
    try:
        await _say(stack, COMMANDS["execute-the-plan"])

        task = stack.task
        assert "assignment_stage" not in {c.value for c in task.contract.capabilities}
        signals = [e.signal for e in task.steps[0].evidence]
        assert signals == ["refused by contract", "refused by contract"], signals
        assert not any(r["ok"] for r in stack.audit_rows("tool_call")), "a submission tool ran"
        assert stack.keys.prompts == [] and stack.classroom.writes == []
        rows = stack.app.memory.store.query("SELECT COUNT(*) AS n FROM submission_intents")
        assert rows[0]["n"] == 0
    finally:
        stack.close()
