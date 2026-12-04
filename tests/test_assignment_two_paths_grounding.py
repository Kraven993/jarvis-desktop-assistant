r"""Both preparation workflows read the sources first and are held to them the same way.

    .venv\Scripts\python.exe -m pytest tests/test_assignment_two_paths_grounding.py -q

There are two ways to ask JARVIS to prepare an assignment, and they plan differently:

* ``execute the plan ...`` -- the assignment planner proposes the steps (``propose_plan``);
* ``prepare my assignment ...`` -- the general task planner chooses them (``Planner.plan``).

Until now only the first was made to read the provided PDF before drafting. Each test here runs
the same request shape down both paths, through ``build_application`` (the real coordinator,
workbench, planners, runner and executor; a scripted model and a read-only Classroom), against a
relevant PDF, a wrong-course PDF and a partially relevant one, and checks that both paths:

* receive the readable source and schedule ``search_document`` -> ``read_document`` first;
* record which pages were seen, as the tools' own evidence;
* carry the source step's coverage finding into the drafting step's prompt;
* tell the drafting step to cite or disclose, and run the same grounding check on the draft.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from jarvis.config.settings import Settings
from jarvis.core.assignments.verify import GROUNDING_REQUIREMENT
from tests.pdf_fixtures import text_pdf
from tests.phase15_harness import RoleLLM, Stack, answer_prompts, build_stack, create, plan_of, read
from tests.test_assignment_grounding_stack import (
    HONEST,
    UNGROUNDED,
    _grounding_line,
    _search,
    partly_relevant_pdf,
    wrong_course_pdf,
)
from tests.test_console_stdin import Keyboard
from tests.test_documents_assignment_stack import (
    _REAL_PDF,
    AttachingClassroom,
    _listed_path,
    _task_prompts,
)
from tests.test_phase15_production_stack import keys

__all__ = ["keys"]  # a pytest fixture, re-exported

DRAFT = "draft.md"

#: The two workflows: what the user says first, and how each planner is answered.
ASSIGNMENT_PLAN = plan_of(
    ("Write the assignment draft", True, []),
    ("Check the draft answers every question", False, [1]),
)
TASK_PLAN = json.dumps(
    {
        "steps": [
            {"id": "s1", "objective": "Write the assignment draft", "tools": ["create_file"]},
            {
                "id": "s2",
                "objective": "Check the draft answers every question",
                "tools": ["read_file"],
                "depends_on": ["s1"],
            },
        ]
    }
)
WORKFLOWS = {
    "execute-the-plan": "execute the plan for my GenAI and LLM assignment",
    "prepare": "prepare my GenAI and LLM assignment",
}


def relevant_pdf() -> bytes:
    """Unit II notes that do cover the questions, on known pages."""
    return text_pdf(
        ["Unit II notes: an overview of the unit."],
        [
            "Positional encoding adds a position signal to each token embedding,",
            "because self-attention alone ignores word order.",
        ],
        ["Multi-head attention runs several attention heads in parallel."],
        ["The transformer architecture stacks encoder and decoder layers built on attention."],
    )


@dataclass(frozen=True)
class Case:
    pdf: Any
    draft: str
    conclusion: str
    verdict: str  # the report's grounding glyph
    evidence: str  # a phrase the grounding evidence must contain


CASES = {
    "relevant": Case(
        relevant_pdf,
        "# Assignment 2\n\nPositional encoding is needed because attention ignores order "
        "(p. 2). The transformer stacks encoder and decoder layers (p. 4).\n",
        "Supported: positional encoding p. 2; transformer architecture p. 4.",
        "[unchecked]",
        "cites page(s) 2, 4 it read",
    ),
    "wrong-course": Case(
        wrong_course_pdf,
        HONEST,
        "The source covers none of the questions: not covered by the source.",
        "[unchecked]",
        "marks material the source does not cover",
    ),
    "wrong-course-general-knowledge": Case(
        wrong_course_pdf,
        UNGROUNDED,
        "The source covers none of the questions.",
        "[missing]",
        "neither cites the provided source nor says what it does not cover",
    ),
    "partly-relevant": Case(
        partly_relevant_pdf,
        "# Assignment 2\n\nBERT and GPT are transformer architectures used for text analysis "
        "(p. 3).\n\nT5 and LLaMA are not covered by the provided source. [External]\n",
        "Supported: BERT and GPT on p. 3; T5, LLaMA and positional encoding not covered.",
        "[unchecked]",
        "cites page(s) 3 it read",
    ),
}


_HIT = re.compile(r"^\[\d+\] page (\d+) \(", re.M)


def _read_found(messages: list[Any]) -> list[tuple[str, dict[str, Any]]]:
    """Read the pages the search returned -- with or without a section heading on the hit."""
    latest = [str(m.content) for m in messages if m.role == "tool"][-1]
    pages = sorted({int(p) for p in _HIT.findall(latest)})[:4]
    return [("read_document", {"path": _listed_path(messages), "pages": pages})]


def _steps(case: Case) -> list[Any]:
    return [
        _search,
        _read_found,
        case.conclusion,
        [create(DRAFT, case.draft)],
        "Created the draft.",
        [read(DRAFT)],
        "The draft answers the questions.",
    ]


async def _flow(stack: Stack, first: str) -> Any:
    import asyncio
    import contextlib

    typer = asyncio.create_task(answer_prompts(stack.keys, ["y"], patience_s=60.0))
    try:
        await stack.say(first)
        return await stack.say("assignment 2")
    finally:
        typer.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await typer


@pytest.mark.parametrize("case_name", list(CASES))
@pytest.mark.parametrize("workflow", list(WORKFLOWS))
async def test_both_workflows_read_the_source_first_and_are_held_to_it(
    monkeypatch: pytest.MonkeyPatch,
    settings: Settings,
    tmp_path: Path,
    keys: Keyboard,
    workflow: str,
    case_name: str,
) -> None:
    case = CASES[case_name]
    llm = RoleLLM(plan=ASSIGNMENT_PLAN, task_plan=TASK_PLAN, steps=_steps(case))
    stack = build_stack(monkeypatch, settings, tmp_path, keys, llm, classroom=AttachingClassroom())
    (stack.documents / "College").mkdir(exist_ok=True)
    (stack.documents / "College" / "AI Unit 5.pdf").write_bytes(case.pdf())
    try:
        result = await _flow(stack, WORKFLOWS[workflow])

        note = stack.describe(result)
        task = stack.task
        assert task is not None, note
        # -- the path taken is the one asked for ----------------------------------------------
        planner_calls = llm.count("plan"), llm.count("task_plan")
        assert planner_calls == ((1, 0) if workflow == "execute-the-plan" else (0, 1)), note
        # -- the readable source was given, and read first ------------------------------------
        lead = task.steps[0]
        assert lead.expected_tools == ("search_document", "read_document"), note
        assert _REAL_PDF in lead.objective and "not covered by the source" in lead.objective
        assert [e.tool for e in lead.evidence] == ["search_document", "read_document"], note
        sequence = [r["target"] for r in stack.audit_rows("tool_call")]
        assert sequence == ["search_document", "read_document", "create_file", "read_file"], note
        # -- page-level evidence, from the tools ------------------------------------------------
        seen = {f.value for e in lead.evidence for f in e.facts if f.key == "pages_seen" and e.ok}
        assert seen and all(set(v) <= set("0123456789,") for v in seen), note
        # -- the drafting step waits for the source, carries its finding and the rule -----------
        drafting = next(s for s in task.steps if "create_file" in s.expected_tools)
        assert drafting.depends_on[0] == lead.step_id, note
        assert "cite its pages" in drafting.objective, note
        prompts = [p for p in _task_prompts(llm) if f"YOUR CURRENT STEP [{drafting.step_id}]" in p]
        assert prompts, note
        assert all(case.conclusion in p for p in prompts), "the source finding did not carry"
        assert all(
            0 <= p.index("ground the work in them") < p.index("--- BEGIN TASK FACTS")
            for p in prompts
        )
        # -- the same grounding verdict, whichever path planned it ------------------------------
        verdict, evidence = _grounding_line(result.text)
        assert verdict.startswith(case.verdict), result.text
        assert case.evidence in evidence, evidence
        assert GROUNDING_REQUIREMENT in result.text
        # -- nothing else changed: permissions, submission, budgets, review ---------------------
        assert len(stack.keys.prompts) == 1, "only the draft write may ask a person"
        assert stack.classroom.writes == [] and stack.classroom.touched == []
        assert task.tool_calls == 4 <= settings.planner.max_tool_calls == 12
        assert "Nothing was submitted" in result.text and "APPROVE" in result.text
    finally:
        stack.close()


async def test_without_a_readable_source_the_prepare_path_plans_exactly_as_before(
    monkeypatch: pytest.MonkeyPatch, settings: Settings, tmp_path: Path, keys: Keyboard
) -> None:
    """No attachment, no named file: no source step, no grounding check -- the planner's steps
    run untouched."""
    from tests.phase15_harness import RecordingClassroom

    steps = [[create(DRAFT, "# Draft\n")], "Created.", [read(DRAFT)], "Checked."]
    llm = RoleLLM(plan=ASSIGNMENT_PLAN, task_plan=TASK_PLAN, steps=steps)
    stack = build_stack(monkeypatch, settings, tmp_path, keys, llm, classroom=RecordingClassroom())
    try:
        result = await _flow(stack, WORKFLOWS["prepare"])

        task = stack.task
        assert [s.step_id for s in task.steps] == ["s1", "s2"], stack.describe(result)
        assert task.steps[0].expected_tools == ("create_file",)
        assert "cite its pages" not in task.steps[0].objective
        assert GROUNDING_REQUIREMENT not in result.text
    finally:
        stack.close()
