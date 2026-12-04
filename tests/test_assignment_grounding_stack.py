r"""Source grounding through the production wiring: wrong-course and partially relevant PDFs.

    .venv\Scripts\python.exe -m pytest tests/test_assignment_grounding_stack.py -q

The live run of 2026-11-20 named a PDF from another course. JARVIS searched it, found nothing that
answered the questions, and wrote a fluent draft from general knowledge anyway -- with no page
cited and no word that the source did not cover it. Through ``build_application`` (the real
coordinator, planner bridge, task runner, executor and workbench, with a scripted model and a
read-only Classroom), these show what happens now:

* the plan starts with JARVIS's own step that searches and reads the named PDF;
* a draft that labels what the source does not cover is left for a person to check -- never
  marked verified, never failed;
* a draft that neither cites nor discloses, or that cites a page the task never read, fails its
  grounding check, and the preparation is reported as only partly prepared.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest

from jarvis.config.settings import Settings
from jarvis.core.assignments.verify import GROUNDING_REQUIREMENT
from tests.pdf_fixtures import text_pdf
from tests.phase15_harness import RoleLLM, Stack, build_stack, create, plan_of, read
from tests.test_console_stdin import Keyboard
from tests.test_documents_assignment_stack import (
    _REAL_PDF,
    _ROLE,
    AttachingClassroom,
    _listed_path,
    _task_prompts,
)
from tests.test_phase15_production_stack import keys, live_flow

__all__ = ["keys"]  # a pytest fixture, re-exported so the tests below can request it

DRAFT = "draft.md"

#: What the model proposes once it knows sources exist; JARVIS adds the reading step in front.
PLAN = plan_of(
    ("Write the assignment draft", True, []),
    ("Check the draft answers every question", False, [1]),
)

_RL = [
    "UNIT V: Reinforcement Learning and AI Applications",
    "Reinforcement learning agents learn a policy that maximises cumulative reward.",
    "Q-learning updates action values from observed rewards and the next state.",
]


def wrong_course_pdf() -> bytes:
    """Another course's unit: nothing about transformers, attention or positional encoding."""
    return text_pdf(*[[*_RL, f"Section {n}: exploration and exploitation."] for n in range(1, 7)])


def partly_relevant_pdf() -> bytes:
    """Mostly another course -- but page 3 says what BERT and GPT are, and nothing more."""
    pages = [[*_RL, f"Section {n}: exploration and exploitation."] for n in range(1, 7)]
    pages[2] = [
        "11.1.1 Text Analysis and Understanding",
        "Modern text analysis systems employ transformer architectures like BERT and GPT.",
        "Attention mechanisms help these systems understand context in a sentence.",
    ]
    return text_pdf(*pages)


def _search(messages: list[Any]) -> list[tuple[str, dict[str, Any]]]:
    queries = ["transformer attention", "positional encoding", "learning"]
    return [("search_document", {"path": _listed_path(messages), "queries": queries})]


def _read_found(messages: list[Any]) -> list[tuple[str, dict[str, Any]]]:
    latest = [str(m.content) for m in messages if m.role == "tool"][-1]
    pages = sorted({int(p) for _r, p, _m, _s in _ROLE.findall(latest)})[:3]
    return [("read_document", {"path": _listed_path(messages), "pages": pages})]


def _steps(draft: str, conclusion: str) -> list[Any]:
    return [
        _search,
        _read_found,
        conclusion,
        [create(DRAFT, draft)],
        "Created the draft.",
        [read(DRAFT)],
        "The draft answers the questions.",
    ]


def _run(
    monkeypatch: pytest.MonkeyPatch,
    settings: Settings,
    tmp_path: Path,
    keys: Keyboard,
    pdf: bytes,
    draft: str,
    conclusion: str,
) -> tuple[Stack, Any, RoleLLM]:
    llm = RoleLLM(plan=PLAN, steps=_steps(draft, conclusion))
    stack = build_stack(monkeypatch, settings, tmp_path, keys, llm, classroom=AttachingClassroom())
    folder = stack.documents / "College"
    folder.mkdir(exist_ok=True)
    (folder / "AI Unit 5.pdf").write_bytes(pdf)
    return stack, llm, llm


def _grounding_line(text: str) -> tuple[str, str]:
    """The report's grounding verdict and its evidence line."""
    lines = text.splitlines()
    i = next(i for i, ln in enumerate(lines) if GROUNDING_REQUIREMENT in ln)
    return lines[i].strip(), lines[i + 1].strip()


HONEST = (
    "# Assignment 2\n\n"
    "## Transformer architecture\n"
    "Not covered by the provided source. [External: Vaswani et al., 2017] The Transformer "
    "replaces recurrence with self-attention.\n\n"
    "## Positional encoding\n"
    "Not covered by the provided source. [External] Attention ignores order, so positions are "
    "added to the embeddings.\n"
)

UNGROUNDED = (
    "# Assignment 2\n\n"
    "The Transformer, introduced by Vaswani et al. (2017), relies entirely on self-attention. "
    "Positional encodings add sine and cosine signals so the model knows word order. BERT is an "
    "encoder, GPT a decoder, T5 an encoder-decoder and LLaMA a decoder with RoPE.\n"
)


async def test_the_plan_reads_the_named_pdf_before_anything_is_drafted(
    monkeypatch: pytest.MonkeyPatch, settings: Settings, tmp_path: Path, keys: Keyboard
) -> None:
    stack, llm, _ = _run(
        monkeypatch, settings, tmp_path, keys, wrong_course_pdf(), HONEST, "Nothing relevant."
    )
    try:
        result = await live_flow(stack, ["y"])

        note = stack.describe(result)
        s1, s2, _s3 = stack.task.steps
        assert s1.expected_tools == ("search_document", "read_document"), note
        assert _REAL_PDF in s1.objective and "not covered by the source" in s1.objective
        assert s2.depends_on[0] == "s1" and "cite its pages" in s2.objective, note
        sequence = [r["target"] for r in stack.audit_rows("tool_call")]
        assert sequence[:2] == ["search_document", "read_document"], sequence
        # The drafting step's own prompt carries the grounding rule, above the untrusted facts.
        drafting = [p for p in _task_prompts(llm) if "YOUR CURRENT STEP [s2]" in p]
        assert drafting and all(
            0 <= p.index("ground the work in them") < p.index("--- BEGIN TASK FACTS")
            for p in drafting
        )
    finally:
        stack.close()


async def test_a_wrong_course_pdf_with_an_honest_draft_is_labelled_and_left_for_a_person(
    monkeypatch: pytest.MonkeyPatch, settings: Settings, tmp_path: Path, keys: Keyboard
) -> None:
    stack, _, _ = _run(
        monkeypatch,
        settings,
        tmp_path,
        keys,
        wrong_course_pdf(),
        HONEST,
        "The source covers none of the questions: not covered by the source.",
    )
    try:
        result = await live_flow(stack, ["y"])

        verdict, evidence = _grounding_line(result.text)
        assert verdict.startswith("[unchecked]"), result.text
        assert "marks material the source does not cover" in evidence
        assert "not met" not in result.text.lower()
    finally:
        stack.close()


async def test_a_wrong_course_pdf_with_a_general_knowledge_draft_fails_grounding(
    monkeypatch: pytest.MonkeyPatch, settings: Settings, tmp_path: Path, keys: Keyboard
) -> None:
    """The live shape: the source has nothing, and the draft says nothing about that."""
    stack, _, _ = _run(
        monkeypatch, settings, tmp_path, keys, wrong_course_pdf(), UNGROUNDED, "Nothing relevant."
    )
    try:
        result = await live_flow(stack, ["y"])

        verdict, evidence = _grounding_line(result.text)
        assert verdict.startswith("[missing]"), result.text
        assert "neither cites the provided source nor says what it does not cover" in evidence
        status = result.text.split("Status:")[1]
        assert status.lstrip().startswith("PARTIAL"), result.text
        assert f"1 not met: {GROUNDING_REQUIREMENT}" in status, result.text
    finally:
        stack.close()


async def test_a_citation_of_a_page_the_task_never_read_fails_grounding(
    monkeypatch: pytest.MonkeyPatch, settings: Settings, tmp_path: Path, keys: Keyboard
) -> None:
    # The PDF has six pages; the search and the read showed some of them, never a page 9.
    fabricated = HONEST + "\nSelf-attention is defined in the unit notes (p. 9).\n"
    stack, _, _ = _run(
        monkeypatch, settings, tmp_path, keys, partly_relevant_pdf(), fabricated, "See page 3."
    )
    try:
        result = await live_flow(stack, ["y"])

        verdict, evidence = _grounding_line(result.text)
        assert verdict.startswith("[missing]"), result.text
        assert "cites page(s) 9 that the task never read" in evidence
        assert "1 not met" in result.text.split("Status:")[1]
    finally:
        stack.close()


async def test_a_partly_relevant_pdf_is_cited_where_it_helps_and_labelled_where_it_does_not(
    monkeypatch: pytest.MonkeyPatch, settings: Settings, tmp_path: Path, keys: Keyboard
) -> None:
    draft = (
        "# Assignment 2\n\n"
        "BERT and GPT are transformer architectures used for text analysis (p. 3).\n\n"
        "T5 and LLaMA are not covered by the provided source. [External: Raffel et al., 2020; "
        "Touvron et al., 2023]\n"
    )
    stack, _, _ = _run(
        monkeypatch, settings, tmp_path, keys, partly_relevant_pdf(), draft, "Page 3: BERT, GPT."
    )
    try:
        result = await live_flow(stack, ["y"])

        read_pages = [
            r["detail"]["arguments"]["pages"]
            for r in stack.audit_rows("tool_call")
            if r["target"] == "read_document"
        ]
        assert any(3 in pages for pages in read_pages), read_pages
        verdict, evidence = _grounding_line(result.text)
        assert verdict.startswith("[unchecked]"), result.text
        assert re.search(r"cites page\(s\) 3 it read", evidence), evidence
        assert "marks material the source does not cover" in evidence
    finally:
        stack.close()
