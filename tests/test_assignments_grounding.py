"""Source grounding: plans read the sources, drafts cite what was read or say what is missing.

    .venv\\Scripts\\python.exe -m pytest tests/test_assignments_grounding.py -q

Live finding (2026-11-20). Asked to prepare an assignment "using AI Unit 5.pdf", JARVIS planned a
generic essay ("gather information from reputable sources"), never scheduled a read of the PDF, and
wrote a polished draft from the model's general knowledge -- with no page cited and no word that the
PDF (another course's unit) covers none of it. Three fixes are pinned here:

* **planning** -- a plan for work with readable sources starts with a JARVIS-authored step that
  searches and reads them, and every drafting step depends on it and is told to cite and disclose;
* **evidence** -- ``search_document`` / ``read_document`` declare which pages they returned, so the
  pages a task actually saw are known from the tools, never from the model;
* **verification** -- the main draft must cite only pages the task saw, or say plainly what the
  source does not cover; a draft that does neither fails its grounding check.
"""

from __future__ import annotations

from typing import Any

import pytest

from jarvis.core.assignments.execution import build_execution_task
from jarvis.core.assignments.models import (
    AssignmentRef,
    PreparationOutcome,
    Requirements,
    RequirementStatus,
    WorkProduct,
)
from jarvis.core.assignments.planning import (
    MAX_PLAN_STEPS,
    PlanStep,
    WorkPlan,
    propose_plan,
    with_source_steps,
)
from jarvis.core.assignments.verify import (
    GROUNDING_REQUIREMENT,
    check_grounding,
    overall_outcome,
)
from jarvis.core.assignments.workbench import _pages_seen
from jarvis.core.tasks.evidence import StateFact, ToolVerification, evidence_for
from jarvis.core.tasks.state import EvidenceItem, Step
from jarvis.providers.llm.protocol import LLMResponse
from jarvis.tools.builtin.documents import ReadDocumentTool, SearchDocumentTool

SOURCE = "documents/College/AI Unit 5.pdf"
DRAFT = "documents/jarvis-assignments/x/draft.md"
LAYOUT = "documents/jarvis-assignments/x/formatted_layout.md"

_M, _I = RequirementStatus.MISSING, RequirementStatus.INCONCLUSIVE


def _plan(*steps: tuple[str, bool, tuple[str, ...]]) -> WorkPlan:
    return WorkPlan(
        steps=tuple(
            PlanStep(
                step_id=f"s{i + 1}", objective=o, expected_output="", is_action=a, depends_on=d
            )
            for i, (o, a, d) in enumerate(steps)
        )
    )


GENERIC = _plan(
    ("Read and understand the brief", False, ()),
    ("Write the first draft", True, ("s1",)),
    ("Proofread the draft", True, ("s2",)),
)


# --- planning: the sources are read first, and drafting is tied to them ---------------------


def test_a_plan_with_sources_starts_by_reading_them() -> None:
    plan = with_source_steps(GENERIC, (SOURCE,))

    first, *rest = plan.steps
    assert first.step_id == "s1" and first.reads_sources and not first.is_action
    assert SOURCE in first.objective
    assert "search_document" in first.objective and "read_document" in first.objective
    assert "not covered by the source" in first.objective
    assert [s.step_id for s in rest] == ["s2", "s3", "s4"]
    # The model's own dependencies survive, renumbered; every drafting step also waits for s1.
    by_id = {s.step_id: s for s in plan.steps}
    assert by_id["s2"].depends_on == ()  # an informational step is not forced to wait
    assert by_id["s3"].depends_on == ("s1", "s2")
    assert by_id["s4"].depends_on == ("s1", "s3")


def test_only_drafting_steps_carry_the_grounding_instruction() -> None:
    plan = with_source_steps(GENERIC, (SOURCE,))
    by_id = {s.step_id: s for s in plan.steps}
    for step_id in ("s3", "s4"):
        assert "cite its pages" in by_id[step_id].objective
        assert "say so plainly in the draft" in by_id[step_id].objective
    assert "cite its pages" not in by_id["s2"].objective


@pytest.mark.parametrize(
    "plan",
    [GENERIC, WorkPlan(steps=(), generated=False), WorkPlan(steps=(), generated=True)],
    ids=["no-sources", "failed-plan", "empty-plan"],
)
def test_nothing_is_added_without_sources_or_without_a_plan(plan: WorkPlan) -> None:
    sources: tuple[str, ...] = () if plan is GENERIC else (SOURCE,)
    assert with_source_steps(plan, sources) is plan


def test_the_source_step_counts_against_the_step_ceiling() -> None:
    full = _plan(*[(f"step {i}", True, ()) for i in range(MAX_PLAN_STEPS)])
    plan = with_source_steps(full, (SOURCE,))
    assert len(plan.steps) == MAX_PLAN_STEPS and plan.steps[0].reads_sources


def test_the_bridge_schedules_the_document_tools_for_the_source_step() -> None:
    from jarvis.core.assignments.context import AssignmentContext

    context = AssignmentContext(
        ref=AssignmentRef(
            source="classroom", source_id="w2", course_id="c1", title="A2", course_name="CS4X01"
        ),
        requirements=Requirements(objective="Explain transformers"),
        local_files=[SOURCE],
    )
    task = build_execution_task(with_source_steps(GENERIC, (SOURCE,)), context, session_id="s")
    tools = {s.step_id: s.expected_tools for s in task.steps}
    assert tools["s1"] == ("search_document", "read_document")
    assert tools["s3"] == ("create_file", "edit_file", "run_task")


class _Planner:
    def __init__(self) -> None:
        self.systems: list[str] = []

    async def complete(self, messages: list[Any], tools: Any = None) -> LLMResponse:
        self.systems.append(messages[0].content)
        return LLMResponse(
            text='{"steps": [{"objective": "Gather information from reputable sources", '
            '"is_action": false}, {"objective": "Write the report", "is_action": true, '
            '"depends_on": [1]}], "notes": ""}'
        )


async def test_propose_plan_tells_the_model_and_adds_the_step() -> None:
    llm = _Planner()
    reqs = Requirements(objective="Explain transformers", deliverables=("a report",))

    plan = await propose_plan(reqs, llm, sources=(SOURCE,))  # type: ignore[arg-type]
    assert "provided 1 readable source document" in llm.systems[0]
    assert [s.reads_sources for s in plan.steps] == [True, False, False]

    plain = await propose_plan(reqs, _Planner())  # type: ignore[arg-type]
    assert not any(s.reads_sources for s in plain.steps)


# --- evidence: which pages the tools put in front of the model ------------------------------


@pytest.mark.parametrize("tool", [SearchDocumentTool(), ReadDocumentTool()], ids=lambda t: t.name)
def test_the_document_tools_declare_the_pages_they_returned(tool: Any) -> None:
    data = {"path": SOURCE, "document_id": "abc", "pages_seen": "7,23", "results": [{"x": 1}]}
    derived = evidence_for(
        tool.name, ToolVerification.of(tool), ok=True, data=data, arguments={"path": SOURCE}
    )
    assert {f.key: f.value for f in derived.facts}["pages_seen"] == "7,23"
    assert "results" not in {f.key for f in derived.facts}  # a payload is never evidence


def test_pages_seen_come_only_from_successful_document_tool_evidence() -> None:
    def item(tool: str, ok: bool, pages: str) -> EvidenceItem:
        return EvidenceItem(
            tool=tool, ok=ok, signal="", facts=(StateFact(tool, "pages_seen", pages, SOURCE),)
        )

    step = Step("s1", "read")
    step.evidence = [
        item("search_document", True, "7,23"),
        item("read_document", True, "23,47"),
        item("read_document", False, "99"),  # a failed call establishes nothing
        item("create_file", True, "58"),  # nor does a tool that does not read the document
    ]
    task = type("T", (), {"steps": [step]})()
    assert _pages_seen(task) == {7, 23, 47}


# --- verification: cite what was read, or say what is missing -------------------------------


def _products(**texts: str) -> tuple[list[WorkProduct], dict[str, str]]:
    paths = {"draft": DRAFT, "layout": LAYOUT}
    products = [
        WorkProduct(path=paths[k], kind="report", word_count=len(v.split()))
        for k, v in texts.items()
    ]
    # Keyed by file name, exactly as the workbench's `_read_products` keys them.
    return products, {paths[k].rsplit("/", 1)[-1]: v for k, v in texts.items()}


#: The shape of the live draft: fluent, technical, external papers named -- and no page, no gap.
UNGROUNDED = (
    "## Transformer\nThe Transformer, introduced by Vaswani et al. (2017), relies on attention. "
    "Self-attention computes softmax(QK^T / sqrt(d_k))V over queries, keys and values. " * 8
)


def test_a_draft_that_neither_cites_nor_discloses_fails_grounding() -> None:
    products, texts = _products(draft=UNGROUNDED)
    check = check_grounding([SOURCE], products=products, file_texts=texts, pages_seen={34})
    assert check is not None and check.requirement == GROUNDING_REQUIREMENT
    assert check.status is _M and "neither cites the provided source" in check.evidence

    outcome, reason = overall_outcome(products, [check])
    assert outcome is PreparationOutcome.PARTIALLY_PREPARED and GROUNDING_REQUIREMENT in reason


def test_a_citation_of_a_page_the_task_never_saw_fails() -> None:
    products, texts = _products(draft="Transformers use attention (p. 34). See also page 12.")
    check = check_grounding([SOURCE], products=products, file_texts=texts, pages_seen={34})
    assert check is not None and check.status is _M
    assert "page(s) 12 that the task never read" in check.evidence


@pytest.mark.parametrize(
    "citation", ["pp. 33-35", "pages 33 to 35", "p.33, p.34 and p. 35"], ids=["pp", "to", "list"]
)
def test_every_page_of_a_cited_range_must_have_been_seen(citation: str) -> None:
    products, texts = _products(draft=f"Attention is introduced on {citation}.")
    seen = check_grounding([SOURCE], products=products, file_texts=texts, pages_seen={33, 35})
    assert seen is not None and seen.status is _M and "34" in seen.evidence
    full = check_grounding([SOURCE], products=products, file_texts=texts, pages_seen={33, 34, 35})
    assert full is not None and full.status is _I


@pytest.mark.parametrize(
    "disclosure",
    [
        "Positional encoding is not covered by the provided source.",
        "The source does not explain multi-head attention; this section uses general knowledge.",
        "[External: Vaswani et al., 2017] Self-attention relates every token to every other.",
    ],
)
def test_a_wrong_course_source_with_honest_gap_labels_is_left_for_a_person(disclosure: str) -> None:
    products, texts = _products(draft=f"## Positional encoding\n{disclosure}")
    check = check_grounding([SOURCE], products=products, file_texts=texts, pages_seen=set())
    assert check is not None and check.status is _I
    assert "marks material the source does not cover" in check.evidence


def test_a_partially_relevant_source_cites_what_it_has_and_labels_the_rest() -> None:
    draft = (
        "BERT and GPT are transformer architectures used for text analysis (p. 34).\n"
        "T5 and LLaMA are not covered by the provided source. [External: Raffel et al., 2020]"
    )
    products, texts = _products(draft=draft)
    check = check_grounding([SOURCE], products=products, file_texts=texts, pages_seen={1, 34})
    assert check is not None and check.status is _I
    assert "cites page(s) 34 it read" in check.evidence
    assert "marks material the source does not cover" in check.evidence


def test_only_the_main_draft_is_judged_not_a_layout_plan() -> None:
    layout = "Page 1: Title\nPage 2: Comparison\nPage 3: Conclusion"
    draft = "Self-attention is not covered by the provided source. " * 20
    products, texts = _products(draft=draft, layout=layout)
    check = check_grounding([SOURCE], products=products, file_texts=texts, pages_seen=set())
    assert check is not None and check.status is _I and DRAFT in check.evidence


def test_no_sources_means_no_grounding_check() -> None:
    products, texts = _products(draft=UNGROUNDED)
    assert check_grounding([], products=products, file_texts=texts, pages_seen=set()) is None
    assert check_grounding([SOURCE], products=[], file_texts={}, pages_seen=set()) is None
