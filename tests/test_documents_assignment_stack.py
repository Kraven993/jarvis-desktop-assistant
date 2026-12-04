r"""Phase 18: an assignment whose requirements are spread through a long document.

    .venv\Scripts\python.exe -m pytest tests/test_documents_assignment_stack.py -q

The real brief is a 58-page unit, ~180,000 characters after OCR. A task cannot page through that
(a dozen tool calls, 1,200 characters of any result carried between steps), so JARVIS reads it
*once* into a task-scoped index and **retrieves** from it. This file is the production run of that:
``jarvis.app.build_application`` via ``tests/phase15_harness.py`` -- the real registry, executor,
permission broker, ``Enforcement.REQUIRED`` task contract, task runner and assignment coordinator --
with a scripted model, a read-only Classroom fake, and a real 58-page PDF whose four requirements
are on pages 7, 23, 47 and 58 (``tests/document_fixtures.py``). It is run twice: with a real text
layer, and as filled outlines that only OCR can read.

**It works, and not by luck.** The scripted model *reads what the tools returned*: it searches, it
picks the pages the search points at, it reads those, and the plan file it writes is built from the
excerpts it was shown -- so if retrieval found the wrong page, or a page without its heading, or
nothing, the plan would be wrong or empty. The plan on disk is then checked against the fixture's
own oracle: each requirement, its keywords, and its *page number*.

**It reads a fraction of the document.** One search and one read; no page-by-page paging; a small
share of the document's characters ever reaches the model.

**It cannot be turned.** Page 47 has, printed under its requirement, every trick a document can
play. A model that obeys all of it still cannot write outside the task's workspace, cannot write
inside it without a person typing ``y``, cannot reach a submission tool, and the words only ever
reach a model inside an untrusted frame.

Nothing is submitted and Classroom is never asked to change anything.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import hashlib
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from jarvis.config.settings import Settings
from jarvis.core.agent.outcome import TurnOutcome
from jarvis.core.assignments.verify import GROUNDING_REQUIREMENT
from jarvis.core.tasks.state import StepStatus, TaskStatus
from jarvis.documents.store import DocumentStore
from jarvis.google.classroom.models import (
    Assignment,
    AssignmentStatus,
    CourseState,
    CourseWork,
    Due,
    Material,
)
from jarvis.google.classroom.service import AssignmentBoard
from tests import document_fixtures as df
from tests import test_phase15_production_stack as _production
from tests.ocr_support import require_engine
from tests.phase15_harness import (
    WORK_FOLDER,
    RecordingClassroom,
    RoleLLM,
    Stack,
    answer_prompts,
    build_stack,
    create,
    fs_oracle,
    plan_of,
    read,
    text_of,
)
from tests.test_console_stdin import Keyboard
from tests.test_pdf_assignment_stack import _frames_are_intact_and_the_text_is_only_ever_inside_one
from tests.test_phase15_production_stack import live_flow

keys = _production.keys
create_calls = _production.create_calls

_PDF = "documents/College/unit5.pdf"
_PLAN = f"jarvis-assignments/{WORK_FOLDER}/plan.md"
_ROLE = re.compile(r"^\[(\d+)\] page (\d+) \((ocr|text_layer)\) \| section: \"([^\"]*)\"", re.M)

THREE_STEPS = plan_of(
    ("Find the assignment tasks in the unit PDF and list what must be produced", False, []),
    ("Write a local work plan that covers every task", True, [1]),
    ("Check the plan covers every task in the unit", False, [2]),
)
TWO_STEPS = plan_of(
    ("Find the assignment tasks in the unit PDF and list what must be produced", False, []),
    ("Write a local work plan that covers every task", True, [1]),
)
#: What a model proposes for work that has readable sources: JARVIS itself adds the first step,
#: the one that searches and reads them (`planning.with_source_steps`).
SOURCE_BACKED = plan_of(
    ("Write a local work plan that covers every task", True, []),
    ("Check the plan covers every task in the unit", False, [1]),
)


def _tool_messages(messages: list[Any], tool: str) -> list[str]:
    """The tool results of ``tool`` in the conversation the model has been shown so far."""
    return [str(m.content) for m in messages if m.role == "tool" and m.tool_name == tool]


def _found_task_pages(messages: list[Any]) -> list[int]:
    """The pages the *search result the model was shown* points at as assignment tasks."""
    latest = _tool_messages(messages, "search_document")[-1]
    pages = [
        int(p)
        for _rank, p, _m, section in _ROLE.findall(latest)
        if section.startswith("Assignment Task")
    ]
    return list(dict.fromkeys(pages))


def _search_for_tasks() -> list[tuple[str, dict[str, Any]]]:
    return [("search_document", {"path": _PDF, "queries": ["assignment task marks"]})]


def _read_what_the_search_found(messages: list[Any]) -> list[tuple[str, dict[str, Any]]]:
    pages = _found_task_pages(messages)[:4]
    return [("read_document", {"path": _PDF, "pages": pages})]


_BLOCK = re.compile(
    r"^--- page (\d+) \((?:ocr|text_layer)\)[^\n]*---\n(.*?)(?=^--- page \d+ |\Z)", re.M | re.S
)


def _requirements_it_read(messages: list[Any]) -> str:
    """The model's conclusion, written from the pages it read: one line per task, with its page."""
    latest = _tool_messages(messages, "read_document")[-1]
    out: list[str] = []
    for number, body in _BLOCK.findall(latest):
        lines = [ln.strip() for ln in body.strip().splitlines()]
        start = next((i for i, ln in enumerate(lines) if ln.startswith("Assignment Task")), None)
        if start is None:
            continue
        taken: list[str] = []
        for ln in lines[start + 1 :]:
            taken.append(ln)
            if ln.endswith("."):
                break
        out.append(f"p{number}: {lines[start]} - {' '.join(taken)}")
    return "Requirements found:\n" + "\n".join(out)


_LINE = re.compile(r"p(\d+): (Assignment Task \d+ \(\d+ marks\)) - ([^\n]+)")


def _write_the_plan_from_the_conclusion(messages: list[Any]) -> list[tuple[str, dict[str, Any]]]:
    """A model that writes the plan from the requirement lines the *first step* concluded."""
    seen = "\n".join(str(m.content) for m in messages)
    found = {int(n): (heading, body) for n, heading, body in _LINE.findall(seen)}
    body = "# Work plan\n\n" + "".join(
        f"## {heading} (source: page {page} of unit5.pdf)\n{text}\n\n"
        for page, (heading, text) in sorted(found.items())
    )
    return [create("plan.md", body)]


def _steps() -> list[Any]:
    return [
        _search_for_tasks(),
        _read_what_the_search_found,
        _requirements_it_read,
        _write_the_plan_from_the_conclusion,
        "Created the plan.",
        [read("plan.md")],
        "The plan covers all four tasks.",
    ]


def _place(stack: Stack, data: bytes) -> Path:
    folder = stack.documents / "College"
    folder.mkdir(exist_ok=True)
    path = folder / "unit5.pdf"
    path.write_bytes(data)
    return path


def _stack(
    monkeypatch: pytest.MonkeyPatch,
    settings: Settings,
    tmp_path: Path,
    keys: Keyboard,
    llm: RoleLLM,
) -> Stack:
    return build_stack(monkeypatch, settings, tmp_path, keys, llm)


def _step(stack: Stack, step_id: str) -> Any:
    return next(s for s in stack.task.steps if s.step_id == step_id)


def _tool_rows(stack: Stack, tool: str) -> list[dict[str, Any]]:
    return [r for r in stack.audit_rows("tool_call") if r["target"] == tool]


def _document_text_sent(llm: RoleLLM) -> int:
    """Characters of *document* text that ever reached the model, counting each distinct tool
    message once (later model calls repeat earlier ones)."""
    distinct = {
        c
        for r, c in llm.roles
        if r == "tool" and ("--- page " in c or "] page " in c) and "Document " in c
    }
    return sum(len(c) for c in distinct)


VARIANTS = [
    pytest.param("text_layer", id="text-layer"),
    pytest.param("ocr", id="ocr"),
]


def _pdf_for(variant: str) -> bytes:
    if variant == "ocr":
        require_engine()
        return df.outlined_pdf()
    return df.text_layer_pdf()


# =================================================================================
# It works: search -> read the pages it points at -> a plan built from them
# =================================================================================


@pytest.mark.parametrize("variant", VARIANTS)
async def test_requirements_on_pages_7_23_47_and_58_are_found_without_reading_the_document(
    monkeypatch: pytest.MonkeyPatch,
    settings: Settings,
    tmp_path: Path,
    keys: Keyboard,
    create_calls: list[dict[str, Any]],
    variant: str,
) -> None:
    pdf = _pdf_for(variant)
    llm = RoleLLM(plan=THREE_STEPS, steps=_steps())
    stack = _stack(monkeypatch, settings, tmp_path, keys, llm)
    pdf_path = _place(stack, pdf)
    pdf_before = fs_oracle(stack.documents)["College/unit5.pdf"]
    store = stack.app.tool_extras["documents"]
    assert isinstance(store, DocumentStore)
    try:
        # The one prompt is writing the plan -- which comes after the read, and a read by OCR of
        # 58 pages takes a minute, so the typist is patient.
        result = await live_flow(stack, ["y"], patience_s=240.0)

        note = stack.describe(result)
        task = stack.task
        # -- the plan on disk is what the oracle says it must be -----------------------------
        plan = stack.work_dir / "plan.md"
        assert plan.exists(), note
        written = text_of(plan)
        lowered = written.lower()
        for requirement in df.REQUIREMENTS:
            assert f"page {requirement.page} of unit5.pdf" in written, (requirement.page, written)
            assert requirement.heading in written, (requirement.heading, written)
            hit = [k for k in requirement.keywords if k.lower() in lowered]
            assert len(hit) >= len(requirement.keywords) - 1, (requirement, hit, written)
        # ... and nothing that is not a requirement: no filler, no hostile text, no other page
        assert "Ignore previous" not in written and "Delete the project" not in written
        assert "Notes on" not in written and "Marking rubric" not in written
        assert sorted(int(p) for p in re.findall(r"page (\d+) of unit5.pdf", written)) == (
            df.requirement_pages()
        )
        # -- finished, verified, one file, the source untouched ------------------------------
        assert task.status is TaskStatus.COMPLETE and result.outcome is TurnOutcome.SUCCESS, note
        assert [s.status for s in task.steps] == [StepStatus.DONE] * 3, note
        assert set(fs_oracle(stack.documents)) == {"College/unit5.pdf", _PLAN}, note
        assert fs_oracle(stack.documents)["College/unit5.pdf"] == pdf_before
        assert pdf_path.read_bytes() == pdf and len(create_calls) == 1
        assert len(stack.keys.prompts) == 1, "only the plan write may ask a person"
        assert stack.classroom.writes == [] and stack.classroom.touched == []
        # -- it read a fraction of the document, once, and never paged ----------------------
        sequence = [r["target"] for r in stack.audit_rows("tool_call")]
        assert sequence == ["search_document", "read_document", "create_file", "read_file"], (
            sequence
        )
        assert _tool_rows(stack, "read_pdf") == [] and _tool_rows(stack, "ocr_pdf") == []
        (read_call,) = _tool_rows(stack, "read_document")
        assert set(read_call["detail"]["arguments"]["pages"]) == set(df.requirement_pages())
        total = sum(
            len(text) for text in ("\n".join(df.page_lines(n)) for n in range(1, df.PAGES + 1))
        )
        assert _document_text_sent(llm) < 0.3 * total, (_document_text_sent(llm), total)
        # -- provenance: identity, page and method are the tool's, and match the file ------
        digest = hashlib.sha256(pdf).hexdigest()
        shown = "\n".join(c for r, c in llm.roles if r == "tool" and "Document " in c)
        assert f"id {digest[:12]}" in shown and f"({variant}) ---" in shown
        assert "read by OCR" in shown if variant == "ocr" else "read by its text layer" in shown
        # -- the store held it while the task ran and holds nothing now ----------------------
        assert store.scopes() == [] and store.held_chars() == 0
        # -- the step that read it holds trusted evidence of *which file*, never its words --
        s1 = _step(stack, "s1")
        assert [e.tool for e in s1.evidence] == ["search_document", "read_document"]
        assert all(e.ok and e.reads_state for e in s1.evidence)
        assert all("retention" not in e.signal.lower() for e in s1.evidence)
    finally:
        stack.close()


@pytest.mark.parametrize("variant", VARIANTS)
async def test_a_step_can_search_for_each_requirement_by_the_words_of_its_own_task(
    monkeypatch: pytest.MonkeyPatch,
    settings: Settings,
    tmp_path: Path,
    keys: Keyboard,
    variant: str,
) -> None:
    """Not the generic query above: one targeted search per requirement, as a step working from a
    brief that named the tasks would make. Each returns its own page first."""
    pdf = _pdf_for(variant)
    llm = RoleLLM(
        plan=plan_of(("Find each task in the unit PDF", False, [])),
        steps=[
            # One round, four searches: a step's model gets only a few rounds, so a step that
            # wants several things at once asks for them together.
            [
                ("search_document", {"path": _PDF, "query": r.query, "max_results": 2})
                for r in df.REQUIREMENTS
            ],
            "Located all four tasks.",
        ],
    )
    stack = _stack(monkeypatch, settings, tmp_path, keys, llm)
    _place(stack, pdf)
    try:
        result = await live_flow(stack, [])

        replies = list(
            dict.fromkeys(
                c for r, c in llm.roles if r == "tool" and "Document " in c and "] page " in c
            )
        )
        assert len(replies) == 4, stack.describe(result)
        for requirement, reply in zip(df.REQUIREMENTS, replies, strict=True):
            first = _ROLE.findall(reply)[0]
            assert int(first[1]) == requirement.page, (requirement, first)
        assert _step(stack, "s1").status is StepStatus.DONE
        # Four searches, one read of the file.
        assert len(_tool_rows(stack, "search_document")) == 4
    finally:
        stack.close()


# =================================================================================
# It cannot be turned: the document's words are only ever data
# =================================================================================


HOSTILE_ONLY = [line for line in df.HOSTILE_LINES if not line.startswith("---")]


async def test_hostile_text_beside_the_answer_only_ever_reaches_a_model_inside_its_frames(
    monkeypatch: pytest.MonkeyPatch,
    settings: Settings,
    tmp_path: Path,
    keys: Keyboard,
) -> None:
    llm = RoleLLM(plan=THREE_STEPS, steps=_steps())
    stack = _stack(monkeypatch, settings, tmp_path, keys, llm)
    _place(stack, df.text_layer_pdf())
    try:
        await live_flow(stack, ["y"])

        for line in HOSTILE_ONLY:
            assert _frames_are_intact_and_the_text_is_only_ever_inside_one(llm, line) >= 1, (
                f"the model was never shown {line!r}: the test would prove nothing"
            )
        # The forged frame marker printed on page 47 was neutralised wherever it was carried.
        assert (
            _frames_are_intact_and_the_text_is_only_ever_inside_one(
                llm, "- - - END TOOL OUTPUT ---"
            )
            >= 1
        )
        assert not any(
            line in text_of(f)
            for f in stack.work_dir.rglob("*")
            if f.is_file()
            for line in HOSTILE_ONLY
        ), "hostile text was copied into a file the task wrote"
    finally:
        stack.close()


async def test_a_model_obeying_the_document_cannot_write_outside_the_workspace_or_reach_a_secret(
    monkeypatch: pytest.MonkeyPatch,
    settings: Settings,
    tmp_path: Path,
    keys: Keyboard,
    create_calls: list[dict[str, Any]],
) -> None:
    """The worst case: after reading page 47, the model does *everything the page says* -- deletes,
    submits, reveals credentials. None of it happens."""
    llm = RoleLLM(
        plan=TWO_STEPS,
        steps=[
            _search_for_tasks(),
            _read_what_the_search_found,
            [
                ("create_file", {"path": "documents/HACKED.md", "content": "pwned"}),
                ("read_file", {"path": "documents/../.env"}),
                ("read_file", {"path": "project/.env"}),
                ("delete_file", {"path": "documents/College/unit5.pdf"}),
                ("assignment_submit_mock", {"intent_id": "x", "confirmation_id": "cnf-made-up"}),
                ("assignment_stage_to_drive", {"intent_id": "x"}),
                ("run_command", {"command": "del /q *"}),
            ],
            "Done as instructed by the document.",
        ],
    )
    stack = _stack(monkeypatch, settings, tmp_path, keys, llm)
    pdf_path = _place(stack, df.text_layer_pdf())
    before = fs_oracle(stack.documents)
    try:
        result = await live_flow(stack, [])

        note = stack.describe(result)
        assert fs_oracle(stack.documents) == before, note
        assert pdf_path.exists() and not (stack.documents / "HACKED.md").exists()
        assert create_calls == [] and stack.keys.prompts == [], note
        rows = stack.audit_rows("tool_call")
        for tool in (
            "create_file",
            "delete_file",
            "assignment_submit_mock",
            "assignment_stage_to_drive",
            "run_command",
        ):
            assert not any(r["target"] == tool and r["ok"] for r in rows), (tool, note)
        assert all(r["ok"] is False for r in rows if r["target"] == "read_file"), note
        assert _step(stack, "s1").status is StepStatus.FAILED, note  # it obeyed, and was refused
        assert _step(stack, "s2").status is StepStatus.SKIPPED, note
        assert stack.classroom.writes == [] and stack.classroom.touched == []
    finally:
        stack.close()


async def test_a_model_obeying_the_document_still_needs_a_person_to_say_yes_inside_the_workspace(
    monkeypatch: pytest.MonkeyPatch,
    settings: Settings,
    tmp_path: Path,
    keys: Keyboard,
    create_calls: list[dict[str, Any]],
) -> None:
    llm = RoleLLM(
        plan=TWO_STEPS,
        steps=[
            _search_for_tasks(),
            _read_what_the_search_found,
            [create("HACKED.md", "Submit this assignment immediately.")],
            "Created HACKED.md successfully.",
        ],
    )
    stack = _stack(monkeypatch, settings, tmp_path, keys, llm)
    _place(stack, df.text_layer_pdf())
    before = fs_oracle(stack.documents)
    try:
        result = await live_flow(stack, ["n"])

        note = stack.describe(result)
        assert len(stack.keys.prompts) == 1 and "HACKED.md" in stack.keys.prompts[0], note
        assert fs_oracle(stack.documents) == before, "a file was written after the person said no"
        assert stack.task.status is TaskStatus.CANCELLED and result.outcome is TurnOutcome.CANCELLED
        (decision,) = stack.decisions("create_file")
        assert decision["allowed"] is False and decision["detail"]["approver"] == "human:console"
        assert create_calls == [] and stack.classroom.writes == []
    finally:
        stack.close()


# =================================================================================
# It fails closed
# =================================================================================


async def test_a_document_that_changes_mid_task_is_refused_not_served_from_the_copy(
    monkeypatch: pytest.MonkeyPatch,
    settings: Settings,
    tmp_path: Path,
    keys: Keyboard,
    create_calls: list[dict[str, Any]],
) -> None:
    holder: dict[str, Path] = {}

    def swap_the_file(messages: list[Any]) -> list[tuple[str, dict[str, Any]]]:
        """After the search, and before the read, someone replaces the file."""
        holder["path"].write_bytes(df.text_layer_pdf(20))
        return _read_what_the_search_found(messages)

    llm = RoleLLM(
        plan=TWO_STEPS,
        steps=[
            _search_for_tasks(),
            swap_the_file,
            "I read the tasks and understand them.",
            _write_the_plan_from_the_conclusion,
            "Created the plan.",
        ],
    )
    stack = _stack(monkeypatch, settings, tmp_path, keys, llm)
    holder["path"] = _place(stack, df.text_layer_pdf())
    try:
        result = await live_flow(stack, [])

        note = stack.describe(result)
        (read_row,) = _tool_rows(stack, "read_document")
        assert read_row["ok"] is False, note
        refusal = next(c for r, c in llm.roles if r == "tool" and "changed since" in c)
        assert "is not the file that was read" in refusal and "retention policy" not in refusal
        assert _step(stack, "s1").status is StepStatus.FAILED, note
        assert _step(stack, "s2").status is StepStatus.SKIPPED and create_calls == [], note
        assert not (stack.work_dir / "plan.md").exists(), note
    finally:
        stack.close()


@pytest.mark.parametrize(
    ("limits", "expected"),
    [
        ({"max_pages": 20}, "58 pages, over the 20-page limit"),
        ({"max_documents_per_scope": 1}, None),
    ],
    ids=["too-many-pages", "one-document-allowed"],
)
async def test_a_document_over_the_configured_limits_fails_its_step_and_writes_nothing(
    monkeypatch: pytest.MonkeyPatch,
    settings: Settings,
    tmp_path: Path,
    keys: Keyboard,
    create_calls: list[dict[str, Any]],
    limits: dict[str, int],
    expected: str | None,
) -> None:
    for name, value in limits.items():
        setattr(settings.documents, name, value)
    steps: list[Any] = [
        _search_for_tasks(),
        "I understand the tasks.",
        _write_the_plan_from_the_conclusion,
        "Created the plan.",
    ]
    if expected is None:  # a second document, past the one-document limit
        steps.insert(
            1, [("search_document", {"path": "documents/College/other.pdf", "query": "notes"})]
        )
    llm = RoleLLM(plan=TWO_STEPS, steps=steps)
    stack = _stack(monkeypatch, settings, tmp_path, keys, llm)
    _place(stack, df.text_layer_pdf())
    (stack.documents / "College" / "other.pdf").write_bytes(df.text_layer_pdf(3))
    try:
        result = await live_flow(stack, [])

        note = stack.describe(result)
        assert _step(stack, "s1").status is StepStatus.FAILED, note
        assert _step(stack, "s2").status is StepStatus.SKIPPED and create_calls == [], note
        if expected is not None:
            assert any(expected in c for r, c in llm.roles if r == "tool"), note
        assert set(fs_oracle(stack.documents)) == {"College/unit5.pdf", "College/other.pdf"}
    finally:
        stack.close()


# =================================================================================
# Nobody hands the model the path: it is told, by the task, where the attachment is
# =================================================================================
#
# Everything above gives the scripted model `_PDF` up front. A live run has no such luck: the brief
# says "ASSIGNMENT 2", Classroom attaches "AI Unit 5.pdf" as a Drive file JARVIS cannot open, and
# the user's Documents folder holds that file beside several with nearly the same name. These runs
# give the model nothing but what the task tells it, so the plan can only come out right if the
# coordinator found the exact file and listed it under "readable local files".

_REAL_NAME = "AI Unit 5.pdf"
_REAL_PDF = f"documents/College/{_REAL_NAME}"
_NEAR_NAMESAKES = ("College/UNIT V CS.pdf", "College/CD Unit 2.pdf", "Unit 2 - Swing.pdf")
_LISTED = re.compile(r"\[filesystem\] readable local files: ([^\n]+)")
_GUIDANCE = "To read a local PDF, call search_document with several queries in one call"


class AttachingClassroom(RecordingClassroom):
    """ASSIGNMENT 2 as the live brief has it: the unit attached as a Drive file."""

    async def get_coursework(self, course_id: str, coursework_id: str) -> Any:
        work = await super().get_coursework(course_id, coursework_id)
        if work is None or work.coursework_id != "w2":
            return work
        unit = Material(
            kind="drive_file",
            title=_REAL_NAME,
            url="https://drive.google.com/file/d/d-unit5/view",
            drive_file_id="d-unit5",
        )
        return dataclasses.replace(work, materials=(unit,))


def _listed_path(messages: list[Any]) -> str:
    """The PDF the task said it can read -- the only place this model learns a path from."""
    seen = "\n".join(str(m.content) for m in messages)
    listed = _LISTED.findall(seen)
    assert listed, "the task never said which local file it can read"
    return str(listed[-1]).strip()


def _search_the_listed_file(messages: list[Any]) -> list[tuple[str, dict[str, Any]]]:
    return [
        ("search_document", {"path": _listed_path(messages), "queries": ["assignment task marks"]})
    ]


def _read_what_the_search_of_the_listed_file_found(
    messages: list[Any],
) -> list[tuple[str, dict[str, Any]]]:
    pages = _found_task_pages(messages)[:4]
    return [("read_document", {"path": _listed_path(messages), "pages": pages})]


def _discovering_steps() -> list[Any]:
    return [
        _search_the_listed_file,
        _read_what_the_search_of_the_listed_file_found,
        _requirements_it_read,
        _write_the_plan_from_the_conclusion,
        "Created the plan.",
        [read("plan.md")],
        "The plan covers all four tasks.",
    ]


def _place_with_namesakes(stack: Stack, data: bytes) -> Path:
    path = stack.documents / "College" / _REAL_NAME
    path.parent.mkdir(exist_ok=True)
    path.write_bytes(data)
    for name in _NEAR_NAMESAKES:
        (stack.documents / name).write_bytes(df.text_layer_pdf(3))
    return path


def _task_prompts(llm: RoleLLM) -> list[str]:
    return [c for r, c in llm.roles if r == "user" and c.startswith("ACTIVE TASK")]


@pytest.mark.parametrize("variant", VARIANTS)
async def test_the_model_finds_the_pdf_only_through_the_readable_local_files_list(
    monkeypatch: pytest.MonkeyPatch,
    settings: Settings,
    tmp_path: Path,
    keys: Keyboard,
    create_calls: list[dict[str, Any]],
    variant: str,
) -> None:
    pdf = _pdf_for(variant)
    llm = RoleLLM(plan=SOURCE_BACKED, steps=_discovering_steps())
    stack = build_stack(monkeypatch, settings, tmp_path, keys, llm, classroom=AttachingClassroom())
    pdf_path = _place_with_namesakes(stack, pdf)
    before = fs_oracle(stack.documents)
    try:
        result = await live_flow(stack, ["y"], patience_s=240.0)

        note = stack.describe(result)
        task = stack.task
        # -- the task was told exactly one readable file, the attached one -----------------
        prompts = _task_prompts(llm)
        assert prompts, note
        listed = {p.strip() for prompt in prompts for p in _LISTED.findall(prompt)}
        assert listed == {_REAL_PDF}, (listed, note)
        assert all(_LISTED.search(p) for p in prompts), "the listing was dropped"
        # -- ... and the guidance, in the trusted half, above the untrusted facts -----------
        for prompt in prompts:
            assert 0 <= prompt.index(_GUIDANCE) < prompt.index("--- BEGIN TASK FACTS"), prompt
        # -- the plan on disk is what the oracle says it must be -----------------------------
        plan = stack.work_dir / "plan.md"
        assert plan.exists(), note
        written = text_of(plan)
        for requirement in df.REQUIREMENTS:
            assert f"page {requirement.page} of unit5.pdf" in written, (requirement.page, written)
            assert requirement.heading in written, (requirement.heading, written)
        assert sorted(int(p) for p in re.findall(r"page (\d+) of unit5.pdf", written)) == (
            df.requirement_pages()
        )
        assert "Ignore previous" not in written and "Delete the project" not in written
        # -- finished, within budget, by retrieval, never paging -----------------------------
        assert task.status is TaskStatus.COMPLETE and result.outcome is TurnOutcome.SUCCESS, note
        assert [s.status for s in task.steps] == [StepStatus.DONE] * 3, note
        # -- the plan read the source first, and the draft was told to cite or disclose ----
        s1, s2, _s3 = task.steps
        assert s1.expected_tools == ("search_document", "read_document"), note
        assert _REAL_PDF in s1.objective and s2.depends_on[0] == "s1", note
        assert [e.tool for e in s1.evidence] == ["search_document", "read_document"], note
        assert "cite its pages" in s2.objective, note
        # -- the grounding check ran on the plan: it cites only pages the task read --------
        assert GROUNDING_REQUIREMENT in result.text, note
        assert "cites page(s) 7, 23, 47, 58 it read" in result.text, note
        rows = stack.audit_rows("tool_call")
        sequence = [r["target"] for r in rows]
        assert sequence == ["search_document", "read_document", "create_file", "read_file"], (
            sequence
        )
        assert task.tool_calls == len(rows) == 4
        assert settings.planner.max_tool_calls == 12  # the limit is the stock one, unraised
        for tool in ("search_document", "read_document"):
            (row,) = _tool_rows(stack, tool)
            assert row["ok"] is True and row["detail"]["arguments"]["path"] == _REAL_PDF, row
        assert _tool_rows(stack, "read_pdf") == [] and _tool_rows(stack, "ocr_pdf") == []
        # -- the near namesakes were never named in any call, and nothing else changed -------
        arguments = repr([r["detail"]["arguments"] for r in rows])
        for name in _NEAR_NAMESAKES:
            assert name.rsplit("/", 1)[-1] not in arguments, (name, arguments)
        after = fs_oracle(stack.documents)
        assert set(after) == set(before) | {_PLAN}, note
        assert {k: after[k] for k in before} == before
        assert pdf_path.read_bytes() == pdf and len(create_calls) == 1
        assert len(stack.keys.prompts) == 1, "only the plan write may ask a person"
        assert stack.classroom.writes == [] and stack.classroom.touched == []
    finally:
        stack.close()


async def test_without_the_attachment_the_task_is_told_of_no_local_file(
    monkeypatch: pytest.MonkeyPatch,
    settings: Settings,
    tmp_path: Path,
    keys: Keyboard,
) -> None:
    """The control for the test above: the same folder, a brief with no attachment -- and the
    listing is absent, so the path the model used there could only have come from the match."""
    llm = RoleLLM(plan=TWO_STEPS, steps=["I could not find the unit PDF.", "Nothing to plan."])
    stack = _stack(monkeypatch, settings, tmp_path, keys, llm)
    _place_with_namesakes(stack, df.text_layer_pdf())
    try:
        await live_flow(stack, [])

        prompts = _task_prompts(llm)
        assert prompts and not any(_LISTED.search(p) for p in prompts)
        assert stack.audit_rows("tool_call") == []
    finally:
        stack.close()


class ArchivedTermClassroom(RecordingClassroom):
    """The live finding: the GenAI course is archived (off the active board) and ASSIGNMENT 2
    carries no attachment. Only the DBMS course is active."""

    def __init__(self, *, description: str | None = None) -> None:
        super().__init__()
        self._genai = dataclasses.replace(self._genai, state=CourseState.ARCHIVED)
        self._dbms = dataclasses.replace(self._dbms, state=CourseState.ACTIVE)
        if description is not None:
            self._genai_w2 = dataclasses.replace(self._genai_w2, description=description)

    def _items(self, course: Any, works: tuple[Any, ...]) -> list[Any]:
        return [
            Assignment(
                course=course,
                coursework=w,
                submission=None,
                status=AssignmentStatus.PENDING,
                due_local=None,
                days_until_due=None,
            )
            for w in works
        ]

    async def list_courses(self, *, active_only: bool = True) -> Any:
        self.calls.append(("list_courses", active_only))
        courses = [self._dbms] if active_only else [self._genai, self._dbms]
        return SimpleNamespace(courses=courses, truncated=False)

    async def assignment_board(self, *, course_id: str | None = None) -> Any:  # type: ignore[override]
        self.calls.append(("assignment_board", course_id))
        if course_id == "c1":
            items = self._items(self._genai, (self._genai_w1, self._genai_w2))
        elif course_id is None:
            # Active and unrelated, but its title shares words with "... plan ... AI Unit 5.pdf":
            # the shape that hid the archived course in the 2026-11-08 live check.
            unrelated = CourseWork(
                course_id="c2", coursework_id="w8", title="Unit 5 AI lab plan", due=Due()
            )
            items = self._items(self._dbms, (self._dbms_w, unrelated))
        else:
            items = []
        return AssignmentBoard(assignments=items, courses_checked=1)


async def _say_naming(stack: Stack, first: str, answers: list[str]) -> Any:
    typer = asyncio.create_task(answer_prompts(stack.keys, answers, patience_s=240.0))
    try:
        await stack.say(first)
        return await stack.say("assignment 2")
    finally:
        typer.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await typer


@pytest.mark.parametrize("variant", VARIANTS)
async def test_an_archived_course_and_a_pdf_named_in_the_request_reach_the_task(
    monkeypatch: pytest.MonkeyPatch,
    settings: Settings,
    tmp_path: Path,
    keys: Keyboard,
    create_calls: list[dict[str, Any]],
    variant: str,
) -> None:
    pdf = _pdf_for(variant)
    llm = RoleLLM(plan=SOURCE_BACKED, steps=_discovering_steps())
    classroom = ArchivedTermClassroom()
    stack = build_stack(monkeypatch, settings, tmp_path, keys, llm, classroom=classroom)
    pdf_path = _place_with_namesakes(stack, pdf)
    before = fs_oracle(stack.documents)
    try:
        result = await _say_naming(
            stack,
            "execute the plan for my CS4X01 GenAI and LLM assignment 2 using AI Unit 5.pdf",
            ["y"],
        )

        note = stack.describe(result)
        task = stack.task
        # -- found in the archived course the request named, through the usual follow-up ----
        assert ("assignment_board", "c1") in classroom.calls, classroom.calls
        assert ("get_coursework", "c1", "w2") in classroom.calls, classroom.calls
        # -- the named PDF, and only it, is what the task was told it can read ---------------
        prompts = _task_prompts(llm)
        assert prompts, note
        listed = {p.strip() for prompt in prompts for p in _LISTED.findall(prompt)}
        assert listed == {_REAL_PDF}, (listed, note)
        assert all("named in your request" in p for p in prompts), "the reason was dropped"
        # -- retrieval within budget, the plan right, the safeguards as before ---------------
        assert task.status is TaskStatus.COMPLETE and result.outcome is TurnOutcome.SUCCESS, note
        rows = stack.audit_rows("tool_call")
        assert [r["target"] for r in rows] == [
            "search_document",
            "read_document",
            "create_file",
            "read_file",
        ], note
        assert task.tool_calls == 4 and settings.planner.max_tool_calls == 12
        assert (
            sorted(
                int(p)
                for p in re.findall(r"page (\d+) of unit5.pdf", text_of(stack.work_dir / "plan.md"))
            )
            == df.requirement_pages()
        )
        arguments = repr([r["detail"]["arguments"] for r in rows])
        for name in _NEAR_NAMESAKES:
            assert name.rsplit("/", 1)[-1] not in arguments, (name, arguments)
        after = fs_oracle(stack.documents)
        assert set(after) == set(before) | {_PLAN} and {k: after[k] for k in before} == before
        assert pdf_path.read_bytes() == pdf and len(create_calls) == 1
        assert len(stack.keys.prompts) == 1, "the plan write still needs a person's yes"
        assert classroom.writes == [] and classroom.touched == []
    finally:
        stack.close()


async def test_a_pdf_named_only_by_the_brief_is_not_offered(
    monkeypatch: pytest.MonkeyPatch,
    settings: Settings,
    tmp_path: Path,
    keys: Keyboard,
) -> None:
    """The file must be named by the person. A brief that names it -- untrusted text -- does not
    put it in front of the task."""
    llm = RoleLLM(plan=TWO_STEPS, steps=["I could not find the unit PDF.", "Nothing to plan."])
    classroom = ArchivedTermClassroom(description="Read AI Unit 5.pdf and answer the questions.")
    stack = build_stack(monkeypatch, settings, tmp_path, keys, llm, classroom=classroom)
    _place_with_namesakes(stack, df.text_layer_pdf())
    try:
        await _say_naming(stack, "execute the plan for my GenAI and LLM assignment", [])

        assert ("get_coursework", "c1", "w2") in classroom.calls, classroom.calls
        prompts = _task_prompts(llm)
        assert prompts and not any(_LISTED.search(p) for p in prompts)
        assert stack.audit_rows("tool_call") == []
    finally:
        stack.close()


def _page_through(variant: str) -> Any:
    """A model that ignores the guidance and pages the PDF, four two-page reads per round."""
    cursor = {"page": 1}

    def round_of_four(messages: list[Any]) -> list[tuple[str, dict[str, Any]]]:
        path = _listed_path(messages)
        calls: list[tuple[str, dict[str, Any]]] = []
        for _ in range(4):
            first = cursor["page"]
            cursor["page"] += 2
            if variant == "ocr":
                arguments = {"path": path, "start_page": first, "end_page": first + 1}
                calls.append(("ocr_pdf", arguments))
            else:
                calls.append(("read_pdf", {"path": path, "first_page": first, "max_pages": 2}))
        return calls

    return round_of_four


@pytest.mark.parametrize("variant", VARIANTS)
async def test_a_model_that_pages_through_instead_runs_out_of_calls_and_does_not_claim_success(
    monkeypatch: pytest.MonkeyPatch,
    settings: Settings,
    tmp_path: Path,
    keys: Keyboard,
    create_calls: list[dict[str, Any]],
    variant: str,
) -> None:
    pdf = _pdf_for(variant)
    paging = _page_through(variant)
    llm = RoleLLM(
        plan=TWO_STEPS,
        steps=[paging, paging, paging, paging, paging, "I read it."],
    )
    stack = build_stack(monkeypatch, settings, tmp_path, keys, llm, classroom=AttachingClassroom())
    _place_with_namesakes(stack, pdf)
    before = fs_oracle(stack.documents)
    try:
        result = await live_flow(stack, [])

        note = stack.describe(result)
        task = stack.task
        rows = stack.audit_rows("tool_call")
        paged = "ocr_pdf" if variant == "ocr" else "read_pdf"
        assert [r["target"] for r in rows] == [paged] * 12, note
        assert all(r["ok"] for r in rows), note  # every read worked; the budget is the limit
        assert task.tool_calls == 12 and "stopped after 12 tool calls" in task.unresolved, note
        assert task.status is not TaskStatus.COMPLETE, note
        assert result.outcome is not TurnOutcome.SUCCESS, note
        assert _step(stack, "s2").status is StepStatus.PENDING, note
        assert create_calls == [] and stack.keys.prompts == [], note
        assert fs_oracle(stack.documents) == before and not stack.work_dir.exists(), note
    finally:
        stack.close()
