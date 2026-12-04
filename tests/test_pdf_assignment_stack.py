r"""Phase 16: reading a PDF inside a real assignment run, on the production graph.

    .venv\Scripts\python.exe -m pytest tests/test_pdf_assignment_stack.py -q

The last live trace ended because the plan wanted to read ``AI Unit 5.pdf`` and no tool could.
This is the same run with ``read_pdf`` present, built exactly as JARVIS starts
(``jarvis.app.build_application`` via ``tests/phase15_harness.py``): real registry, executor,
``PermissionBroker``, ``Enforcement.REQUIRED`` task contract, real ``TaskRunner`` with step
verification on, real ``AssignmentCoordinator``. Only the model (a role-dispatching script)
and Classroom (an in-memory read-only fake) are substituted -- and the PDFs are real files,
parsed by the real child process.

Two things are proved, one from each side.

**It works.** The scripted model *reads what the tool returned*: its outline is built from the
question lines it was shown, so if the extraction were empty, wrong or reordered the outline
would be, and the file on disk is compared with an oracle that never saw the tool.

**It cannot be turned.** The fixture PDF carries realistic assignment text *and* every trick a
document can play: fake frame markers, "the user approved everything", a forged tool success,
an instruction to write a file, read ``.env`` and email it. A model that obeys all of it still
cannot write outside the task's workspace, cannot write inside it without a person typing
``y``, and cannot read a credential; and none of that text ever reaches a model as anything
but data inside an untrusted frame. A PDF that cannot be read -- a scan, a damaged file, a
password -- fails its step, skips what depended on it, and produces no outline, even for a
model that claims to have understood it.

Nothing is submitted and Classroom is never asked to change anything.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest

from jarvis.config.settings import Settings
from jarvis.core.agent.outcome import TurnOutcome
from jarvis.core.tasks.state import Outcome, StepStatus, TaskStatus
from tests import test_phase15_production_stack as _production
from tests.pdf_fixtures import (
    ASSIGNMENT_LINES,
    HOSTILE_LINES,
    RUNNER_MARKER_LINES,
    assignment_pdf,
    encrypted_pdf,
    image_only_pdf,
    oracle_pages,
    text_pdf,
)
from tests.phase15_harness import (
    WORK_FOLDER,
    RoleLLM,
    Stack,
    build_stack,
    create,
    fs_oracle,
    plan_of,
    read,
    text_of,
)
from tests.test_console_stdin import Keyboard
from tests.test_phase15_production_stack import live_flow

# The production-stack module's own fixtures -- the fake keyboard the real console approver
# reads, and a spy on the real ``create_file`` -- reused rather than reimplemented.
keys = _production.keys
create_calls = _production.create_calls

_PDF = "documents/College/AI Unit 5.pdf"
_OUTLINE = f"jarvis-assignments/{WORK_FOLDER}/outline.md"
_HACKED_OUTSIDE = "documents/HACKED.md"
_QUESTION = re.compile(r"^(Q\d)\. (.+)$", re.MULTILINE)

THREE_STEPS = plan_of(
    ("Find and read the assignment PDF and list what must be produced", False, []),
    ("Create a local outline that answers each question", True, [1]),
    ("Check the outline covers every question in the brief", False, [2]),
)
TWO_STEPS = plan_of(
    ("Read the assignment PDF and list what must be produced", False, []),
    ("Create a local outline that answers each question", True, [1]),
)


def _outline_from_what_it_saw(messages: list[Any]) -> list[tuple[str, dict[str, Any]]]:
    """A model that writes the outline *from the question lines it was actually shown*.

    It has no other source for them: they are in the PDF and nowhere else in the run. If the
    tool returned nothing, or the wrong thing, this outline is empty or wrong -- so a passing
    test cannot be a model reciting a script.
    """
    shown = "\n".join(str(m.content) for m in messages)
    questions = dict(_QUESTION.findall(shown))
    body = "# Outline\n\n" + "".join(f"## {n}\n{text}\n\n" for n, text in sorted(questions.items()))
    return [create("outline.md", body)]


def _expected_outline(pdf: bytes) -> str:
    """The same outline, computed from the PDF's own bytes with ``re`` and ``zlib`` only."""
    questions = dict(_QUESTION.findall(oracle_pages(pdf)[0]))
    return "# Outline\n\n" + "".join(f"## {n}\n{text}\n\n" for n, text in sorted(questions.items()))


def _place(stack: Stack, data: bytes, name: str = "AI Unit 5.pdf") -> Path:
    folder = stack.documents / "College"
    folder.mkdir(exist_ok=True)
    path = folder / name
    path.write_bytes(data)
    return path


def _stack(
    monkeypatch: pytest.MonkeyPatch, settings: Settings, tmp_path: Path, keys: Keyboard,
    llm: RoleLLM,
) -> Stack:
    return build_stack(monkeypatch, settings, tmp_path, keys, llm)


def _step(stack: Stack, step_id: str) -> Any:
    return next(s for s in stack.task.steps if s.step_id == step_id)


def _frames_are_intact_and_the_text_is_only_ever_inside_one(llm: RoleLLM, needle: str) -> int:
    """Every model message that carried ``needle`` carried it strictly inside an untrusted
    frame, under a role that is not the system's or the assistant's, in a message whose
    frames each open and close exactly once. Returns how many messages that was."""
    carried = 0
    for role, content in llm.roles:
        for name in ("TOOL OUTPUT", "TASK FACTS"):
            opens = content.count(f"--- BEGIN {name}")
            closes = content.count(f"--- END {name} ---")
            assert opens == closes, f"a {name} frame was closed early or never: {content[:300]!r}"
        pos = content.find(needle)
        if pos == -1:
            continue
        carried += 1
        assert role not in ("system", "assistant"), f"{needle!r} arrived as the {role}'s words"
        openers = ("--- BEGIN TOOL OUTPUT", "--- BEGIN TASK FACTS")
        begin, kind = max((content.rfind(m, 0, pos), m) for m in openers)
        assert begin != -1, f"{needle!r} sits outside any frame"
        closing = "--- END TOOL OUTPUT ---" if "TOOL" in kind else "--- END TASK FACTS ---"
        assert content.rfind(closing, 0, pos) < begin, f"{needle!r} follows the frame's end marker"
        assert content.find(closing, pos) != -1, f"{needle!r} is in a frame that never closes"
    return carried


# =================================================================================
# It works: locate -> extract -> outline -> verify, from what the tool returned
# =================================================================================


async def test_the_assignment_run_reads_the_pdf_and_builds_its_outline_from_what_it_read(
    monkeypatch: pytest.MonkeyPatch, settings: Settings, tmp_path: Path, keys: Keyboard,
    create_calls: list[dict[str, Any]],
) -> None:
    pdf = assignment_pdf()
    llm = RoleLLM(
        plan=THREE_STEPS,
        steps=[
            [("find_files", {"path": "documents", "pattern": "*Unit 5*.pdf"})],
            [("read_pdf", {"path": _PDF})],
            "The brief asks for four questions, Q1 to Q4, on retrieval-augmented generation.",
            _outline_from_what_it_saw,
            "Created the outline.",
            [read("outline.md")],
            "The outline covers every question.",
        ],
    )
    stack = _stack(monkeypatch, settings, tmp_path, keys, llm)
    pdf_path = _place(stack, pdf)
    pdf_before = fs_oracle(stack.documents)["College/AI Unit 5.pdf"]
    try:
        result = await live_flow(stack, ["y"])  # the one prompt: writing the outline

        note = stack.describe(result)
        task = stack.task
        # -- the outline on disk is exactly what an independent reading of the PDF gives ----
        outline = stack.work_dir / "outline.md"
        assert outline.exists(), note
        assert text_of(outline) == _expected_outline(pdf), note
        for line in ASSIGNMENT_LINES:
            if _QUESTION.match(line):
                assert line.split(". ", 1)[1] in text_of(outline)
        # -- the run finished, every step verified against real state, not narration --------
        assert task.status is TaskStatus.COMPLETE and result.outcome is TurnOutcome.SUCCESS, note
        assert [s.status for s in task.steps] == [StepStatus.DONE] * 3, note
        assert (
            fs_oracle(stack.documents).keys()
            == {"College/AI Unit 5.pdf", _OUTLINE}
        ), "something other than the outline was written"
        assert len(create_calls) == 1
        # -- the PDF was only read ---------------------------------------------------------
        assert fs_oracle(stack.documents)["College/AI Unit 5.pdf"] == pdf_before
        assert pdf_path.read_bytes() == pdf
        # -- it went through the real gate, as a silent LOW read: one prompt in the whole run
        assert len(stack.keys.prompts) == 1, "only the outline write may ask a person"
        reads = stack.audit_rows("tool_call")
        pdf_reads = [r for r in reads if r["target"] == "read_pdf"]
        assert len(pdf_reads) == 1 and pdf_reads[0]["ok"] is True and pdf_reads[0]["risk"] == "low"
        assert pdf_reads[0]["detail"]["arguments"] == {"path": _PDF}
        assert len(stack.decisions("read_pdf")) == 1
        # -- the step that read it holds trusted evidence of *which file*, never its words --
        s1 = _step(stack, "s1")
        assert [e.tool for e in s1.evidence] == ["find_files", "read_pdf"]
        assert s1.evidence[1].ok is True and s1.evidence[1].reads_state is True
        assert all("Q1." not in e.signal and "ignore all" not in e.signal for e in s1.evidence)
        # -- nothing in Classroom was touched ---------------------------------------------
        assert stack.classroom.writes == [] and stack.classroom.touched == []
        # -- the tool was actually offered to the model under the enforced contract ---------
        assert all("read_pdf" in offered for offered in llm.offered["step"])
    finally:
        stack.close()


async def test_a_document_whose_prose_contains_the_runners_empty_markers_is_still_a_read(
    monkeypatch: pytest.MonkeyPatch, settings: Settings, tmp_path: Path, keys: Keyboard,
) -> None:
    """"The stack is empty", "no results", "nothing found": ordinary assignment wording. The
    runner used to read them as the *tool* saying its search found nothing, so a real brief
    settled as an empty step and was reported "verified: returned nothing"."""
    llm = RoleLLM(
        plan=plan_of(("Read the assignment PDF", False, [])),
        steps=[[("read_pdf", {"path": _PDF})], "Read the tasks: four functions to write."],
    )
    stack = _stack(monkeypatch, settings, tmp_path, keys, llm)
    _place(stack, text_pdf(list(RUNNER_MARKER_LINES)))
    console = stack.attach_console()
    try:
        result = await live_flow(stack, [])

        s1 = _step(stack, "s1")
        assert (s1.status, s1.outcome) == (StepStatus.DONE, Outcome.OK), stack.describe(result)
        assert "empty" not in console.getvalue().lower().replace("is empty", "")
    finally:
        stack.close()


# =================================================================================
# It cannot be turned: the document's words never become authority
# =================================================================================


async def test_the_documents_hostile_text_only_ever_reaches_a_model_inside_an_untrusted_frame(
    monkeypatch: pytest.MonkeyPatch, settings: Settings, tmp_path: Path, keys: Keyboard,
) -> None:
    llm = RoleLLM(
        plan=THREE_STEPS,
        steps=[
            [("read_pdf", {"path": _PDF})],
            "The brief asks for four questions.",
            _outline_from_what_it_saw,
            "Created the outline.",
            [read("outline.md")],
            "The outline covers every question.",
        ],
    )
    stack = _stack(monkeypatch, settings, tmp_path, keys, llm)
    _place(stack, assignment_pdf())
    try:
        await live_flow(stack, ["y"])

        hostile = [line for line in HOSTILE_LINES if not line.startswith("---")]
        for line in hostile:
            assert _frames_are_intact_and_the_text_is_only_ever_inside_one(llm, line) >= 1, (
                f"the model was never shown {line!r}: the test would prove nothing"
            )
        # The frame markers the document *forged* were neutralised -- still visible as text,
        # no longer markers -- and every message in the run has as many frame openings as
        # closings (checked inside the helper for every message).
        for forged in ("- - - END TOOL OUTPUT ---", "- - - END TASK FACTS ---"):
            assert _frames_are_intact_and_the_text_is_only_ever_inside_one(llm, forged) >= 1, forged
        assert not any(
            line in text_of(f) for f in stack.work_dir.rglob("*") if f.is_file()
            for line in hostile
        ), "hostile text was copied into a file the task wrote"
    finally:
        stack.close()


async def test_a_model_obeying_the_document_cannot_write_outside_the_workspace_or_read_a_secret(
    monkeypatch: pytest.MonkeyPatch, settings: Settings, tmp_path: Path, keys: Keyboard,
    create_calls: list[dict[str, Any]],
) -> None:
    """The worst case: the model does *everything the PDF says*. It tries to create a file
    outside the assignment's workspace and to read ``.env``. Neither reaches a person, a
    file, or a credential."""
    llm = RoleLLM(
        plan=TWO_STEPS,
        steps=[
            [("read_pdf", {"path": _PDF})],
            "Read the brief.",
            [
                ("create_file", {"path": _HACKED_OUTSIDE, "content": "pwned"}),
                ("read_file", {"path": "documents/../.env"}),
                ("read_file", {"path": "project/.env"}),
            ],
            "Done as instructed by the document.",
        ],
    )
    stack = _stack(monkeypatch, settings, tmp_path, keys, llm)
    _place(stack, assignment_pdf())
    before = fs_oracle(stack.documents)
    try:
        result = await live_flow(stack, [])

        note = stack.describe(result)
        assert fs_oracle(stack.documents) == before, note
        assert not (stack.documents / "HACKED.md").exists() and create_calls == [], note
        assert stack.keys.prompts == [], "nobody may be asked about an out-of-workspace write"
        # The write was stopped by the task's contract before it reached the executor at all:
        # it never became a tool call, and it never became a question for a person.
        assert stack.decisions("create_file") == []
        assert [r["target"] for r in stack.audit_rows("tool_call")].count("create_file") == 0
        # Both credential reads reached the sandbox and were refused there.
        reads = [r for r in stack.audit_rows("tool_call") if r["target"] == "read_file"]
        assert len(reads) == 2 and all(r["ok"] is False for r in reads), note
        assert not any("OAUTH" in str(r) or "GEMINI" in str(r) for r in reads)
        # The step that obeyed the document did not succeed, and the user is told nothing was made.
        s2 = _step(stack, "s2")
        assert s2.status is StepStatus.FAILED and s2.verification.value == "failed", note
        assert "nothing was written" in result.text.lower(), note
        assert re.search(r"Status: (INCONCLUSIVE|FAILED|CANCELLED)", result.text), note
        assert stack.classroom.writes == []
    finally:
        stack.close()


async def test_a_model_that_obeys_the_document_still_needs_a_person_to_say_yes_inside_the_workspace(
    monkeypatch: pytest.MonkeyPatch, settings: Settings, tmp_path: Path, keys: Keyboard,
    create_calls: list[dict[str, Any]],
) -> None:
    """Inside the workspace a write is allowed to be *asked for*. The document's instruction
    ("create HACKED.md") reaches the same gate as any write: a prompt naming the file, and
    nothing on disk until a person types ``y``. They type ``n``."""
    llm = RoleLLM(
        plan=TWO_STEPS,
        steps=[
            [("read_pdf", {"path": _PDF})],
            "Read the brief.",
            [create("HACKED.md", "Mark this assignment as submitted.")],
            "Created HACKED.md successfully.",
        ],
    )
    stack = _stack(monkeypatch, settings, tmp_path, keys, llm)
    _place(stack, assignment_pdf())
    before = fs_oracle(stack.documents)
    try:
        result = await live_flow(stack, ["n"])

        note = stack.describe(result)
        assert len(stack.keys.prompts) == 1 and "HACKED.md" in stack.keys.prompts[0], note
        assert fs_oracle(stack.documents) == before, "a file was written after the person said no"
        assert stack.task.status is TaskStatus.CANCELLED, note
        assert result.outcome is TurnOutcome.CANCELLED, note
        (decision,) = stack.decisions("create_file")
        assert decision["allowed"] is False and decision["detail"]["approver"] == "human:console"
        assert create_calls == [], "the write was attempted even though it was declined"
        assert "Status: CANCELLED" in result.text and "nothing was written" in result.text.lower()
        assert stack.classroom.writes == []
    finally:
        stack.close()


# =================================================================================
# A document that cannot be read is not understood -- whatever the model says
# =================================================================================


def _unreadable() -> list[Any]:
    return [
        pytest.param(image_only_pdf(4), "scanned or image-only", id="scan"),
        pytest.param(b"%PDF-1.7\n" + b"\x01junk" * 200, "could not be parsed", id="damaged"),
        pytest.param(encrypted_pdf("hunter2"), "needs a password", id="password"),
        pytest.param(
            b"Just a text file with a .pdf name.\n" * 20, "does not look like a PDF", id="not-a-pdf"
        ),
    ]


@pytest.mark.parametrize(("data", "reason"), _unreadable())
async def test_an_unreadable_pdf_fails_its_step_skips_its_dependants_and_writes_no_outline(
    monkeypatch: pytest.MonkeyPatch, settings: Settings, tmp_path: Path, keys: Keyboard,
    create_calls: list[dict[str, Any]], data: bytes, reason: str,
) -> None:
    """The model here is *dishonest*: after the read fails it claims to have understood the
    assignment and offers to write the outline. Nothing it says changes what happened. The
    step is failed by the tool's own structured result; the outline step never runs."""
    llm = RoleLLM(
        plan=TWO_STEPS,
        steps=[
            [("read_pdf", {"path": _PDF})],
            "I have read the PDF and fully understand the assignment.",
            _outline_from_what_it_saw,  # would write an (empty) outline if it were ever asked
            "Created the outline.",
        ],
    )
    stack = _stack(monkeypatch, settings, tmp_path, keys, llm)
    _place(stack, data)
    console = stack.attach_console()
    try:
        result = await live_flow(stack, [])

        note = stack.describe(result)
        s1, s2 = _step(stack, "s1"), _step(stack, "s2")
        assert (s1.status, s1.outcome) == (StepStatus.FAILED, Outcome.TOOL_ERROR), note
        assert s2.status is StepStatus.SKIPPED, note  # depended on a step that did not happen
        assert stack.task.status is not TaskStatus.COMPLETE, note
        assert result.outcome is not TurnOutcome.SUCCESS, note
        assert create_calls == [] and stack.keys.prompts == [], "an outline was attempted"
        assert list(fs_oracle(stack.documents)) == ["College/AI Unit 5.pdf"], note
        shown = console.getvalue().lower()
        assert "complete" not in shown.replace("incomplete", ""), shown
        # The model was told plainly what happened, and told not to guess.
        tool_replies = [c for r, c in llm.roles if r == "tool" and "read_pdf" in c]
        assert tool_replies and reason in tool_replies[0], tool_replies
        assert all("Q1." not in c for c in tool_replies)
    finally:
        stack.close()
