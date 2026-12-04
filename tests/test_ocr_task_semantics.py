r"""The two small task-layer changes ``ocr_pdf`` needed, on their own.

    .venv\Scripts\python.exe -m pytest tests/test_ocr_task_semantics.py -q

* **A failed read that is read again.** ``read_pdf`` says a document has no text layer (a tool
  error), ``ocr_pdf`` on the *same file* then recognises it. The runner's step outcome is "the last
  thing that was not fine", so without a narrow rule the step would settle as failed although its
  own later call got what it was for, and everything depending on it would be skipped. The rule is
  deliberately narrow -- these tests are mostly about what it must *not* excuse.
* **Truncated facts say so.** A task carries only the head of each tool result forward; the cut
  used to be silent, so a later step could reason over the start of a document as if it were all.
"""

from __future__ import annotations

import pytest

from jarvis.core.tasks.runner import _failed_reads_were_made_good
from jarvis.core.tasks.state import MAX_FACT_CHARS, EvidenceItem, Outcome, Task, clip_fact


def _read(tool: str, target: str, *, ok: bool) -> EvidenceItem:
    return EvidenceItem(tool=tool, ok=ok, signal="", target=target, reads_state=True)


def _write(target: str, *, ok: bool) -> EvidenceItem:
    return EvidenceItem(tool="create_file", ok=ok, signal="", target=target, changes_state=True)


DOC = "documents/College/unit5.pdf"


def test_a_read_that_failed_and_was_then_read_again_successfully_is_made_good() -> None:
    attempts = [
        (Outcome.TOOL_ERROR, _read("read_pdf", DOC, ok=False)),
        (Outcome.OK, _read("ocr_pdf", DOC, ok=True)),
    ]

    assert _failed_reads_were_made_good(attempts) is True


def test_a_step_with_no_failure_has_nothing_to_make_good() -> None:
    assert _failed_reads_were_made_good([(Outcome.OK, _read("read_pdf", DOC, ok=True))]) is True
    assert _failed_reads_were_made_good([]) is True
    assert (
        _failed_reads_were_made_good([(Outcome.EMPTY, _read("find_files", "x", ok=True))]) is True
    )


def test_a_failure_that_is_never_repaired_stays_a_failure() -> None:
    attempts = [(Outcome.TOOL_ERROR, _read("read_pdf", DOC, ok=False))]

    assert _failed_reads_were_made_good(attempts) is False


def test_a_success_that_came_before_the_failure_repairs_nothing() -> None:
    attempts = [
        (Outcome.OK, _read("ocr_pdf", DOC, ok=True)),
        (Outcome.TOOL_ERROR, _read("read_pdf", DOC, ok=False)),
    ]

    assert _failed_reads_were_made_good(attempts) is False


def test_reading_a_different_file_does_not_excuse_the_one_that_failed() -> None:
    attempts = [
        (Outcome.TOOL_ERROR, _read("read_pdf", DOC, ok=False)),
        (Outcome.OK, _read("ocr_pdf", "documents/College/other.pdf", ok=True)),
    ]

    assert _failed_reads_were_made_good(attempts) is False


def test_a_failure_with_no_named_target_cannot_be_matched_and_is_not_excused() -> None:
    attempts = [
        (Outcome.TOOL_ERROR, _read("read_pdf", "", ok=False)),
        (Outcome.OK, _read("ocr_pdf", "", ok=True)),
    ]

    assert _failed_reads_were_made_good(attempts) is False


@pytest.mark.parametrize(
    "bad",
    [
        Outcome.POLICY_REFUSED,
        Outcome.USER_DENIED,
        Outcome.UNAUTHORIZED,
        Outcome.TRANSIENT,
        Outcome.CANCELLED,
    ],
)
def test_a_refusal_a_denial_or_a_sign_in_problem_is_never_made_good_by_a_later_read(
    bad: Outcome,
) -> None:
    attempts = [
        (bad, _read("read_pdf", DOC, ok=False)),
        (Outcome.OK, _read("ocr_pdf", DOC, ok=True)),
    ]

    assert _failed_reads_were_made_good(attempts) is False


def test_a_failed_write_is_not_repaired_by_a_read_of_the_same_target() -> None:
    attempts = [
        (Outcome.TOOL_ERROR, _write(DOC, ok=False)),
        (Outcome.OK, _read("read_file", DOC, ok=True)),
    ]

    assert _failed_reads_were_made_good(attempts) is False


def test_a_failure_of_a_tool_that_does_not_read_is_not_excused() -> None:
    opaque = EvidenceItem(tool="run_command", ok=False, signal="", target=DOC)
    attempts = [(Outcome.TOOL_ERROR, opaque), (Outcome.OK, _read("read_pdf", DOC, ok=True))]

    assert _failed_reads_were_made_good(attempts) is False


def test_the_repairing_call_must_itself_have_succeeded_and_only_read() -> None:
    failed_again = [
        (Outcome.TOOL_ERROR, _read("read_pdf", DOC, ok=False)),
        (Outcome.TOOL_ERROR, _read("ocr_pdf", DOC, ok=False)),
    ]
    a_write_named_the_same = [
        (Outcome.TOOL_ERROR, _read("read_pdf", DOC, ok=False)),
        (Outcome.OK, _write(DOC, ok=True)),
    ]
    ok_outcome_but_not_ok_result = [
        (Outcome.TOOL_ERROR, _read("read_pdf", DOC, ok=False)),
        (Outcome.OK, _read("ocr_pdf", DOC, ok=False)),
    ]

    assert _failed_reads_were_made_good(failed_again) is False
    assert _failed_reads_were_made_good(a_write_named_the_same) is False
    assert _failed_reads_were_made_good(ok_outcome_but_not_ok_result) is False


def test_every_failure_in_the_step_must_be_made_good_not_just_the_first() -> None:
    other = "documents/College/second.pdf"
    attempts = [
        (Outcome.TOOL_ERROR, _read("read_pdf", DOC, ok=False)),
        (Outcome.TOOL_ERROR, _read("read_pdf", other, ok=False)),
        (Outcome.OK, _read("ocr_pdf", DOC, ok=True)),
    ]
    repaired = [*attempts, (Outcome.OK, _read("ocr_pdf", other, ok=True))]

    assert _failed_reads_were_made_good(attempts) is False
    assert _failed_reads_were_made_good(repaired) is True


# =============================================================================================
# Facts that were cut say so
# =============================================================================================


def test_a_short_value_is_kept_exactly() -> None:
    assert clip_fact("short") == "short"
    assert clip_fact("x" * MAX_FACT_CHARS) == "x" * MAX_FACT_CHARS
    assert clip_fact("") == ""


@pytest.mark.parametrize("length", [MAX_FACT_CHARS + 1, 1_500, 5_000, 99_999, 1_234_567])
def test_a_long_value_is_cut_to_exactly_the_limit_and_says_how_much_was_left_out(
    length: int,
) -> None:
    value = "".join(chr(97 + i % 26) for i in range(length))

    clipped = clip_fact(value)

    assert len(clipped) == MAX_FACT_CHARS
    marker = " more characters not kept]"
    assert clipped.endswith(marker)
    stated = int(clipped.rsplit("[... ", 1)[1].split(" ", 1)[0])
    kept = clipped.rsplit(" [... ", 1)[0]
    assert value.startswith(kept)
    assert stated == length - len(kept), "the marker's count is not what was actually left out"


def test_a_fact_learned_from_a_long_ocr_page_carries_the_marker_and_its_own_head() -> None:
    task = Task(objective="read the brief", session_id="s")
    header = "OCR of space/doc.pdf: pages 1-6 of 58, recognised from page images. Pages: p1 400w"
    long_result = header + "\n" + "word " * 4_000

    task.learn("ocr_pdf result", long_result, "ocr_pdf")

    (fact,) = task.facts
    assert fact.value.startswith(header), "the navigation header is the part that must survive"
    assert "more characters not kept]" in fact.value and len(fact.value) == MAX_FACT_CHARS
