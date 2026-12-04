"""Material discovery: honest about what JARVIS can open, and what it only knows exists.

    .venv\\Scripts\\python.exe -m pytest tests/test_assignments_materials.py -q
"""

from __future__ import annotations

from typing import Any

import pytest

from jarvis.core.assignments.materials import (
    attachment_names,
    discover_materials,
    missing_materials,
    normal_name,
)
from jarvis.core.assignments.models import Requirements
from jarvis.google.classroom.models import CourseWork, Material
from jarvis.google.drive.models import DriveFile


def _work(*materials: Material) -> CourseWork:
    return CourseWork(
        course_id="c1",
        coursework_id="w1",
        title="Lexer implementation",
        description="Write a lexer.",
        materials=tuple(materials),
    )


REQS = Requirements(
    objective="Build a lexer",
    resources=("grammar.txt", "the starter repo"),
    deliverables=("lexer source",),
)


def test_classroom_drive_attachment_is_reported_but_not_readable() -> None:
    work = _work(Material(kind="drive_file", title="Starter code", drive_file_id="d-1"))
    found = discover_materials(work, course_name="CS302", requirements=REQS)
    assert len(found) == 1
    assert found[0].accessible is False
    assert "metadata" in found[0].note.lower()


def test_drive_metadata_match_is_never_accessible() -> None:
    files = [
        DriveFile(file_id="f1", name="Lexer grammar.txt", mime_type="text/plain"),
        DriveFile(file_id="f2", name="Holiday photos", mime_type="image/jpeg"),
    ]
    found = discover_materials(
        _work(), course_name="CS302", requirements=REQS, drive_files=files
    )
    drive_hits = [m for m in found if m.kind == "drive_file"]
    assert [m.title for m in drive_hits] == ["Lexer grammar.txt"]
    assert all(m.accessible is False for m in drive_hits)


def test_local_files_matched_by_name_are_readable() -> None:
    found = discover_materials(
        _work(),
        course_name="CS302",
        requirements=REQS,
        local_paths=["documents/cs302/lexer_notes.md", "documents/unrelated_taxes.pdf"],
    )
    local = [m for m in found if m.kind == "local_file"]
    assert [m.title for m in local] == ["lexer_notes.md"]
    assert local[0].accessible is True


def test_missing_materials_names_what_is_needed() -> None:
    found = discover_materials(_work(), course_name="CS302", requirements=REQS)
    gaps = missing_materials(REQS, found)
    assert any("grammar.txt" in g for g in gaps)


def test_a_resource_in_drive_but_unreadable_is_flagged_as_such() -> None:
    files = [DriveFile(file_id="f1", name="grammar.txt notes", mime_type="text/plain")]
    found = discover_materials(
        _work(), course_name="CS302", requirements=REQS, drive_files=files
    )
    gaps = missing_materials(REQS, found)
    grammar_gap = next(g for g in gaps if "grammar" in g)
    assert "Drive" in grammar_gap and "not readable" in grammar_gap


def test_a_readable_local_copy_closes_the_gap() -> None:
    found = discover_materials(
        _work(),
        course_name="CS302",
        requirements=REQS,
        local_paths=["documents/grammar.txt"],
    )
    gaps = missing_materials(REQS, found)
    assert not any(g.startswith("grammar.txt") for g in gaps)


# --- a local file named exactly like one of the coursework's attachments ---------------

#: The real shape: an attachment JARVIS cannot open, and a Documents folder holding it
#: beside several files with nearly the same name.
GENAI_REQS = Requirements(
    objective="Explain the Transformer architecture and related LLM concepts",
    deliverables=("a written explanation",),
)
UNIT5 = "documents/AI Unit 5.pdf"
DECOYS = [
    "documents/UNIT V CS.pdf",
    "documents/CD Unit 2.pdf",
    "documents/CD Unit 3.pdf",
    "documents/Unit 2 - Swing.pdf",
]


def _genai(*materials: Material) -> CourseWork:
    return CourseWork(
        course_id="c1",
        coursework_id="w2",
        title="ASSIGNMENT 2",
        description="Answer the questions from the unit.",
        materials=tuple(materials),
    )


def _attached(title: str | None) -> Material:
    return Material(kind="drive_file", title=title, drive_file_id="d-5")


def _local(found: list[Any]) -> list[Any]:
    return [m for m in found if m.kind == "local_file"]


def test_the_file_named_like_the_attachment_is_readable_and_its_near_namesakes_are_not() -> None:
    found = discover_materials(
        _genai(_attached("AI Unit 5.pdf")),
        course_name="CS4X01 - GenAI & LLM (III CSE COMMON)",
        requirements=GENAI_REQS,
        local_paths=[*DECOYS, UNIT5],
    )
    (local,) = _local(found)
    assert (local.title, local.location, local.accessible) == ("AI Unit 5.pdf", UNIT5, True)
    assert local.note == "same name as a Classroom attachment"
    # The attachment itself is still reported, and still unreadable.
    (attachment,) = [m for m in found if m.kind == "classroom_material"]
    assert attachment.accessible is False


def test_without_the_attachment_rule_the_file_would_not_have_matched_at_all() -> None:
    """The reason the rule exists: by token overlap alone the real file scores below the bar."""
    found = discover_materials(
        _genai(),
        course_name="CS4X01 - GenAI & LLM (III CSE COMMON)",
        requirements=GENAI_REQS,
        local_paths=[*DECOYS, UNIT5],
    )
    assert _local(found) == []


@pytest.mark.parametrize(
    ("title", "leaf"),
    [
        ("AI Unit 5.pdf", "ai unit 5.PDF"),
        ("AI Unit 5", "AI Unit 5.pdf"),
        ("AI Unit 5.pdf", "AI Unit 5"),
        ("  AI   Unit 5.pdf ", "AI Unit 5.pdf"),
        ("AI Unit 5 .pdf", "AI Unit 5.pdf"),
    ],
    ids=[
        "case",
        "attachment-without-extension",
        "file-without-extension",
        "spacing",
        "space-before-extension",
    ],
)
def test_case_spacing_and_a_pdf_extension_do_not_matter(title: str, leaf: str) -> None:
    path = f"documents/College/{leaf}"
    found = discover_materials(
        _genai(_attached(title)), course_name="X", requirements=GENAI_REQS, local_paths=[path]
    )
    assert [m.location for m in _local(found)] == [path]


@pytest.mark.parametrize(
    "leaf",
    ["AI Unit 5.docx", "AI Unit 5.pdf.bak", "AI Unit 50.pdf", "Copy of AI Unit 5.pdf", "AI Unit"],
)
def test_any_other_difference_is_a_different_file(leaf: str) -> None:
    found = discover_materials(
        _genai(_attached("AI Unit 5.pdf")),
        course_name="X",
        requirements=GENAI_REQS,
        local_paths=[f"documents/{leaf}"],
    )
    assert _local(found) == []


@pytest.mark.parametrize("title", [None, "", "   ", ".pdf"])
def test_an_untitled_attachment_matches_nothing(title: str | None) -> None:
    found = discover_materials(
        _genai(_attached(title)),
        course_name="X",
        requirements=GENAI_REQS,
        local_paths=["documents/.pdf", "documents/(drive_file)", "documents/ .pdf"],
    )
    assert _local(found) == []


def test_two_same_named_files_are_both_reported_in_the_order_given() -> None:
    paths = ["downloads/AI Unit 5.pdf", UNIT5]
    found = discover_materials(
        _genai(_attached("AI Unit 5.pdf")),
        course_name="X",
        requirements=GENAI_REQS,
        local_paths=paths,
    )
    assert [m.location for m in _local(found)] == paths


def test_the_token_overlap_rule_is_unchanged_beside_it() -> None:
    """An attachment-named file and an ordinary name match, side by side, each as before."""
    found = discover_materials(
        _work(_attached("AI Unit 5.pdf")),
        course_name="CS302",
        requirements=REQS,
        local_paths=["documents/cs302/lexer_notes.md", UNIT5, "documents/unrelated_taxes.pdf"],
    )
    local = _local(found)
    assert [(m.title, m.note) for m in local] == [
        ("lexer_notes.md", ""),
        ("AI Unit 5.pdf", "same name as a Classroom attachment"),
    ]


def test_an_attachment_named_local_file_closes_the_gap_for_a_resource_it_names() -> None:
    reqs = Requirements(objective="Answer the questions", resources=("AI Unit 5 notes",))
    found = discover_materials(
        _genai(_attached("AI Unit 5.pdf")),
        course_name="X",
        requirements=reqs,
        local_paths=[UNIT5],
    )
    assert missing_materials(reqs, found) == []


def test_attachment_names_are_compared_normalised() -> None:
    work = _genai(_attached("AI Unit 5.pdf"), _attached(None), _attached(" Notes  1 "))
    assert attachment_names(work) == frozenset({"ai unit 5", "notes 1"})
    assert normal_name("Report.PDF") == "report" and normal_name("Report.pdf.pdf") == "report.pdf"
