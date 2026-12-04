"""Mixed PDFs: a text layer on some pages, only pictures on the rest.

    .venv\\Scripts\\python.exe -m pytest tests/test_documents_mixed_pdf.py -q

Live finding (2026-11-20). The CS4X01 course deck has a typed title page and 29 slides that are
pictures. ``ingest_document`` saw text on page 1, chose the text layer for the whole file, and
indexed 201 characters out of 30 pages -- the syllabus on page 2 that names every topic of the
assignment was never read. Under ``auto`` the text-less pages are now recognised by OCR, and only
those: a text-rich page is never sent to OCR, and every existing limit still applies.

The workers are scripted (``tests.test_documents_tool.Reader``) so the slicing, budgets and limits
can be pinned exactly; the last test reads a real mixed PDF with the real Windows OCR engine.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import pytest

import jarvis.documents.ingest as ingest_module
from jarvis.config.settings import Settings
from tests import ocr_fixtures as fx
from tests.ocr_support import require_engine
from tests.pdf_fixtures import text_pdf
from tests.test_documents_tool import (
    Reader,
    Session,
    _put,
    reader,
    sandbox_settings,
    space,
)

__all__ = ["reader", "sandbox_settings", "space"]  # pytest fixtures, re-exported

TYPED = "Course plan: Unit II covers transformer architecture and attention mechanisms."


class MixedReader(Reader):
    """The text layer has text only on ``typed`` pages; OCR sees every page."""

    def __init__(self, pages: dict[int, str], *, typed: set[int], **kwargs: Any) -> None:
        super().__init__(pages, **kwargs)
        self.typed = typed

    def _answer(self, first: int, last: int, kind: str) -> dict[str, Any]:
        answer = super()._answer(first, last, kind)
        if kind == "text":
            answer["pages"] = [(n, t) for n, t in answer["pages"] if n in self.typed]
            have = {n for n, _ in answer["pages"]}
            answer["empty_pages"] = [
                n for n in range(first, answer["last_page"] + 1) if n not in have
            ]
        return answer


def _deck(count: int = 12) -> dict[int, str]:
    pages = {1: TYPED}
    for n in range(2, count + 1):
        pages[n] = f"Slide {n}: positional encoding and multi-head attention, part {n}."
    if count >= 7:
        pages[7] = "Slide 7: rotary position embeddings rotate queries and keys."
    return pages


def _ocr_calls(fake: Reader) -> list[tuple[int, int]]:
    return [(c["first"], c["last"]) for c in fake.calls if c["kind"] == "ocr"]


async def test_a_deck_with_one_typed_page_has_its_picture_pages_recognised(
    sandbox_settings: Settings, space: Path, tmp_path: Path, reader: Any
) -> None:
    fake = MixedReader(_deck(), typed={1})
    reader.current = fake
    session = Session(sandbox_settings, tmp_path)
    path = _put(space)

    result = await session.call("ingest_document", path)

    assert result.ok and result.data is not None, result.content
    assert _ocr_calls(fake) == [(2, 12)]  # page 1 has a text layer and is never sent to OCR
    assert result.data["extraction_method"] == "mixed" and result.data["ocr"] is True
    assert result.data["complete"] is True and result.data["pages_with_text"] == 12
    assert "with OCR for 11 picture-only page(s)" in result.content
    assert "have no text layer" not in result.content

    found = await session.call("search_document", path, query="rotary embeddings")
    assert found.ok and "[1] page 7 (ocr)" in found.content, found.content
    typed = await session.call("read_document", path, pages=[1])
    assert typed.ok and "--- page 1 (text_layer)" in typed.content


async def test_a_text_rich_pdf_is_never_sent_to_ocr(
    sandbox_settings: Settings, space: Path, tmp_path: Path, reader: Any
) -> None:
    fake = MixedReader(_deck(), typed=set(range(1, 13)))
    reader.current = fake
    result = await Session(sandbox_settings, tmp_path).call("ingest_document", _put(space))

    assert result.ok and result.data is not None
    assert _ocr_calls(fake) == [] and result.data["extraction_method"] == "text_layer"


async def test_only_pages_without_usable_text_are_recognised_in_runs_of_bounded_length(
    sandbox_settings: Settings, space: Path, tmp_path: Path, reader: Any
) -> None:
    sandbox_settings.documents.ingest_pages_per_slice = 3
    pages = _deck(12)
    pages[4] = "12"  # a page number alone is not usable text
    pages[8] = "Notes about 8 and other things."  # a short sentence is
    fake = MixedReader(pages, typed={1, 4, 8})
    reader.current = fake

    result = await Session(sandbox_settings, tmp_path).call("ingest_document", _put(space))

    assert result.ok, result.content
    assert _ocr_calls(fake) == [(2, 4), (5, 7), (9, 11), (12, 12)]


async def test_forcing_the_text_layer_never_runs_ocr(
    sandbox_settings: Settings, space: Path, tmp_path: Path, reader: Any
) -> None:
    fake = MixedReader(_deck(), typed={1})
    reader.current = fake
    result = await Session(sandbox_settings, tmp_path).call(
        "ingest_document", _put(space), method="text"
    )

    assert result.ok and result.data is not None
    assert _ocr_calls(fake) == [] and result.data["extraction_method"] == "text_layer"
    assert "have no text layer" in result.content  # and it says so


async def test_without_ocr_the_picture_pages_are_reported_not_hidden(
    sandbox_settings: Settings,
    space: Path,
    tmp_path: Path,
    reader: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(ingest_module, "ocr_available", lambda: False)
    fake = MixedReader(_deck(), typed={1})
    reader.current = fake
    result = await Session(sandbox_settings, tmp_path).call("ingest_document", _put(space))

    assert result.ok and _ocr_calls(fake) == []
    assert "p2, 3, 4" in result.content and "have no text layer" in result.content


async def test_a_spent_budget_stops_the_ocr_and_the_next_call_finishes_it(
    sandbox_settings: Settings,
    space: Path,
    tmp_path: Path,
    reader: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(ingest_module, "MIN_SLICE_S", 0.0)
    sandbox_settings.documents.ingest_pages_per_slice = 4
    sandbox_settings.documents.ingest_budget_s = 0.1  # spent by the first slice
    fake = MixedReader(_deck(12), typed={1}, delay=0.3)
    reader.current = fake
    session = Session(sandbox_settings, tmp_path)
    path = _put(space)

    first = await session.call("ingest_document", path)
    assert first.ok and first.data is not None, first.content
    assert first.data["complete"] is False
    assert "all 12 pages indexed, but not all fully read" in first.content
    assert "time ran out before every picture-only page was recognised" in first.content
    assert "call ingest_document again to finish recognising the picture-only pages" in (
        first.content
    )
    done_first = _ocr_calls(fake)

    sandbox_settings.documents.ingest_budget_s = 60.0
    second = await session.call("ingest_document", path)
    assert second.data is not None and second.data["complete"] is True
    later = _ocr_calls(fake)[len(done_first) :]
    recognised = {n for a, b in done_first + later for n in range(a, b + 1)}
    assert recognised == set(range(2, 13))  # every picture page once, none twice
    assert not (
        {n for a, b in done_first for n in range(a, b + 1)}
        & {n for a, b in later for n in range(a, b + 1)}
    )


async def test_the_document_text_limit_still_holds(
    sandbox_settings: Settings, space: Path, tmp_path: Path, reader: Any
) -> None:
    sandbox_settings.documents.max_chars = len(TYPED) + 100
    sandbox_settings.documents.ingest_pages_per_slice = 2
    fake = MixedReader(_deck(), typed={1})
    reader.current = fake
    result = await Session(sandbox_settings, tmp_path).call("ingest_document", _put(space))

    assert result.ok and result.data is not None, result.content
    assert result.data["complete"] is False and "over its text limit" in result.content
    # The first run (pages 2-3, ~120 characters) would pass the limit: it is refused, nothing
    # from it is kept, and no further run is attempted.
    assert _ocr_calls(fake) == [(2, 3)]
    assert result.data["pages_with_text"] == 1


async def test_a_file_that_changes_during_the_ocr_pass_is_dropped(
    sandbox_settings: Settings, space: Path, tmp_path: Path, reader: Any
) -> None:
    fake = MixedReader(_deck(), typed={1})
    reader.current = fake
    session = Session(sandbox_settings, tmp_path)
    path = _put(space)

    def swap(number: int) -> None:
        if fake.calls[-1]["kind"] == "ocr":
            (space / "doc.pdf").write_bytes(b"%PDF-1.7\na different file entirely")

    fake.on_call = swap
    result = await session.call("ingest_document", path)
    assert not result.ok and "changed" in result.content.lower(), result.content


def _mixed_pdf() -> bytes:
    """A real mixed PDF: a typed first page, then two pages of filled outlines (no text layer)."""
    import pypdf

    typed = pypdf.PdfReader(io.BytesIO(text_pdf([TYPED, "Read the slides that follow."])))
    drawn_pages = [
        fx.prose_page("Positional encoding", [fx.PARAGRAPHS[0]]),
        fx.prose_page("Multi-head attention", [fx.PARAGRAPHS[1]]),
    ]
    drawn = pypdf.PdfReader(io.BytesIO(fx.vector_pdf(drawn_pages)))
    writer = pypdf.PdfWriter()
    for page in [*typed.pages, *drawn.pages]:
        writer.add_page(page)
    out = io.BytesIO()
    writer.write(out)
    return out.getvalue()


async def test_a_real_mixed_pdf_is_read_by_text_layer_and_ocr_together(
    sandbox_settings: Settings, space: Path, tmp_path: Path
) -> None:
    require_engine()
    session = Session(sandbox_settings, tmp_path)
    path = _put(space, _mixed_pdf(), name="deck.pdf")

    result = await session.call("ingest_document", path)

    assert result.ok and result.data is not None, result.content
    assert result.data["extraction_method"] == "mixed"
    assert result.data["pages_with_text"] == 3, result.content
    pages = await session.call("read_document", path, pages=[1, 2, 3])
    assert "--- page 1 (text_layer)" in pages.content
    assert "--- page 2 (ocr)" in pages.content and "--- page 3 (ocr)" in pages.content
    words = [w for w in fx.key_words(fx.prose_page("x", [fx.PARAGRAPHS[0]])) if len(w) > 5][:3]
    assert words and all(w.lower() in pages.content.lower() for w in words), (words, pages.content)
