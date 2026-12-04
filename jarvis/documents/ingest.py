"""Reading a long PDF, once, into the task's document store -- through the existing workers.

Nothing here reads a PDF itself. Ingestion calls the two supervised workers that already exist --
the text-layer reader (``read_pdf``'s child process) and the OCR worker (``ocr_pdf``'s, in its job
object) -- through their shared slice runners, so every boundary they enforce applies unchanged:
the sandbox-resolved path, the scrubbed environment, the deadline, memory and output ceilings,
cancellation, and a re-check of every field of every answer. What is different is only *where the
text goes*: into :class:`~jarvis.documents.store.DocumentStore`, not back to the model, which is
why the slices here may be larger than a tool result is allowed to be.

The rules, in the order they matter:

* **The file is the identity.** Its SHA-256 is taken first; every slice is followed by a check
  that the file is still the one that was hashed (size and modification time, then the hash if
  either moved). A file that changes while it is being read is dropped, whole, and reported --
  pages from two versions are never mixed.
* **Text layer first, OCR when there is none.** ``auto`` reads the text layer; a document whose
  first pages have none is read by OCR instead. ``text`` and ``ocr`` force one or the other.
  A *mixed* document -- text on some pages, only pictures on others, like a slide deck with a
  typed title page -- is read by its text layer and then, under ``auto``, only its pages without
  usable text are recognised by OCR. A text-rich page is never sent to OCR.
* **Bounded.** A page limit, a character limit per document and per task, a per-call wall-clock
  budget below the executor's own timeout. Running out of any of them *stops and says so*: what was
  read stays searchable, the coverage is stated, and the next call resumes where this one stopped.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from jarvis.config.settings import DocumentSettings, FilesystemSettings
from jarvis.documents.store import (
    DocPage,
    DocumentStore,
    StoredDocument,
    StoreFull,
    sha256_of,
)
from jarvis.tools.builtin.ocr_pdf import _warnings as ocr_warnings
from jarvis.tools.builtin.ocr_pdf import ocr_available, run_ocr_slice
from jarvis.tools.builtin.pdf import run_text_slice

#: A slice is not started with less than this many seconds of the budget left: a worker needs
#: about that long just to start, and a slice killed at its deadline is a wasted slice.
MIN_SLICE_S = 4.0

#: A text-layer page with fewer letters and digits than this has no usable text -- a blank, a
#: picture with only a page number or a stray label -- and under ``auto`` is worth recognising by
#: OCR. One short sentence is already more than this, so a sparse but real text page is kept.
MIN_USABLE_CHARS = 16

#: ``doc.stopped`` when the budget ran out while recognising picture-only pages. Like a plain
#: ``"time"`` stop, it is resumable: the next ingest call carries on with the pages still missing.
OCR_TIME_STOPPED = "time ran out before every picture-only page was recognised"


def resumable(doc: StoredDocument) -> bool:
    """Whether another ingest call would read more of ``doc``: pages still missing after a time
    stop, or picture-only pages the budget ran out before recognising."""
    if doc.next_missing is not None:
        return doc.stopped in ("", "time")
    return doc.stopped == OCR_TIME_STOPPED


@dataclass
class IngestResult:
    """What one ingest call did. Exactly one of ``doc`` / ``code`` is meaningful."""

    doc: StoredDocument | None = None
    code: str = ""
    #: Fields for formatting the failure message (page counts, limits, ...).
    detail: dict[str, Any] = field(default_factory=dict)
    #: Pages added by *this* call, slices run, and whether an earlier ingest was continued.
    new_pages: int = 0
    slices: int = 0
    resumed: bool = False
    elapsed_s: float = 0.0


def freshness_sync(doc: StoredDocument, path: Path, max_bytes: int) -> str:
    """``""`` if ``path`` is still the file ``doc`` was read from, else ``"changed"`` or ``"gone"``.

    A cheap stat comparison first; the hash only if the size or time moved (a file touched but not
    changed is still the same document).
    """
    try:
        info = path.stat()
    except OSError:
        return "gone"
    if info.st_size == doc.size and info.st_mtime_ns == doc.mtime_ns:
        return ""
    if sha256_of(path, max_bytes) != doc.sha256:
        return "changed"
    doc.size, doc.mtime_ns = info.st_size, info.st_mtime_ns
    return ""


async def freshness(doc: StoredDocument, path: Path, max_bytes: int) -> str:
    return await asyncio.to_thread(freshness_sync, doc, path, max_bytes)


def page_warnings(doc: StoredDocument) -> list[str]:
    """Fixed-sentence warnings about how the document was read, naming pages by number."""
    records = [
        {"page": n, "flags": list(p.flags)}
        for n, p in sorted(doc.pages.items())
        if p.flags and p.method == "ocr"
    ]
    if doc.method == "ocr":
        return ocr_warnings(records)
    warnings: list[str] = []
    empty = [n for n, p in sorted(doc.pages.items()) if "no_text_layer" in p.flags]
    if empty:
        shown = ", ".join(str(n) for n in empty[:12]) + (
            f" and {len(empty) - 12} more" if len(empty) > 12 else ""
        )
        warnings.append(
            f"p{shown} have no text layer (images or blank), so nothing was read from them"
        )
    if doc.method == "mixed":
        warnings.extend(ocr_warnings(records))
    return warnings


def _unusable(page: DocPage) -> bool:
    """A text-layer page with no usable text: the pages a mixed document needs OCR for."""
    return page.method == "text_layer" and (
        sum(ch.isalnum() for ch in page.text) < MIN_USABLE_CHARS
    )


def _runs(numbers: list[int], longest: int) -> list[tuple[int, int]]:
    """Consecutive page numbers as ``(first, last)`` runs of at most ``longest`` pages."""
    runs: list[tuple[int, int]] = []
    for number in numbers:
        if runs and number == runs[-1][1] + 1 and number - runs[-1][0] < longest:
            runs[-1] = (runs[-1][0], number)
        else:
            runs.append((number, number))
    return runs


async def ingest(
    fs: FilesystemSettings,
    cfg: DocumentSettings,
    store: DocumentStore,
    scope: str,
    where: str,
    path: Path,
    *,
    method: str = "auto",
) -> IngestResult:
    """Read ``path`` (already resolved by the sandbox as ``where``) into ``store`` under ``scope``.

    Idempotent and resumable: a document already held, and still the same file, is continued from
    its first missing page, or returned as it is if complete. Never raises for a bad *file*.
    """
    started = time.monotonic()
    deadline = started + cfg.ingest_budget_s
    try:
        info = path.stat()
    except OSError:
        return IngestResult(code="not_file")
    if info.st_size == 0:
        return IngestResult(code="empty_file")
    if info.st_size > fs.max_pdf_bytes:
        return IngestResult(code="too_large")
    digest = await asyncio.to_thread(sha256_of, path, fs.max_pdf_bytes)
    if digest is None:
        return IngestResult(code="not_file")

    async with store.lock(scope, where):
        held = store.get(scope, where)
        resumed = False
        if held is not None and held.sha256 != digest:
            store.drop(scope, where)  # a different file under the same name: not this one
            held = None
        if held is not None:
            resumed = held.next_missing is not None
            doc = held
        else:
            doc = StoredDocument(
                path=where,
                sha256=digest,
                size=info.st_size,
                mtime_ns=info.st_mtime_ns,
                page_count=0,
                method="",
            )
        result = await _fill(fs, cfg, store, scope, path, doc, method, deadline, digest)
        result.resumed = resumed
        result.elapsed_s = time.monotonic() - started
        return result


async def _fill(
    fs: FilesystemSettings,
    cfg: DocumentSettings,
    store: DocumentStore,
    scope: str,
    path: Path,
    doc: StoredDocument,
    method: str,
    deadline: float,
    digest: str,
) -> IngestResult:
    result = IngestResult(doc=doc)
    doc.stopped = ""
    registered = store.get(scope, doc.path) is doc
    #: Pages a slice failed for in THIS call: skipped, so one bad slice does not leave every page
    #: after it unread. They stay failed (and missing), and the next call tries them again.
    skipped: set[int] = set()

    def next_page() -> int | None:
        for number in range(1, doc.page_count + 1):
            if number not in doc.pages and number not in skipped:
                return number
        return None

    while doc.page_count == 0 or next_page() is not None:
        remaining = deadline - time.monotonic()
        if remaining < MIN_SLICE_S:
            doc.stopped = "time"
            break
        first = next_page() or 1
        chosen = {"text_layer": "text", "ocr": "ocr"}.get(doc.method, method)
        parsed, code, count = await _read_slice(fs, cfg, path, first, chosen, remaining)
        if parsed is None:
            if not doc.pages:
                if registered:
                    store.drop(scope, doc.path)
                return IngestResult(code=code, detail={"page_count": count})
            # The pages this slice was for are recorded as failed -- not silently unread -- and
            # the next ingest tries them again.
            size = cfg.ingest_pages_per_slice if chosen == "ocr" else fs.pdf_pages_per_call
            span = range(first, min(first + size, doc.page_count + 1))
            doc.failed_pages.update(span)
            skipped.update(span)
            doc.stopped = f"a read failed ({code})"
            continue
        used = parsed["_method"]
        result.slices += 1

        if doc.page_count == 0:
            if parsed["page_count"] > cfg.max_pages:
                return IngestResult(
                    code="too_many_pages",
                    detail={"page_count": parsed["page_count"], "limit": cfg.max_pages},
                )
            doc.page_count, doc.method = parsed["page_count"], used
            doc.engine = parsed.get("_engine", "")

        added = sum(len(t) for _, t in parsed["pages"])
        try:
            if doc.chars + added > cfg.max_chars:
                raise StoreFull("the document is over its text limit")
            store.check_room(scope, doc, added)
            if not registered:
                store.put(scope, doc)
                registered = True
        except StoreFull as exc:
            if not doc.pages:
                return IngestResult(code="store_full", detail={"reason": str(exc)})
            doc.stopped = str(exc)
            break

        if parsed["last_page"] < first:
            doc.stopped = "a read made no progress"
            break
        _absorb(doc, parsed, first)
        doc.failed_pages.difference_update(range(first, parsed["last_page"] + 1))
        result.new_pages += parsed["last_page"] - first + 1

        # The file must still be the one that was hashed; else nothing of it is kept.
        state = await freshness(doc, path, fs.max_pdf_bytes)
        if state:
            store.drop(scope, doc.path)
            return IngestResult(code="changed" if state == "changed" else "not_file")
    if doc.page_count == 0:
        # Not one slice completed: the budget was spent before a worker could be started. There
        # is nothing to hold, and the caller is told to try again, not shown an empty document.
        return IngestResult(code="budget")
    if doc.next_missing is None:
        doc.stopped = ""
        if method == "auto" and doc.method in ("text_layer", "mixed"):
            code = await _ocr_pages_without_text(fs, cfg, store, scope, path, doc, deadline, result)
            if code:
                return IngestResult(code=code)
    doc.warnings = page_warnings(doc)
    return result


async def _ocr_pages_without_text(
    fs: FilesystemSettings,
    cfg: DocumentSettings,
    store: DocumentStore,
    scope: str,
    path: Path,
    doc: StoredDocument,
    deadline: float,
    result: IngestResult,
) -> str:
    """Recognise, by OCR, the pages of a text-layer document that have no usable text.

    The same worker, slice size, budget, character limits and freshness check as every other
    read. Stopping early (time, characters, a failed slice) keeps what was read and says why in
    ``doc.stopped``; the next ingest call carries on with the pages still missing text. Returns a
    failure code only when the file changed underneath -- then nothing of it is kept.
    """
    todo = [n for n, page in sorted(doc.pages.items()) if _unusable(page)]
    if not todo:
        doc.pending_ocr.clear()
        return ""
    # Until recognised, these pages hold no real text: they are unread, never "empty".
    doc.pending_ocr = set(todo)
    if not fs.ocr_enabled or not ocr_available():
        # They cannot be read here at all. Said as a failure, so the document is never taken
        # for fully read; a run where OCR is available tries them again.
        doc.failed_pages.update(todo)
        return ""
    for first, last in _runs(todo, cfg.ingest_pages_per_slice):
        remaining = deadline - time.monotonic()
        if remaining < MIN_SLICE_S:
            doc.stopped = OCR_TIME_STOPPED
            return ""
        parsed, code, _count = await run_ocr_slice(
            fs, path, first, last, max_chars=cfg.ingest_slice_chars, timeout_s=remaining
        )
        if parsed is None:
            doc.failed_pages.update(range(first, last + 1))
            doc.stopped = f"OCR of the picture-only pages failed ({code})"
            return ""
        texts = dict(parsed["pages"])
        span = range(first, last + 1)
        added = sum(len(texts.get(n, "")) for n in span) - sum(
            len(doc.pages[n].text) for n in span if n in doc.pages
        )
        try:
            if doc.chars + added > cfg.max_chars:
                raise StoreFull("the document is over its text limit")
            store.check_room(scope, doc, added)
        except StoreFull as exc:
            doc.stopped = str(exc)
            return ""
        flags = {record["page"]: tuple(record["flags"]) for record in parsed["quality"]}
        for number in span:
            doc.add_page(DocPage(number, texts.get(number, ""), "ocr", flags.get(number, ())))
        doc.pending_ocr.difference_update(span)
        doc.failed_pages.difference_update(span)
        doc.method = "mixed"
        doc.engine = doc.engine or f"windows-ocr ({parsed['engine']})"
        result.slices += 1
        state = await freshness(doc, path, fs.max_pdf_bytes)
        if state:
            store.drop(scope, doc.path)
            return "changed" if state == "changed" else "not_file"
    return ""


async def _read_slice(
    fs: FilesystemSettings,
    cfg: DocumentSettings,
    path: Path,
    first: int,
    method: str,
    remaining: float,
) -> tuple[dict[str, Any] | None, str, int | None]:
    """One slice, by the method in force (choosing it, on the first slice, for ``auto``).

    The answer carries ``_method`` and ``_engine`` so the caller can record how it was read.
    """
    use_ocr = method == "ocr"
    if method in ("auto", "text", ""):
        parsed, code, count = await run_text_slice(
            fs, path, first, fs.pdf_pages_per_call, max_chars=cfg.ingest_slice_chars
        )
        if parsed is None:
            return None, code, count
        if parsed["pages"] or method == "text" or first > 1:
            parsed["_method"], parsed["_engine"] = "text_layer", ""
            return parsed, "", None
        use_ocr = True  # auto, and the first pages have no text layer
    if use_ocr:
        if not fs.ocr_enabled or not ocr_available():
            return None, "no_text_no_ocr", None
        last = first + cfg.ingest_pages_per_slice - 1
        parsed, code, count = await run_ocr_slice(
            fs, path, first, last, max_chars=cfg.ingest_slice_chars, timeout_s=remaining
        )
        if parsed is None:
            return None, code, count
        parsed["_method"], parsed["_engine"] = "ocr", f"windows-ocr ({parsed['engine']})"
        return parsed, "", None
    return None, "bad_method", None  # pragma: no cover - the tool validates ``method``


def _absorb(doc: StoredDocument, parsed: dict[str, Any], first: int) -> None:
    """Put a slice's pages into the document, with how each was read and what it earned."""
    texts = dict(parsed["pages"])
    if parsed["_method"] == "ocr":
        for record in parsed["quality"]:
            number = record["page"]
            doc.add_page(DocPage(number, texts.get(number, ""), "ocr", tuple(record["flags"])))
        return
    empty = set(parsed["empty_pages"]) | set(parsed["unreadable_pages"])
    for number in range(first, parsed["last_page"] + 1):
        flags = ("no_text_layer",) if number in empty else ()
        doc.add_page(DocPage(number, texts.get(number, ""), "text_layer", flags))


__all__ = [
    "MIN_SLICE_S",
    "MIN_USABLE_CHARS",
    "OCR_TIME_STOPPED",
    "IngestResult",
    "freshness",
    "freshness_sync",
    "ingest",
    "page_warnings",
    "resumable",
]
