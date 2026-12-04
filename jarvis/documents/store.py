"""A task-scoped, in-memory home for the text of long documents. Nothing here touches a disk.

The problem this exists for: a 58-page brief is ~180,000 characters, a task keeps 1,200 characters
of any tool result from one step to the next, and a tool result is bounded. So the document is
read **once**, held here, and *retrieved from* -- a few excerpts at a time, chosen by a search --
instead of being paged through or summarised.

What this store is, deliberately:

* **In memory only.** The extracted text is never written to SQLite, to a file, or to the
  long-term memory: coursework is not something JARVIS remembers. A process that ends takes it
  with it, and a task that is resumed in a new process simply ingests again.
* **Scoped.** Every document lives under a *scope* -- ``task:<id>`` while a task runs (the task
  service releases it the moment the run returns, for any reason), ``session:<id>`` for a direct
  tool call outside a task. A document ingested in one scope is invisible in another.
* **Bounded.** Documents per scope, characters per document and per scope, scopes in all, and a
  time-to-live for a scope nobody has touched. A scope over its limit refuses; it never grows.
* **Identified.** A document is its canonical sandbox path *and* the SHA-256 of the file it was
  read from, with its page count and how it was extracted. A retrieval re-checks the file first;
  a file that changed since it was ingested is refused as stale, never served from the copy.

It holds text a stranger wrote. Nothing here interprets it.
"""

from __future__ import annotations

import asyncio
import hashlib
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from jarvis.documents.index import PassageIndex, build_index, outline

#: How a document may be asked to be read: the text layer if it has one else OCR, or one of them.
METHODS = ("auto", "text", "ocr")

#: How much of a file is read per step when hashing it.
_HASH_CHUNK = 1 << 20


def sha256_of(path: Path, max_bytes: int) -> str | None:
    """The SHA-256 of ``path``, or ``None`` if it cannot be read or is larger than ``max_bytes``.

    Streamed, so a large file costs its size in time and nothing in memory, and bounded, so a file
    that grows while it is being read cannot make this run away.
    """
    digest = hashlib.sha256()
    total = 0
    try:
        with path.open("rb") as handle:
            while chunk := handle.read(_HASH_CHUNK):
                total += len(chunk)
                if total > max_bytes:
                    return None
                digest.update(chunk)
    except OSError:
        return None
    return digest.hexdigest()


def scope_for(task_id: str | None, session_id: str) -> str:
    """The scope a tool call belongs to: its task if it is running inside one, else its session."""
    return f"task:{task_id}" if task_id else f"session:{session_id}"


@dataclass
class DocPage:
    """One page of a stored document."""

    number: int
    text: str
    #: How this page's text was obtained: ``"ocr"`` or ``"text_layer"``.
    method: str
    #: The quality flags the extractor reported for it (fixed codes, never document text).
    flags: tuple[str, ...] = ()


@dataclass
class StoredDocument:
    """A document's identity, its pages so far, and the index over them."""

    path: str  # canonical, sandbox-relative, as the tools describe it
    sha256: str
    size: int
    mtime_ns: int
    page_count: int
    #: How the document as a whole was read: "ocr", "text_layer", or "mixed" (a text layer, with
    #: its picture-only pages recognised by OCR -- each page's own ``method`` says which).
    method: str
    engine: str = ""  # e.g. "windows-ocr (en-US)"; "" for a text layer
    pages: dict[int, DocPage] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    #: Set when ingestion stopped early (time, characters), so coverage is honest.
    stopped: str = ""
    created: float = 0.0
    #: Pages a read was attempted on and failed (a worker error, a refused slice). Never mixed
    #: with ``pages``: a failed page holds no text, and the next ingest tries it again.
    failed_pages: set[int] = field(default_factory=set)
    #: Text-layer pages that still need OCR (a mixed document whose OCR pass ran out of time).
    #: They are held, but what they hold is not yet their text -- they count as unread.
    pending_ocr: set[int] = field(default_factory=set)
    _index: PassageIndex | None = field(default=None, repr=False)
    _dirty: bool = field(default=True, repr=False)

    @property
    def doc_id(self) -> str:
        """A short, stable label for the file's content: the first twelve hex digits of its hash."""
        return self.sha256[:12]

    @property
    def chars(self) -> int:
        return sum(len(p.text) for p in self.pages.values())

    @property
    def complete(self) -> bool:
        return len(self.pages) >= self.page_count and not self.stopped

    @property
    def next_missing(self) -> int | None:
        """The first page not yet ingested (ingestion is contiguous from page 1), if any."""
        for number in range(1, self.page_count + 1):
            if number not in self.pages:
                return number
        return None

    def add_page(self, page: DocPage) -> None:
        self.pages[page.number] = page
        self._dirty = True

    @property
    def index(self) -> PassageIndex:
        if self._index is None or self._dirty:
            self._index = build_index({n: p.text for n, p in self.pages.items()})
            self._dirty = False
        return self._index

    def outline(self, limit: int = 25) -> list[tuple[int, str]]:
        return outline({n: p.text for n, p in self.pages.items()}, limit)

    def pages_with_text(self) -> int:
        return sum(1 for p in self.pages.values() if p.text.strip())

    def page_status(self) -> dict[int, str]:
        """Every expected page's extraction status, from what was actually done to it:

        * ``extracted`` -- read (text layer or OCR) and holds text;
        * ``empty``     -- read completely and holds no text (a blank page, a figure);
        * ``failed``    -- a read was attempted and failed;
        * ``unread``    -- not read yet: never reached, or still waiting for OCR.
        """
        status: dict[int, str] = {}
        for number in range(1, self.page_count + 1):
            page = self.pages.get(number)
            if page is None or number in self.pending_ocr:
                status[number] = "failed" if number in self.failed_pages else "unread"
            elif page.text.strip():
                status[number] = "extracted"
            else:
                status[number] = "empty"
        return status

    def extraction_counts(self) -> dict[str, int]:
        """``expected``, ``extracted``, ``ocr`` (pages read by OCR), ``empty``, ``failed`` and
        ``unread`` -- the numbers a report quotes, so "fully inspected" is never assumed."""
        status = self.page_status()
        return {
            "expected": self.page_count,
            "extracted": sum(1 for s in status.values() if s == "extracted"),
            "ocr": sum(
                1
                for n, p in self.pages.items()
                if p.method == "ocr" and status.get(n) in ("extracted", "empty")
            ),
            "empty": sum(1 for s in status.values() if s == "empty"),
            "failed": sum(1 for s in status.values() if s == "failed"),
            "unread": sum(1 for s in status.values() if s == "unread"),
        }

    @property
    def fully_read(self) -> bool:
        """Every expected page was read -- none failed, none unread. What "complete" must mean
        before any report may say a document was fully inspected."""
        counts = self.extraction_counts()
        return self.page_count > 0 and counts["failed"] == 0 and counts["unread"] == 0


class StoreFull(Exception):
    """A scope is at one of its limits. Carries the reason, in words."""


class DocumentStore:
    """Documents by scope, bounded, expiring, and never persisted."""

    def __init__(
        self,
        *,
        ttl_s: float = 1800.0,
        max_scopes: int = 8,
        max_documents_per_scope: int = 4,
        max_chars_per_scope: int = 4_000_000,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._ttl = ttl_s
        self._max_scopes = max_scopes
        self._max_docs = max_documents_per_scope
        self._max_scope_chars = max_chars_per_scope
        self._clock = clock
        self._scopes: dict[str, dict[str, StoredDocument]] = {}
        self._touched: dict[str, float] = {}
        self._locks: dict[tuple[str, str], asyncio.Lock] = {}

    # --- access -------------------------------------------------------------------------

    def get(self, scope: str, path: str) -> StoredDocument | None:
        self._expire()
        doc = self._scopes.get(scope, {}).get(path)
        if doc is not None:
            self._touched[scope] = self._clock()
        return doc

    def documents(self, scope: str) -> list[StoredDocument]:
        self._expire()
        return list(self._scopes.get(scope, {}).values())

    def put(self, scope: str, doc: StoredDocument) -> None:
        """Add or replace ``doc`` in ``scope``. Raises :class:`StoreFull` at a limit."""
        self._expire()
        docs = self._scopes.get(scope)
        if docs is None:
            while len(self._scopes) >= self._max_scopes:
                oldest = min(self._touched, key=lambda s: self._touched[s])
                self.release(oldest)
            docs = self._scopes[scope] = {}
        if doc.path not in docs and len(docs) >= self._max_docs:
            raise StoreFull(f"{self._max_docs} documents are already held for this task")
        doc.created = doc.created or self._clock()
        docs[doc.path] = doc
        self._touched[scope] = self._clock()

    def check_room(self, scope: str, doc: StoredDocument, more_chars: int) -> None:
        """Raise :class:`StoreFull` if adding ``more_chars`` would put the scope over its limit."""
        held = sum(d.chars for p, d in self._scopes.get(scope, {}).items() if p != doc.path)
        if held + doc.chars + more_chars > self._max_scope_chars:
            raise StoreFull("the text held for this task is at its limit")

    def drop(self, scope: str, path: str) -> None:
        docs = self._scopes.get(scope)
        if docs is not None:
            docs.pop(path, None)
            if not docs:
                self.release(scope)

    def lock(self, scope: str, path: str) -> asyncio.Lock:
        """One ingest at a time per document, so two calls for the same file cannot interleave."""
        return self._locks.setdefault((scope, path), asyncio.Lock())

    # --- lifecycle ----------------------------------------------------------------------

    def release(self, scope: str) -> int:
        """Forget everything held under ``scope``. Returns how many documents that was."""
        docs = self._scopes.pop(scope, {})
        self._touched.pop(scope, None)
        for key in [k for k in self._locks if k[0] == scope]:
            del self._locks[key]
        return len(docs)

    def release_task(self, task_id: str) -> int:
        return self.release(scope_for(task_id, ""))

    def release_session(self, session_id: str) -> int:
        return self.release(scope_for(None, session_id))

    def clear(self) -> int:
        count = sum(len(d) for d in self._scopes.values())
        self._scopes.clear()
        self._touched.clear()
        self._locks.clear()
        return count

    def _expire(self) -> None:
        now = self._clock()
        for scope in [s for s, t in self._touched.items() if now - t > self._ttl]:
            self.release(scope)

    # --- introspection (tests, doctor) --------------------------------------------------

    def scopes(self) -> list[str]:
        self._expire()
        return sorted(self._scopes)

    def held_chars(self) -> int:
        return sum(d.chars for docs in self._scopes.values() for d in docs.values())


__all__ = [
    "METHODS",
    "DocPage",
    "DocumentStore",
    "StoreFull",
    "StoredDocument",
    "scope_for",
    "sha256_of",
]
