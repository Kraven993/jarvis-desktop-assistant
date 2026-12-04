"""Reading and judging an assignment's sources before a single word is drafted.

The live run of 2026-11-20 handed the drafting model a PDF from another course and let it find
that out for itself, one tool call at a time, inside the task's clock -- and then write the
assignment from general knowledge anyway. This module is the stage that replaces that: it runs
*before* the drafting task, deterministically, with no model call:

1. **Read** each readable source through the existing ingestion -- the same supervised workers,
   sandbox, OCR (including the picture-only pages of a mixed PDF), budgets and limits -- into the
   task's own document scope, so the drafting step can still search or read it without a second
   OCR pass.
2. **Judge the course.** A source that names the course's code, or most of its name, is course
   material. One that does not is not, however well it happens to match some words.
3. **Find what supports each requirement**: the best-scoring passages of the index for the
   requirement's own words, kept only when they share its distinctive terms.
4. **Classify** each source -- course material, partially relevant, or not relevant (a wrong-course
   document) -- and say, per requirement, which pages support it or that nothing does.

What comes out is a :class:`SourceReport`: bounded excerpts with their pages (untrusted document
text, framed as such wherever it is shown) and a plain coverage table. It is what the drafting
step works from, what the grounding check counts as "seen", and what the final report shows.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any

from jarvis.core.assignments.models import Requirements
from jarvis.documents.index import Query, tokens_of
from jarvis.documents.store import DocumentStore, StoredDocument

log = logging.getLogger("jarvis.assignments.sources")

#: How a source is judged. Fixed words: they reach the report and the drafting prompt.
COURSE_MATERIAL = "course material"
PARTLY_RELEVANT = "partially relevant"
NOT_RELEVANT = "not relevant to this assignment"

#: Characters of one excerpt, and of all excerpts handed to the drafting step together. The
#: task's fact budget is 6,000 characters; the requirements and coverage table need the rest.
EXCERPT_CHARS = 600
EXCERPTS_BUDGET = 2_800
#: Passages kept per requirement.
PER_REQUIREMENT = 2

#: Words too common in a brief to count as a requirement's distinctive terms.
_GENERIC = frozenset(
    tokens_of(
        "explain describe discuss compare briefly detail write answer question questions "
        "assignment brief report essay note notes give example examples role use used using "
        "need needed important concept concepts model models"
    )
)


@dataclass
class Excerpt:
    source: str
    page: int
    text: str


@dataclass
class Coverage:
    """One requirement, and the passages (if any) that support it."""

    requirement: str
    excerpts: list[Excerpt] = field(default_factory=list)

    @property
    def covered(self) -> bool:
        return bool(self.excerpts)


@dataclass
class SourceJudgement:
    source: str
    verdict: str
    pages: int = 0
    method: str = ""
    course_match: bool = False
    read_error: str = ""
    #: Page-level extraction counts (see ``StoredDocument.extraction_counts``).
    extracted: int = 0
    ocr: int = 0
    empty: int = 0
    failed: int = 0
    unread: int = 0
    #: Compact page lists, e.g. "41-58", for the report.
    unread_pages: str = ""
    failed_pages: str = ""

    @property
    def complete(self) -> bool:
        """Every expected page was read. Only then may anything call the document fully read."""
        return self.pages > 0 and self.failed == 0 and self.unread == 0 and not self.read_error

    def describe_reading(self) -> str:
        """How much of the document was actually read -- never more than was."""
        if self.read_error:
            return f"could not be read: {self.read_error}"
        if not self.pages:
            return ""
        read = self.extracted + self.empty
        ocr = f", {self.ocr} by OCR" if self.ocr else ""
        if self.complete:
            return f"complete: {read} of {self.pages} pages read{ocr}"
        parts = [f"PARTIAL: {read} of {self.pages} pages read{ocr}"]
        if self.unread_pages:
            parts.append(f"unread p. {self.unread_pages}")
        if self.failed_pages:
            parts.append(f"failed p. {self.failed_pages}")
        return "; ".join(parts)


@dataclass
class SourceReport:
    """What the sources hold for this assignment. Built once; read by drafting, verification
    and the report alike."""

    judgements: list[SourceJudgement] = field(default_factory=list)
    coverage: list[Coverage] = field(default_factory=list)

    @property
    def sources(self) -> list[str]:
        return [j.source for j in self.judgements]

    @property
    def pages_seen(self) -> set[int]:
        """Every page whose text is handed to the drafting step -- what a citation may name."""
        return {e.page for c in self.coverage for e in c.excerpts}

    @property
    def uncovered(self) -> list[str]:
        return [c.requirement for c in self.coverage if not c.covered]

    @property
    def partial(self) -> bool:
        """Whether any source was not read in full. Then "not covered" can only ever mean "not
        found in the pages that were read"."""
        return any(not j.complete for j in self.judgements if not j.read_error)

    def coverage_table(self) -> str:
        """JARVIS's own words: one line per source, one per requirement. No document text."""
        lines = [
            f"- {j.source}: {j.verdict}"
            + (f" ({j.describe_reading()})" if j.describe_reading() else "")
            for j in self.judgements
        ]
        missing = (
            "NOT FOUND in the pages read (some source pages are unread)"
            if self.partial
            else "NOT COVERED by the provided sources"
        )
        for c in self.coverage:
            if c.covered:
                pages = ", ".join(f"p. {p}" for p in sorted({e.page for e in c.excerpts}))
                lines.append(f"- SUPPORTED ({pages}): {c.requirement}")
            else:
                lines.append(f"- {missing}: {c.requirement}")
        return "\n".join(lines)

    def excerpts_block(self) -> str:
        """The supporting passages, tagged by source and page, within :data:`EXCERPTS_BUDGET`."""
        out: list[str] = []
        used = 0
        seen: set[tuple[str, int, str]] = set()
        for c in self.coverage:
            for e in c.excerpts:
                key = (e.source, e.page, e.text[:80])
                if key in seen:
                    continue
                seen.add(key)
                block = f"[{e.source.rsplit('/', 1)[-1]}, p. {e.page}] {e.text}"
                if used + len(block) > EXCERPTS_BUDGET:
                    return "\n".join(out)
                out.append(block)
                used += len(block)
        return "\n".join(out)

    def to_dict(self) -> dict[str, Any]:
        return {
            "judgements": [vars(j) for j in self.judgements],
            "coverage": [
                {"requirement": c.requirement, "excerpts": [vars(e) for e in c.excerpts]}
                for c in self.coverage
            ],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SourceReport:
        return cls(
            judgements=[SourceJudgement(**j) for j in data.get("judgements", [])],
            coverage=[
                Coverage(c["requirement"], [Excerpt(**e) for e in c.get("excerpts", [])])
                for c in data.get("coverage", [])
            ],
        )


def _ranges(numbers: list[int]) -> str:
    """``[1, 2, 3, 7]`` -> ``"1-3, 7"``."""
    runs: list[list[int]] = []
    for n in sorted(set(numbers)):
        if runs and n == runs[-1][1] + 1:
            runs[-1][1] = n
        else:
            runs.append([n, n])
    return ", ".join(f"{a}-{b}" if a != b else str(a) for a, b in runs)


def requirement_list(requirements: Requirements) -> list[str]:
    """The requirements the draft is answerable for, in the brief's order, without repeats."""
    items = [*requirements.explicit_requirements, *requirements.questions]
    if not items:
        items = [*requirements.deliverables] or [requirements.objective]
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        key = " ".join(item.split()).lower()
        if key and key not in seen:
            seen.add(key)
            out.append(" ".join(item.split()))
    return out


def course_markers(course_label: str) -> tuple[set[str], set[str]]:
    """The course's code tokens (letters and digits together, e.g. ``cs4x01``) and the
    distinctive words of its name."""
    words = re.findall(r"[a-z0-9]+", course_label.lower())
    codes = {w for w in words if re.search(r"[a-z]", w) and re.search(r"\d", w) and len(w) >= 4}
    names = {
        w
        for w in tokens_of(course_label)
        if len(w) >= 3 and w not in codes and not w.isdigit() and w not in {"iii", "cse", "common"}
    }
    return codes, names


def names_the_course(doc: StoredDocument, course_label: str) -> bool:
    """Whether the document says it belongs to this course: its code, or most of its name."""
    codes, names = course_markers(course_label)
    text = " ".join(p.text for p in doc.pages.values()).lower()
    words = set(re.findall(r"[a-z0-9]+", text))
    if codes & words:
        return True
    stems = set(tokens_of(text))
    return bool(names) and len(names & stems) >= max(2, (len(names) + 1) // 2)


def _distinctive(requirement: str) -> set[str]:
    return {t for t in tokens_of(requirement) if len(t) >= 3 and t not in _GENERIC}


def supporting_passages(
    doc: StoredDocument, requirement: str, *, limit: int = PER_REQUIREMENT
) -> list[Excerpt]:
    """The document's best passages for ``requirement`` -- only those that actually share its
    distinctive terms (two of them, or all when it has fewer)."""
    terms = _distinctive(requirement)
    if not terms:
        return []
    need = min(2, len(terms))
    out: list[Excerpt] = []
    for hit in doc.index.search(Query.parse(" ".join(sorted(terms))), per_page=1):
        shared = terms & set(tokens_of(hit.passage.text))
        if len(shared) < need:
            continue
        text = " ".join(hit.passage.text.split())[:EXCERPT_CHARS]
        out.append(Excerpt(doc.path, hit.passage.page, text))
        if len(out) >= limit:
            break
    return out


def judge(
    docs: dict[str, StoredDocument | str],
    requirements: Requirements,
    course_label: str,
) -> SourceReport:
    """Build the report from documents already read (or the reason one could not be)."""
    wanted = requirement_list(requirements)
    report = SourceReport(coverage=[Coverage(r) for r in wanted])
    for source, doc in docs.items():
        if isinstance(doc, str):
            report.judgements.append(SourceJudgement(source, NOT_RELEVANT, read_error=doc))
            continue
        course = names_the_course(doc, course_label)
        hits = 0
        for coverage in report.coverage:
            found = supporting_passages(doc, coverage.requirement)
            coverage.excerpts.extend(found)
            hits += bool(found)
        if course:
            verdict = COURSE_MATERIAL
        elif hits:
            verdict = PARTLY_RELEVANT
        else:
            verdict = NOT_RELEVANT
        how = {"ocr": "OCR", "mixed": "text layer + OCR"}.get(doc.method, "text layer")
        counts = doc.extraction_counts()
        status = doc.page_status()
        report.judgements.append(
            SourceJudgement(
                source,
                verdict,
                doc.page_count,
                how,
                course_match=course,
                extracted=counts["extracted"],
                ocr=counts["ocr"],
                empty=counts["empty"],
                failed=counts["failed"],
                unread=counts["unread"],
                unread_pages=_ranges([n for n, s in status.items() if s == "unread"]),
                failed_pages=_ranges([n for n, s in status.items() if s == "failed"]),
            )
        )
    log.info(
        "sources judged: %s; %d of %d requirement(s) supported",
        ", ".join(f"{j.source}={j.verdict}" for j in report.judgements) or "none",
        sum(c.covered for c in report.coverage),
        len(report.coverage),
    )
    return report


async def read_sources(
    sources: tuple[str, ...],
    settings: Any,
    store: DocumentStore,
    scope: str,
    *,
    pages_db: Any = None,
    budget_s: float = 300.0,
) -> dict[str, StoredDocument | str]:
    """Read each source into ``scope`` through the existing workers. A source that cannot be
    read is reported by its failure code, never guessed at.

    One ingest call has its own time budget; a long scanned document can need several, so this
    keeps calling while the document is not fully read, each call makes progress, and
    ``budget_s`` for the whole stage lasts. With ``pages_db`` (a ``Checkpoints``), pages read by
    an earlier, interrupted run are restored first -- so only the pages still missing are read,
    and successful OCR is never repeated -- and the page-level state is saved after every pass.
    """
    import time

    import jarvis.documents.ingest as ingest_module
    from jarvis.documents.store import DocPage, sha256_of
    from jarvis.tools.fs_sandbox import Sandbox, SandboxError

    sandbox = Sandbox.from_settings(settings)
    out: dict[str, StoredDocument | str] = {}
    if not settings.documents.enabled:
        return {source: "document reading is switched off in settings" for source in sources}
    deadline = time.monotonic() + budget_s
    for source in sources:
        try:
            resolved = sandbox.resolve(source, must_exist=True)
        except SandboxError:
            out[source] = "outside the allowed folders or missing"
            continue
        where, path = resolved.describe(), resolved.path
        digest = sha256_of(path, settings.filesystem.max_pdf_bytes) or ""
        if pages_db is not None and digest:
            _restore(store, scope, where, path, digest, pages_db, DocPage)
        result = None
        while True:
            result = await ingest_module.ingest(
                settings.filesystem, settings.documents, store, scope, where, path, method="auto"
            )
            doc = result.doc
            if doc is not None and pages_db is not None and digest:
                _persist(doc, digest, pages_db)
            if (
                doc is None
                or doc.fully_read
                or not (result.new_pages or result.slices)
                or time.monotonic() >= deadline
            ):
                break
        out[source] = result.doc if result.doc is not None else (result.code or "unreadable")
    return out


def _restore(
    store: DocumentStore, scope: str, where: str, path: Any, digest: str, pages_db: Any, page: Any
) -> None:
    """Put the pages an earlier run read for this exact file back into ``scope``."""
    meta, saved = pages_db.load_pages(digest)
    if not meta or not saved or store.get(scope, where) is not None:
        return
    info = path.stat()
    doc = StoredDocument(
        path=where,
        sha256=digest,
        size=info.st_size,
        mtime_ns=info.st_mtime_ns,
        page_count=int(meta.get("page_count", 0)),
        method=str(meta.get("method", "")),
        engine=str(meta.get("engine", "")),
    )
    for entry in saved:
        number, status = int(entry["page"]), str(entry["status"])
        if status in ("extracted", "empty"):
            doc.add_page(page(number, entry["text"], entry["method"], tuple(entry["flags"])))
        elif status == "failed":
            doc.failed_pages.add(number)
    doc.pending_ocr = {int(n) for n in meta.get("pending_ocr", [])}
    for number in doc.pending_ocr:
        # A page held only as an unusable text layer, waiting for OCR.
        entry = next((e for e in saved if int(e["page"]) == number), None)
        doc.add_page(page(number, entry["text"] if entry else "", "text_layer", ()))
    try:
        store.put(scope, doc)
    except Exception:  # pragma: no cover - a full store: read from scratch instead
        log.warning("could not restore saved pages for %s", where, exc_info=True)
    else:
        log.info(
            "restored %d page(s) of %s read by an earlier run; reading only what is missing",
            len(doc.pages) - len(doc.pending_ocr), where,
        )


def _persist(doc: StoredDocument, digest: str, pages_db: Any) -> None:
    status = doc.page_status()
    pages = [
        {
            "page": n,
            "status": status.get(n, "unread"),
            "method": p.method,
            "flags": list(p.flags),
            "text": p.text,
        }
        for n, p in sorted(doc.pages.items())
        if status.get(n) in ("extracted", "empty") or n in doc.pending_ocr
    ] + [
        {"page": n, "status": "failed", "method": "", "flags": [], "text": ""}
        for n, s in sorted(status.items())
        if s == "failed" and n not in doc.pages
    ]
    meta = {
        "page_count": doc.page_count,
        "method": doc.method,
        "engine": doc.engine,
        "pending_ocr": sorted(doc.pending_ocr),
    }
    pages_db.save_pages(digest, meta, pages)


__all__ = [
    "COURSE_MATERIAL",
    "NOT_RELEVANT",
    "PARTLY_RELEVANT",
    "Coverage",
    "Excerpt",
    "SourceJudgement",
    "SourceReport",
    "judge",
    "read_sources",
    "requirement_list",
]
