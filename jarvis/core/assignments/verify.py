"""Checking prepared work against the requirements. Deterministic where it can be.

The distinction §14 insists on: "draft created" is not "assignment completed". So every
requirement gets one of four verdicts, chosen from evidence:

* ``verified``     -- something concrete in the work meets it
* ``missing``      -- the work does not meet it and should
* ``inconclusive`` -- cannot be judged mechanically (a subjective quality)
* ``blocked``      -- cannot be judged because material or access is missing

This works off the sandbox files JARVIS actually wrote, read back through the read-only
filesystem tools. It never runs the code. Where a check genuinely needs execution -- "the
tests pass" -- it returns ``inconclusive`` unless a test run already happened through the
allowlisted command path and its result is available.

:func:`overall_outcome` turns the checks into one honest summary line.
"""

from __future__ import annotations

import re

from jarvis.core.assignments.models import (
    PreparationOutcome,
    RequirementCheck,
    Requirements,
    RequirementStatus,
    WorkProduct,
)

_LEN = r"(\d[\d,]*)\s*[-\u2013]?\s*(?:to\s*\d[\d,]*\s*)?"
_WORD_RE = re.compile(_LEN + r"word", re.IGNORECASE)
_PAGE_RE = re.compile(_LEN + r"page", re.IGNORECASE)
_SECTION_RE = re.compile(
    r"(?:section|heading|part)\s+(?:on |called |titled )?['\"]?([a-z0-9 ]{3,40})"
)
_IMPL_RE = re.compile(r"\bdef \w+|\bclass \w+|\bfunction \w+|\bpublic .*\(")

_V, _M, _I, _B = (
    RequirementStatus.VERIFIED,
    RequirementStatus.MISSING,
    RequirementStatus.INCONCLUSIVE,
    RequirementStatus.BLOCKED,
)

_COMMON = frozenset(
    {"must", "should", "that", "this", "with", "your", "from", "have", "will", "each",
     "which", "when", "them", "then", "also", "student", "work", "assignment", "using"}
)


def _int(text: str) -> int | None:
    try:
        return int(text.replace(",", ""))
    except ValueError:
        return None


def check_requirement(
    requirement: str,
    *,
    products: list[WorkProduct],
    file_texts: dict[str, str],
    test_output: str | None = None,
) -> RequirementCheck:
    """One requirement, checked against the prepared files. Deterministic, never runs code."""
    low = requirement.lower()
    corpus = "\n".join(file_texts.values())
    corpus_low = corpus.lower()

    def check(status: RequirementStatus, evidence: str) -> RequirementCheck:
        return RequirementCheck(requirement, status, evidence)

    if match := _WORD_RE.search(requirement):
        target = _int(match.group(1))
        actual = max((p.word_count or 0 for p in products), default=0)
        if target is None:
            return check(_I, "unclear target length")
        if actual >= target * 0.9:
            return check(_V, f"draft is ~{actual} words (target {target})")
        return check(_M, f"draft is ~{actual} words, needs ~{target}")

    if _PAGE_RE.search(requirement):
        return check(_I, "page count depends on formatting -- a person should check")

    if section := _SECTION_RE.search(low):
        wanted = section.group(1).strip()
        if wanted and wanted in corpus_low:
            return check(_V, f"'{wanted}' appears in the draft")
        return check(_M, f"no '{wanted}' section found")

    if any(w in low for w in ("test", "unit test", "test case")):
        return _check_tests(low, requirement, products, corpus, test_output)

    if any(w in low for w in ("complexity", "big-o", "big o", "time complexity")):
        if re.search(r"\bO\([^)]+\)|complexity", corpus, re.IGNORECASE):
            return check(_V, "complexity is discussed in the work")
        return check(_M, "no complexity analysis found")

    if any(w in low for w in ("implement", "function", "method", "class", "implementation")):
        if _IMPL_RE.search(corpus):
            return check(_V, "an implementation is present")
        return check(_M, "no implementation found in the work")

    if any(w in low for w in ("submit", "provide", "write", "produce", "deliver", "document")):
        if products:
            paths = ", ".join(p.path for p in products)
            return check(_I, f"a draft exists ({paths}) -- a person should check it meets this")
        return check(_M, "nothing was prepared")

    keywords = {t for t in re.findall(r"[a-z]{4,}", low) if t not in _COMMON}
    corpus_words = set(re.findall(r"[a-z]{4,}", corpus_low))
    if keywords and len(keywords & corpus_words) >= max(1, len(keywords) // 2):
        return check(_I, "the topic appears in the work -- a person should confirm it")
    return check(_I, "cannot be checked mechanically")


def _check_tests(
    low: str,
    requirement: str,
    products: list[WorkProduct],
    corpus: str,
    test_output: str | None,
) -> RequirementCheck:
    def check(status: RequirementStatus, evidence: str) -> RequirementCheck:
        return RequirementCheck(requirement, status, evidence)

    if test_output is not None:
        passed = bool(re.search(r"\b\d+ passed\b|all tests? passed|\bOK\b", test_output, re.I))
        failed = bool(re.search(r"\bfailed\b|\berror\b", test_output, re.I))
        if passed and not failed:
            return check(_V, "a test run reported passing")
        if failed:
            return check(_M, "a test run reported failures")

    has_test_file = any("test" in p.path.lower() for p in products)
    has_asserts = bool(re.search(r"\bassert\b|\bunittest\b|def test_", corpus))
    if has_test_file or has_asserts:
        return check(_I, "tests were written but not run -- a person should run them")
    return check(_M, "no tests found in the prepared work")


def verify_all(
    requirements: Requirements,
    *,
    products: list[WorkProduct],
    file_texts: dict[str, str],
    test_output: str | None = None,
) -> list[RequirementCheck]:
    """Check every deliverable and explicit requirement. Deterministic."""
    seen: set[str] = set()
    checks: list[RequirementCheck] = []
    for req in (*requirements.deliverables, *requirements.explicit_requirements):
        key = req.lower().strip()
        if key in seen:
            continue
        seen.add(key)
        checks.append(
            check_requirement(
                req, products=products, file_texts=file_texts, test_output=test_output
            )
        )
    return checks


#: The check that stands for "the answers come from the sources, or say they do not".
GROUNDING_REQUIREMENT = "Answers are grounded in the provided source(s)"

#: A page citation: "p. 34", "pp. 7-9", "page 12", "pages 7 and 23".
_CITE_RE = re.compile(
    r"\b(?:pp?\.|pages?)\s*(\d{1,4})(?:\s*(?:[-\u2013]|to|and|,)\s*(\d{1,4}))?", re.IGNORECASE
)
#: Plain statements that something is NOT from the source -- the honest alternative to a citation.
_DISCLOSURE_RE = re.compile(
    r"not (?:covered|found|present|included|discussed|supported|given)\s+(?:by|in)\s+the\s+"
    r"(?:provided\s+|course\s+)?(?:source|material|pdf|document|notes)"
    r"|the (?:provided\s+)?source (?:does not|doesn't) (?:cover|discuss|include|mention|explain)"
    r"|\[external|external (?:academic )?reference|general knowledge|outside the provided source",
    re.IGNORECASE,
)


def _cited_pages(text: str) -> set[int]:
    cited: set[int] = set()
    for match in _CITE_RE.finditer(text):
        first = int(match.group(1))
        last = int(match.group(2)) if match.group(2) else first
        if last < first or last - first > 50:
            last = first  # "pages 7 and 3", or a range too wide to be one citation
        cited.update(range(first, last + 1))
    return cited


def check_grounding(
    sources: list[str],
    *,
    products: list[WorkProduct],
    file_texts: dict[str, str],
    pages_seen: set[int],
) -> RequirementCheck | None:
    """Whether the main draft is honest about where its answers come from. Deterministic.

    Only asked when the task was given readable sources. The main draft is the longest report
    JARVIS wrote; outlines and layout plans legitimately say "Page 1:" and are not judged. It
    fails (``missing``) when it cites a page the task never saw -- a citation the work did not
    earn -- or when it neither cites the sources nor says what they do not cover, which is the
    silent substitution of general knowledge this check exists to catch. Otherwise it is at most
    ``inconclusive``: no mechanical check can confirm that a cited page says what the draft
    claims, so a person still has to.
    """
    if not sources:
        return None

    def text_of(product: WorkProduct) -> str | None:
        # The workbench keys file texts by file name; accept a full path too.
        name = product.path.rsplit("/", 1)[-1]
        return file_texts.get(product.path, file_texts.get(name))

    reports = [p for p in products if p.kind == "report" and text_of(p) is not None]
    if not reports:
        return None
    draft = max(reports, key=lambda p: p.word_count or 0)
    text = text_of(draft) or ""

    def check(status: RequirementStatus, evidence: str) -> RequirementCheck:
        return RequirementCheck(GROUNDING_REQUIREMENT, status, evidence)

    cited = _cited_pages(text)
    unseen = sorted(cited - pages_seen)
    if unseen:
        shown = ", ".join(str(n) for n in unseen[:8])
        return check(_M, f"{draft.path} cites page(s) {shown} that the task never read")
    discloses = bool(_DISCLOSURE_RE.search(text))
    if not cited and not discloses:
        return check(
            _M,
            f"{draft.path} neither cites the provided source nor says what it does not "
            "cover -- its answers cannot be told apart from general knowledge",
        )
    parts = []
    if cited:
        parts.append(f"cites page(s) {', '.join(str(n) for n in sorted(cited)[:8])} it read")
    if discloses:
        parts.append("marks material the source does not cover")
    return check(_I, f"{draft.path} {' and '.join(parts)} -- a person should confirm the rest")


def overall_outcome(
    products: list[WorkProduct],
    checks: list[RequirementCheck],
    *,
    blocked_reason: str = "",
) -> tuple[PreparationOutcome, str]:
    """The single honest summary line. Never 'completed'."""
    if blocked_reason:
        return PreparationOutcome.BLOCKED, blocked_reason
    if not products:
        return PreparationOutcome.NOT_STARTED, "no work product was prepared"

    missing = [c for c in checks if c.status is _M]
    blocked = [c for c in checks if c.status is _B]
    inconclusive = [c for c in checks if c.status is _I]

    if missing or blocked:
        # §27: some met, some not -- that is PARTIAL, never "failed" and never "done".
        unmet = [*missing, *blocked]
        names = "; ".join(c.requirement for c in unmet[:3])
        detail = []
        if missing:
            detail.append(f"{len(missing)} not met")
        if blocked:
            detail.append(f"{len(blocked)} blocked on material JARVIS cannot access")
        return (
            PreparationOutcome.PARTIALLY_PREPARED,
            f"{', '.join(detail)}: {names}",
        )
    if not checks:
        return (
            PreparationOutcome.INCONCLUSIVE,
            "a draft exists but no checkable requirements were extracted; "
            "a person must review it",
        )
    if len(inconclusive) == len(checks):
        return (
            PreparationOutcome.INCONCLUSIVE,
            "a draft exists; none of the requirements could be verified mechanically",
        )
    verified = len(checks) - len(inconclusive)
    return (
        PreparationOutcome.PREPARED,
        f"a draft exists and {verified}/{len(checks)} requirement(s) were verified",
    )


__all__ = [
    "GROUNDING_REQUIREMENT",
    "check_grounding",
    "check_requirement",
    "overall_outcome",
    "verify_all",
]
