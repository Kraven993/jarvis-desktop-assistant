"""A small, deterministic lexical index over the pages of one document.

This is deliberately *not* the memory system and *not* a vector store. Coursework must not be
persisted as long-term memory, and nothing about "find the page that says X" needs embeddings: a
document is a few hundred pages of text a person wrote for other people, and the words of the
question are, almost always, words on the answer's page. What is needed is a ranking that is

* **deterministic** -- the same document and the same query give the same results in the same
  order, on every run, so a test can pin them and a step can be repeated;
* **local** -- no network, no model, no file written;
* **explainable** -- BM25 over short *passages*, plus three signals a reader would recognise: the
  query's words appear together (coverage), as a phrase, or in the passage's section heading;
* **bounded** -- every result is a passage of at most ``max_chars`` and a result list of at most
  ``limit`` entries.

Text here is a stranger's text. Nothing in this module interprets it: it is split, lower-cased
and counted, never executed, evaluated or followed.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field

#: Words too common to say anything about which passage matters.
_STOP = frozenset(
    """
    a an and are as at be been but by can could did do does for from had has have how i if in is
    it its of on or our should so than that the their them then there these they this to was we
    were what when where which who whom why will with would you your
    """.split()  # noqa: SIM905 - a block of words is easier to read and diff
)
_TOKEN = re.compile(r"[a-z0-9]+")
_QUOTED = re.compile(r'"([^"]{2,200})"')

#: A passage is grown line by line to about this many characters.
PASSAGE_TARGET = 450
#: No passage is longer than this, whatever the layout (a page of one very long line).
PASSAGE_MAX = 900

# BM25 constants (the usual defaults).
_K1 = 1.2
_B = 0.75

#: Section words that make a short line a heading whatever it looks like.
_HEADING_WORDS = re.compile(
    r"^(unit|chapter|section|part|module|lesson|topic|question|task|assignment|exercise|"
    r"objectives?|overview|summary|introduction|conclusion|marks?|marking|rubric|requirements?|"
    r"deliverables?|instructions?|submission|appendix|references?|table|figure|listing|"
    r"q\s?\d+)\b",
    re.IGNORECASE,
)
_NUMBERED = re.compile(r"^\d+(\.\d+){0,3}[.)]?\s+\S")
_MAX_HEADING = 90
_CONNECTIVES = frozenset(
    (
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "but",
        "by",
        "for",
        "from",
        "in",
        "is",
        "of",
        "on",
        "or",
        "that",
        "the",
        "to",
        "was",
        "were",
        "with",
    )
)


def stem(token: str) -> str:
    """A very light, deterministic normaliser: plurals and ``-ing``/``-ed`` only.

    Not linguistics -- just enough that "policies" finds "policy" and "chunks" finds "chunk",
    applied identically to the document and the query so any mistake is a consistent one.
    """
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 5 and token.endswith("ing"):
        return token[:-3]
    if len(token) > 4 and token.endswith("ed"):
        return token[:-2]
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def tokens_of(text: str, *, keep_stop: bool = False) -> list[str]:
    """The stemmed word tokens of ``text``, stop words removed unless ``keep_stop``."""
    words = _TOKEN.findall(text.lower())
    if keep_stop:
        return [stem(w) for w in words]
    return [stem(w) for w in words if w not in _STOP]


def is_heading(line: str) -> bool:
    """Whether a line *looks like* a heading. A heuristic on shape alone: recognition gives no
    font information, so this is deliberately conservative and only ever labels; it never hides
    or reorders text."""
    text = line.strip()
    if not text or len(text) > _MAX_HEADING or not any(c.isalpha() for c in text):
        return False
    if text.endswith((".", ",", ";", ":")) and not _HEADING_WORDS.match(text):
        return False
    if text.endswith(".") and len(text.split()) > 6:
        return False  # a sentence that happens to start with a heading word
    if _HEADING_WORDS.match(text) or _NUMBERED.match(text):
        return len(text.split()) <= 14
    words = text.split()
    if len(words) > 10:
        return False
    if text.isupper() and len(words) >= 2:
        return True
    if len(words) < 2:
        return False
    if len(words) <= 8 and all(w[:1].isupper() or not w[:1].isalpha() for w in words):
        return True
    # Sentence-case titles ("Data retention", "Vector stores again"): a short line that starts
    # with a capital and ends on a word, not on punctuation or a connective, and is not a table
    # row (cells are joined with two spaces). A label only -- mistaking a line for a heading costs
    # a wrong section name on an excerpt, never a lost or reordered line.
    return (
        len(words) <= 6
        and len(text) <= 50
        and text[:1].isupper()
        and "  " not in text
        and words[-1].lower() not in _CONNECTIVES
    )


@dataclass(frozen=True)
class Passage:
    """A run of lines from one page, the unit that is ranked and returned."""

    page: int
    index: int  # position within the document, for a stable tie-break
    text: str
    section: str  # the nearest heading at or before it ("" if none seen yet)
    tokens: tuple[str, ...] = field(repr=False, default=())


def split_page(page: int, text: str, section: str, start_index: int) -> tuple[list[Passage], str]:
    """A page's passages, and the section heading in force at the end of it."""
    passages: list[Passage] = []
    group: list[str] = []
    size = 0
    index = start_index

    def flush() -> None:
        nonlocal group, size, index
        body = "\n".join(group).strip()
        group, size = [], 0
        if not body:
            return
        for piece in _bounded(body):
            passages.append(Passage(page, index, piece, section, tuple(tokens_of(piece))))
            index += 1

    for raw in text.split("\n"):
        line = raw.rstrip()
        if not line.strip():
            if size >= PASSAGE_TARGET // 2:
                flush()
            continue
        if is_heading(line):
            flush()
            section = line.strip()
        group.append(line)
        size += len(line) + 1
        if size >= PASSAGE_TARGET:
            flush()
    flush()
    return passages, section


def _bounded(body: str) -> list[str]:
    """``body`` cut into pieces of at most :data:`PASSAGE_MAX`, at whitespace where possible."""
    if len(body) <= PASSAGE_MAX:
        return [body]
    pieces: list[str] = []
    while len(body) > PASSAGE_MAX:
        cut = body.rfind("\n", 0, PASSAGE_MAX)
        if cut < PASSAGE_MAX // 2:
            cut = body.rfind(" ", 0, PASSAGE_MAX)
        if cut < PASSAGE_MAX // 2:
            cut = PASSAGE_MAX
        pieces.append(body[:cut].strip())
        body = body[cut:].strip()
    if body:
        pieces.append(body)
    return [p for p in pieces if p]


@dataclass(frozen=True)
class Hit:
    passage: Passage
    score: float


@dataclass
class Query:
    """A parsed query: its words, and the phrases the caller put in quotes."""

    terms: list[str]
    phrases: list[list[str]]

    @classmethod
    def parse(cls, text: str) -> Query:
        phrases = [tokens_of(m, keep_stop=True) for m in _QUOTED.findall(text)]
        plain = _QUOTED.sub(" ", text)
        terms = tokens_of(plain) or tokens_of(plain, keep_stop=True)
        for phrase in phrases:
            terms.extend(t for t in phrase if t not in _STOP)
        seen: dict[str, None] = {}
        for term in terms:
            seen.setdefault(term)
        return cls(list(seen), [p for p in phrases if p])

    def empty(self) -> bool:
        return not self.terms and not self.phrases


class PassageIndex:
    """BM25 over a document's passages, with coverage, phrase and heading signals."""

    def __init__(self, passages: list[Passage]) -> None:
        self.passages = passages
        self._df: Counter[str] = Counter()
        for passage in passages:
            self._df.update(set(passage.tokens))
        total = sum(len(p.tokens) for p in passages)
        self._avg = (total / len(passages)) if passages else 1.0
        self._heading_tokens = {p.index: set(tokens_of(p.section)) for p in passages}
        # The passage as a padded token stream, for phrase matching: built once, not per query.
        self._streams = {
            p.index: " " + " ".join(tokens_of(p.text, keep_stop=True)) + " " for p in passages
        }

    def _idf(self, term: str) -> float:
        n = len(self.passages)
        df = self._df.get(term, 0)
        return math.log(1.0 + (n - df + 0.5) / (df + 0.5))

    def score(self, passage: Passage, query: Query) -> float:
        counts = Counter(passage.tokens)
        length = max(1, len(passage.tokens))
        bm25 = 0.0
        matched = 0
        for term in query.terms:
            tf = counts.get(term, 0)
            if not tf:
                continue
            matched += 1
            bm25 += (
                self._idf(term) * (tf * (_K1 + 1)) / (tf + _K1 * (1 - _B + _B * length / self._avg))
            )
        phrase = 0.0
        stream = self._streams[passage.index]
        for words in query.phrases:
            if " " + " ".join(words) + " " in stream:
                phrase += 2.0 + 0.5 * len(words)
        if not query.terms and not phrase:
            return 0.0
        coverage = matched / len(query.terms) if query.terms else 1.0
        heading = sum(
            0.4 * self._idf(t) for t in query.terms if t in self._heading_tokens[passage.index]
        )
        if not matched and not phrase:
            return 0.0
        return round(bm25 * (0.4 + 0.6 * coverage) + phrase + heading, 4)

    def search(
        self,
        query: Query,
        *,
        first_page: int = 1,
        last_page: int | None = None,
        per_page: int = 2,
    ) -> list[Hit]:
        """Every passage that matches, best first, at most ``per_page`` from any one page.

        The order is total and deterministic: score (descending), then page, then position.
        """
        if query.empty():
            return []
        hits = [
            Hit(p, s)
            for p in self.passages
            if p.page >= first_page and (last_page is None or p.page <= last_page)
            for s in (self.score(p, query),)
            if s > 0.0
        ]
        hits.sort(key=lambda h: (-h.score, h.passage.page, h.passage.index))
        taken: Counter[int] = Counter()
        out: list[Hit] = []
        for hit in hits:
            if taken[hit.passage.page] >= per_page:
                continue
            taken[hit.passage.page] += 1
            out.append(hit)
        return out


def build_index(pages: dict[int, str]) -> PassageIndex:
    """The index of a whole document: ``pages`` maps page number to text, in any order."""
    passages: list[Passage] = []
    section = ""
    index = 0
    for number in sorted(pages):
        found, section = split_page(number, pages[number], section, index)
        passages.extend(found)
        index += len(found)
    return PassageIndex(passages)


def outline(pages: dict[int, str], limit: int = 25) -> list[tuple[int, str]]:
    """The first ``limit`` heading-shaped lines of the document as (page, text), in order."""
    found: list[tuple[int, str]] = []
    for number in sorted(pages):
        for line in pages[number].split("\n"):
            if is_heading(line):
                found.append((number, line.strip()[:_MAX_HEADING]))
                if len(found) >= limit:
                    return found
    return found


__all__ = [
    "PASSAGE_MAX",
    "PASSAGE_TARGET",
    "Hit",
    "Passage",
    "PassageIndex",
    "Query",
    "build_index",
    "is_heading",
    "outline",
    "split_page",
    "stem",
    "tokens_of",
]
