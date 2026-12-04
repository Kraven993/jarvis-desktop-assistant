"""Turning "the PDF I uploaded last week" into a Drive search string.

Drive's ``q`` language is genuinely expressive and reimplementing it would be worse than
using it, so this builds Drive's own syntax from typed fields. Unlike Gmail's, Drive's
query language has real syntax -- balanced quotes, ``and``/``or``, parenthesised
clauses -- and a stray quote in a filename fragment does not fail loudly; it changes
what was searched for. So every user-supplied fragment is escaped rather than
interpolated.

**The trap worth knowing about**: ``files.list`` returns trashed files *by default*.
Google's own documentation says so, and the effect is that "find my notes" cheerfully
returns the copy the user deleted last month. So ``trashed = false`` is added to every
query unless a caller explicitly asks otherwise -- it is not something the model can
forget.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from jarvis.google.drive.models import FOLDER_MIME

#: A hard ceiling on query length. Drive's own limit is generous; longer than this is a
#: model looping rather than a search.
MAX_QUERY_CHARS = 800

_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]")


class InvalidQuery(ValueError):
    """The search could not be run as written."""


def escape(value: str) -> str:
    """Make a fragment safe inside a single-quoted Drive query literal.

    Drive uses single quotes for string literals and backslash escaping inside them.
    Escaping the backslash first matters: doing it second would double-escape the
    backslashes this function itself introduces.
    """
    cleaned = _CONTROL_RE.sub(" ", value).strip()
    return cleaned.replace("\\", "\\\\").replace("'", "\\'")


@dataclass(frozen=True)
class FileQuery:
    """A Drive search expressed in fields rather than a raw string."""

    name_contains: str | None = None
    full_text: str | None = None
    mime_type: str | None = None
    parent_folder_id: str | None = None
    folders_only: bool = False
    files_only: bool = False
    starred_only: bool = False
    include_trashed: bool = False
    modified_after: str | None = None  # RFC 3339
    #: An extra clause for something not represented above. Validated like the rest.
    raw: str | None = None

    def build(self) -> str:
        """Render Drive query syntax. Raises :class:`InvalidQuery` if it cannot."""
        clauses: list[str] = []

        if not self.include_trashed:
            # Not optional in practice: Drive returns deleted files unless told not to,
            # and "find my notes" returning last month's deleted copy is a wrong answer
            # that looks right.
            clauses.append("trashed = false")

        if self.name_contains:
            clauses.append(f"name contains '{escape(self.name_contains)}'")
        if self.full_text:
            clauses.append(f"fullText contains '{escape(self.full_text)}'")
        if self.mime_type:
            clauses.append(f"mimeType = '{escape(self.mime_type)}'")
        if self.folders_only:
            clauses.append(f"mimeType = '{FOLDER_MIME}'")
        elif self.files_only:
            clauses.append(f"mimeType != '{FOLDER_MIME}'")
        if self.parent_folder_id:
            clauses.append(f"'{escape(self.parent_folder_id)}' in parents")
        if self.starred_only:
            clauses.append("starred = true")
        if self.modified_after:
            clauses.append(f"modifiedTime > '{escape(self.modified_after)}'")
        if self.raw:
            clauses.append(f"({self.raw.strip()})")

        return validate(" and ".join(clauses))


def validate(query: str) -> str:
    """Check a finished query. Returns it unchanged, or raises."""
    cleaned = _CONTROL_RE.sub(" ", query or "").strip()
    if len(cleaned) > MAX_QUERY_CHARS:
        raise InvalidQuery(
            f"that search is too long ({len(cleaned)} characters, limit {MAX_QUERY_CHARS})."
        )
    # Count only *unescaped* quotes. Counting all of them would reject every correctly
    # escaped apostrophe: "Bob's notes" becomes a clause containing three quote
    # characters -- the two delimiters plus one escaped -- and a naive parity check
    # calls that unbalanced. Apostrophes in filenames are common enough that this would
    # have broken ordinary searches while looking like a security check doing its job.
    unescaped = 0
    index = 0
    while index < len(cleaned):
        char = cleaned[index]
        if char == "\\":
            index += 2  # skip whatever was escaped, including a backslash
            continue
        if char == "'":
            unescaped += 1
        index += 1
    if unescaped % 2 != 0:
        # An unbalanced quote does not make Drive fail; it makes it search for something
        # else. Refusing is the only way the caller finds out.
        raise InvalidQuery("that search has an unbalanced quote and would not mean what it says.")
    return cleaned


def name_search(text: str, *, include_trashed: bool = False) -> str:
    """"Find my quantum computing notes" -- name first, then contents.

    Drive's ``fullText`` also matches the name, but a file *called* what you asked for
    is a better hit than one that mentions it in passing, and combining both with ``or``
    lets Drive return the union while the service orders by relevance-ish recency.
    """
    escaped = escape(text)
    parts = [f"(name contains '{escaped}' or fullText contains '{escaped}')"]
    if not include_trashed:
        parts.append("trashed = false")
    return validate(" and ".join(parts))
