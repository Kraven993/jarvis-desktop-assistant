"""Turning "unread mail from my professor this week" into a Gmail search string.

Gmail already has a good search language and reimplementing it would be worse than
using it, so this builds Gmail's own syntax from typed fields rather than inventing a
parallel one. What it does *not* do is let a model hand over a raw query string
unexamined.

**Why filter a search query at all.** ``q`` cannot reach another API or another
mailbox -- it is a filter over the authenticated user's own mail, and the API layer
supplies the account. So the risk is not escalation; it is scope. Two operators are
refused:

* ``in:anywhere`` / ``is:spam`` / ``in:trash`` -- these reach into spam and deleted
  mail, which is exactly where the hostile and the discarded live, and no question in
  scope needs them. The API also passes ``includeSpamTrash=False``, so this is the
  second of two locks.
* ``rfc822msgid:`` and ``has:userlabels`` are allowed; nothing here needs blocking for
  its own sake.

Everything else Gmail understands is passed through. A model that writes
``from:prof@x.edu is:unread newer_than:7d`` gets exactly that, which is the point.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

log = logging.getLogger("jarvis.google.gmail.query")

#: Operators that would widen a search into spam or deleted mail. Refused rather than
#: silently dropped, so a caller learns its query was not run as written.
FORBIDDEN_OPERATORS = ("in:anywhere", "in:spam", "in:trash", "is:spam", "label:spam", "label:trash")

#: A hard ceiling on query length. Gmail's own limit is generous; a query longer than
#: this is a model looping, not a search.
MAX_QUERY_CHARS = 500

_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]")


class InvalidQuery(ValueError):
    """The search could not be run as written."""


@dataclass(frozen=True)
class SearchTerms:
    """A search expressed in fields, which the model fills in rather than a raw string.

    Every field is optional and they combine with AND, which is Gmail's own default.
    ``raw`` is the escape hatch for an operator not represented here; it goes through
    the same validation as everything else.
    """

    text: str | None = None
    sender: str | None = None
    recipient: str | None = None
    subject: str | None = None
    label: str | None = None
    unread_only: bool = False
    has_attachment: bool = False
    newer_than_days: int | None = None
    older_than_days: int | None = None
    raw: str | None = None

    def build(self) -> str:
        """Render Gmail search syntax. Raises :class:`InvalidQuery` if it cannot."""
        parts: list[str] = []
        if self.sender:
            parts.append(f"from:({_quote(self.sender)})")
        if self.recipient:
            parts.append(f"to:({_quote(self.recipient)})")
        if self.subject:
            parts.append(f"subject:({_quote(self.subject)})")
        if self.label:
            parts.append(f"label:{_quote(self.label)}")
        if self.unread_only:
            parts.append("is:unread")
        if self.has_attachment:
            parts.append("has:attachment")
        if self.newer_than_days:
            parts.append(f"newer_than:{int(self.newer_than_days)}d")
        if self.older_than_days:
            parts.append(f"older_than:{int(self.older_than_days)}d")
        if self.text:
            parts.append(_quote(self.text))
        if self.raw:
            parts.append(self.raw.strip())
        return validate(" ".join(p for p in parts if p))


def _quote(value: str) -> str:
    """Make a user-supplied fragment safe to drop into a query.

    Quotes are stripped rather than escaped: Gmail has no escape syntax inside a quoted
    phrase, so a stray quote would unbalance the query and silently change what was
    searched for. Control characters go for the same reason.
    """
    cleaned = _CONTROL_RE.sub(" ", value).replace('"', " ").strip()
    if not cleaned:
        return ""
    return f'"{cleaned}"' if " " in cleaned else cleaned


def validate(query: str) -> str:
    """Check a finished query. Returns it unchanged, or raises.

    Applied to hand-written queries as well as built ones, so the CLI and the tools get
    the same guarantees.
    """
    cleaned = _CONTROL_RE.sub(" ", query or "").strip()
    if len(cleaned) > MAX_QUERY_CHARS:
        raise InvalidQuery(
            f"that search is too long ({len(cleaned)} characters, limit {MAX_QUERY_CHARS})."
        )
    lowered = cleaned.lower()
    for operator in FORBIDDEN_OPERATORS:
        if operator in lowered:
            raise InvalidQuery(
                f"'{operator}' is not available: JARVIS does not read spam or deleted "
                "mail. Remove it and search again."
            )
    return cleaned


#: Ready-made searches for the questions that come up constantly. Named so a tool can
#: offer them without the model having to know any syntax at all.
PRESETS: dict[str, SearchTerms] = {
    "unread": SearchTerms(unread_only=True),
    "today": SearchTerms(newer_than_days=1),
    "this_week": SearchTerms(newer_than_days=7),
    "unread_this_week": SearchTerms(unread_only=True, newer_than_days=7),
    "with_attachments": SearchTerms(has_attachment=True, newer_than_days=30),
}
