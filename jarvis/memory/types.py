"""The shape of a long-term memory.

A memory is a *useful durable fact*, not a transcript line. "The user prefers concise
answers" is a memory; "user said 'yeah sure' on the 6th" is not. The type says what
kind of durable fact it is; the confidence says how much authority it carries; the
source says where it came from. Retrieval and conflict handling both lean on these.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from enum import StrEnum
from typing import Any


class MemoryType(StrEnum):
    """What kind of durable fact this is.

    ``instruction`` is the only type the persona is told it may act on directly (it is
    a standing request like "answers in SI units"); the rest are background context.
    """

    PREFERENCE = "preference"        # "prefers Python", "likes concise replies"
    PERSONAL_FACT = "personal_fact"  # "lives in Chennai", "studies physics"
    INSTRUCTION = "instruction"      # "physics answers in SI units", "always be brief"
    PROJECT = "project"              # "the JARVIS project is at C:/Users/.../Jarvis"
    ROUTINE = "routine"              # "works on assignments in the evening"
    RELATIONSHIP = "relationship"    # "physics teacher is Mr Rao"
    NOTE = "note"                    # explicitly asked to remember, fits nothing else

    @classmethod
    def coerce(cls, value: object) -> MemoryType:
        """Best-effort parse; anything unrecognised becomes NOTE rather than raising."""
        if isinstance(value, cls):
            return value
        try:
            return cls(str(value).strip().lower())
        except ValueError:
            return cls.NOTE


class Confidence(StrEnum):
    """How much authority a memory carries.

    HIGH   -- the user explicitly asked for it to be remembered.
    MEDIUM -- a clearly, durably stated preference or fact.
    LOW    -- the model's inference. Stored only cautiously, retrieved only on a strong
              match, never allowed to read as an established fact.
    """

    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"

    @property
    def rank(self) -> int:
        return {"low": 0, "medium": 1, "high": 2}[self.value]

    @classmethod
    def coerce(cls, value: object) -> Confidence:
        if isinstance(value, cls):
            return value
        try:
            return cls(str(value).strip().lower())
        except ValueError:
            return cls.MEDIUM


class MemorySource(StrEnum):
    EXPLICIT_REQUEST = "explicit_request"  # "remember that ..."
    AUTO_EXTRACTED = "auto_extracted"      # picked up from ordinary conversation
    IMPORTED = "imported"                  # carried over from the Phase-1 facts table

    @classmethod
    def coerce(cls, value: object) -> MemorySource:
        if isinstance(value, cls):
            return value
        try:
            return cls(str(value).strip().lower())
        except ValueError:
            return cls.AUTO_EXTRACTED


class MemoryOrigin(StrEnum):
    """Who authored the words in this memory. The authority field (Phase 8D).

    :class:`MemorySource` says *how* a memory came to be stored; this says *whose
    words they are*, which is the only question that can safely decide whether a
    memory carries standing authority. They are kept apart deliberately: the old
    `EXPLICIT_REQUEST` source was set by a tool on the theory that "the tool was
    called, therefore the user asked" -- but the model chooses when to call a tool and
    what text to put in it, so that was the model attesting to its own trustworthiness.

    ``USER`` is established by deterministic code reading the user's own utterance --
    never by a caller passing a flag, and never by a tool argument. Everything a model
    composes is ``MODEL``, whatever it says about itself.
    """

    USER = "user"          # the user's own words, recognised by rule from their utterance
    MODEL = "model"        # the model composed it -- the fail-closed default
    EXTERNAL = "external"  # derived from tool output, a page, a brief, a file, an email
    SYSTEM = "system"      # JARVIS itself: imports, migrations, internal bookkeeping

    @classmethod
    def coerce(cls, value: object) -> MemoryOrigin:
        """Anything unrecognised, absent or malformed becomes MODEL.

        Fail-closed by construction: a missing, tampered or forward-dated provenance
        value reads as "the model wrote this", which grants nothing.
        """
        if isinstance(value, cls):
            return value
        try:
            return cls(str(value).strip().lower())
        except (ValueError, AttributeError, TypeError):
            return cls.MODEL


#: Content bounds. A memory is a sentence, not a document.
MIN_CONTENT_CHARS = 3
MAX_CONTENT_CHARS = 600

#: Importance is a 1-5 dial; 3 is "ordinary useful fact".
MIN_IMPORTANCE = 1
MAX_IMPORTANCE = 5
DEFAULT_IMPORTANCE = 3


@dataclass(frozen=True)
class MemoryRecord:
    """One row of the ``memories`` table, as the rest of the system sees it."""

    id: str
    content: str
    type: MemoryType
    confidence: Confidence
    importance: int
    source: MemorySource
    session_id: str | None
    key: str | None
    tags: list[str]
    active: bool
    superseded_by: str | None
    created_at: float
    updated_at: float
    last_used_at: float | None
    use_count: int
    #: Who authored these words (Phase 8D). Last, and defaulted, so that constructing a
    #: record without mentioning provenance yields the unprivileged answer instead of
    #: an error -- the same reason `MemoryOrigin.coerce` resolves the unknown to MODEL.
    origin: MemoryOrigin = MemoryOrigin.MODEL

    @property
    def is_standing_instruction(self) -> bool:
        """Whether this memory carries standing-directive authority.

        The one place that question is answered, and it is answered from persisted
        provenance rather than from the type alone. A row typed ``instruction`` whose
        words the model composed -- or whose provenance is missing, migrated or
        tampered with -- is ordinary background context, because `MemoryOrigin.coerce`
        resolves all of those to MODEL.
        """
        return self.type is MemoryType.INSTRUCTION and self.origin is MemoryOrigin.USER

    def summary(self) -> str:
        """A one-line rendering for the prompt's memory block."""
        return self.content.strip()

    @classmethod
    def from_row(cls, row: Any) -> MemoryRecord:
        return cls(
            id=str(row["id"]),
            content=str(row["content"]),
            type=MemoryType.coerce(row["type"]),
            confidence=Confidence.coerce(row["confidence"]),
            importance=clamp_importance(row["importance"]),
            source=MemorySource.coerce(row["source"]),
            origin=MemoryOrigin.coerce(_column(row, "origin")),
            session_id=row["session_id"],
            key=row["key"],
            tags=_load_tags(row["tags"]),
            active=bool(row["active"]),
            superseded_by=row["superseded_by"],
            created_at=float(row["created_at"]),
            updated_at=float(row["updated_at"]),
            last_used_at=float(row["last_used_at"]) if row["last_used_at"] is not None else None,
            use_count=int(row["use_count"]),
        )


@dataclass(frozen=True)
class RememberedContext:
    """One remembered line handed to a domain layer, with its provenance intact.

    Phase 8D's assignment path originally passed `list[str]`, which dropped the origin
    at the boundary -- so model-composed text arrived somewhere that labelled it as the
    user's own preferences. The provenance is the whole point of the phase, so it
    travels with the content rather than being re-derived (or assumed) downstream.
    """

    content: str
    origin: MemoryOrigin
    type: MemoryType

    @property
    def from_user(self) -> bool:
        """Whether the user authored these words. The only question a caller should ask."""
        return self.origin is MemoryOrigin.USER

    @property
    def is_standing_instruction(self) -> bool:
        return self.type is MemoryType.INSTRUCTION and self.from_user


def _column(row: Any, name: str) -> object:
    """One column, or None when this row does not carry it.

    A row read before migration 10 has no ``origin``; `MemoryOrigin.coerce(None)` is
    MODEL, so an old row is unprivileged rather than an error.
    """
    try:
        return row[name]
    except (IndexError, KeyError):
        return None


def _load_tags(raw: object) -> list[str]:
    if not raw:
        return []
    try:
        parsed = json.loads(str(raw))
    except (ValueError, TypeError):
        return []
    return [str(tag) for tag in parsed] if isinstance(parsed, list) else []


def clamp_importance(value: object) -> int:
    try:
        n = int(str(value).strip())
    except (TypeError, ValueError):
        return DEFAULT_IMPORTANCE
    return max(MIN_IMPORTANCE, min(MAX_IMPORTANCE, n))
