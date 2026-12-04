"""The memory interface the rest of the system codes against.

Nothing outside ``jarvis.memory`` should import ``MemoryStore`` or write SQL. The
agent depends on ``Memory``, so Phase 2 can put a vector index behind ``search_facts``
and ``search_turns`` without a single caller changing.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass(frozen=True)
class Turn:
    """One message in a conversation, as persisted."""

    id: int
    session_id: str
    role: str  # "user" | "assistant" | "tool" | "system"
    content: str
    created_at: float
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Fact:
    """One durable thing JARVIS knows about you.

    Keyed, so learning the same thing twice updates rather than duplicates. The key is
    a short slug ("preferred_editor"); the value is prose.
    """

    key: str
    value: str
    category: str
    source: str
    created_at: float
    updated_at: float


class Memory(Protocol):
    """Persistence for conversations and durable facts."""

    # --- episodic ----------------------------------------------------------

    def start_session(self, session_id: str, label: str | None = None) -> None: ...

    def end_session(self, session_id: str) -> None: ...

    def add_turn(
        self, session_id: str, role: str, content: str, meta: dict[str, Any] | None = None
    ) -> Turn: ...

    def recent_turns(self, session_id: str, limit: int = 20) -> list[Turn]: ...

    def search_turns(self, query: str, limit: int = 5) -> list[Turn]: ...

    # --- semantic ----------------------------------------------------------

    def remember_fact(
        self, key: str, value: str, category: str = "general", source: str = "user"
    ) -> Fact: ...

    def forget_fact(self, key: str) -> bool: ...

    def get_fact(self, key: str) -> Fact | None: ...

    def search_facts(self, query: str, limit: int = 10) -> list[Fact]: ...

    def all_facts(self, limit: int = 100) -> list[Fact]: ...
