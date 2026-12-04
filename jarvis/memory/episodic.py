"""Sessions and turns: what was said, when, in which conversation."""

from __future__ import annotations

import json
import sqlite3
import time
from typing import Any

from jarvis.memory.protocol import Turn
from jarvis.memory.store import MemoryStore


class EpisodicMemory:
    """Conversation history, persisted per session."""

    def __init__(self, store: MemoryStore) -> None:
        self._store = store

    def start_session(self, session_id: str, label: str | None = None) -> None:
        """Record a new session. Re-starting an existing id is a no-op, not an error --
        resuming a session after a crash should not require special handling."""
        self._store.execute(
            "INSERT OR IGNORE INTO sessions (id, started_at, label) VALUES (?, ?, ?)",
            (session_id, time.time(), label),
        )

    def end_session(self, session_id: str) -> None:
        self._store.execute(
            "UPDATE sessions SET ended_at = ? WHERE id = ? AND ended_at IS NULL",
            (time.time(), session_id),
        )

    def add_turn(
        self, session_id: str, role: str, content: str, meta: dict[str, Any] | None = None
    ) -> Turn:
        now = time.time()
        cursor = self._store.execute(
            "INSERT INTO turns (session_id, role, content, created_at, meta) "
            "VALUES (?, ?, ?, ?, ?)",
            (session_id, role, content, now, json.dumps(meta) if meta else None),
        )
        return Turn(
            id=int(cursor.lastrowid or 0),
            session_id=session_id,
            role=role,
            content=content,
            created_at=now,
            meta=meta or {},
        )

    def recent_turns(self, session_id: str, limit: int = 20) -> list[Turn]:
        """The last ``limit`` turns of a session, oldest first.

        Oldest-first because that is the order a prompt needs them in; reversing at
        every call site is how off-by-one conversation bugs happen.
        """
        rows = self._store.query(
            "SELECT * FROM turns WHERE session_id = ? ORDER BY id DESC LIMIT ?",
            (session_id, limit),
        )
        return [_row_to_turn(row) for row in reversed(rows)]

    def search_turns(self, query: str, limit: int = 5) -> list[Turn]:
        """Substring search across all sessions, most recent first.

        Phase 1 only. This finds "assignment" in "the assignment is due"; it does not
        find it in "the coursework is due". Phase 2 replaces the WHERE clause with a
        vector search behind the same signature.
        """
        term = query.strip()
        if not term:
            return []
        rows = self._store.query(
            "SELECT * FROM turns WHERE content LIKE ? ORDER BY id DESC LIMIT ?",
            (f"%{term}%", limit),
        )
        return [_row_to_turn(row) for row in rows]

    def session_turn_count(self, session_id: str) -> int:
        rows = self._store.query(
            "SELECT COUNT(*) AS n FROM turns WHERE session_id = ?", (session_id,)
        )
        return int(rows[0]["n"]) if rows else 0


def _row_to_turn(row: sqlite3.Row) -> Turn:
    return Turn(
        id=int(row["id"]),
        session_id=str(row["session_id"]),
        role=str(row["role"]),
        content=str(row["content"]),
        created_at=float(row["created_at"]),
        meta=json.loads(row["meta"]) if row["meta"] else {},
    )
