"""The record of what JARVIS did, and what it was allowed to do.

Separate from application logging on purpose. Log files are prose, they rotate away,
and nobody queries them. Audit records are structured, append-only, and exist to answer
questions months later: what did it run last Tuesday, what did I approve, what got
refused. When this thing can control a laptop, that record is the difference between
trusting it and guessing.

Written twice, deliberately:
  * to the ``audit`` table, so it can be joined against the conversation that caused it;
  * to ``~/.jarvis/audit.jsonl``, so it survives a corrupted database and can be read
    with nothing but a text editor.

Neither write is allowed to break a turn. Losing an audit line is bad; crashing the
assistant because a disk is full is worse, and the failure is logged either way.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

from jarvis.memory.store import MemoryStore

log = logging.getLogger("jarvis.audit")


class AuditLog:
    """Append-only action record."""

    def __init__(self, store: MemoryStore | None = None, jsonl_path: Path | None = None) -> None:
        self._store = store
        self._jsonl_path = jsonl_path

    def record(
        self,
        *,
        action: str,
        actor: str = "agent",
        target: str | None = None,
        risk: str | None = None,
        allowed: bool | None = None,
        ok: bool | None = None,
        session_id: str | None = None,
        detail: dict[str, Any] | None = None,
    ) -> None:
        """Append one entry.

        ``action`` is the verb ("tool_call", "permission_decision", "session_start").
        ``target`` is what it acted on. ``detail`` is anything else worth keeping.
        """
        record: dict[str, Any] = {
            "ts": time.time(),
            "session_id": session_id,
            "actor": actor,
            "action": action,
            "target": target,
            "risk": risk,
            "allowed": allowed,
            "ok": ok,
            "detail": detail,
        }

        if self._store is not None:
            try:
                self._store.append_audit(record)
            except Exception:
                log.exception("could not write audit record to the database: %s", action)

        if self._jsonl_path is not None:
            try:
                self._jsonl_path.parent.mkdir(parents=True, exist_ok=True)
                with self._jsonl_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(record, default=str) + "\n")
            except OSError:
                log.exception("could not write audit record to %s", self._jsonl_path)

    def recent(self, limit: int = 50) -> list[dict[str, Any]]:
        """Most recent entries, newest first. Empty when there is no database."""
        if self._store is None:
            return []
        return [dict(row) for row in self._store.recent_audit(limit)]
