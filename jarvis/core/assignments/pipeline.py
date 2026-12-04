"""The assignment workflow: one continuous run for "prepare my assignment" and "execute the plan".

Before this, the two commands took different roads -- one asked a model for a plan, the other let
the general planner invent one -- and both produced long, generic plans (outline, research notes,
draft, format, proofread, "print the A4 sheets"), each step a few model calls, each intermediate
file a separate yes, a final summary nobody read, and no way to resume. The live run of 2026-11-20
took 14 model calls, 8 tool calls and 4 approvals in 352 s, and a network blip at step 7 lost it.

Now both commands run the same stages:

    resolve -> (analyse the brief || read the sources, page by page) -> judge the sources
            -> draft each requirement as a bounded, checked section
            -> assemble ONE assignment.md and write it once -> verify (deterministic) -> report

A whole assignment in one model response does not fit: the provider's output limit (1536 tokens
by default) cuts it off, and a truncated draft looks like a finished one. Sections are small,
each is checked before it is kept, and each is checkpointed the moment it passes.

What lives here:

* :class:`WorkspaceFileGrant` -- the narrow, temporary yes for creating a *new* file inside this
  assignment's own folder while the preparation the user asked for runs. Nothing else is covered.
* :class:`Checkpoints` -- how far an unfinished preparation got (requirements, source report,
  accepted sections, and every page read, by file hash), so the same command resumes at the first
  unread page or unfinished section; deleted when the preparation completes.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from jarvis.core.permissions.risk import ActionRequest, RiskLevel

log = logging.getLogger("jarvis.assignments.pipeline")

#: The one deliverable file the drafting step writes, inside the assignment's folder.
DRAFT_NAME = "assignment.md"

#: The stage a checkpoint records: requirements analysed and sources read and judged. Accepted
#: sections are added to the same state as they pass; the checkpoint is cleared once the
#: assembled file is written.
STAGE_SOURCED = "sourced"


def next_draft_path(settings: Any, work_dir: str) -> str:
    """The first free ``assignment.md``, ``assignment-2.md``, ... in ``work_dir``. A second run
    writes a new file beside the first rather than ever overwriting it."""
    from jarvis.tools.fs_sandbox import Sandbox, SandboxError

    stem, suffix = DRAFT_NAME.rsplit(".", 1)
    try:
        sandbox = Sandbox.from_settings(settings)
    except (SandboxError, OSError):  # pragma: no cover
        return f"{work_dir}/{DRAFT_NAME}"
    for n in range(1, 100):
        name = DRAFT_NAME if n == 1 else f"{stem}-{n}.{suffix}"
        candidate = f"{work_dir}/{name}"
        try:
            if not sandbox.resolve(candidate).path.exists():
                return candidate
        except SandboxError:
            return candidate
    return f"{work_dir}/{stem}-{int(time.time())}.{suffix}"


@dataclass
class WorkspaceFileGrant:
    """Create NEW files inside one assignment folder, for one session, while one run lasts.

    Covers exactly: ``create_file`` (never edit, move, delete or a command), in this session, at
    CONFIRM level (never FORBIDDEN), at a path that resolves inside ``workspace`` and does not
    exist yet. ``create_file`` already refuses to overwrite; this refuses to cover it too.
    """

    settings: Any
    workspace: str  # sandbox label path, e.g. documents/jarvis-assignments/<slug>
    session_id: str
    title: str
    approver: str = "grant:assignment-workspace"
    reason: str = field(init=False, default="")
    _root: Path | None = field(init=False, default=None, repr=False)

    def __post_init__(self) -> None:
        self.reason = (
            f"a new file in {self.workspace}/, part of preparing \"{self.title}\" as the user "
            "asked (creating files there needs no separate yes)"
        )
        from jarvis.tools.fs_sandbox import Sandbox, SandboxError

        try:
            sandbox = Sandbox.from_settings(self.settings)
            label, _, rest = self.workspace.partition("/")
            root = sandbox.root_for(label)
            self._root = (root / rest).resolve() if root is not None else None
        except (SandboxError, OSError):  # pragma: no cover - a broken sandbox config
            self._root = None

    def covers(self, request: ActionRequest) -> bool:
        if (
            self._root is None
            or request.tool != "create_file"
            or request.session_id != self.session_id
            or request.risk >= RiskLevel.FORBIDDEN
        ):
            return False
        from jarvis.tools.fs_sandbox import Sandbox, SandboxError

        raw = request.arguments.get("path")
        if not isinstance(raw, str):
            return False
        try:
            resolved = Sandbox.from_settings(self.settings).resolve(raw)
        except SandboxError:
            return False
        target = resolved.path
        try:
            target.relative_to(self._root)
        except ValueError:
            return False
        return not target.exists()


class Checkpoints:
    """How far an unfinished preparation got, one row per assignment. Never raises."""

    def __init__(self, store: Any = None) -> None:
        self._store = store
        self._mem: dict[str, tuple[str, dict[str, Any]]] = {}
        self._pages: dict[str, dict[int, dict[str, Any]]] = {}

    def load(self, key: str) -> tuple[str, dict[str, Any]] | None:
        if self._store is None:
            return self._mem.get(key)
        try:
            rows = self._store.query(
                "SELECT stage, state FROM assignment_workflows WHERE assignment_key = ?", (key,)
            )
        except Exception:  # pragma: no cover - a missing table on a very old database
            log.warning("could not read the workflow checkpoint", exc_info=True)
            return None
        if not rows:
            return None
        try:
            return str(rows[0]["stage"]), json.loads(rows[0]["state"] or "{}")
        except ValueError:
            return None

    def save(self, key: str, stage: str, state: dict[str, Any]) -> None:
        if self._store is None:
            self._mem[key] = (stage, state)
            return
        try:
            self._store.execute(
                "INSERT INTO assignment_workflows (assignment_key, stage, state, updated_at) "
                "VALUES (?, ?, ?, ?) ON CONFLICT(assignment_key) DO UPDATE SET "
                "stage = excluded.stage, state = excluded.state, updated_at = excluded.updated_at",
                (key, stage, json.dumps(state), time.time()),
            )
        except Exception:  # pragma: no cover
            log.warning("could not save the workflow checkpoint", exc_info=True)

    def clear(self, key: str) -> None:
        if self._store is None:
            self._mem.pop(key, None)
            return
        try:
            self._store.execute("DELETE FROM assignment_workflows WHERE assignment_key = ?", (key,))
        except Exception:  # pragma: no cover
            log.warning("could not clear the workflow checkpoint", exc_info=True)

    # --- page-level extraction state, by file hash ---------------------------------------

    def load_pages(self, sha256: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """``(meta, pages)`` saved for this file: meta holds page_count/method/engine; each page
        its number, status, method, flags and text. Empty when nothing is saved."""
        rows: list[Any]
        if self._store is None:
            rows = list(self._pages.get(sha256, {}).values())
        else:
            try:
                rows = self._store.query(
                    "SELECT page, status, method, flags, text FROM document_pages "
                    "WHERE sha256 = ? ORDER BY page",
                    (sha256,),
                )
            except Exception:  # pragma: no cover
                log.warning("could not read saved pages", exc_info=True)
                return {}, []
        meta: dict[str, Any] = {}
        pages: list[dict[str, Any]] = []
        for row in rows:
            entry = dict(row) if not isinstance(row, dict) else row
            if int(entry["page"]) == 0:
                try:
                    meta = json.loads(entry["text"] or "{}")
                except ValueError:
                    meta = {}
                continue
            try:
                entry["flags"] = json.loads(entry.get("flags") or "[]")
            except ValueError:
                entry["flags"] = []
            pages.append(entry)
        return meta, pages

    def save_pages(self, sha256: str, meta: dict[str, Any], pages: list[dict[str, Any]]) -> None:
        """Replace what is saved for this file. Page 0 carries ``meta``."""
        now = time.time()
        rows = [(sha256, 0, "meta", "", "[]", json.dumps(meta), now)] + [
            (
                sha256,
                int(p["page"]),
                str(p["status"]),
                str(p.get("method", "")),
                json.dumps(list(p.get("flags", []))),
                str(p.get("text", "")),
                now,
            )
            for p in pages
        ]
        if self._store is None:
            self._pages[sha256] = {
                r[1]: {"page": r[1], "status": r[2], "method": r[3], "flags": r[4], "text": r[5]}
                for r in rows
            }
            return
        try:
            self._store.execute("DELETE FROM document_pages WHERE sha256 = ?", (sha256,))
            for row in rows:
                self._store.execute(
                    "INSERT INTO document_pages (sha256, page, status, method, flags, text, "
                    "updated_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                    row,
                )
        except Exception:  # pragma: no cover
            log.warning("could not save page-level extraction state", exc_info=True)

    def clear_pages(self, hashes: list[str]) -> None:
        for sha256 in hashes:
            if self._store is None:
                self._pages.pop(sha256, None)
                continue
            try:
                self._store.execute("DELETE FROM document_pages WHERE sha256 = ?", (sha256,))
            except Exception:  # pragma: no cover
                log.warning("could not clear saved pages", exc_info=True)


__all__ = [
    "DRAFT_NAME",
    "STAGE_SOURCED",
    "Checkpoints",
    "WorkspaceFileGrant",
    "next_draft_path",
]
