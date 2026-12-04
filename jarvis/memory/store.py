"""The SQLite database behind every kind of memory.

One file, ``~/.jarvis/jarvis.db``, holds sessions, turns, facts and the audit log.
Splitting "short term" and "long term" into separate stores was tempting and would
have been a mistake: they are different *access patterns* over the same conversation
history, not different storage systems, and giving them separate schemas guarantees
the schemas drift.

Schema changes go in ``_MIGRATIONS`` and are applied in order against
``PRAGMA user_version``. Never edit a migration that has shipped; add another.

Concurrency: one connection, ``check_same_thread=False``, guarded by a lock. Calls
arrive from asyncio worker threads (``asyncio.to_thread``), and SQLite's own
serialisation is not enough to protect a shared cursor.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from jarvis.runtime.errors import MemoryStoreError

log = logging.getLogger("jarvis.memory.store")

# Each entry is (version, list of statements). Applied in one transaction per version.
_MIGRATIONS: list[tuple[int, list[str]]] = [
    (
        1,
        [
            """
            CREATE TABLE sessions (
                id         TEXT PRIMARY KEY,
                started_at REAL NOT NULL,
                ended_at   REAL,
                label      TEXT
            )
            """,
            """
            CREATE TABLE turns (
                id         INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                role       TEXT NOT NULL,
                content    TEXT NOT NULL,
                created_at REAL NOT NULL,
                meta       TEXT
            )
            """,
            "CREATE INDEX idx_turns_session ON turns (session_id, id)",
            "CREATE INDEX idx_turns_created ON turns (created_at DESC)",
            """
            CREATE TABLE facts (
                id         INTEGER PRIMARY KEY AUTOINCREMENT,
                key        TEXT NOT NULL UNIQUE,
                value      TEXT NOT NULL,
                category   TEXT NOT NULL DEFAULT 'general',
                source     TEXT NOT NULL DEFAULT 'user',
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL
            )
            """,
            "CREATE INDEX idx_facts_updated ON facts (updated_at DESC)",
            """
            CREATE TABLE audit (
                id         INTEGER PRIMARY KEY AUTOINCREMENT,
                ts         REAL NOT NULL,
                session_id TEXT,
                actor      TEXT NOT NULL,
                action     TEXT NOT NULL,
                target     TEXT,
                risk       TEXT,
                allowed    INTEGER,
                ok         INTEGER,
                detail     TEXT
            )
            """,
            "CREATE INDEX idx_audit_ts ON audit (ts DESC)",
        ],
    ),
    (
        2,
        [
            # The rich long-term memory store (Phase 2C). One row per durable thing
            # JARVIS knows. `key` is a nullable compatibility slug for the Phase-1
            # keyed-fact API; content-addressed memories leave it NULL (many NULLs are
            # allowed under a UNIQUE index, one non-NULL each).
            """
            CREATE TABLE memories (
                id            TEXT PRIMARY KEY,
                content       TEXT NOT NULL,
                type          TEXT NOT NULL DEFAULT 'note',
                confidence    TEXT NOT NULL DEFAULT 'medium',
                importance    INTEGER NOT NULL DEFAULT 3,
                source        TEXT NOT NULL DEFAULT 'explicit_request',
                session_id    TEXT,
                key           TEXT UNIQUE,
                tags          TEXT NOT NULL DEFAULT '[]',
                active        INTEGER NOT NULL DEFAULT 1,
                superseded_by TEXT,
                created_at    REAL NOT NULL,
                updated_at    REAL NOT NULL,
                last_used_at  REAL,
                use_count     INTEGER NOT NULL DEFAULT 0
            )
            """,
            "CREATE INDEX idx_memories_active ON memories (active, updated_at DESC)",
            "CREATE INDEX idx_memories_type ON memories (active, type)",
            # Vectors live in their own table so a memory can exist before it is
            # embedded (embedding is best-effort) and so re-embedding with a new
            # provider is a single delete-and-insert.
            """
            CREATE TABLE memory_embeddings (
                memory_id  TEXT PRIMARY KEY REFERENCES memories(id) ON DELETE CASCADE,
                provider   TEXT NOT NULL,
                dim        INTEGER NOT NULL,
                vector     BLOB NOT NULL,
                updated_at REAL NOT NULL
            )
            """,
            # Append-only provenance. "Why do you remember that?" / "when did I tell
            # you?" are answered from here without exposing the row itself.
            """
            CREATE TABLE memory_events (
                id        INTEGER PRIMARY KEY AUTOINCREMENT,
                memory_id TEXT NOT NULL,
                ts        REAL NOT NULL,
                event     TEXT NOT NULL,
                detail    TEXT
            )
            """,
            "CREATE INDEX idx_memory_events_mem ON memory_events (memory_id, ts)",
            # Carry every Phase-1 keyed fact into the new store so nothing already
            # remembered disappears. `facts` is left intact but is no longer written.
            """
            INSERT INTO memories
                (id, content, type, confidence, importance, source, key,
                 created_at, updated_at)
            SELECT
                lower(hex(randomblob(16))),
                value,
                CASE category
                    WHEN 'preference'  THEN 'preference'
                    WHEN 'project'     THEN 'project'
                    WHEN 'person'      THEN 'relationship'
                    WHEN 'instruction' THEN 'instruction'
                    WHEN 'routine'     THEN 'routine'
                    ELSE 'note'
                END,
                'high', 3,
                'imported', key, created_at, updated_at
            FROM facts
            """,
            """
            INSERT INTO memory_events (memory_id, ts, event, detail)
            SELECT id, created_at, 'imported', '{"from": "facts"}'
            FROM memories WHERE key IS NOT NULL
            """,
        ],
    ),
]

_MIGRATIONS.append(
    (
        3,
        [
            # Non-secret metadata about connected Google accounts. There is deliberately
            # no token column here and there never will be: access and refresh tokens
            # are credentials and live in the encrypted token store
            # (jarvis.google.tokenstore), not in a database that `jarvis memory` reads
            # and that gets backed up alongside conversation history. This table exists
            # so `google status` and `doctor` can answer "who is connected, with which
            # scopes, how healthy?" without decrypting anything.
            """
            CREATE TABLE google_accounts (
                account_id      TEXT PRIMARY KEY,
                email           TEXT,
                display_name    TEXT,
                scopes          TEXT NOT NULL DEFAULT '[]',
                connected_at    REAL NOT NULL,
                last_refresh_at REAL,
                last_error      TEXT,
                is_default      INTEGER NOT NULL DEFAULT 0
            )
            """,
            "CREATE INDEX idx_google_accounts_default ON google_accounts (is_default)",
        ],
    )
)

_MIGRATIONS.append(
    (
        4,
        [
            # The OpenID `hd` claim: the Workspace or Cloud organisation the account
            # belongs to, absent for a personal account. Stored because it decides how
            # a permission failure should be explained -- an organisation's
            # administrator can refuse the app regardless of what the user approves,
            # and that is not something signing in again will fix. Not a secret: it is
            # the domain half of an email address already in the row above it.
            "ALTER TABLE google_accounts ADD COLUMN hosted_domain TEXT",
        ],
    )
)

_MIGRATIONS.append(
    (
        5,
        [
            # Which of the user's Google accounts this is, in their terms: "college",
            # "personal". Multi-account stopped being hypothetical the moment two
            # services wanted two different mailboxes, and "the default account" is not
            # a safe way to pick between them -- signing in to the second one would
            # silently re-point the first one's services.
            #
            # Backfilled from hosted_domain: an account administered by an organisation
            # is the work/college one, anything else is personal. That is a heuristic
            # and only ever applied once, to rows that predate roles; afterwards the
            # role is set explicitly at sign-in and can be reassigned.
            "ALTER TABLE google_accounts ADD COLUMN role TEXT",
            """
            UPDATE google_accounts
               SET role = CASE
                   WHEN hosted_domain IS NOT NULL AND hosted_domain != '' THEN 'college'
                   ELSE 'personal'
               END
             WHERE role IS NULL
            """,
        ],
    )
)

_MIGRATIONS.append(
    (
        6,
        [
            # Phase 7C: human review + approval of prepared assignment work. This table
            # holds review *metadata and fingerprints* only -- never the reviewed file
            # contents, never a credential. It exists so an approval can be made in a
            # later process (the `jarvis assignments approve` command runs in a fresh
            # one) and still be bound to the exact work the user saw: `fingerprint` is a
            # SHA-256 over the frozen snapshot, and it is recomputed from the files on
            # disk before any approval is honoured. A row that cannot be recovered, or
            # whose fingerprint no longer matches, fails closed.
            #
            # `snapshot` is JSON: the product paths + their content hashes, the
            # requirement verdicts, the verification outcome, the gaps and open
            # questions. Bounded and non-secret by construction.
            """
            CREATE TABLE assignment_reviews (
                review_id           TEXT PRIMARY KEY,
                session_id          TEXT,
                assignment_source   TEXT NOT NULL,
                assignment_source_id TEXT NOT NULL,
                assignment_course_id TEXT NOT NULL,
                assignment_key      TEXT NOT NULL,
                title               TEXT NOT NULL,
                course_name         TEXT NOT NULL,
                fingerprint         TEXT NOT NULL,
                snapshot            TEXT NOT NULL,
                status              TEXT NOT NULL,
                decision            TEXT,
                reason              TEXT,
                decided_by          TEXT,
                created_at          REAL NOT NULL,
                presented_at        REAL,
                decided_at          REAL,
                expires_at          REAL NOT NULL
            )
            """,
            "CREATE INDEX idx_reviews_assignment ON assignment_reviews (assignment_key)",
            "CREATE INDEX idx_reviews_session ON assignment_reviews (session_id)",
        ],
    )
)

_MIGRATIONS.append(
    (
        7,
        [
            # Phase 7D: assignment submission intents, the human confirmations bound to
            # them, and what a submission attempt actually did.
            #
            # Two tables rather than one because they answer different questions and
            # have different lifetimes: an intent describes a submission that *could*
            # happen and is rebuilt whenever anything changes, while a confirmation is a
            # human decision about one exact intent and is spent by a single attempt.
            #
            # Metadata and digests only. `artifacts` is a JSON list of
            # {path, filename, kind, size, sha256, drive_file_id} -- never file
            # contents, never a credential, never an OAuth token. `fingerprint` is the
            # SHA-256 an attempt is re-checked against; if it no longer matches the
            # world, the confirmation is void and no submission happens.
            """
            CREATE TABLE submission_intents (
                intent_id           TEXT PRIMARY KEY,
                session_id          TEXT,
                assignment_key      TEXT NOT NULL,
                review_id           TEXT NOT NULL,
                review_fingerprint  TEXT NOT NULL,
                fingerprint         TEXT NOT NULL,
                submission_provider TEXT NOT NULL,
                account_role        TEXT NOT NULL,
                account_key         TEXT NOT NULL,
                course_id           TEXT NOT NULL,
                coursework_id       TEXT NOT NULL,
                destination_id      TEXT NOT NULL,
                course_name         TEXT NOT NULL DEFAULT '',
                coursework_title    TEXT NOT NULL DEFAULT '',
                operation           TEXT NOT NULL,
                observed_state      TEXT NOT NULL,
                due_local           TEXT NOT NULL DEFAULT '',
                would_be_late       INTEGER NOT NULL DEFAULT 0,
                artifacts           TEXT NOT NULL,
                state               TEXT NOT NULL,
                created_at          REAL NOT NULL,
                outcome             TEXT,
                outcome_detail      TEXT,
                resolved_at         REAL
            )
            """,
            "CREATE INDEX idx_intents_assignment ON submission_intents (assignment_key)",
            """
            CREATE TABLE submission_confirmations (
                confirmation_id     TEXT PRIMARY KEY,
                intent_id           TEXT NOT NULL,
                intent_fingerprint  TEXT NOT NULL,
                actor               TEXT NOT NULL,
                created_at          REAL NOT NULL,
                expires_at          REAL NOT NULL,
                consumed            INTEGER NOT NULL DEFAULT 0,
                consumed_at         REAL
            )
            """,
            "CREATE INDEX idx_confirmations_intent ON submission_confirmations (intent_id)",
        ],
    )
)

_MIGRATIONS.append(
    (
        8,
        [
            # Phase 8B: planned multi-step tasks, made durable so a process restart does
            # not lose where a task had got to -- and, crucially, does not blindly
            # re-run work that already happened.
            #
            # This is *resumption* state, not a forensic record: the audit log already
            # keeps the per-step trail with its own redaction. So there is deliberately
            # no column for which model answered a step -- task state is provider-neutral
            # by design, and a restart picks models afresh through the router anyway.
            #
            # No raw tool output, no page content, no file contents, no email subjects.
            # `objective` and `constraints` are JARVIS-authored or the user's own words;
            # `result` is a step's own short conclusion, bounded like the audit preview;
            # `evidence` is the safe derived-signal list ("returned 3 items", "state
            # changed") that the verification layer already produces, never raw text.
            """
            CREATE TABLE tasks (
                task_id           TEXT PRIMARY KEY,
                session_id        TEXT,
                origin            TEXT NOT NULL DEFAULT 'planner',
                route_kind        TEXT NOT NULL DEFAULT '',
                objective         TEXT NOT NULL,
                status            TEXT NOT NULL,
                constraints       TEXT NOT NULL DEFAULT '[]',
                replans           INTEGER NOT NULL DEFAULT 0,
                recovery_attempts INTEGER NOT NULL DEFAULT 0,
                model_calls       INTEGER NOT NULL DEFAULT 0,
                recoveries        TEXT NOT NULL DEFAULT '[]',
                final_answer      TEXT NOT NULL DEFAULT '',
                failure_reason    TEXT NOT NULL DEFAULT '',
                created_at        REAL NOT NULL,
                updated_at        REAL NOT NULL,
                finished_at       REAL
            )
            """,
            "CREATE INDEX idx_tasks_status ON tasks (status, updated_at DESC)",
            "CREATE INDEX idx_tasks_session ON tasks (session_id)",
            """
            CREATE TABLE task_steps (
                task_id             TEXT NOT NULL
                                    REFERENCES tasks(task_id) ON DELETE CASCADE,
                step_id             TEXT NOT NULL,
                ordinal             INTEGER NOT NULL,
                objective           TEXT NOT NULL,
                expected_tools      TEXT NOT NULL DEFAULT '[]',
                depends_on          TEXT NOT NULL DEFAULT '[]',
                status              TEXT NOT NULL,
                outcome             TEXT NOT NULL DEFAULT 'unknown',
                result              TEXT NOT NULL DEFAULT '',
                tools_called        TEXT NOT NULL DEFAULT '[]',
                verification        TEXT NOT NULL DEFAULT 'not_required',
                verification_detail TEXT,
                verify_required     INTEGER NOT NULL DEFAULT 0,
                evidence            TEXT NOT NULL DEFAULT '[]',
                recovers            TEXT NOT NULL DEFAULT '',
                approval            TEXT NOT NULL DEFAULT 'not_required',
                error               TEXT NOT NULL DEFAULT '',
                attempts            INTEGER NOT NULL DEFAULT 0,
                started_at          REAL NOT NULL DEFAULT 0,
                finished_at         REAL NOT NULL DEFAULT 0,
                PRIMARY KEY (task_id, step_id)
            )
            """,
            "CREATE INDEX idx_task_steps_task ON task_steps (task_id, ordinal)",
        ],
    )
)

_MIGRATIONS.append(
    (
        9,
        [
            # Phase 8C: the capability contract a task ran under -- what its planner was
            # allowed to *propose*. Stored so a resumed task keeps exactly the remit it
            # started with: a restart is never a permission reset, and never a permission
            # grant either. A row this build cannot read narrows to read-only rather than
            # being trusted, so a corrupted or forward-dated contract cannot widen
            # anything.
            #
            # A short JSON object: a version tag, a sorted list of capability names, an
            # optional sandbox-relative workspace, and a one-line JARVIS-authored note.
            # No paths outside the sandbox, no secrets, no tool output, no prompts.
            "ALTER TABLE tasks ADD COLUMN contract TEXT",
        ],
    )
)

_MIGRATIONS.append(
    (
        10,
        [
            # Phase 8D: provenance. `source` said how a memory came to be stored;
            # `origin` says whose words it is, which is the only question that can
            # safely decide whether it may direct anything.
            #
            # The default is 'model', not 'user': a row that arrives without
            # provenance -- written by older code, restored from a backup, or edited
            # by hand -- reads as "the model wrote this", which grants nothing. A
            # fail-open default here would undo the whole point of the column.
            "ALTER TABLE memories ADD COLUMN origin TEXT NOT NULL DEFAULT 'model'",
            # Backfill, conservatively and factually. `auto_extracted` is the one old
            # source with a provable author: the only writer that ever set it was
            # `MemoryService.extract_and_store`, which runs the rule-based extractor
            # over the user's own utterance and rewrites *their* words. So those rows
            # really are USER-authored and saying so is accurate, not a promotion.
            "UPDATE memories SET origin = 'user' WHERE source = 'auto_extracted'",
            # Everything else keeps 'model'. `explicit_request` in particular cannot be
            # trusted retroactively: it was set both by genuine keyed-fact writes and
            # by the `remember` tool, whose text the model composed, and nothing in the
            # row distinguishes them. An old `instruction` row therefore stops being a
            # standing direction and becomes ordinary context -- the safe direction,
            # and the one case the migration must never get wrong.
            "CREATE INDEX idx_memories_origin ON memories (active, origin)",
        ],
    )
)

_MIGRATIONS.append(
    (
        11,
        [
            # Phase 8E: what a state-changing step was aiming at, recorded from the
            # call's own arguments *before* the tool ran. Verification requires a
            # declared fact bound to this exact value, so a change to some other file,
            # resource or account cannot satisfy the step -- and a resumed task keeps
            # the expectation it started with rather than re-deriving one from whatever
            # the evidence happens to say afterwards.
            #
            # A short identity string ("path=notes/essay.md"), bounded to 300 chars. No
            # tool output, no page text, no file contents, no secrets.
            "ALTER TABLE task_steps ADD COLUMN expected_target TEXT NOT NULL DEFAULT ''",
        ],
    )
)

_MIGRATIONS.append(
    (
        12,
        [
            # Phase 8 final pass (F-2): the tool a step had *started* running when the
            # process ended. Committed before the executor is called and cleared after
            # the result is committed, so it is the one fact about a call that survives
            # a crash in the window between the side effect and the record of it.
            #
            # Without this, a process that died in that window left a step whose
            # `tools_called` was empty -- indistinguishable from a step that never ran
            # -- and a resume would run it again. A file already deleted, a button
            # already clicked, a command already executed.
            #
            # A tool name, nothing else: no arguments, no paths, no recipients, no
            # values. Bounded by the tool registry's own naming.
            "ALTER TABLE task_steps ADD COLUMN pending_call TEXT NOT NULL DEFAULT ''",
        ],
    )
)

_MIGRATIONS.append(
    (
        13,
        [
            # Phase 9B: the record of the plan changing its mind. `plan_version` is the
            # counter a step record can be read against; `revisions` is the JSON list of
            # :class:`~jarvis.core.tasks.state.PlanRevision`.
            #
            # Metadata only, and deliberately so. A revision is triggered by an
            # observation that may have come from an email, a web page or a file, and
            # none of that is recorded here -- a revision row holds step ids, a version
            # number, and a sentence JARVIS wrote itself from the dependency graph.
            "ALTER TABLE tasks ADD COLUMN plan_version INTEGER NOT NULL DEFAULT 0",
            "ALTER TABLE tasks ADD COLUMN revisions TEXT NOT NULL DEFAULT '[]'",
        ],
    )
)

_MIGRATIONS.append(
    (
        14,
        [
            # Phase 9C: what "done" means for this task, and whether the user asked it
            # not to stop before then.
            #
            # Compact structured state only: a criterion row is an id, a kind, a target,
            # a status, JARVIS's own description, and a rendered fact ("run_task: tests
            # exited 0"). No tool output, no file contents, no command output, no model
            # transcript.
            "ALTER TABLE tasks ADD COLUMN criteria TEXT NOT NULL DEFAULT '[]'",
            "ALTER TABLE tasks ADD COLUMN stop_when_met INTEGER NOT NULL DEFAULT 0",
        ],
    )
)

_MIGRATIONS.append(
    (
        15,
        [
            # Phase 10A: how many model calls were a bounded repair of a structured
            # request rather than a first ask. One integer, already a subset of
            # `model_calls` -- it buys nothing and permits nothing, it only lets
            # "answered badly once" be told apart from "failed" after the fact.
            "ALTER TABLE tasks ADD COLUMN repair_calls INTEGER NOT NULL DEFAULT 0",
        ],
    )
)

_MIGRATIONS.append(
    (
        16,
        [
            # Assignment workflow checkpoints: how far one preparation got, so running the
            # same command again resumes at the stage that failed instead of starting over.
            # One row per assignment while a preparation is unfinished; the row is deleted
            # when the preparation completes. ``state`` holds the analysed requirements and
            # the source report -- including bounded excerpts of the user's own course
            # documents -- which is why it lives only as long as the unfinished run.
            """
            CREATE TABLE assignment_workflows (
                assignment_key TEXT PRIMARY KEY,
                stage          TEXT NOT NULL,
                state          TEXT NOT NULL DEFAULT '{}',
                updated_at     REAL NOT NULL
            )
            """,
            # Page-level extraction state of an unfinished workflow's sources, keyed by the
            # file's SHA-256: how each page was read and with what result -- and its text, so a
            # resumed run reads only the pages still missing instead of repeating OCR. Rows are
            # deleted with the workflow's checkpoint when the preparation completes.
            """
            CREATE TABLE document_pages (
                sha256     TEXT NOT NULL,
                page       INTEGER NOT NULL,
                status     TEXT NOT NULL,
                method     TEXT NOT NULL DEFAULT '',
                flags      TEXT NOT NULL DEFAULT '[]',
                text       TEXT NOT NULL DEFAULT '',
                updated_at REAL NOT NULL,
                PRIMARY KEY (sha256, page)
            )
            """,
        ],
    )
)

SCHEMA_VERSION = _MIGRATIONS[-1][0]


class MemoryStore:
    """Owns the database connection and the schema.

    Pass ``":memory:"`` as the path in tests; everything else behaves identically.
    """

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = db_path
        self._lock = threading.RLock()
        try:
            if db_path != ":memory:":
                Path(db_path).parent.mkdir(parents=True, exist_ok=True)
            self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        except (sqlite3.Error, OSError) as exc:
            raise MemoryStoreError(
                f"could not open the memory database at {db_path}: {exc}",
                remediation=(
                    "Check the path is writable, or set JARVIS_HOME to a directory you own."
                ),
            ) from exc

        self._conn.row_factory = sqlite3.Row
        # WAL lets a reader (a `jarvis memory` command) run while a turn is writing.
        # It is a no-op for an in-memory database, hence the tolerated failure.
        try:
            self._conn.execute("PRAGMA journal_mode=WAL")
        except sqlite3.Error:
            log.debug("WAL unavailable for %s; continuing in the default journal mode", db_path)
        # Stated rather than inherited (F-9). SQLite's default is already FULL, so this
        # line changes nothing today -- which is exactly why it is worth writing down.
        #
        # The durability guarantee is load-bearing and was not readable from this file.
        # WAL is usually paired with `synchronous=NORMAL`, and a reader who knew that
        # convention could reasonably assume it applied here; the Phase 8 audit assumed
        # precisely that and recorded a power-loss risk that does not exist. Under WAL,
        # NORMAL fsyncs only at a checkpoint, so a power cut can lose recent *committed*
        # transactions. FULL fsyncs the WAL on every commit, so a commit that returned
        # survives the machine losing power.
        #
        # That is the right trade here, and not a close call. What gets committed is the
        # record of consequential actions -- which tool a task was about to run, what a
        # human approved -- and `_resolve_interrupted` reads exactly that record after a
        # crash to decide whether an action may be repeated. Losing the last few commits
        # would not lose a convenience; it would make a resumed task re-run a deletion it
        # had already performed. The cost is measured and small: 0.71 ms per task commit
        # against 0.18 ms at NORMAL, a few times a turn.
        self._conn.execute("PRAGMA synchronous=FULL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._migrate()

    # --- schema ------------------------------------------------------------

    def _migrate(self) -> None:
        with self._lock:
            current = int(self._conn.execute("PRAGMA user_version").fetchone()[0])
            for version, statements in _MIGRATIONS:
                if version <= current:
                    continue
                try:
                    with self._conn:  # implicit transaction; rolls back on error
                        for statement in statements:
                            self._conn.execute(statement)
                        self._conn.execute(f"PRAGMA user_version={version}")
                except sqlite3.Error as exc:
                    raise MemoryStoreError(
                        f"migration to schema version {version} failed: {exc}",
                        remediation=(
                            f"If this database is disposable, delete {self.db_path} and "
                            "restart. Otherwise back it up first."
                        ),
                    ) from exc
                log.info("memory schema migrated to version %d", version)

    def schema_version(self) -> int:
        with self._lock:
            return int(self._conn.execute("PRAGMA user_version").fetchone()[0])

    # --- primitives --------------------------------------------------------

    def execute(self, sql: str, params: tuple[Any, ...] = ()) -> sqlite3.Cursor:
        """Run a single write. Commits immediately."""
        with self._lock, self._conn:
            return self._conn.execute(sql, params)

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """Run several writes as one unit -- committed together, or not at all.

        Used where a partial write would leave an inconsistent picture: persisting a
        task and its steps, for instance, must not be interruptible between the two, or
        a reader could see a task whose steps disagree with it.
        """
        with self._lock, self._conn:
            yield self._conn

    def query(self, sql: str, params: tuple[Any, ...] = ()) -> list[sqlite3.Row]:
        with self._lock:
            return self._conn.execute(sql, params).fetchall()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # --- audit -------------------------------------------------------------
    # Audit lives here rather than in its own database so that a tool call and the
    # turn that caused it are committed to the same file and can be joined.

    def append_audit(self, record: dict[str, Any]) -> int:
        cursor = self.execute(
            """
            INSERT INTO audit (ts, session_id, actor, action, target, risk, allowed, ok, detail)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record.get("ts", time.time()),
                record.get("session_id"),
                record.get("actor", "agent"),
                record["action"],
                record.get("target"),
                record.get("risk"),
                _as_nullable_int(record.get("allowed")),
                _as_nullable_int(record.get("ok")),
                json.dumps(record.get("detail"), default=str) if record.get("detail") else None,
            ),
        )
        return int(cursor.lastrowid or 0)

    def recent_audit(self, limit: int = 50) -> list[sqlite3.Row]:
        return self.query("SELECT * FROM audit ORDER BY ts DESC LIMIT ?", (limit,))


def _as_nullable_int(value: object) -> int | None:
    """SQLite has no boolean type; ``None`` must survive the round trip as ``None``."""
    if value is None:
        return None
    return int(bool(value))
