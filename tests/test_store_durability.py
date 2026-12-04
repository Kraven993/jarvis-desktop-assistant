r"""F-9: what the database actually guarantees when the machine loses power.

    .venv\Scripts\python.exe -m pytest tests/test_store_durability.py -q

The Phase 8 audit recorded F-9 as "process-crash-safe but not power-loss-safe", reasoning
that WAL is conventionally paired with ``synchronous=NORMAL``. That was wrong: nothing
set ``synchronous`` at all, and SQLite's default is FULL. The database was already
power-loss durable and had been all along.

The finding was still worth having, because the reason it was plausible is real -- the
guarantee was *implicit*, inherited from a default, and not readable from `store.py`. It
is now stated in the code and pinned here, so the next reader does not have to know
SQLite's defaults to know what JARVIS promises.

Why FULL is right rather than merely current: what these commits carry is the record of
consequential actions -- which tool a task was about to run, what a human approved -- and
`TaskRunner._resolve_interrupted` reads exactly that record after a crash to decide
whether an action may be repeated. Losing the last few commits would make a resumed task
re-run a deletion it had already performed.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from jarvis.core.tasks.state import Step, Task
from jarvis.core.tasks.store import TaskStore
from jarvis.memory.store import MemoryStore


@pytest.fixture
def store(tmp_path: Path) -> MemoryStore:
    return MemoryStore(tmp_path / "jarvis.db")


def pragma(store: MemoryStore, name: str) -> object:
    return store._conn.execute(f"PRAGMA {name}").fetchone()[0]


def test_commits_are_flushed_to_disk_not_merely_to_the_page_cache(
    store: MemoryStore,
) -> None:
    """`synchronous=FULL` (2). Under WAL, NORMAL (1) fsyncs only at a checkpoint, so a
    power cut can lose recent *committed* transactions."""
    assert pragma(store, "synchronous") == 2


def test_the_journal_mode_is_wal(store: MemoryStore) -> None:
    """So a `jarvis memory` command can read while a turn is writing."""
    assert pragma(store, "journal_mode") == "wal"


def test_foreign_keys_are_enforced(store: MemoryStore) -> None:
    assert pragma(store, "foreign_keys") == 1


def test_the_durability_setting_is_explicit_in_the_source() -> None:
    """The point of the F-9 fix. An inherited default is not a documented guarantee --
    it is what made a careful audit conclude the opposite of the truth."""
    import inspect

    from jarvis.memory import store as store_module

    source = inspect.getsource(store_module.MemoryStore.__init__)
    assert "PRAGMA synchronous=FULL" in source


def test_a_task_commit_is_visible_to_a_separate_connection_immediately(
    tmp_path: Path,
) -> None:
    """The observable half of durability: once `save` returns, the row is committed --
    not sitting in an open transaction that a crash would discard."""
    db = tmp_path / "jarvis.db"
    store = MemoryStore(db)
    task = Task(objective="delete the archive", session_id="s")
    task.steps = [Step(step_id="s1", objective="delete it", pending_call="delete_file")]
    TaskStore(store).save(task)

    # A second connection, as a separate process would open.
    other = sqlite3.connect(str(db))
    other.row_factory = sqlite3.Row
    rows = other.execute(
        "SELECT pending_call FROM task_steps WHERE task_id = ?", (task.task_id,)
    ).fetchall()
    other.close()

    assert [r["pending_call"] for r in rows] == ["delete_file"]


def test_the_task_and_its_steps_commit_together(tmp_path: Path) -> None:
    """A reader must never see a task whose steps disagree with it -- the property
    `TaskStore.save` wraps in one transaction, checked here from outside."""
    db = tmp_path / "jarvis.db"
    store = MemoryStore(db)
    task = Task(objective="x", session_id="s")
    task.steps = [Step(step_id=f"s{i}", objective="o") for i in range(4)]
    TaskStore(store).save(task)

    other = sqlite3.connect(str(db))
    tasks = other.execute("SELECT COUNT(*) FROM tasks WHERE task_id = ?", (task.task_id,))
    count = tasks.fetchone()[0]
    steps = other.execute(
        "SELECT COUNT(*) FROM task_steps WHERE task_id = ?", (task.task_id,)
    ).fetchone()[0]
    other.close()

    assert count == 1
    assert steps == 4
