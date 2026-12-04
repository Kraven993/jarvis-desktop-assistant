r"""The task-scoped document store: bounded, expiring, isolated, in memory only.

    .venv\Scripts\python.exe -m pytest tests/test_documents_store.py -q

What matters about the store is what it *refuses to be*: a database (nothing is ever written to a
file), a shared pool (one scope's documents are invisible to another), or a place text can pile up
(every dimension has a limit and a scope over its limit refuses rather than grows). And that it lets
go: releasing a scope forgets its documents, its locks and its time-to-live, at once.
"""

from __future__ import annotations

import asyncio
import hashlib
import os
from pathlib import Path

import pytest

from jarvis.documents.store import (
    DocPage,
    DocumentStore,
    StoredDocument,
    StoreFull,
    scope_for,
    sha256_of,
)


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def _doc(path: str = "documents/a.pdf", pages: int = 3, text: str = "some words") -> StoredDocument:
    doc = StoredDocument(
        path=path,
        sha256=hashlib.sha256(path.encode()).hexdigest(),
        size=10,
        mtime_ns=1,
        page_count=pages,
        method="text_layer",
    )
    for n in range(1, pages + 1):
        doc.add_page(DocPage(n, f"{text} {n}", "text_layer"))
    return doc


def _store(clock: Clock | None = None, **kwargs: int | float) -> DocumentStore:
    return DocumentStore(clock=clock or Clock(), **kwargs)  # type: ignore[arg-type]


# =============================================================================================
# Identity
# =============================================================================================


def test_a_documents_identity_is_its_path_hash_pages_and_method() -> None:
    doc = _doc("documents/College/unit5.pdf", pages=4)

    assert doc.path == "documents/College/unit5.pdf" and doc.page_count == 4
    assert doc.doc_id == doc.sha256[:12] and len(doc.doc_id) == 12
    assert doc.method == "text_layer" and doc.complete and doc.next_missing is None
    assert doc.chars == sum(len(p.text) for p in doc.pages.values())


def test_coverage_reports_the_first_missing_page_and_stopped_documents_are_incomplete() -> None:
    doc = _doc(pages=5)
    del doc.pages[3], doc.pages[4], doc.pages[5]

    assert doc.next_missing == 3 and not doc.complete
    doc.stopped = "time"
    assert not doc.complete


def test_the_index_is_rebuilt_when_pages_arrive() -> None:
    doc = StoredDocument(path="p", sha256="0" * 64, size=1, mtime_ns=1, page_count=2, method="ocr")
    doc.add_page(DocPage(1, "alpha beta", "ocr"))
    first = doc.index
    assert doc.index is first
    doc.add_page(DocPage(2, "gamma delta", "ocr"))

    assert doc.index is not first and len(doc.index.passages) == 2


def test_pages_with_text_ignores_pages_that_read_as_nothing() -> None:
    doc = _doc(pages=3)
    doc.add_page(DocPage(2, "   \n", "text_layer", ("no_text_layer",)))

    assert doc.pages_with_text() == 2


def test_the_scope_of_a_call_is_its_task_else_its_session() -> None:
    assert scope_for("t-1", "s-1") == "task:t-1"
    assert scope_for(None, "s-1") == "session:s-1"
    assert scope_for("", "s-1") == "session:s-1"


# =============================================================================================
# Hashing is streamed and bounded
# =============================================================================================


def test_the_hash_is_the_files_sha256(tmp_path: Path) -> None:
    path = tmp_path / "f.bin"
    data = os.urandom(3_000_000)
    path.write_bytes(data)

    assert sha256_of(path, 10_000_000) == hashlib.sha256(data).hexdigest()


def test_a_file_over_the_byte_limit_is_not_hashed_and_a_missing_one_is_none(tmp_path: Path) -> None:
    path = tmp_path / "f.bin"
    path.write_bytes(b"x" * 5000)

    assert sha256_of(path, 4999) is None
    assert sha256_of(path, 5000) is not None
    assert sha256_of(tmp_path / "missing", 100) is None


# =============================================================================================
# Scoping
# =============================================================================================


def test_one_scopes_documents_are_invisible_to_another() -> None:
    store = _store()
    doc = _doc()
    store.put("task:a", doc)

    assert store.get("task:a", doc.path) is doc
    assert store.get("task:b", doc.path) is None
    assert store.get("session:a", doc.path) is None
    assert store.documents("task:b") == [] and store.scopes() == ["task:a"]


def test_releasing_a_scope_forgets_everything_it_held_and_only_that() -> None:
    store = _store()
    store.put("task:a", _doc("documents/1.pdf"))
    store.put("task:a", _doc("documents/2.pdf"))
    store.put("task:b", _doc("documents/3.pdf"))
    store.lock("task:a", "documents/1.pdf")

    assert store.release("task:a") == 2
    assert store.scopes() == ["task:b"] and store.get("task:a", "documents/1.pdf") is None
    assert store.release("task:a") == 0  # idempotent
    assert store.release_task("b") == 1 and store.scopes() == []


def test_release_session_and_clear() -> None:
    store = _store()
    store.put("session:s1", _doc())
    store.put("task:t1", _doc())

    assert store.release_session("s1") == 1 and store.scopes() == ["task:t1"]
    assert store.clear() == 1 and store.scopes() == [] and store.held_chars() == 0


def test_dropping_the_last_document_releases_the_scope() -> None:
    store = _store()
    doc = _doc()
    store.put("task:a", doc)

    store.drop("task:a", doc.path)

    assert store.scopes() == [] and store.get("task:a", doc.path) is None
    store.drop("task:zzz", "nothing")  # harmless


# =============================================================================================
# Bounds
# =============================================================================================


def test_a_scope_holds_at_most_its_documents_and_refuses_the_next() -> None:
    store = _store(max_documents_per_scope=2)
    store.put("task:a", _doc("documents/1.pdf"))
    store.put("task:a", _doc("documents/2.pdf"))

    with pytest.raises(StoreFull, match="2 documents"):
        store.put("task:a", _doc("documents/3.pdf"))
    store.put("task:a", _doc("documents/2.pdf", text="replaced"))  # the same document is a replace
    assert len(store.documents("task:a")) == 2


def test_the_characters_a_scope_holds_are_bounded() -> None:
    store = _store(max_chars_per_scope=100)
    first = _doc("documents/1.pdf", pages=1, text="x" * 60)
    store.put("task:a", first)
    second = _doc("documents/2.pdf", pages=1, text="")

    store.check_room("task:a", second, 30)  # 61 + 30 fits
    with pytest.raises(StoreFull, match="limit"):
        store.check_room("task:a", second, 50)
    store.check_room("task:a", first, 30)  # growing the same document counts once


def test_only_so_many_scopes_are_held_and_the_least_recently_touched_goes_first() -> None:
    clock = Clock()
    store = _store(clock, max_scopes=2)
    store.put("task:old", _doc("documents/1.pdf"))
    clock.now += 1
    store.put("task:new", _doc("documents/2.pdf"))
    clock.now += 1
    store.get("task:old", "documents/1.pdf")  # touching it makes it the newest
    clock.now += 1

    store.put("task:third", _doc("documents/3.pdf"))

    assert store.scopes() == ["task:old", "task:third"]


def test_a_scope_nobody_touches_expires() -> None:
    clock = Clock()
    store = _store(clock, ttl_s=60)
    doc = _doc()
    store.put("session:s", doc)

    clock.now += 59
    assert store.get("session:s", doc.path) is doc  # a read renews it
    clock.now += 59
    assert store.get("session:s", doc.path) is doc
    clock.now += 61

    assert store.get("session:s", doc.path) is None and store.scopes() == []
    assert store.held_chars() == 0


# =============================================================================================
# Concurrency
# =============================================================================================


async def test_one_ingest_at_a_time_per_document() -> None:
    store = _store()
    order: list[str] = []

    async def worker(name: str) -> None:
        async with store.lock("task:a", "documents/a.pdf"):
            order.append(f"{name}-in")
            await asyncio.sleep(0.02)
            order.append(f"{name}-out")

    await asyncio.gather(worker("a"), worker("b"))

    assert order in (["a-in", "a-out", "b-in", "b-out"], ["b-in", "b-out", "a-in", "a-out"])
    assert store.lock("task:a", "documents/a.pdf") is store.lock("task:a", "documents/a.pdf")
    assert store.lock("task:a", "documents/a.pdf") is not store.lock("task:b", "documents/a.pdf")


# =============================================================================================
# Nothing is ever written
# =============================================================================================


def test_using_the_store_creates_no_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    before = sorted(p.name for p in tmp_path.rglob("*"))
    store = _store()
    doc = _doc(pages=20, text="coursework words " * 50)

    store.put("task:a", doc)
    _ = doc.index.search  # build the index
    store.release("task:a")

    assert sorted(p.name for p in tmp_path.rglob("*")) == before


def test_the_store_module_imports_nothing_that_can_write_or_reach_out() -> None:
    import ast

    import jarvis.documents.store as store_module

    assert store_module.__file__ is not None
    source = Path(store_module.__file__).read_text("utf-8")
    tree = ast.parse(source)
    imported = {
        n.split(".")[0]
        for node in ast.walk(tree)
        for n in (
            [a.name for a in node.names]
            if isinstance(node, ast.Import)
            else [node.module or ""]
            if isinstance(node, ast.ImportFrom)
            else []
        )
    }

    assert not imported & {
        "sqlite3",
        "shelve",
        "pickle",
        "json",
        "socket",
        "subprocess",
        "urllib",
        "http",
        "requests",
        "httpx",
        "tempfile",
        "shutil",
    }
    banned = {"write_text", "write_bytes", "mkdir", "unlink", "rename", "touch"}
    called = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not called & banned
    assert not any(
        isinstance(n, ast.Call)
        and getattr(n.func, "id", "") == "open"
        and (len(n.args) > 1 and getattr(n.args[1], "value", "") != "rb")
        for n in ast.walk(tree)
    ), "the store opens a file for something other than reading"
