"""An expired review is history: new work neither counts it as open nor rewrites it.

    .venv\\Scripts\\python.exe -m pytest tests/test_review_expiry.py -q

Live finding (2026-11-20). A review created on 18 September -- no products, never decided --
expired a day later but kept its ``ready_for_review`` status, because expiry is only noticed when
someone tries to approve. Two months on, the next preparation for the same assignment counted it
as "open" and rewrote it to ``stale -- superseded by newly prepared work``, changing a historical
record that nothing had superseded. These pin the fix: expired reviews are left exactly as they
were, and an unexpired open review is still superseded as before.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import pytest

from jarvis.config.settings import Settings
from jarvis.core.assignments.review import DEFAULT_REVIEW_TTL_S, ReviewStatus
from jarvis.core.assignments.review_service import ReviewService
from jarvis.core.assignments.review_store import ReviewStore
from jarvis.core.audit.log import AuditLog
from jarvis.memory.store import MemoryStore
from tests.test_assignments_review_service import _session


@pytest.fixture
def space(settings: Settings, tmp_path: Path) -> Path:
    root = tmp_path / "space"
    (root / "wd").mkdir(parents=True)
    settings.filesystem.roots = {"space": root}
    settings.filesystem.include_project_root = False
    (root / "wd" / "fib.py").write_text("def fib(n):\n    return n\n")
    (root / "wd" / "test_fib.py").write_text("def test():\n    assert True\n")
    return root


class Clock:
    def __init__(self, t: float) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t


def _row(db: Path, review_id: str) -> dict[str, Any]:
    conn = sqlite3.connect(db)
    conn.row_factory = sqlite3.Row
    try:
        row = conn.execute(
            "SELECT * FROM assignment_reviews WHERE review_id = ?", (review_id,)
        ).fetchone()
        return dict(row)
    finally:
        conn.close()


def _events(jsonl: Path, review_id: str) -> list[str]:
    rows = [json.loads(line) for line in jsonl.read_text("utf-8").splitlines() if line.strip()]
    return [r["action"] for r in rows if (r.get("detail") or {}).get("review_id") == review_id]


def test_an_expired_review_is_left_exactly_as_it_was_when_new_work_arrives(
    space: Path, settings: Settings, tmp_path: Path
) -> None:
    db, jsonl = tmp_path / "jarvis.db", tmp_path / "audit.jsonl"
    clock = Clock(1_000.0)
    svc = ReviewService(ReviewStore(MemoryStore(db)), audit=AuditLog(jsonl_path=jsonl), clock=clock)
    old = svc.create(_session(), session_id="sept", account_label="college", settings=settings)
    before = _row(db, old.review_id)

    clock.t = old.expires_at + 60 * 86_400  # two months later
    new = svc.create(_session(), session_id="nov", account_label="college", settings=settings)

    assert _row(db, old.review_id) == before  # every column, byte for byte
    assert svc.get(old.review_id).status is ReviewStatus.READY_FOR_REVIEW
    assert "review_stale" not in _events(jsonl, old.review_id)
    # ... and it did not block the new review, which is the current one.
    assert svc.get(new.review_id).status is ReviewStatus.READY_FOR_REVIEW
    assert svc.latest_for_assignment(new.snapshot.assignment_key).review_id == new.review_id


def test_an_unexpired_open_review_is_still_superseded(space: Path, settings: Settings) -> None:
    clock = Clock(1_000.0)
    svc = ReviewService(ReviewStore(MemoryStore(":memory:")), clock=clock)
    first = svc.create(_session(), session_id="a", account_label="college", settings=settings)

    clock.t = first.expires_at - 1  # still inside its window
    second = svc.create(_session(), session_id="b", account_label="college", settings=settings)

    old = svc.get(first.review_id)
    assert old.status is ReviewStatus.STALE
    assert old.reason == "superseded by newly prepared work"
    assert svc.get(second.review_id).status is ReviewStatus.READY_FOR_REVIEW


def test_an_expired_approval_is_not_rewritten_either(space: Path, settings: Settings) -> None:
    """An approval past its window is no longer usable -- `check_current` reports the expiry when
    anything tries to rely on it -- but the record of the decision is not new work's to change."""
    clock = Clock(1_000.0)
    svc = ReviewService(ReviewStore(MemoryStore(":memory:")), clock=clock)
    first = svc.create(_session(), session_id="a", account_label="college", settings=settings)
    svc.approve(first.review_id, actor="human:cli", settings=settings)

    clock.t = first.expires_at + 1
    svc.create(_session(), session_id="b", account_label="college", settings=settings)

    kept = svc.get(first.review_id)
    assert kept.status is ReviewStatus.APPROVED and kept.decided_by == "human:cli"
    ok, notes = svc.check_current(kept, settings)
    assert not ok and "the review has expired" in notes  # still refused if anyone tries it


def test_expiry_is_judged_at_the_boundary(space: Path, settings: Settings) -> None:
    clock = Clock(1_000.0)
    store = ReviewStore(MemoryStore(":memory:"))
    svc = ReviewService(store, clock=clock)
    review = svc.create(_session(), session_id="a", account_label="college", settings=settings)
    key = review.snapshot.assignment_key
    assert review.expires_at == pytest.approx(1_000.0 + DEFAULT_REVIEW_TTL_S)

    assert [r.review_id for r in store.open_for_assignment(key, now=review.expires_at - 1)] == [
        review.review_id
    ]
    assert store.open_for_assignment(key, now=review.expires_at) == []
    # Without a clock the store answers as it always did: by status alone.
    assert [r.review_id for r in store.open_for_assignment(key)] == [review.review_id]
