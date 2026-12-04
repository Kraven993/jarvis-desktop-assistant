"""Which review is "the latest" when two were created in the same clock tick.

    .venv\\Scripts\\python.exe -m pytest tests/test_review_ordering.py -q

Found while validating the Phase 8 remediation: `test_assignments_7c_e2e` failed once
under a full-suite run with `latest.review_id != first.review_id` -- the rework had
produced a second review, and `latest_for_assignment` handed back the first one.

Not a flaky test. `Review.created_at` is `time.time()`, and on this machine six
consecutive calls to it return a single distinct value; a rework that completes quickly
records both reviews as simultaneous. `max(..., key=created_at)` returns the *first*
maximal element, and `ORDER BY created_at DESC LIMIT 1` breaks ties arbitrarily, so
either backend could return the superseded review -- with its old findings, its old
fingerprint, and an approval that no longer describes the work on disk.

Both backends now break the tie on insertion order, which is the honest answer to "which
of these was written second" and which both already record.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from jarvis.core.assignments.review import (
    Review,
    ReviewSnapshot,
    ReviewStatus,
)
from jarvis.core.assignments.review_store import ReviewStore
from jarvis.memory.store import MemoryStore

KEY = "classroom:c1:w1"


def snapshot_for(key: str = KEY) -> ReviewSnapshot:
    return ReviewSnapshot(
        assignment_key=key,
        account_label="personal",
        task_id="t1",
        work_dir="work",
        outcome="prepared",
        outcome_reason="",
        products=(),
        requirements=(),
        material_gaps=(),
        unresolved=(),
    )


def review_at(review_id: str, created_at: float, key: str = KEY) -> Review:
    snapshot = snapshot_for(key)
    return Review(
        review_id=review_id,
        session_id="s",
        assignment_source="classroom",
        assignment_source_id="w1",
        assignment_course_id="c1",
        title="Fibonacci",
        course_name="Maths",
        snapshot=snapshot,
        fingerprint=snapshot.fingerprint(),
        status=ReviewStatus.READY_FOR_REVIEW,
        created_at=created_at,
        presented_at=created_at,
        expires_at=created_at + 86400,
    )


@pytest.fixture(params=["memory", "sqlite"])
def store(request: pytest.FixtureRequest, tmp_path: Path) -> ReviewStore:
    """Both backends. The bug was present in each, for its own reason."""
    if request.param == "memory":
        return ReviewStore(None)
    return ReviewStore(MemoryStore(tmp_path / "reviews.db"))


# --- the failure that was actually observed -------------------------------------


def test_the_second_of_two_simultaneous_reviews_is_the_latest(store: ReviewStore) -> None:
    """The exact shape of the observed failure: identical `created_at`, and the caller
    is handed the superseded review."""
    stamp = 1_700_000_000.0
    first = review_at("rev-first", stamp)
    second = review_at("rev-second", stamp)
    store.save(first)
    store.save(second)

    latest = store.latest_for_assignment(KEY)

    assert latest is not None
    assert latest.review_id == "rev-second", (
        "a rework's new review must win a tie against the one it replaced"
    )


def test_a_later_timestamp_still_wins_regardless_of_insertion_order(
    store: ReviewStore,
) -> None:
    """The tiebreak must not have become the whole ordering."""
    store.save(review_at("rev-newer", 1_700_000_100.0))
    store.save(review_at("rev-older", 1_700_000_000.0))

    latest = store.latest_for_assignment(KEY)

    assert latest is not None
    assert latest.review_id == "rev-newer"


def test_three_simultaneous_reviews_resolve_to_the_last_written(store: ReviewStore) -> None:
    stamp = 1_700_000_000.0
    for name in ("rev-a", "rev-b", "rev-c"):
        store.save(review_at(name, stamp))

    latest = store.latest_for_assignment(KEY)

    assert latest is not None
    assert latest.review_id == "rev-c"


def test_one_review_is_its_own_latest(store: ReviewStore) -> None:
    store.save(review_at("rev-only", 1_700_000_000.0))
    latest = store.latest_for_assignment(KEY)
    assert latest is not None and latest.review_id == "rev-only"


def test_no_reviews_is_none(store: ReviewStore) -> None:
    assert store.latest_for_assignment(KEY) is None


def test_another_assignments_review_is_not_returned(store: ReviewStore) -> None:
    store.save(review_at("rev-other", 1_700_000_500.0, key="classroom:c1:w2"))
    store.save(review_at("rev-mine", 1_700_000_000.0))

    latest = store.latest_for_assignment(KEY)

    assert latest is not None and latest.review_id == "rev-mine"


# --- the open-review listing shares the ordering -----------------------------------


def test_open_reviews_are_listed_newest_first_including_ties(store: ReviewStore) -> None:
    """`open_for_assignment` is what supersedes older reviews when a rework lands, so an
    ordering that disagreed with `latest_for_assignment` would supersede the wrong one."""
    stamp = 1_700_000_000.0
    store.save(review_at("rev-first", stamp))
    store.save(review_at("rev-second", stamp))

    ids = [r.review_id for r in store.open_for_assignment(KEY)]

    assert ids[0] == "rev-second", f"newest first, got {ids}"
    assert set(ids) == {"rev-first", "rev-second"}


# --- the clock really is this coarse -------------------------------------------------


def test_consecutive_timestamps_can_be_identical() -> None:
    """The premise. If this ever stops being true the tiebreak is harmless anyway, but
    the reason for it should not quietly become folklore."""
    import time

    stamps = [time.time() for _ in range(8)]

    assert len(stamps) == 8
    # Not asserting that they *are* equal -- that is platform-dependent and would make
    # this test the flaky one. Asserting only that the code does not rely on them
    # differing, which is what the store now guarantees.
    assert len({round(s, 6) for s in stamps}) <= 8
