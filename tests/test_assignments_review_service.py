"""The review lifecycle: fail-closed approval, staleness, rejection, persistence.

    .venv\\Scripts\\python.exe -m pytest tests/test_assignments_review_service.py -q

Covers §15 (fail closed), §16 (expiry -> STALE), §5/§18 (any reviewed-file change ->
STALE), §12 (rejection), §32/§33 (survives a process restart; missing state fails
closed).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from jarvis.config.settings import Settings
from jarvis.core.assignments.models import (
    AssignmentRef,
    PreparationOutcome,
    RequirementCheck,
    Requirements,
    RequirementStatus,
    WorkProduct,
)
from jarvis.core.assignments.review import ReviewInvalid, ReviewStale, ReviewStatus
from jarvis.core.assignments.review_service import ReviewService
from jarvis.core.assignments.review_store import ReviewStore
from jarvis.core.assignments.workbench import RequirementWork, WorkSession
from jarvis.memory.store import MemoryStore


@pytest.fixture
def space(settings: Settings, tmp_path: Path) -> Path:
    root = tmp_path / "space"
    (root / "wd").mkdir(parents=True)
    settings.filesystem.roots = {"space": root}
    settings.filesystem.include_project_root = False
    (root / "wd" / "fib.py").write_text("def fib(n):\n    return n\n")
    (root / "wd" / "test_fib.py").write_text("def test():\n    assert True\n")
    return root


def _session(work_dir: str = "space/wd") -> WorkSession:
    products = [
        WorkProduct(path="space/wd/fib.py", kind="code", line_count=2),
        WorkProduct(path="space/wd/test_fib.py", kind="code", line_count=2),
    ]
    _v = RequirementStatus.VERIFIED
    reqs = [
        RequirementWork(
            requirement="provide the implementation",
            check=RequirementCheck("provide the implementation", _v, "present"),
        ),
        RequirementWork(
            requirement="include tests",
            check=RequirementCheck("include tests", _v, "a run passed"),
        ),
    ]
    return WorkSession(
        ref=AssignmentRef(
            source="classroom", source_id="w1", course_id="c1",
            title="Fibonacci", course_name="CS101",
        ),
        objective="prepare fibonacci",
        requirements=Requirements(),
        work_dir=work_dir,
        task_id="t-fib",
        products=products,
        requirement_work=reqs,
        outcome=PreparationOutcome.PREPARED,
        outcome_reason="2/2 verified",
    )


def _service(store: MemoryStore | None, *, clock: object | None = None) -> ReviewService:
    return ReviewService(ReviewStore(store), clock=clock)  # type: ignore[arg-type]


# --- the happy path -------------------------------------------------


def test_create_present_approve(space: Path, settings: Settings) -> None:
    svc = _service(MemoryStore(":memory:"))
    review = svc.create(_session(), session_id="s", account_label="college", settings=settings)
    assert review.status is ReviewStatus.READY_FOR_REVIEW
    svc.present(review.review_id)

    approved = svc.approve(review.review_id, actor="human:cli", settings=settings)
    assert approved.status is ReviewStatus.APPROVED
    assert approved.decided_by == "human:cli"


# --- §9: a decision must come from a person -----------------------


def test_a_non_human_actor_is_refused(space: Path, settings: Settings) -> None:
    svc = _service(MemoryStore(":memory:"))
    review = svc.create(_session(), session_id="s", account_label="college", settings=settings)
    for bad in ("", "agent", "model", "tool:approve_review", "system"):
        with pytest.raises(ReviewInvalid):
            svc.approve(review.review_id, actor=bad, settings=settings)
    assert svc.get(review.review_id).status is ReviewStatus.READY_FOR_REVIEW


# --- §15: fail closed --------------------------------------------


def test_unknown_review_id_is_refused(settings: Settings) -> None:
    svc = _service(MemoryStore(":memory:"))
    with pytest.raises(ReviewInvalid):
        svc.approve("rev-nope", actor="human:cli", settings=settings)


def test_double_approval_is_refused(space: Path, settings: Settings) -> None:
    svc = _service(MemoryStore(":memory:"))
    review = svc.create(_session(), session_id="s", account_label="college", settings=settings)
    svc.approve(review.review_id, actor="human:cli", settings=settings)
    with pytest.raises(ReviewInvalid):
        svc.approve(review.review_id, actor="human:cli", settings=settings)


def test_approval_after_a_file_change_is_stale(space: Path, settings: Settings) -> None:
    svc = _service(MemoryStore(":memory:"))
    review = svc.create(_session(), session_id="s", account_label="college", settings=settings)
    (space / "wd" / "fib.py").write_text("def fib(n):\n    return n + 1  # edited\n")
    with pytest.raises(ReviewStale):
        svc.approve(review.review_id, actor="human:cli", settings=settings)
    assert svc.get(review.review_id).status is ReviewStatus.STALE


def test_approval_after_a_file_deletion_is_stale(space: Path, settings: Settings) -> None:
    svc = _service(MemoryStore(":memory:"))
    review = svc.create(_session(), session_id="s", account_label="college", settings=settings)
    (space / "wd" / "test_fib.py").unlink()
    with pytest.raises(ReviewStale):
        svc.approve(review.review_id, actor="human:cli", settings=settings)
    assert svc.get(review.review_id).status is ReviewStatus.STALE


def test_expired_review_is_stale(space: Path, settings: Settings) -> None:
    clock = {"t": 1000.0}
    svc = _service(MemoryStore(":memory:"), clock=lambda: clock["t"])
    review = svc.create(_session(), session_id="s", account_label="college", settings=settings)
    clock["t"] = review.expires_at + 1
    with pytest.raises(ReviewStale):
        svc.approve(review.review_id, actor="human:cli", settings=settings)
    assert svc.get(review.review_id).status is ReviewStatus.STALE


def test_a_new_review_supersedes_an_open_one(space: Path, settings: Settings) -> None:
    svc = _service(MemoryStore(":memory:"))
    first = svc.create(_session(), session_id="s", account_label="college", settings=settings)
    svc.approve(first.review_id, actor="human:cli", settings=settings)
    second = svc.create(_session(), session_id="s", account_label="college", settings=settings)

    assert svc.get(first.review_id).status is ReviewStatus.STALE  # approval no longer applies
    assert second.review_id != first.review_id
    assert svc.get(second.review_id).status is ReviewStatus.READY_FOR_REVIEW


# --- §12 rejection / change requests -----------------------------


def test_reject_is_terminal_and_changes_nothing(space: Path, settings: Settings) -> None:
    from jarvis.core.assignments.review import ReviewDecision

    svc = _service(MemoryStore(":memory:"))
    review = svc.create(_session(), session_id="s", account_label="college", settings=settings)
    svc.decide(
        review.review_id, ReviewDecision.REJECT, actor="human:cli",
        settings=settings, reason="not my style",
    )
    got = svc.get(review.review_id)
    assert got.status is ReviewStatus.REJECTED
    assert got.reason == "not my style"
    # a rejected review takes no further decision
    with pytest.raises(ReviewInvalid):
        svc.approve(review.review_id, actor="human:cli", settings=settings)
    # files untouched
    assert (space / "wd" / "fib.py").read_text().startswith("def fib")


def test_changes_requested_invalidates_the_review(space: Path, settings: Settings) -> None:
    from jarvis.core.assignments.review import ReviewDecision

    svc = _service(MemoryStore(":memory:"))
    review = svc.create(_session(), session_id="s", account_label="college", settings=settings)
    svc.decide(
        review.review_id, ReviewDecision.REQUEST_CHANGES, actor="human:cli",
        settings=settings, reason="add edge cases",
    )
    assert svc.get(review.review_id).status is ReviewStatus.CHANGES_REQUESTED
    with pytest.raises(ReviewInvalid):
        svc.approve(review.review_id, actor="human:cli", settings=settings)


# --- §32 / §33: persistence and restart --------------------------


def test_survives_a_process_restart(space: Path, settings: Settings, tmp_path: Path) -> None:
    db = tmp_path / "jarvis.db"

    store1 = MemoryStore(db)
    svc1 = _service(store1)
    review = svc1.create(_session(), session_id="s", account_label="college", settings=settings)
    review_id = review.review_id
    store1.close()  # the process ends

    # a fresh process: new store over the same file, new service
    store2 = MemoryStore(db)
    svc2 = _service(store2)
    recovered = svc2.get(review_id)
    assert recovered is not None
    assert recovered.status is ReviewStatus.READY_FOR_REVIEW
    assert recovered.fingerprint == review.fingerprint

    approved = svc2.approve(review_id, actor="human:cli", settings=settings)
    assert approved.status is ReviewStatus.APPROVED
    store2.close()


def test_restart_then_file_changed_during_downtime_is_stale(
    space: Path, settings: Settings, tmp_path: Path
) -> None:
    db = tmp_path / "jarvis.db"
    store1 = MemoryStore(db)
    review = _service(store1).create(
        _session(), session_id="s", account_label="college", settings=settings
    )
    store1.close()

    (space / "wd" / "fib.py").write_text("def fib(n):\n    return 0  # changed while off\n")

    store2 = MemoryStore(db)
    with pytest.raises(ReviewStale):
        _service(store2).approve(review.review_id, actor="human:cli", settings=settings)
    assert _service(store2).get(review.review_id).status is ReviewStatus.STALE
    store2.close()


def test_missing_persisted_state_fails_closed(settings: Settings, tmp_path: Path) -> None:
    # the in-memory fallback: a review created here is not on disk, so a "fresh process"
    # (a store with nothing in it) cannot find it and must refuse.
    svc_mem = _service(None)
    review = svc_mem.create(
        WorkSession(
            ref=AssignmentRef(
                source="classroom", source_id="w", course_id="c", title="T", course_name="C"
            ),
            objective="x", requirements=Requirements(), task_id="t",
        ),
        session_id="s", account_label="unknown", settings=settings,
    )
    fresh = _service(MemoryStore(tmp_path / "other.db"))
    assert fresh.get(review.review_id) is None
    with pytest.raises(ReviewInvalid):
        fresh.approve(review.review_id, actor="human:cli", settings=settings)


# --- audit --------------------------------------------------------


def test_audit_records_the_lifecycle_without_file_contents(
    space: Path, settings: Settings, tmp_path: Path
) -> None:
    import json

    from jarvis.core.audit.log import AuditLog

    jsonl = tmp_path / "audit.jsonl"
    svc = ReviewService(ReviewStore(MemoryStore(":memory:")), audit=AuditLog(jsonl_path=jsonl))
    review = svc.create(_session(), session_id="s", account_label="college", settings=settings)
    svc.approve(review.review_id, actor="human:cli", settings=settings)

    rows = [json.loads(x) for x in jsonl.read_text().splitlines() if x]
    actions = [r["action"] for r in rows]
    assert "review_created" in actions and "review_approved" in actions
    blob = jsonl.read_text()
    assert "def fib" not in blob  # no file contents
    assert "return n" not in blob
    approved_row = next(r for r in rows if r["action"] == "review_approved")
    assert approved_row["detail"]["fingerprint"] == review.fingerprint
    assert approved_row["detail"]["decided_by"] == "human:cli"
