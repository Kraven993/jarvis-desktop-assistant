"""§4-§15 / §21.B,D,E,G,H,K: every gate on the way to a submission, and past it.

    .venv\\Scripts\\python.exe -m pytest tests/test_submission_service.py -q

The rules this file exists to hold in place:

* a Phase 7C ``APPROVED`` review is required and is **not** submission permission;
* a confirmation binds to one intent fingerprint, is single-use and expires;
* the final preflight re-reads the world and aborts on any movement;
* already turned in means nothing is sent;
* an inconclusive attempt is never retried automatically;
* a provider's "success" is not a submission until verification agrees.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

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
from jarvis.core.assignments.review_service import ReviewService
from jarvis.core.assignments.review_store import ReviewStore
from jarvis.core.assignments.submission import (
    StagingState,
    SubmissionArtifact,
    SubmissionDestination,
    SubmissionInvalid,
    SubmissionStale,
    SubmissionState,
)
from jarvis.core.assignments.submission_service import SubmissionService
from jarvis.core.assignments.submission_store import SubmissionStore
from jarvis.core.assignments.workbench import RequirementWork, WorkSession
from jarvis.google.classroom.mock_submission import (
    MockBehaviour,
    MockClassroomSubmissionProvider,
)
from jarvis.google.classroom.submission_provider import SubmissionProviderRegistry
from jarvis.memory.store import MemoryStore


@pytest.fixture
def space(settings: Settings, tmp_path: Path) -> Path:
    root = tmp_path / "space"
    (root / "wd").mkdir(parents=True)
    (root / "wd" / "fib.py").write_text("def fib(n):\n    return n\n")
    (root / "wd" / "test_fib.py").write_text("def test():\n    assert True\n")
    settings.filesystem.roots = {"space": root}
    settings.filesystem.include_project_root = False
    return root


def _session() -> WorkSession:
    products = [
        WorkProduct(path="space/wd/fib.py", kind="code", line_count=2),
        WorkProduct(path="space/wd/test_fib.py", kind="code", line_count=2),
    ]
    checks = [
        RequirementWork(
            requirement="provide the implementation",
            check=RequirementCheck(
                "provide the implementation", RequirementStatus.VERIFIED, "present"
            ),
        )
    ]
    return WorkSession(
        ref=AssignmentRef(
            source="classroom", source_id="w1", course_id="c1",
            title="Fibonacci", course_name="CS101",
        ),
        objective="prepare fibonacci",
        requirements=Requirements(),
        work_dir="space/wd",
        task_id="t-fib",
        products=products,
        requirement_work=checks,
        outcome=PreparationOutcome.PREPARED,
        outcome_reason="1/1 verified",
    )


class _Stack:
    """A whole submission stack over one in-memory database and one mock backend."""

    def __init__(
        self,
        settings: Settings,
        *,
        behaviour: MockBehaviour = MockBehaviour.SUCCEED,
        state: str = "CREATED",
        clock: Any = None,
        store: MemoryStore | None = None,
    ) -> None:
        self.db = store or MemoryStore(":memory:")
        self.reviews = ReviewService(ReviewStore(self.db))
        self.provider = MockClassroomSubmissionProvider(behaviour=behaviour)
        self.provider.seed("c1", "w1", submission_id="sub-1", state=state)
        self.registry = SubmissionProviderRegistry()
        self.registry.register(self.provider)
        self.submissions = SubmissionService(
            SubmissionStore(self.db), self.registry, reviews=self.reviews,
            clock=clock or (lambda: 1000.0),
        )
        self.settings = settings

    def approved_review(self) -> Any:
        review = self.reviews.create(
            _session(), session_id="s", account_label="student@college.edu",
            settings=self.settings,
        )
        return self.reviews.approve(review.review_id, actor="human:cli", settings=self.settings)

    def artifacts(self, review: Any) -> tuple[SubmissionArtifact, ...]:
        return tuple(
            SubmissionArtifact(
                path=p.path, filename=p.path.rsplit("/", 1)[-1], kind=p.kind,
                size_bytes=p.size_bytes, sha256=p.sha256,
            )
            for p in review.snapshot.products
        )

    def destination(self, **over: Any) -> SubmissionDestination:
        base: dict[str, Any] = {
            "provider": self.provider.name, "account_role": "college",
            "account_key": "student@college.edu", "course_id": "c1",
            "coursework_id": "w1", "destination_id": "sub-1",
            "course_name": "CS101", "coursework_title": "Fibonacci",
        }
        base.update(over)
        return SubmissionDestination(**base)

    def intent(self, *, state: str = "CREATED", **over: Any) -> Any:
        review = over.pop("review", None) or self.approved_review()
        return self.submissions.build_intent(
            review=review,
            destination=over.pop("destination", None) or self.destination(),
            artifacts=over.pop("artifacts", None) or self.artifacts(review),
            observed_state=state,
            **over,
        )


# --- §4: the approved review is required, and is not permission ----


def test_an_unapproved_review_blocks_submission(settings: Settings, space: Path) -> None:
    stack = _Stack(settings)
    review = stack.reviews.create(
        _session(), session_id="s", account_label="a", settings=settings
    )  # READY_FOR_REVIEW, never approved
    _, blockers = stack.submissions.check_review(review.review_id, settings)
    assert blockers and "not approved" in blockers[0]


def test_an_approved_review_whose_files_changed_blocks(
    settings: Settings, space: Path
) -> None:
    stack = _Stack(settings)
    review = stack.approved_review()
    (space / "wd" / "fib.py").write_text("def fib(n):\n    return n + 1\n")
    _, blockers = stack.submissions.check_review(review.review_id, settings)
    assert blockers and "changed after it was approved" in blockers[0]


def test_approval_alone_does_not_produce_a_confirmation(
    settings: Settings, space: Path
) -> None:
    """The heart of §4: approving the work is a different decision from submitting it."""
    stack = _Stack(settings)
    intent = stack.intent()
    confirmation, reason = stack.submissions.usable_confirmation(intent)
    assert confirmation is None
    assert "separate, explicit decision" in reason


# --- §5: preflight is read-only and names its blockers -------------


def test_preflight_reports_a_ready_submission(settings: Settings, space: Path) -> None:
    stack = _Stack(settings)
    review = stack.approved_review()
    report = stack.submissions.preflight(
        review=review, destination=stack.destination(),
        artifacts=stack.artifacts(review), observed_state="CREATED",
        settings=settings, account_label="student@college.edu",
    )
    assert report.ok and not report.blockers
    rendered = report.render()
    assert "SUBMISSION PREFLIGHT" in rendered and "nothing was submitted" in rendered.lower()
    assert "simulated" in rendered.lower()  # the mock backend is called out
    assert stack.provider.turn_in_count == 0


def test_preflight_blocks_an_already_submitted_assignment(
    settings: Settings, space: Path
) -> None:
    stack = _Stack(settings, state="TURNED_IN")
    review = stack.approved_review()
    report = stack.submissions.preflight(
        review=review, destination=stack.destination(),
        artifacts=stack.artifacts(review), observed_state="TURNED_IN", settings=settings,
    )
    assert not report.ok
    assert any("already TURNED_IN" in b for b in report.blockers)


def test_preflight_warns_about_a_late_submission(settings: Settings, space: Path) -> None:
    stack = _Stack(settings)
    review = stack.approved_review()
    report = stack.submissions.preflight(
        review=review, destination=stack.destination(),
        artifacts=stack.artifacts(review), observed_state="CREATED",
        settings=settings, would_be_late=True,
    )
    assert report.ok  # late is a warning, not a blocker
    assert any("late" in w for w in report.warnings)


def test_preflight_blocks_with_no_destination(settings: Settings, space: Path) -> None:
    stack = _Stack(settings)
    review = stack.approved_review()
    report = stack.submissions.preflight(
        review=review, destination=None, artifacts=stack.artifacts(review),
        observed_state="CREATED", settings=settings,
    )
    assert not report.ok
    assert any("never inferred" in b for b in report.blockers)


def test_preflight_notes_that_staging_is_not_submission(
    settings: Settings, space: Path
) -> None:
    stack = _Stack(settings)
    review = stack.approved_review()
    report = stack.submissions.preflight(
        review=review, destination=stack.destination(),
        artifacts=stack.artifacts(review), observed_state="CREATED",
        settings=settings, staging=StagingState.NOT_STAGED,
    )
    assert any("storage, not submission" in w for w in report.warnings)


# --- §8: the confirmation ------------------------------------------


def test_only_a_human_actor_may_confirm(settings: Settings, space: Path) -> None:
    stack = _Stack(settings)
    intent = stack.intent()
    for bad in ("", "agent", "model", "tool", "system", "assistant"):
        with pytest.raises(SubmissionInvalid):
            stack.submissions.confirm(intent.intent_id, actor=bad)


def test_a_confirmation_authorises_exactly_one_attempt(
    settings: Settings, space: Path
) -> None:
    stack = _Stack(settings)
    intent = stack.intent()
    stack.submissions.confirm(intent.intent_id, actor="human:cli")
    live, reason = stack.submissions.usable_confirmation(intent)
    assert live is not None and not reason


def test_a_confirmation_expires(settings: Settings, space: Path) -> None:
    clock = {"t": 1000.0}
    stack = _Stack(settings, clock=lambda: clock["t"])
    intent = stack.intent()
    confirmation = stack.submissions.confirm(intent.intent_id, actor="human:cli")
    clock["t"] = confirmation.expires_at + 1
    live, reason = stack.submissions.usable_confirmation(intent)
    assert live is None and "expired" in reason


def test_confirming_an_unknown_submission_is_refused(
    settings: Settings, space: Path
) -> None:
    stack = _Stack(settings)
    with pytest.raises(SubmissionInvalid):
        stack.submissions.confirm("int-nope", actor="human:cli")


# --- §10-11: the gates at execution time ---------------------------


async def test_the_happy_path_submits_and_verifies(
    settings: Settings, space: Path
) -> None:
    stack = _Stack(settings)
    intent = stack.intent()
    confirmation = stack.submissions.confirm(intent.intent_id, actor="human:cli")
    result, verification = await stack.submissions.execute(
        intent.intent_id, confirmation_id=confirmation.confirmation_id, settings=settings
    )
    assert result.state is SubmissionState.SUBMITTED
    assert verification.conclusive_success
    assert verification.state is SubmissionState.SUBMITTED
    assert stack.provider.turn_in_count == 1


async def test_execution_without_a_confirmation_is_refused(
    settings: Settings, space: Path
) -> None:
    stack = _Stack(settings)
    intent = stack.intent()
    with pytest.raises(SubmissionInvalid):
        await stack.submissions.execute(
            intent.intent_id, confirmation_id="cnf-invented", settings=settings
        )
    assert stack.provider.turn_in_count == 0


async def test_a_replayed_confirmation_is_refused(settings: Settings, space: Path) -> None:
    """§12: one confirmation, one attempt. A second use submits nothing."""
    stack = _Stack(settings)
    intent = stack.intent()
    confirmation = stack.submissions.confirm(intent.intent_id, actor="human:cli")
    await stack.submissions.execute(
        intent.intent_id, confirmation_id=confirmation.confirmation_id, settings=settings
    )
    with pytest.raises(SubmissionInvalid):
        await stack.submissions.execute(
            intent.intent_id, confirmation_id=confirmation.confirmation_id, settings=settings
        )
    assert stack.provider.turn_in_count == 1


async def test_a_changed_review_aborts_before_anything_is_sent(
    settings: Settings, space: Path
) -> None:
    stack = _Stack(settings)
    intent = stack.intent()
    confirmation = stack.submissions.confirm(intent.intent_id, actor="human:cli")
    (space / "wd" / "fib.py").write_text("def fib(n):\n    return 0  # edited\n")
    with pytest.raises(SubmissionStale):
        await stack.submissions.execute(
            intent.intent_id, confirmation_id=confirmation.confirmation_id, settings=settings
        )
    assert stack.provider.turn_in_count == 0


async def test_a_moved_classroom_state_aborts(settings: Settings, space: Path) -> None:
    """§11: the final preflight re-reads, and any movement is an abort, not a repair."""
    stack = _Stack(settings)
    intent = stack.intent()
    confirmation = stack.submissions.confirm(intent.intent_id, actor="human:cli")
    stack.provider.submissions[("c1", "w1")].state = "RECLAIMED_BY_STUDENT"
    with pytest.raises(SubmissionStale) as caught:
        await stack.submissions.execute(
            intent.intent_id, confirmation_id=confirmation.confirmation_id, settings=settings
        )
    assert "changed" in str(caught.value)
    assert stack.provider.turn_in_count == 0


async def test_a_moved_destination_aborts(settings: Settings, space: Path) -> None:
    stack = _Stack(settings)
    intent = stack.intent()
    confirmation = stack.submissions.confirm(intent.intent_id, actor="human:cli")
    stack.provider.submissions[("c1", "w1")].submission_id = "sub-elsewhere"
    with pytest.raises(SubmissionStale):
        await stack.submissions.execute(
            intent.intent_id, confirmation_id=confirmation.confirmation_id, settings=settings
        )
    assert stack.provider.turn_in_count == 0


async def test_a_provider_mismatch_aborts(settings: Settings, space: Path) -> None:
    stack = _Stack(settings)
    intent = stack.intent(destination=stack.destination(provider="some-other-backend"))
    confirmation = stack.submissions.confirm(intent.intent_id, actor="human:cli")
    with pytest.raises(SubmissionStale):
        await stack.submissions.execute(
            intent.intent_id, confirmation_id=confirmation.confirmation_id, settings=settings
        )
    assert stack.provider.turn_in_count == 0


# --- §12: idempotency ----------------------------------------------


async def test_already_turned_in_sends_nothing(settings: Settings, space: Path) -> None:
    stack = _Stack(settings, state="CREATED")
    intent = stack.intent()
    confirmation = stack.submissions.confirm(intent.intent_id, actor="human:cli")
    # somebody handed it in between the confirmation and the attempt
    stack.provider.submissions[("c1", "w1")].state = "TURNED_IN"
    result, verification = await stack.submissions.execute(
        intent.intent_id, confirmation_id=confirmation.confirmation_id, settings=settings
    )
    assert result.state is SubmissionState.ALREADY_SUBMITTED
    assert verification.state is SubmissionState.ALREADY_SUBMITTED
    assert stack.provider.turn_in_count == 0
    assert "already" in verification.headline().lower()


# --- §13-14: outcomes stay distinct, and success is verified -------


async def test_a_transient_failure_is_failed_not_submitted(
    settings: Settings, space: Path
) -> None:
    stack = _Stack(settings, behaviour=MockBehaviour.TRANSIENT_FAILURE)
    intent = stack.intent()
    confirmation = stack.submissions.confirm(intent.intent_id, actor="human:cli")
    result, verification = await stack.submissions.execute(
        intent.intent_id, confirmation_id=confirmation.confirmation_id, settings=settings
    )
    assert result.state is SubmissionState.FAILED
    assert not verification.conclusive_success


async def test_a_refusal_is_policy_refused(settings: Settings, space: Path) -> None:
    stack = _Stack(settings, behaviour=MockBehaviour.REJECT)
    intent = stack.intent()
    confirmation = stack.submissions.confirm(intent.intent_id, actor="human:cli")
    result, _ = await stack.submissions.execute(
        intent.intent_id, confirmation_id=confirmation.confirmation_id, settings=settings
    )
    assert result.state is SubmissionState.POLICY_REFUSED


async def test_a_timeout_is_inconclusive_and_never_retried(
    settings: Settings, space: Path
) -> None:
    """§12: the request may have arrived. One attempt, then stop and say so."""
    stack = _Stack(settings, behaviour=MockBehaviour.TIMEOUT)
    intent = stack.intent()
    confirmation = stack.submissions.confirm(intent.intent_id, actor="human:cli")
    result, verification = await stack.submissions.execute(
        intent.intent_id, confirmation_id=confirmation.confirmation_id, settings=settings
    )
    assert result.state is SubmissionState.INCONCLUSIVE
    assert verification.state is SubmissionState.INCONCLUSIVE
    assert "INCONCLUSIVE" in verification.headline()
    assert stack.provider.turn_in_count == 1  # exactly one attempt, not two

    # and the spent confirmation means an automatic retry is impossible
    with pytest.raises(SubmissionInvalid):
        await stack.submissions.execute(
            intent.intent_id, confirmation_id=confirmation.confirmation_id, settings=settings
        )
    assert stack.provider.turn_in_count == 1


async def test_a_malformed_response_is_inconclusive_not_success(
    settings: Settings, space: Path
) -> None:
    stack = _Stack(settings, behaviour=MockBehaviour.MALFORMED)
    intent = stack.intent()
    confirmation = stack.submissions.confirm(intent.intent_id, actor="human:cli")
    result, verification = await stack.submissions.execute(
        intent.intent_id, confirmation_id=confirmation.confirmation_id, settings=settings
    )
    assert result.state is SubmissionState.INCONCLUSIVE
    assert not verification.conclusive_success


async def test_a_wrong_destination_is_not_reported_as_submitted(
    settings: Settings, space: Path
) -> None:
    """The provider claims success against the wrong id. Verification refuses it."""
    stack = _Stack(settings, behaviour=MockBehaviour.DESTINATION_MISMATCH)
    intent = stack.intent()
    confirmation = stack.submissions.confirm(intent.intent_id, actor="human:cli")
    result, verification = await stack.submissions.execute(
        intent.intent_id, confirmation_id=confirmation.confirmation_id, settings=settings
    )
    assert result.claims_success
    assert not verification.conclusive_success
    assert verification.state is SubmissionState.INCONCLUSIVE


async def test_a_wrong_attachment_set_is_not_reported_as_submitted(
    settings: Settings, space: Path
) -> None:
    stack = _Stack(settings, behaviour=MockBehaviour.ATTACHMENT_MISMATCH)
    intent = stack.intent()
    confirmation = stack.submissions.confirm(intent.intent_id, actor="human:cli")
    _, verification = await stack.submissions.execute(
        intent.intent_id, confirmation_id=confirmation.confirmation_id, settings=settings
    )
    assert not verification.attachments_match
    assert not verification.conclusive_success


# --- §15: conservative recovery ------------------------------------


async def test_the_status_check_is_read_only(settings: Settings, space: Path) -> None:
    """The only automatic follow-up to an inconclusive attempt: a read."""
    stack = _Stack(settings, behaviour=MockBehaviour.TIMEOUT)
    intent = stack.intent()
    confirmation = stack.submissions.confirm(intent.intent_id, actor="human:cli")
    await stack.submissions.execute(
        intent.intent_id, confirmation_id=confirmation.confirmation_id, settings=settings
    )
    before = stack.provider.turn_in_count
    verification = await stack.submissions.status_check(intent.intent_id)
    assert stack.provider.turn_in_count == before  # nothing was written
    assert verification.state is SubmissionState.INCONCLUSIVE


async def test_a_status_check_can_prove_it_did_land(
    settings: Settings, space: Path
) -> None:
    stack = _Stack(settings, behaviour=MockBehaviour.TIMEOUT)
    intent = stack.intent()
    confirmation = stack.submissions.confirm(intent.intent_id, actor="human:cli")
    await stack.submissions.execute(
        intent.intent_id, confirmation_id=confirmation.confirmation_id, settings=settings
    )
    # it turns out the request did arrive after all
    record = stack.provider.submissions[("c1", "w1")]
    record.state = "TURNED_IN"
    record.attachments = tuple(sorted(a.sha256 for a in intent.artifacts))
    verification = await stack.submissions.status_check(intent.intent_id)
    assert verification.conclusive_success
    assert stack.provider.turn_in_count == 1


# --- §21.K: persistence across a restart ----------------------------


async def test_a_confirmation_survives_a_restart(
    settings: Settings, space: Path, tmp_path: Path
) -> None:
    db_path = tmp_path / "jarvis.db"
    first = _Stack(settings, store=MemoryStore(db_path))
    intent = first.intent()
    confirmation = first.submissions.confirm(intent.intent_id, actor="human:cli")
    intent_id, confirmation_id = intent.intent_id, confirmation.confirmation_id
    first.db.close()

    second = _Stack(settings, store=MemoryStore(db_path))
    recovered = second.submissions.get_intent(intent_id)
    assert recovered is not None
    assert recovered.fingerprint() == intent.fingerprint()
    result, verification = await second.submissions.execute(
        intent_id, confirmation_id=confirmation_id, settings=settings
    )
    assert verification.conclusive_success
    assert result.state is SubmissionState.SUBMITTED
    second.db.close()


async def test_artifacts_changed_during_downtime_abort_after_a_restart(
    settings: Settings, space: Path, tmp_path: Path
) -> None:
    db_path = tmp_path / "jarvis.db"
    first = _Stack(settings, store=MemoryStore(db_path))
    intent = first.intent()
    confirmation = first.submissions.confirm(intent.intent_id, actor="human:cli")
    ids = (intent.intent_id, confirmation.confirmation_id)
    first.db.close()

    (space / "wd" / "fib.py").write_text("def fib(n):\n    return 999  # changed\n")

    second = _Stack(settings, store=MemoryStore(db_path))
    with pytest.raises(SubmissionStale):
        await second.submissions.execute(ids[0], confirmation_id=ids[1], settings=settings)
    assert second.provider.turn_in_count == 0
    second.db.close()


def test_a_missing_confirmation_record_fails_closed(
    settings: Settings, space: Path, tmp_path: Path
) -> None:
    """An in-memory confirmation is invisible to a fresh process. Refuse, do not assume."""
    stack = _Stack(settings, store=None)
    intent = stack.intent()
    other = SubmissionService(
        SubmissionStore(MemoryStore(tmp_path / "other.db")),
        stack.registry, reviews=stack.reviews,
    )
    assert other.get_intent(intent.intent_id) is None


# --- audit ----------------------------------------------------------


async def test_audit_records_the_lifecycle_without_file_contents(
    settings: Settings, space: Path, tmp_path: Path
) -> None:
    import json

    from jarvis.core.audit.log import AuditLog

    jsonl = tmp_path / "audit.jsonl"
    stack = _Stack(settings)
    stack.submissions = SubmissionService(
        SubmissionStore(stack.db), stack.registry, reviews=stack.reviews,
        audit=AuditLog(jsonl_path=jsonl), clock=lambda: 1000.0,
    )
    intent = stack.intent()
    confirmation = stack.submissions.confirm(intent.intent_id, actor="human:cli")
    await stack.submissions.execute(
        intent.intent_id, confirmation_id=confirmation.confirmation_id, settings=settings
    )

    rows = [json.loads(x) for x in jsonl.read_text().splitlines() if x]
    actions = [r["action"] for r in rows]
    assert "submission_intent_built" in actions
    assert "submission_confirmed" in actions
    assert "submission_attempted" in actions
    assert "submission_finished" in actions

    blob = jsonl.read_text()
    assert "def fib" not in blob and "return n" not in blob  # no file contents
    assert "token" not in blob.lower() and "password" not in blob.lower()

    finished = next(r for r in rows if r["action"] == "submission_finished")
    assert finished["detail"]["intent_fingerprint"] == intent.fingerprint()
    assert finished["detail"]["verified"] is True
    assert finished["detail"]["actor"] == "human:cli"
