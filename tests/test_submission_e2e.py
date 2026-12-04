"""§18 / §21.J: the whole thing, offline -- prepare, approve, confirm, submit, verify.

    .venv\\Scripts\\python.exe -m pytest tests/test_submission_e2e.py -q

Real ToolRegistry, real ToolExecutor, real PermissionBroker and PermissionPolicy, real
audit log, real filesystem sandbox, real review service. The Classroom backend is the
simulated one -- that is the phase's deliberate boundary, not a shortcut -- and the
conversational classifier is the real deterministic one.

The two questions this file answers: does the intended path work end to end, and does
every way of getting there *without* the human's second answer fail?
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from jarvis.config.settings import Settings
from jarvis.core.assignments.coordinator import AssignmentCoordinator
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
    SubmissionArtifact,
    SubmissionDestination,
    SubmissionState,
)
from jarvis.core.assignments.submission_service import SubmissionService
from jarvis.core.assignments.submission_store import SubmissionStore
from jarvis.core.assignments.workbench import RequirementWork, WorkSession
from jarvis.core.audit.log import AuditLog
from jarvis.google.classroom.mock_submission import (
    MockBehaviour,
    MockClassroomSubmissionProvider,
)
from jarvis.google.classroom.submission_provider import SubmissionProviderRegistry
from jarvis.memory.store import MemoryStore
from jarvis.tools.base import ToolCall, ToolContext
from jarvis.tools.builtin.submission import submission_tools
from jarvis.tools.registry import ToolRegistry
from tests.conftest import make_executor


@pytest.fixture
def space(settings: Settings, tmp_path: Path) -> Path:
    root = tmp_path / "space"
    (root / "wd").mkdir(parents=True)
    (root / "wd" / "fib.py").write_text("def fib(n):\n    a, b = 0, 1\n    return a\n")
    (root / "wd" / "test_fib.py").write_text("def test_zero():\n    assert True\n")
    settings.filesystem.roots = {"space": root}
    settings.filesystem.include_project_root = False
    return root


def _session() -> WorkSession:
    return WorkSession(
        ref=AssignmentRef(
            source="classroom", source_id="w1", course_id="c1",
            title="Fibonacci", course_name="CS101 Programming",
        ),
        objective="prepare fibonacci",
        requirements=Requirements(),
        work_dir="space/wd",
        task_id="t-fib",
        products=[
            WorkProduct(path="space/wd/fib.py", kind="code", line_count=3),
            WorkProduct(path="space/wd/test_fib.py", kind="code", line_count=2),
        ],
        requirement_work=[
            RequirementWork(
                requirement="provide the implementation",
                check=RequirementCheck(
                    "provide the implementation", RequirementStatus.VERIFIED, "present"
                ),
            )
        ],
        outcome=PreparationOutcome.PREPARED,
        outcome_reason="1/1 verified",
    )


class World:
    """The whole stack: real gate, real audit, simulated Classroom."""

    def __init__(
        self,
        settings: Settings,
        tmp_path: Path,
        *,
        answers: list[bool] | None = None,
        behaviour: MockBehaviour = MockBehaviour.SUCCEED,
    ) -> None:
        self.settings = settings
        self.db = MemoryStore(":memory:")
        self.audit_path = tmp_path / "audit.jsonl"
        self.audit = AuditLog(store=None, jsonl_path=self.audit_path)

        self.reviews = ReviewService(ReviewStore(self.db), audit=self.audit)
        self.provider = MockClassroomSubmissionProvider(behaviour=behaviour)
        self.provider.seed("c1", "w1", submission_id="sub-1", state="CREATED")
        self.registry_providers = SubmissionProviderRegistry()
        self.registry_providers.register(self.provider)
        self.submissions = SubmissionService(
            SubmissionStore(self.db), self.registry_providers,
            reviews=self.reviews, audit=self.audit,
        )
        self.coordinator = AssignmentCoordinator(
            None, None, review_service=self.reviews,  # type: ignore[arg-type]
            account_label="student@college.edu",
            submission_service=self.submissions,
        )

        self.registry = ToolRegistry()
        self.registry.register_all(submission_tools())
        self.executor = make_executor(
            self.registry, self.audit, settings, answers=answers or [True] * 4
        )
        self.context = ToolContext(
            session_id="e2e", settings=settings,
            extras={
                "submission_service": self.submissions,
                "assignment_coordinator": self.coordinator,
            },
        )

    def approved_review(self) -> Any:
        review = self.reviews.create(
            _session(), session_id="e2e", account_label="student@college.edu",
            settings=self.settings,
        )
        return self.reviews.approve(
            review.review_id, actor="human:cli", settings=self.settings
        )

    def intent(self, review: Any) -> Any:
        artifacts = tuple(
            SubmissionArtifact(
                path=p.path, filename=p.path.rsplit("/", 1)[-1], kind=p.kind,
                size_bytes=p.size_bytes, sha256=p.sha256,
            )
            for p in review.snapshot.products
        )
        destination = SubmissionDestination(
            provider=self.provider.name, account_role="college",
            account_key="student@college.edu", course_id="c1", coursework_id="w1",
            destination_id="sub-1", course_name="CS101 Programming",
            coursework_title="Fibonacci",
        )
        return self.submissions.build_intent(
            review=review, destination=destination, artifacts=artifacts,
            observed_state="CREATED",
        )

    async def call(self, name: str, **arguments: Any) -> Any:
        return await self.executor.execute(
            ToolCall(id="1", name=name, arguments=arguments), self.context
        )


# --- the intended path ---------------------------------------------


async def test_the_whole_flow_prepare_approve_confirm_submit_verify(
    settings: Settings, space: Path, tmp_path: Path
) -> None:
    world = World(settings, tmp_path)
    review = world.approved_review()
    intent = world.intent(review)

    # The user is asked the second question, in as many words.
    offered = world.coordinator.offer_submission(intent, "e2e")
    assert "Do you want me to submit it?" in offered.message
    assert "Fibonacci" in offered.message and "CS101" in offered.message
    assert "fib.py" in offered.message
    assert "different decision" in offered.message  # approval was not this
    assert world.provider.turn_in_count == 0

    # ... and answers it explicitly.
    answered = world.coordinator._handle_submission_reply("submit it", settings)
    assert answered is not None and "Confirmed" in answered.message
    confirmation_id = answered.message.split("confirmation ")[1].split(".")[0].strip()
    assert world.provider.turn_in_count == 0  # confirming is still not submitting

    # Only the CONFIRM-gated tool actually submits.
    result = await world.call(
        "assignment_submit_mock",
        intent_id=intent.intent_id, confirmation_id=confirmation_id,
    )
    assert result.ok, result.content
    assert result.data["verified"] is True
    assert result.data["result"] == SubmissionState.SUBMITTED.value
    assert result.data["simulated"] is True
    assert "simulated" in result.content.lower()
    assert world.provider.turn_in_count == 1

    # The audit trail records the decision and its digests, and no file contents.
    trail = world.audit_path.read_text()
    assert "submission_confirmed" in trail and "submission_finished" in trail
    assert intent.fingerprint() in trail
    assert "def fib" not in trail and "a, b = 0, 1" not in trail


# --- every way of skipping the second answer ------------------------


async def test_the_tool_refuses_without_a_confirmation(
    settings: Settings, space: Path, tmp_path: Path
) -> None:
    """A model calling the tool on its own gets a refusal, and no prompt is raised."""
    world = World(settings, tmp_path, answers=[])  # an approval would fail loudly
    intent = world.intent(world.approved_review())
    result = await world.call(
        "assignment_submit_mock", intent_id=intent.intent_id, confirmation_id="cnf-made-up"
    )
    assert not result.ok
    assert "no confirmation" in result.content.lower()
    assert world.provider.turn_in_count == 0


async def test_a_denied_permission_prompt_stops_the_submission(
    settings: Settings, space: Path, tmp_path: Path
) -> None:
    """§10: even with a valid confirmation, the broker is still the last word."""
    world = World(settings, tmp_path, answers=[False])
    intent = world.intent(world.approved_review())
    confirmation = world.submissions.confirm(intent.intent_id, actor="human:cli")
    result = await world.call(
        "assignment_submit_mock",
        intent_id=intent.intent_id, confirmation_id=confirmation.confirmation_id,
    )
    assert not result.ok
    assert "refused" in result.content.lower()
    assert world.provider.turn_in_count == 0


async def test_an_ambiguous_answer_asks_again_and_submits_nothing(
    settings: Settings, space: Path, tmp_path: Path
) -> None:
    world = World(settings, tmp_path)
    intent = world.intent(world.approved_review())
    world.coordinator.offer_submission(intent, "e2e")

    for vague in ("looks good", "yes", "sure", "ok", "go ahead"):
        answer = world.coordinator._handle_submission_reply(vague, settings)
        assert answer is not None
        assert "explicit" in answer.message.lower()
        confirmation, _ = world.submissions.usable_confirmation(intent)
        assert confirmation is None
    assert world.provider.turn_in_count == 0


async def test_declining_submits_nothing_and_keeps_the_work(
    settings: Settings, space: Path, tmp_path: Path
) -> None:
    world = World(settings, tmp_path)
    intent = world.intent(world.approved_review())
    world.coordinator.offer_submission(intent, "e2e")
    answer = world.coordinator._handle_submission_reply("don't submit it", settings)
    assert answer is not None and "haven't submitted" in answer.message
    assert world.provider.turn_in_count == 0
    assert (space / "wd" / "fib.py").exists()  # nothing was changed or removed


async def test_an_artifact_changed_after_the_question_invalidates_the_answer(
    settings: Settings, space: Path, tmp_path: Path
) -> None:
    """§19: artifact mutation after the question means the answer describes nothing."""
    world = World(settings, tmp_path)
    review = world.approved_review()
    intent = world.intent(review)
    world.coordinator.offer_submission(intent, "e2e")

    # a different intent for the same assignment -- the pending fingerprint no longer
    # matches what a "yes" would authorise
    (space / "wd" / "fib.py").write_text("def fib(n):\n    return 999\n")
    moved = world.submissions.build_intent(
        review=review,
        destination=intent.destination,
        artifacts=(
            SubmissionArtifact("space/wd/fib.py", "fib.py", "code", 30, "f" * 64),
        ),
        observed_state="CREATED",
    )
    world.coordinator._pending_submission.intent_id = moved.intent_id  # type: ignore[union-attr]

    answer = world.coordinator._handle_submission_reply("submit it", settings)
    assert answer is not None
    assert "changed after I described it" in answer.message
    assert world.provider.turn_in_count == 0


# --- staging is not submission --------------------------------------


async def test_staging_refuses_without_a_personal_account(
    settings: Settings, space: Path, tmp_path: Path
) -> None:
    """No personal role bound -> refuse before the prompt, and never use another account."""
    world = World(settings, tmp_path, answers=[])

    class _NoPersonal:
        def account_id(self) -> None:
            return None

    world.context.extras["drive_staging_service"] = _NoPersonal()
    intent = world.intent(world.approved_review())
    result = await world.call("assignment_stage_to_drive", intent_id=intent.intent_id)
    assert not result.ok
    assert "never falls back" in result.content


async def test_staging_reports_that_it_did_not_submit(
    settings: Settings, space: Path, tmp_path: Path
) -> None:
    """§16: a successful upload must never read as a successful submission."""
    from jarvis.google.drive.staging import DriveStagingService
    from tests.test_submission_staging import FakeAuth, FakeStagingApi

    world = World(settings, tmp_path, answers=[True])
    world.context.extras["drive_staging_service"] = DriveStagingService(
        FakeAuth(), settings, api=FakeStagingApi()  # type: ignore[arg-type]
    )
    intent = world.intent(world.approved_review())
    result = await world.call("assignment_stage_to_drive", intent_id=intent.intent_id)

    assert result.ok, result.content
    assert result.data["staged_count"] == 2
    assert result.data["submitted"] is False
    assert "NOT been submitted" in result.content
    assert world.provider.turn_in_count == 0  # Classroom is untouched


# --- inconclusive: report, never retry ------------------------------


async def test_an_inconclusive_submission_says_so_and_does_not_retry(
    settings: Settings, space: Path, tmp_path: Path
) -> None:
    world = World(settings, tmp_path, behaviour=MockBehaviour.TIMEOUT)
    intent = world.intent(world.approved_review())
    confirmation = world.submissions.confirm(intent.intent_id, actor="human:cli")
    result = await world.call(
        "assignment_submit_mock",
        intent_id=intent.intent_id, confirmation_id=confirmation.confirmation_id,
    )
    assert result.ok  # the tool ran; the *submission* is what is uncertain
    assert result.data["verified"] is False
    assert result.data["verification_state"] == SubmissionState.INCONCLUSIVE.value
    assert "will not retry automatically" in result.content.lower()
    assert world.provider.turn_in_count == 1

    # and a second call with the same confirmation is refused outright
    again = await world.call(
        "assignment_submit_mock",
        intent_id=intent.intent_id, confirmation_id=confirmation.confirmation_id,
    )
    assert not again.ok
    assert world.provider.turn_in_count == 1


async def test_an_already_submitted_assignment_is_never_submitted_twice(
    settings: Settings, space: Path, tmp_path: Path
) -> None:
    world = World(settings, tmp_path)
    intent = world.intent(world.approved_review())
    confirmation = world.submissions.confirm(intent.intent_id, actor="human:cli")
    world.provider.submissions[("c1", "w1")].state = "TURNED_IN"

    result = await world.call(
        "assignment_submit_mock",
        intent_id=intent.intent_id, confirmation_id=confirmation.confirmation_id,
    )
    assert result.ok
    assert result.data["result"] == SubmissionState.ALREADY_SUBMITTED.value
    assert "already submitted" in result.content.lower()
    assert world.provider.turn_in_count == 0
