"""§9 / §21.A: the submission intent fingerprint, and the state vocabulary.

    .venv\\Scripts\\python.exe -m pytest tests/test_submission_models.py -q

The same submission produces the same digest; changing any consequential detail --
an artifact, a hash, the destination, the account, the Classroom state, the review it
came from -- produces a different one. That is what makes a confirmation bind to one
exact submission and nothing else.
"""

from __future__ import annotations

from dataclasses import replace

import pytest

from jarvis.core.assignments.submission import (
    DEFAULT_CONFIRMATION_TTL_S,
    StagingState,
    SubmissionArtifact,
    SubmissionConfirmation,
    SubmissionDestination,
    SubmissionIntent,
    SubmissionOperation,
    SubmissionState,
    SubmissionVerification,
    new_confirmation_id,
    new_intent_id,
)


def _artifact(path: str = "documents/wd/fib.py", sha: str = "a" * 64) -> SubmissionArtifact:
    return SubmissionArtifact(
        path=path, filename=path.rsplit("/", 1)[-1], kind="code",
        size_bytes=120, sha256=sha,
    )


def _destination(**over: object) -> SubmissionDestination:
    base = {
        "provider": "classroom-mock", "account_role": "college",
        "account_key": "student@college.edu", "course_id": "c1",
        "coursework_id": "w1", "destination_id": "sub-1",
        "course_name": "CS101", "coursework_title": "Fibonacci",
    }
    base.update(over)
    return SubmissionDestination(**base)  # type: ignore[arg-type]


def _intent(**over: object) -> SubmissionIntent:
    base = {
        "intent_id": "int-fixed",
        "assignment_key": "classroom:w1:c1",
        "review_id": "rev-1",
        "review_fingerprint": "r" * 64,
        "destination": _destination(),
        "artifacts": (_artifact(),),
        "operation": SubmissionOperation.TURN_IN,
        "observed_submission_state": "CREATED",
        "due_local": "19 Sep 2026",
        "would_be_late": False,
        "created_at": 1000.0,
    }
    base.update(over)
    return SubmissionIntent(**base)  # type: ignore[arg-type]


# --- stability -----------------------------------------------------


def test_same_intent_same_fingerprint() -> None:
    assert _intent().fingerprint() == _intent().fingerprint()


def test_creation_time_is_not_in_the_fingerprint() -> None:
    """A digest that moved with the clock could never be re-checked."""
    assert _intent(created_at=1.0).fingerprint() == _intent(created_at=9e9).fingerprint()


def test_artifact_order_does_not_matter() -> None:
    a, b = _artifact("documents/a.py", "1" * 64), _artifact("documents/b.py", "2" * 64)
    assert _intent(artifacts=(a, b)).fingerprint() == _intent(artifacts=(b, a)).fingerprint()


# --- sensitivity ---------------------------------------------------


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("assignment_key", "classroom:OTHER:c1"),
        ("review_id", "rev-2"),
        ("review_fingerprint", "z" * 64),
        ("observed_submission_state", "TURNED_IN"),
        ("would_be_late", True),
    ],
)
def test_changing_any_consequential_field_changes_the_fingerprint(
    field: str, value: object
) -> None:
    assert _intent().fingerprint() != _intent(**{field: value}).fingerprint()


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("provider", "classroom"),
        ("account_role", "personal"),
        ("account_key", "someone.else@gmail.com"),
        ("course_id", "c2"),
        ("coursework_id", "w2"),
        ("destination_id", "sub-2"),
    ],
)
def test_changing_the_destination_changes_the_fingerprint(field: str, value: str) -> None:
    """§19: a destination-switch injection cannot reuse an existing confirmation."""
    moved = _intent(destination=_destination(**{field: value}))
    assert _intent().fingerprint() != moved.fingerprint()


def test_changing_an_artifact_hash_changes_the_fingerprint() -> None:
    assert _intent().fingerprint() != _intent(
        artifacts=(_artifact(sha="b" * 64),)
    ).fingerprint()


def test_replacing_an_artifact_changes_the_fingerprint() -> None:
    assert _intent().fingerprint() != _intent(
        artifacts=(_artifact("documents/wd/other.py"),)
    ).fingerprint()


def test_adding_an_artifact_changes_the_fingerprint() -> None:
    two = (_artifact(), _artifact("documents/wd/test_fib.py", "c" * 64))
    assert _intent().fingerprint() != _intent(artifacts=two).fingerprint()


def test_staging_a_different_copy_changes_the_fingerprint() -> None:
    """A staged Drive id is part of the submission, so swapping it invalidates it."""
    staged = replace(_artifact(), drive_file_id="drive-abc", staging=StagingState.STAGED)
    assert _intent().fingerprint() != _intent(artifacts=(staged,)).fingerprint()


# --- confirmations -------------------------------------------------


def _confirmation(intent: SubmissionIntent, **over: object) -> SubmissionConfirmation:
    base = {
        "confirmation_id": "cnf-1", "intent_id": intent.intent_id,
        "intent_fingerprint": intent.fingerprint(), "actor": "human:cli",
        "created_at": 1000.0, "expires_at": 1000.0 + DEFAULT_CONFIRMATION_TTL_S,
    }
    base.update(over)
    return SubmissionConfirmation(**base)  # type: ignore[arg-type]


def test_a_fresh_confirmation_matches_its_intent() -> None:
    intent = _intent()
    assert _confirmation(intent).why_unusable(intent, 1001.0) is None


def test_a_spent_confirmation_is_refused() -> None:
    intent = _intent()
    confirmation = _confirmation(intent)
    confirmation.consume(1001.0)
    reason = confirmation.why_unusable(intent, 1002.0)
    assert reason is not None and "already been used" in reason


def test_an_expired_confirmation_is_refused() -> None:
    intent = _intent()
    confirmation = _confirmation(intent)
    reason = confirmation.why_unusable(intent, confirmation.expires_at + 1)
    assert reason is not None and "expired" in reason


def test_a_confirmation_does_not_carry_to_a_changed_submission() -> None:
    intent = _intent()
    confirmation = _confirmation(intent)
    moved = _intent(artifacts=(_artifact(sha="9" * 64),))
    reason = confirmation.why_unusable(moved, 1001.0)
    assert reason is not None and "changed after you confirmed" in reason


def test_a_confirmation_for_another_intent_is_refused() -> None:
    intent = _intent()
    other = _confirmation(intent, intent_id="int-somethingelse")
    reason = other.why_unusable(intent, 1001.0)
    assert reason is not None and "different submission" in reason


# --- the state vocabulary -----------------------------------------


def test_only_two_states_count_as_submitted() -> None:
    counted = [s for s in SubmissionState if s.counts_as_submitted]
    assert set(counted) == {
        SubmissionState.SUBMITTED, SubmissionState.ALREADY_SUBMITTED
    }
    # staging and confirmation are emphatically not submission
    for state in (
        SubmissionState.STAGED, SubmissionState.CONFIRMED,
        SubmissionState.INTENT_BUILT, SubmissionState.APPROVED,
        SubmissionState.SUBMITTING, SubmissionState.INCONCLUSIVE,
    ):
        assert not state.counts_as_submitted


def test_the_outcomes_are_not_collapsed() -> None:
    """§13: every failure shape stays distinguishable."""
    for name in (
        "SUBMITTED", "ALREADY_SUBMITTED", "FAILED", "BLOCKED",
        "USER_DENIED", "INCONCLUSIVE", "POLICY_REFUSED",
    ):
        assert name in SubmissionState.__members__


def test_verification_needs_all_three_checks() -> None:
    ok = SubmissionVerification(
        state=SubmissionState.SUBMITTED, destination_matches=True,
        state_matches=True, attachments_match=True,
    )
    assert ok.conclusive_success
    for field in ("destination_matches", "state_matches", "attachments_match"):
        assert not replace(ok, **{field: False}).conclusive_success
    # and a claim of success with the wrong state is not success
    assert not replace(ok, state=SubmissionState.INCONCLUSIVE).conclusive_success


def test_describe_shows_the_destination_and_never_says_it_was_sent() -> None:
    text = _intent().describe()
    assert "Fibonacci" in text and "CS101" in text
    assert "classroom-mock" in text
    assert "would submit" in text.lower()
    assert "has been submitted" not in text.lower()


def test_audit_detail_carries_hashes_not_contents() -> None:
    detail = _intent().audit_detail()
    assert detail["intent_fingerprint"] == _intent().fingerprint()
    assert detail["artifact_hashes"] == ["a" * 64]
    blob = repr(detail)
    assert "def fib" not in blob and "token" not in blob


def test_ids_are_prefixed_and_unique() -> None:
    assert new_intent_id().startswith("int-") and new_intent_id() != new_intent_id()
    assert new_confirmation_id().startswith("cnf-")
