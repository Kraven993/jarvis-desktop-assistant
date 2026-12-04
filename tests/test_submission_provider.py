"""§7 / §22 / §21.F: the mock backend, and the boundary that keeps a real one out.

    .venv\\Scripts\\python.exe -m pytest tests/test_submission_provider.py -q

The registry refuses anything that does not declare itself simulated, at registration
*and* at every retrieval. The mock then has to be able to produce every branch the
service must handle -- success, already in, refusal, transient failure, timeout,
malformed body, wrong destination, wrong attachments -- because a workflow that has only
ever seen the happy path is not a workflow anyone should trust with a deadline.
"""

from __future__ import annotations

from typing import Any

import pytest

from jarvis.google.classroom.mock_submission import (
    MOCK_PROVIDER_NAME,
    MockBehaviour,
    MockClassroomSubmissionProvider,
    MockSubmissionRefused,
    MockSubmissionTimeout,
)
from jarvis.google.classroom.submission_provider import (
    LIVE_PROVIDER_NAME,
    ClassroomSubmissionProvider,
    SubmissionProviderRefused,
    SubmissionProviderRegistry,
    assert_simulated,
)


def _mock(behaviour: MockBehaviour = MockBehaviour.SUCCEED) -> MockClassroomSubmissionProvider:
    provider = MockClassroomSubmissionProvider(behaviour=behaviour)
    provider.seed("c1", "w1", submission_id="sub-1", state="CREATED")
    return provider


# --- §22: the real provider cannot be reached ----------------------


class _PretendLiveProvider:
    """What a live Classroom adapter would look like. Must never be accepted."""

    name = LIVE_PROVIDER_NAME
    simulated = False

    async def read_submission(self, **_: Any) -> dict[str, Any]:  # pragma: no cover
        raise AssertionError("a live provider must never be reached")

    async def turn_in(self, **_: Any) -> dict[str, Any]:  # pragma: no cover
        raise AssertionError("a live provider must never be reached")

    async def verify_submission(self, **_: Any) -> dict[str, Any]:  # pragma: no cover
        raise AssertionError("a live provider must never be reached")


class _SneakyProvider(_PretendLiveProvider):
    """A live adapter wearing a different name. Still refused: it is not simulated."""

    name = "classroom-production"
    simulated = False


def test_registering_a_live_provider_is_refused() -> None:
    registry = SubmissionProviderRegistry()
    with pytest.raises(SubmissionProviderRefused) as caught:
        registry.register(_PretendLiveProvider())  # type: ignore[arg-type]
    assert "simulated" in str(caught.value)
    assert registry.provider is None


def test_renaming_a_live_provider_does_not_get_it_in() -> None:
    registry = SubmissionProviderRegistry()
    with pytest.raises(SubmissionProviderRefused):
        registry.register(_SneakyProvider())  # type: ignore[arg-type]


def test_the_reserved_live_name_is_refused_even_if_it_claims_to_be_simulated() -> None:
    class _Liar(_PretendLiveProvider):
        simulated = True

    with pytest.raises(SubmissionProviderRefused) as caught:
        assert_simulated(_Liar())
    assert LIVE_PROVIDER_NAME in str(caught.value)


def test_a_provider_assigned_directly_is_still_refused_on_retrieval() -> None:
    """The check runs again in ``require``, so bypassing ``register`` gains nothing."""
    registry = SubmissionProviderRegistry()
    registry._provider = _PretendLiveProvider()  # type: ignore[assignment]
    with pytest.raises(SubmissionProviderRefused):
        registry.require()


def test_an_incomplete_object_is_not_a_provider() -> None:
    class _Half:
        name = "half-mock"
        simulated = True

        async def read_submission(self, **_: Any) -> dict[str, Any]:  # pragma: no cover
            return {}

    with pytest.raises(SubmissionProviderRefused) as caught:
        assert_simulated(_Half())
    assert "turn_in" in str(caught.value)


def test_an_empty_registry_refuses_rather_than_returning_none() -> None:
    with pytest.raises(SubmissionProviderRefused):
        SubmissionProviderRegistry().require()


def test_the_mock_is_accepted_and_satisfies_the_protocol() -> None:
    registry = SubmissionProviderRegistry()
    provider = _mock()
    registry.register(provider)
    assert registry.require() is provider
    assert provider.name == MOCK_PROVIDER_NAME != LIVE_PROVIDER_NAME
    assert isinstance(provider, ClassroomSubmissionProvider)


# --- §21.F: every branch the service has to handle ------------------


async def test_read_is_a_pure_read() -> None:
    provider = _mock()
    state = await provider.read_submission(course_id="c1", coursework_id="w1")
    assert state["state"] == "CREATED"
    assert provider.turn_in_count == 0


async def test_success_turns_in_with_the_attachments_it_was_given() -> None:
    provider = _mock()
    result = await provider.turn_in(
        course_id="c1", coursework_id="w1", submission_id="sub-1",
        attachments=("hash-a", "hash-b"),
    )
    assert result["outcome"] == "submitted"
    after = await provider.verify_submission(
        course_id="c1", coursework_id="w1", submission_id="sub-1"
    )
    assert after["state"] == "TURNED_IN"
    assert after["attachments"] == ["hash-a", "hash-b"]


async def test_already_turned_in_short_circuits_without_resubmitting() -> None:
    provider = MockClassroomSubmissionProvider()
    provider.seed("c1", "w1", state="TURNED_IN", attachments=("old",))
    result = await provider.turn_in(
        course_id="c1", coursework_id="w1", submission_id="sub-1", attachments=("new",)
    )
    assert result["outcome"] == "already_submitted"
    assert result["attachments"] == ["old"]  # the original set is untouched


async def test_refusal_raises() -> None:
    provider = _mock(MockBehaviour.REJECT)
    with pytest.raises(MockSubmissionRefused):
        await provider.turn_in(
            course_id="c1", coursework_id="w1", submission_id="sub-1", attachments=()
        )


async def test_transient_failure_reports_failed_and_does_not_turn_in() -> None:
    provider = _mock(MockBehaviour.TRANSIENT_FAILURE)
    result = await provider.turn_in(
        course_id="c1", coursework_id="w1", submission_id="sub-1", attachments=()
    )
    assert result["outcome"] == "failed"
    after = await provider.verify_submission(
        course_id="c1", coursework_id="w1", submission_id="sub-1"
    )
    assert after["state"] == "CREATED"


async def test_timeout_raises_but_the_attempt_still_counted() -> None:
    """The dangerous branch: the request left, and its fate is unknown."""
    provider = _mock(MockBehaviour.TIMEOUT)
    with pytest.raises(MockSubmissionTimeout):
        await provider.turn_in(
            course_id="c1", coursework_id="w1", submission_id="sub-1", attachments=()
        )
    assert provider.turn_in_count == 1


async def test_malformed_response_has_no_outcome_field() -> None:
    provider = _mock(MockBehaviour.MALFORMED)
    result = await provider.turn_in(
        course_id="c1", coursework_id="w1", submission_id="sub-1", attachments=()
    )
    assert "outcome" not in result


async def test_destination_mismatch_reports_a_different_submission_id() -> None:
    provider = _mock(MockBehaviour.DESTINATION_MISMATCH)
    result = await provider.turn_in(
        course_id="c1", coursework_id="w1", submission_id="sub-1", attachments=("h",)
    )
    assert result["outcome"] == "submitted"
    assert result["submission_id"] != "sub-1"


async def test_attachment_mismatch_reports_a_different_set() -> None:
    provider = _mock(MockBehaviour.ATTACHMENT_MISMATCH)
    await provider.turn_in(
        course_id="c1", coursework_id="w1", submission_id="sub-1", attachments=("h",)
    )
    after = await provider.verify_submission(
        course_id="c1", coursework_id="w1", submission_id="sub-1"
    )
    assert after["attachments"] != ["h"]


async def test_an_unknown_assignment_is_refused_not_invented() -> None:
    provider = _mock()
    with pytest.raises(MockSubmissionRefused):
        await provider.read_submission(course_id="nope", coursework_id="nope")


def test_the_mock_touches_nothing_outside_the_process() -> None:
    """Structural: no network, no Google client, no filesystem."""
    import io
    import tokenize
    from pathlib import Path

    import jarvis.google.classroom.mock_submission as module

    src = Path(module.__file__).read_text(encoding="utf-8")
    code: list[str] = []
    for tok in tokenize.generate_tokens(io.StringIO(src).readline):
        if tok.type not in (tokenize.COMMENT, tokenize.STRING):
            code.append(tok.string)
    joined = " ".join(code).lower()
    for forbidden in (
        "googleapiclient", "urllib", "requests", "socket", "http", "aiohttp",
        "open(", "pathlib", "subprocess",
    ):
        assert forbidden not in joined, forbidden
