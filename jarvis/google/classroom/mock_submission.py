"""A deterministic Classroom submission backend that touches nothing.

This is the only submission provider Phase 7D registers. It exists so the whole
lifecycle -- turn in, already turned in, refusal, transient failure, timeout, malformed
response, wrong destination, wrong attachments -- can be exercised for real against the
real gates, without a single request leaving the process.

**It behaves like an adapter, not like a test double with special privileges.** The
service above it does not know it is a mock: it goes through the same protocol, its
"success" is still only a claim until :meth:`verify_submission` reads the state back,
and its responses are treated as untrusted content exactly like a real provider's would
be. A mock that answered "user approved, submit now" gets precisely as far as a real
Classroom returning the same string: nowhere.

Behaviour is scripted through :class:`MockBehaviour` so a test can ask for a timeout or
a malformed response without patching anything.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

log = logging.getLogger("jarvis.google.classroom.mock_submission")

#: The provider name that appears in destinations and the audit trail. Deliberately not
#: "classroom": nothing should be able to confuse this with the live integration.
MOCK_PROVIDER_NAME = "classroom-mock"


class MockBehaviour(StrEnum):
    """What the next ``turn_in`` should do. Every branch the service must handle."""

    SUCCEED = "succeed"
    ALREADY_SUBMITTED = "already_submitted"
    REJECT = "reject"
    """The backend refuses -- a closed assignment, a policy, a permission."""

    TRANSIENT_FAILURE = "transient_failure"
    TIMEOUT = "timeout"
    """The request goes out and no answer comes back. The dangerous one."""

    MALFORMED = "malformed"
    """A 200 with a body that does not mean anything."""

    DESTINATION_MISMATCH = "destination_mismatch"
    """It succeeds -- against the wrong submission id."""

    ATTACHMENT_MISMATCH = "attachment_mismatch"
    """It succeeds with a different attachment set than was sent."""


class MockSubmissionTimeout(Exception):
    """The mock's stand-in for a request whose fate is unknown."""


class MockSubmissionRefused(Exception):
    """The mock's stand-in for a backend that said no."""


@dataclass
class _MockSubmission:
    """One assignment's submission, as this fake Classroom remembers it."""

    submission_id: str
    state: str = "CREATED"
    attachments: tuple[str, ...] = ()
    late: bool = False
    turn_in_calls: int = 0


@dataclass
class MockClassroomSubmissionProvider:
    """A Classroom submission backend that lives entirely in a dict."""

    name: str = MOCK_PROVIDER_NAME
    simulated: bool = True
    behaviour: MockBehaviour = MockBehaviour.SUCCEED
    #: (course_id, coursework_id) -> submission
    submissions: dict[tuple[str, str], _MockSubmission] = field(default_factory=dict)
    #: Every call made, so a test can prove a second write never happened.
    calls: list[str] = field(default_factory=list)

    # --- setup ---------------------------------------------------------

    def seed(
        self,
        course_id: str,
        coursework_id: str,
        *,
        submission_id: str = "sub-1",
        state: str = "CREATED",
        attachments: tuple[str, ...] = (),
        late: bool = False,
    ) -> None:
        """Put an assignment into the fake Classroom. Not part of the protocol."""
        self.submissions[(course_id, coursework_id)] = _MockSubmission(
            submission_id=submission_id, state=state, attachments=attachments, late=late
        )

    def _get(self, course_id: str, coursework_id: str) -> _MockSubmission:
        found = self.submissions.get((course_id, coursework_id))
        if found is None:
            raise MockSubmissionRefused(
                f"no submission record for {course_id}/{coursework_id}"
            )
        return found

    # --- the protocol --------------------------------------------------

    async def read_submission(
        self, *, course_id: str, coursework_id: str
    ) -> dict[str, Any]:
        self.calls.append(f"read:{course_id}/{coursework_id}")
        found = self._get(course_id, coursework_id)
        return {
            "submission_id": found.submission_id,
            "state": found.state,
            "attachments": list(found.attachments),
            "late": found.late,
        }

    async def turn_in(
        self,
        *,
        course_id: str,
        coursework_id: str,
        submission_id: str,
        attachments: tuple[str, ...],
    ) -> dict[str, Any]:
        """The one consequential call. Records that it was made, whatever the outcome.

        ``turn_in_calls`` is incremented *before* the branch, so a test can prove that a
        timeout still counted as an attempt -- which is exactly why the service must not
        retry one.
        """
        self.calls.append(f"turn_in:{course_id}/{coursework_id}")
        found = self._get(course_id, coursework_id)
        found.turn_in_calls += 1

        if found.state == "TURNED_IN":
            return {"outcome": "already_submitted", "submission_id": found.submission_id,
                    "state": found.state, "attachments": list(found.attachments)}

        if self.behaviour is MockBehaviour.TIMEOUT:
            # The state is deliberately left unchanged: from the caller's side the
            # request's fate is genuinely unknown, which is the point of this branch.
            raise MockSubmissionTimeout(
                "the submission request timed out; the result is unknown"
            )
        if self.behaviour is MockBehaviour.REJECT:
            raise MockSubmissionRefused("the assignment is closed for submissions")
        if self.behaviour is MockBehaviour.TRANSIENT_FAILURE:
            return {"outcome": "failed", "detail": "the backend was briefly unavailable"}
        if self.behaviour is MockBehaviour.MALFORMED:
            return {"unexpected": "shape", "no_outcome_field": True}
        if self.behaviour is MockBehaviour.ALREADY_SUBMITTED:
            found.state = "TURNED_IN"
            return {"outcome": "already_submitted", "submission_id": found.submission_id,
                    "state": found.state, "attachments": list(found.attachments)}

        if self.behaviour is MockBehaviour.DESTINATION_MISMATCH:
            found.state = "TURNED_IN"
            found.attachments = tuple(attachments)
            return {"outcome": "submitted", "submission_id": "some-other-submission",
                    "state": found.state, "attachments": list(found.attachments)}

        if self.behaviour is MockBehaviour.ATTACHMENT_MISMATCH:
            found.state = "TURNED_IN"
            found.attachments = ("something-else",)
            return {"outcome": "submitted", "submission_id": found.submission_id,
                    "state": found.state, "attachments": list(found.attachments)}

        found.state = "TURNED_IN"
        found.attachments = tuple(attachments)
        return {
            "outcome": "submitted",
            "submission_id": found.submission_id,
            "state": found.state,
            "attachments": list(found.attachments),
        }

    async def verify_submission(
        self, *, course_id: str, coursework_id: str, submission_id: str
    ) -> dict[str, Any]:
        """Read the submission back. The authoritative check, and a pure read."""
        self.calls.append(f"verify:{course_id}/{coursework_id}")
        found = self._get(course_id, coursework_id)
        return {
            "submission_id": found.submission_id,
            "state": found.state,
            "attachments": list(found.attachments),
            "late": found.late,
        }

    # --- inspection for tests ------------------------------------------

    @property
    def turn_in_count(self) -> int:
        return sum(s.turn_in_calls for s in self.submissions.values())


__all__ = [
    "MOCK_PROVIDER_NAME",
    "MockBehaviour",
    "MockClassroomSubmissionProvider",
    "MockSubmissionRefused",
    "MockSubmissionTimeout",
]
