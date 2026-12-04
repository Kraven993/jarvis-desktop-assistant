"""The submission provider contract, and the boundary that keeps it off real Classroom.

Phase 7D builds the whole submission machine -- intent, confirmation, execution gate,
verification, recovery -- and deliberately does **not** connect it to a real Google
Classroom. The reason is ordinary caution: a turn-in cannot be undone, the user cannot
safely test one against their college account, and a submission workflow that has never
been exercised end to end is not a workflow you want to debug on a real deadline.

So there is an interface, and exactly one implementation of it registered:

    SubmissionService -> ClassroomSubmissionProvider -> MockClassroomSubmissionProvider

:class:`SubmissionProviderRegistry` is the hard boundary. It refuses to hold anything
that does not declare ``simulated = True``, and it refuses at *registration* time rather
than at call time -- so a live provider cannot be reached even by a code path nobody
tested. That check is a property of the class, not of an environment variable: a
misconfigured env var is exactly the failure this is guarding against.

The real adapter is a future phase and will be reviewed on its own. Adding one means
deleting the assertion below, which is not something anybody does by accident.
"""

from __future__ import annotations

import logging
from typing import Any, Protocol, runtime_checkable

log = logging.getLogger("jarvis.google.classroom.submission_provider")

#: The provider name a real Classroom adapter would take. Reserved and refused here so
#: that registering one is a deliberate act against a failing assertion.
LIVE_PROVIDER_NAME = "classroom"


class SubmissionProviderRefused(Exception):
    """A provider was rejected by the registry. Carries the reason and the fix."""


@runtime_checkable
class ClassroomSubmissionProvider(Protocol):
    """What a submission backend must offer. Four operations, three of them reads.

    A future real adapter implements this same protocol, so nothing above it -- the
    intent, the confirmation gate, the executor tool, verification, recovery, the audit
    trail -- changes when it arrives.
    """

    name: str
    """A stable identifier that appears in the destination and the audit trail."""

    simulated: bool
    """True for a backend that touches nothing outside this process. The registry
    refuses anything else in this phase."""

    async def read_submission(self, *, course_id: str, coursework_id: str) -> dict[str, Any]:
        """The current submission as the backend sees it. Read-only.

        Returns at least ``{"submission_id", "state", "attachments", "late"}``.
        """
        ...

    async def turn_in(
        self,
        *,
        course_id: str,
        coursework_id: str,
        submission_id: str,
        attachments: tuple[str, ...],
    ) -> dict[str, Any]:
        """Attempt the one consequential operation. May fail, refuse, or time out.

        ``attachments`` are opaque handles the caller has already validated -- in this
        phase, the artifact digests. Returns ``{"outcome", ...}``; a raised exception and
        an ``outcome`` of ``"inconclusive"`` mean different things and both are handled.
        """
        ...

    async def verify_submission(
        self, *, course_id: str, coursework_id: str, submission_id: str
    ) -> dict[str, Any]:
        """Read the submission back after an attempt. The authoritative check."""
        ...


class SubmissionProviderRegistry:
    """Holds the one provider submission may use, and refuses every other kind.

    Deliberately not a lookup by name from configuration. The only way a provider gets
    in is a call to :meth:`register` with an object that declares itself simulated, and
    the check runs there -- before anything holds a reference to it.
    """

    def __init__(self) -> None:
        self._provider: ClassroomSubmissionProvider | None = None

    def register(self, provider: ClassroomSubmissionProvider) -> None:
        """Accept a provider, or refuse it loudly.

        Three checks, all of which must pass: it implements the protocol, it declares
        itself simulated, and its name is not the reserved live-Classroom one.
        """
        assert_simulated(provider)
        self._provider = provider
        log.info("submission provider registered: %s (simulated)", provider.name)

    @property
    def provider(self) -> ClassroomSubmissionProvider | None:
        return self._provider

    def require(self) -> ClassroomSubmissionProvider:
        """The provider, or a refusal naming why there is none.

        Re-asserts the safety property on the way out. A registry that was somehow
        mutated past :meth:`register` still cannot hand out a live adapter.
        """
        provider = self._provider
        if provider is None:
            raise SubmissionProviderRefused(
                "no submission provider is registered, so nothing can be submitted. "
                "This phase registers only the simulated Classroom backend."
            )
        assert_simulated(provider)
        return provider

    def clear(self) -> None:
        self._provider = None


def assert_simulated(provider: Any) -> None:
    """Raise unless ``provider`` is a simulated submission backend.

    The single choke point. Called at registration and again at every retrieval, so a
    live provider cannot be reached through the registry by any path -- including one
    that assigned the attribute directly.
    """
    name = getattr(provider, "name", None)
    if not isinstance(name, str) or not name:
        raise SubmissionProviderRefused(
            "a submission provider must declare a name; this one does not."
        )
    if not getattr(provider, "simulated", False):
        raise SubmissionProviderRefused(
            f"{name!r} is not a simulated submission provider. Phase 7D may not submit "
            "to a real Google Classroom: the workflow and its safety gates are being "
            "verified against a mock backend first. A live adapter is a separate phase "
            "and a separate review."
        )
    if name == LIVE_PROVIDER_NAME:
        raise SubmissionProviderRefused(
            f"{LIVE_PROVIDER_NAME!r} is the reserved name for the live Classroom "
            "adapter, which this phase does not implement or permit."
        )
    for method in ("read_submission", "turn_in", "verify_submission"):
        if not callable(getattr(provider, method, None)):
            raise SubmissionProviderRefused(
                f"{name!r} does not implement {method}(); it is not a submission provider."
            )


__all__ = [
    "LIVE_PROVIDER_NAME",
    "ClassroomSubmissionProvider",
    "SubmissionProviderRefused",
    "SubmissionProviderRegistry",
    "assert_simulated",
]
