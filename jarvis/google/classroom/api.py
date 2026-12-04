"""The only place a Google API client object exists.

Everything above this file works in :mod:`.models` dataclasses. Everything below is
``googleapiclient``. That line is the whole point of the module: it is a small, fully
mockable surface (:class:`ClassroomApi`), so the service and tool layers can be tested
end to end without a network, and there is exactly one file to read when asking "can
JARVIS write to Classroom?".

**The answer is no, structurally.** This protocol declares five methods and all five
are ``list`` or ``get``. There is no ``create``, ``patch``, ``delete``, ``turnIn``,
``reclaim``, ``return`` or ``modifyAttachments`` anywhere -- not commented out, not
behind a flag. The discovery client makes those methods available on the resource
object it builds; nothing here calls them, and adding one would mean adding a method to
a protocol whose docstring says it must not exist.

The other structural guarantee: the only student identifier ever sent is the literal
``"me"``. There is no parameter, on any method here, that could carry another
student's id.
"""

from __future__ import annotations

import logging
from typing import Any, Protocol

from jarvis.google.classroom.errors import (
    ClassroomApiDisabled,
    ClassroomAuthorizationRequired,
    ClassroomError,
    ClassroomPermissionDenied,
    ClassroomRateLimited,
    ClassroomTransientError,
    ClassroomUnavailable,
)
from jarvis.google.classroom.pagination import DEFAULT_PAGE_SIZE, Page
from jarvis.google.redact import redact

log = logging.getLogger("jarvis.google.classroom.api")

#: The literal Classroom accepts for "whoever is holding this token". The only
#: identifier this module will ever send.
ME = "me"


class ClassroomApi(Protocol):
    """Read-only access to Classroom. Five methods, all of them reads."""

    def list_courses(
        self, *, states: tuple[str, ...], page_token: str | None, page_size: int
    ) -> Page: ...

    def list_coursework(
        self, *, course_id: str, page_token: str | None, page_size: int
    ) -> Page: ...

    def get_coursework(self, *, course_id: str, coursework_id: str) -> dict[str, Any]: ...

    def list_submissions(
        self,
        *,
        course_id: str,
        coursework_id: str,
        page_token: str | None,
        page_size: int,
    ) -> Page: ...

    def get_submission(
        self, *, course_id: str, coursework_id: str, submission_id: str
    ) -> dict[str, Any]: ...


class GoogleClassroomApi:
    """The real one: Google's discovery client, wrapped and narrowed.

    Blocking. Callers run it through ``asyncio.to_thread`` -- the same boundary the TTS
    and command tools use -- so the Qt loop keeps painting while a request is in flight.
    """

    def __init__(self, credentials: Any) -> None:
        try:
            from googleapiclient.discovery import build
        except ImportError as exc:
            raise ClassroomUnavailable(
                "the Google API client is not installed.",
                remediation='Install it with: pip install -e ".[classroom]"',
            ) from exc

        try:
            # cache_discovery=False: the default on-disk discovery cache warns noisily
            # under oauth2client-less installs and buys nothing for one short-lived
            # client.
            self._service = build(
                "classroom", "v1", credentials=credentials, cache_discovery=False
            )
        except Exception as exc:
            raise _translate(exc, "could not connect to Google Classroom") from None

    # --- courses ---------------------------------------------------------

    def list_courses(
        self, *, states: tuple[str, ...], page_token: str | None, page_size: int = DEFAULT_PAGE_SIZE
    ) -> Page:
        request = self._service.courses().list(
            # studentId="me" is what keeps this to the signed-in user's own courses.
            studentId=ME,
            courseStates=list(states) or None,
            pageSize=page_size,
            pageToken=page_token,
        )
        payload = self._execute(request, "list courses")
        return Page(
            items=payload.get("courses") or [],
            next_page_token=payload.get("nextPageToken"),
        )

    # --- coursework ------------------------------------------------------

    def list_coursework(
        self, *, course_id: str, page_token: str | None, page_size: int = DEFAULT_PAGE_SIZE
    ) -> Page:
        request = self._service.courses().courseWork().list(
            courseId=course_id,
            # PUBLISHED only: a DRAFT is a teacher's unfinished item that students
            # cannot see, and a DELETED one is gone. Neither is homework.
            courseWorkStates=["PUBLISHED"],
            orderBy="dueDate asc",
            pageSize=page_size,
            pageToken=page_token,
        )
        payload = self._execute(request, "list coursework")
        return Page(
            items=payload.get("courseWork") or [], next_page_token=payload.get("nextPageToken")
        )

    def get_coursework(self, *, course_id: str, coursework_id: str) -> dict[str, Any]:
        request = self._service.courses().courseWork().get(
            courseId=course_id, id=coursework_id
        )
        return self._execute(request, "read coursework")

    # --- submissions -----------------------------------------------------

    def list_submissions(
        self,
        *,
        course_id: str,
        coursework_id: str,
        page_token: str | None,
        page_size: int = DEFAULT_PAGE_SIZE,
    ) -> Page:
        """The student's own submissions.

        ``coursework_id="-"`` is Classroom's documented literal for "all coursework in
        this course", which turns the pending-assignments query from one request per
        assignment into one per course.
        """
        request = (
            self._service.courses()
            .courseWork()
            .studentSubmissions()
            .list(
                courseId=course_id,
                courseWorkId=coursework_id,
                userId=ME,  # never anything else
                pageSize=page_size,
                pageToken=page_token,
            )
        )
        payload = self._execute(request, "list submissions")
        return Page(
            items=payload.get("studentSubmissions") or [],
            next_page_token=payload.get("nextPageToken"),
        )

    def get_submission(
        self, *, course_id: str, coursework_id: str, submission_id: str
    ) -> dict[str, Any]:
        request = (
            self._service.courses()
            .courseWork()
            .studentSubmissions()
            .get(courseId=course_id, courseWorkId=coursework_id, id=submission_id)
        )
        return self._execute(request, "read submission")

    # --- plumbing --------------------------------------------------------

    def _execute(self, request: Any, what: str) -> dict[str, Any]:
        try:
            result = request.execute()
        except Exception as exc:
            raise _translate(exc, f"could not {what}") from None
        return result if isinstance(result, dict) else {}


def _translate(exc: Exception, what: str) -> ClassroomError:
    """Turn a Google client exception into something a user can act on.

    Messages go through ``redact`` first: an ``HttpError`` stringifies with the request
    URI, and a request URI can carry a token.

    Imported lazily: by the time this runs, ``googleapiclient.discovery.build`` has
    already succeeded once (it is what constructs the client this module wraps), so
    ``httplib2`` -- its own transitive dependency -- is guaranteed importable here. A
    module-level import would instead make merely *importing* this file require the
    optional classroom extra, which the constructor's own lazy import of
    ``googleapiclient`` deliberately does not.
    """
    import httplib2

    status = getattr(exc, "status_code", None)
    detail = redact(getattr(exc, "reason", None) or exc)

    if status == 401:
        return ClassroomAuthorizationRequired(
            "Google rejected the stored credentials.",
            remediation="Run `jarvis classroom login` to authorise again.",
        )
    if status == 403:
        lowered = str(detail).lower()
        if "insufficient" in lowered and "scope" in lowered:
            return ClassroomAuthorizationRequired(
                "the signed-in account has not granted Classroom access.",
                remediation="Run `jarvis classroom login` and approve the request.",
            )
        # Checked before the project-level markers below, and the order is load-bearing:
        # Classroom words a *domain* block as "Classroom API is disabled for this
        # domain", which the generic "is disabled" test would otherwise claim as an
        # unticked box in the Cloud console. The two look alike and have nothing in
        # common -- one is a checkbox the owner of the project can tick, the other is a
        # policy only a school administrator can lift.
        domain_markers = (
            "@classroomdisabled",
            "@classroomapidisabled",
            "disabled for this domain",
            "admin_policy_enforced",
        )
        if any(marker in lowered for marker in domain_markers):
            return ClassroomPermissionDenied(
                "the school's Google Workspace administrator has not allowed this app "
                "to use the Classroom API.",
                remediation=(
                    "Only a Workspace administrator can change this, in the Admin "
                    "console under Security > Access and data control > API controls. "
                    "Read-only Classroom access is what would need approving."
                ),
            )
        disabled_markers = ("has not been used", "is disabled", "accessnotconfig")
        if any(marker in lowered for marker in disabled_markers):
            return ClassroomApiDisabled(
                "the Google Classroom API is not enabled on this Cloud project.",
                remediation=(
                    "Enable it at console.cloud.google.com > APIs & Services > Library "
                    "> Google Classroom API, then try again."
                ),
            )
        return ClassroomPermissionDenied(
            f"Google refused the request: {detail}",
            remediation=(
                "Classroom needs a school (Google Workspace for Education) account; a "
                "personal gmail.com account has no Classroom data to read."
            ),
        )
    if status == 404:
        return ClassroomError(f"{what}: Google Classroom has no such item.")
    if status == 429:
        return ClassroomRateLimited(
            "Google is rate-limiting Classroom requests.",
            remediation="Wait a minute and try again.",
        )
    if status is not None and 500 <= int(status) < 600:
        return ClassroomTransientError(f"Google Classroom is having trouble ({status}).")
    if isinstance(exc, (OSError, httplib2.HttpLib2Error)):
        # httplib2 raises its own exception family (ServerNotFoundError on a DNS
        # failure, ProxiesUnavailableError, ...) for exactly the network conditions
        # OSError already covers -- none of them are OSError subclasses, so without
        # this a transient DNS hiccup fell through to the generic, permanent-sounding
        # ClassroomError below instead of the transient one.
        return ClassroomTransientError(f"{what}: the network is unavailable.")
    return ClassroomError(f"{what}: {detail}")
