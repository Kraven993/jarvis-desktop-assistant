"""The only place a Google Calendar client object exists.

Everything above this file works in :mod:`.models` dataclasses. Everything below is
``googleapiclient``. That line is the whole point of the module: it is a small, fully
mockable surface (:class:`CalendarApi`), so the service and tool layers can be tested
end to end without a network, and there is exactly one file to read when asking "can
JARVIS change my calendar?".

**The answer is no, structurally.** This protocol declares four methods and all four
are ``list`` or ``get``. There is no ``insert``, ``update``, ``patch``, ``delete``,
``move``, ``import``, ``quickAdd``, ACL method or settings method anywhere -- not
commented out, not behind a flag. The discovery client makes all of those available on
the resource object it builds; nothing here calls them, and adding one would mean
adding a method to a protocol whose docstring says it must not exist.

Two more structural points:

* **No caller supplies a URL or an endpoint.** Every method takes ids and typed
  parameters; there is nothing a model could fill in that would reach a different API.
* **Recurring events are expanded by Google, not by us.** ``singleEvents=True`` asks
  Calendar to return concrete instances rather than the underlying series with its
  RRULE, so nothing here has to reimplement RFC 5545 -- which is the sort of thing that
  looks fine until the first event that skips a week or shifts for a public holiday.
  ``orderBy="startTime"`` is only legal alongside it, which is the other reason.
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Any, Protocol

from jarvis.google.calendar.errors import (
    CalendarApiDisabled,
    CalendarAuthorizationRequired,
    CalendarError,
    CalendarNotFound,
    CalendarPermissionDenied,
    CalendarRateLimited,
    CalendarTransientError,
    CalendarUnavailable,
)
from jarvis.google.pagination import Page
from jarvis.google.redact import redact

log = logging.getLogger("jarvis.google.calendar.api")

#: Calendar's literal for "the signed-in user's own calendar". The only calendar
#: identifier this module ever invents; anything else came from a listing.
PRIMARY = "primary"

#: Google's page-size caps for the two endpoints used here. Asking for more is an
#: error, not a bigger page.
CALENDAR_LIST_PAGE_SIZE = 250
EVENTS_PAGE_SIZE = 250


class CalendarApi(Protocol):
    """Read-only access to Calendar. Four methods, all of them reads."""

    def list_calendars(self, *, page_token: str | None, page_size: int) -> Page: ...

    def get_calendar(self, *, calendar_id: str) -> dict[str, Any]: ...

    def list_events(
        self,
        *,
        calendar_id: str,
        time_min: datetime,
        time_max: datetime,
        page_token: str | None,
        page_size: int,
        show_deleted: bool,
    ) -> Page: ...

    def get_event(self, *, calendar_id: str, event_id: str) -> dict[str, Any]: ...


class GoogleCalendarApi:
    """The real one: Google's discovery client, wrapped and narrowed.

    Blocking. Callers run it through ``asyncio.to_thread`` -- the same boundary the TTS,
    command and Classroom layers use -- so the Qt loop keeps painting while a request is
    in flight.
    """

    def __init__(self, credentials: Any) -> None:
        try:
            from googleapiclient.discovery import build
        except ImportError as exc:
            raise CalendarUnavailable(
                "the Google API client is not installed.",
                remediation='Install it with: pip install -e ".[calendar]"',
            ) from exc

        try:
            # cache_discovery=False: the default on-disk discovery cache warns noisily
            # under oauth2client-less installs and buys nothing for one short-lived
            # client.
            self._service = build(
                "calendar", "v3", credentials=credentials, cache_discovery=False
            )
        except Exception as exc:
            raise _translate(exc, "could not connect to Google Calendar") from None

    # --- calendars -------------------------------------------------------

    def list_calendars(
        self, *, page_token: str | None, page_size: int = CALENDAR_LIST_PAGE_SIZE
    ) -> Page:
        request = self._service.calendarList().list(
            maxResults=min(page_size, CALENDAR_LIST_PAGE_SIZE),
            pageToken=page_token,
            # Calendars the user removed from their list are not calendars they have.
            showDeleted=False,
            # Hidden ones are, though: hiding is a display choice in the Calendar UI,
            # and "what's on my calendar" should still count a hidden work calendar.
            showHidden=True,
        )
        payload = self._execute(request, "list calendars")
        return Page(
            items=payload.get("items") or [],
            next_page_token=payload.get("nextPageToken"),
        )

    def get_calendar(self, *, calendar_id: str) -> dict[str, Any]:
        """One calendar, from the user's own list.

        ``calendarList.get`` rather than ``calendars.get``: the entry carries the name,
        description, timezone, primary flag and access role, which is everything the
        domain model holds, and it needs no additional OAuth scope.
        """
        request = self._service.calendarList().get(calendarId=calendar_id)
        return self._execute(request, "read a calendar")

    # --- events ----------------------------------------------------------

    def list_events(
        self,
        *,
        calendar_id: str,
        time_min: datetime,
        time_max: datetime,
        page_token: str | None,
        page_size: int = EVENTS_PAGE_SIZE,
        show_deleted: bool = False,
    ) -> Page:
        """Events overlapping ``[time_min, time_max)``.

        Google's bounds are worth stating exactly, because they are not the obvious
        ones: ``timeMin`` is an exclusive lower bound on an event's **end**, and
        ``timeMax`` an exclusive upper bound on its **start**. The effect is overlap
        semantics -- a lecture that started before the window and is still running is
        returned, and so is a conference spanning the whole of it. That is what makes
        "what do I have now" and "anything this week" work without extra arithmetic.
        """
        request = self._service.events().list(
            calendarId=calendar_id,
            timeMin=_rfc3339(time_min),
            timeMax=_rfc3339(time_max),
            # Expand recurrences server-side; see the module docstring.
            singleEvents=True,
            orderBy="startTime",
            showDeleted=show_deleted,
            maxResults=min(page_size, EVENTS_PAGE_SIZE),
            pageToken=page_token,
        )
        payload = self._execute(request, "list events")
        return Page(
            items=payload.get("items") or [],
            next_page_token=payload.get("nextPageToken"),
        )

    def get_event(self, *, calendar_id: str, event_id: str) -> dict[str, Any]:
        request = self._service.events().get(calendarId=calendar_id, eventId=event_id)
        return self._execute(request, "read an event")

    # --- plumbing --------------------------------------------------------

    def _execute(self, request: Any, what: str) -> dict[str, Any]:
        try:
            result = request.execute()
        except Exception as exc:
            raise _translate(exc, f"could not {what}") from None
        return result if isinstance(result, dict) else {}


def _rfc3339(moment: datetime) -> str:
    """Google requires an offset. A naive datetime here would be a bug, not a default.

    ``timeMin``/``timeMax`` are documented as "RFC3339 timestamp with mandatory time
    zone offset". Sending one without would either be rejected or, worse, interpreted
    in a zone nobody chose -- so an aware datetime is a precondition and saying so here
    is cheaper than debugging an eight-hour shift later.
    """
    if moment.tzinfo is None:
        raise CalendarError(
            "an internal time range had no timezone attached.",
            remediation="This is a bug in JARVIS, not a problem with your account.",
        )
    return moment.isoformat()


def _translate(exc: Exception, what: str) -> CalendarError:
    """Turn a Google client exception into something a user can act on.

    Messages go through ``redact`` first: an ``HttpError`` stringifies with the request
    URI, and a request URI can carry a token.

    Imported lazily: by the time this runs, ``googleapiclient.discovery.build`` has
    already succeeded once (it is what constructs the client this module wraps), so
    ``httplib2`` -- its own transitive dependency -- is guaranteed importable here. A
    module-level import would instead make merely *importing* this file require the
    optional extra, which the constructor's own lazy import of ``googleapiclient``
    deliberately does not.
    """
    import httplib2

    status = getattr(exc, "status_code", None)
    detail = redact(getattr(exc, "reason", None) or exc)
    lowered = str(detail).lower()

    if status == 401:
        return CalendarAuthorizationRequired(
            "Google rejected the stored credentials.",
            remediation="Run `jarvis calendar login` to authorise again.",
        )
    if status == 403:
        # Checked before the scope and project markers: Calendar reports its own quota
        # exhaustion as a 403 rather than a 429, and reading that as a permissions
        # problem would send someone to re-authorise something that is already fine.
        rate_markers = ("usage limits", "rate limit", "ratelimit", "quota exceeded")
        if any(marker in lowered for marker in rate_markers):
            return CalendarRateLimited(
                "Google is rate-limiting Calendar requests.",
                remediation="Wait a minute and try again.",
            )
        if "insufficient" in lowered and "scope" in lowered:
            return CalendarAuthorizationRequired(
                "the signed-in account has not granted Calendar access.",
                remediation="Run `jarvis calendar login` and approve the request.",
            )
        # A domain block and an unticked project checkbox use similar words and have
        # nothing in common: one needs a Workspace administrator, the other needs the
        # owner of the Cloud project. Ordered so the administrator case wins.
        domain_markers = ("admin_policy_enforced", "disabled for this domain", "org_internal")
        if any(marker in lowered for marker in domain_markers):
            return CalendarPermissionDenied(
                "the account's Google Workspace administrator has not allowed this app "
                "to use the Calendar API.",
                remediation=(
                    "Only a Workspace administrator can change this, in the Admin "
                    "console under Security > Access and data control > API controls. "
                    "Read-only Calendar access is what would need approving."
                ),
            )
        disabled_markers = ("has not been used", "is disabled", "accessnotconfig")
        if any(marker in lowered for marker in disabled_markers):
            return CalendarApiDisabled(
                "the Google Calendar API is not enabled on this Cloud project.",
                remediation=(
                    "Enable it at console.cloud.google.com > APIs & Services > Library "
                    "> Google Calendar API, then try again."
                ),
            )
        return CalendarPermissionDenied(
            f"Google refused the request: {detail}",
            remediation=(
                "The signed-in account may not have access to that calendar. "
                "`jarvis calendar calendars` lists the ones it can read."
            ),
        )
    if status == 404:
        return CalendarNotFound(
            f"{what}: no such calendar or event for this account.",
            remediation="Use `jarvis calendar calendars` to see the available calendars.",
        )
    if status == 410:
        # Google uses 410 Gone for an expired sync token. Nothing here syncs, but a
        # 410 on a range query means the window is too far in the past to serve.
        return CalendarError(f"{what}: Google says that request is no longer valid.")
    if status == 429:
        return CalendarRateLimited(
            "Google is rate-limiting Calendar requests.",
            remediation="Wait a minute and try again.",
        )
    if status is not None and 500 <= int(status) < 600:
        return CalendarTransientError(f"Google Calendar is having trouble ({status}).")
    if isinstance(exc, (OSError, httplib2.HttpLib2Error)):
        # httplib2 raises its own exception family (ServerNotFoundError on a DNS
        # failure, ProxiesUnavailableError, ...) for exactly the network conditions
        # OSError already covers -- none of them are OSError subclasses, so without
        # this a transient DNS hiccup fell through to the generic, permanent-sounding
        # CalendarError below instead of the transient one.
        return CalendarTransientError(f"{what}: the network is unavailable.")
    return CalendarError(f"{what}: {detail}")
