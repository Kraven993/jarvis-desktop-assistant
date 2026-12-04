"""What can go wrong reading Calendar, in terms a user can act on.

Every message here has been through :func:`jarvis.google.redact.redact` before it
leaves the package, for the same reason Phases 3A and 3B do it: an ``HttpError`` from
the discovery client carries the request URL, and a URL can carry a token.
"""

from __future__ import annotations

from jarvis.google.errors import GoogleAuthError


class CalendarError(GoogleAuthError):
    """Reading Google Calendar failed."""


class CalendarUnavailable(CalendarError):
    """The Google API client is not installed.

    Optional, like the voice extras: JARVIS runs fine without it and says so rather
    than failing to start.
    """


class CalendarAuthorizationRequired(CalendarError):
    """The signed-in account has not granted the Calendar scopes.

    Distinct from a generic auth failure because the cure is specific and the user
    should be told it exactly: run ``jarvis calendar login`` and approve. Scopes are
    never broadened silently mid-conversation.
    """


class CalendarApiDisabled(CalendarError):
    """The Calendar API is not enabled on the Google Cloud project.

    A different problem from the one below, despite the similar wording Google uses
    for both: this one is a checkbox the owner of the Cloud project can tick.
    """


class CalendarPermissionDenied(CalendarError):
    """Google refused the request for this account.

    Either a calendar the user cannot see, or -- on a school or work account -- an
    administrator policy, which is not something this machine can lift.
    """


class CalendarNotFound(CalendarError):
    """No such calendar or event, for this account.

    Its own class because it is routinely *not* an error worth alarming anyone about:
    a calendar id copied from somewhere stale, or an event that has since been deleted.
    """


class CalendarRateLimited(CalendarError):
    """Google is asking us to slow down. Transient; retrying later is reasonable."""


class CalendarTransientError(CalendarError):
    """A network blip or a 5xx from Google. Worth retrying, not worth reporting as broken."""
