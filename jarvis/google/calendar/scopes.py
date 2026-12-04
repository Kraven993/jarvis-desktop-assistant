"""Exactly which Google Calendar access JARVIS asks for.

Two scopes, both read-only, both verified against Google's current Calendar
authorization guide:

=================================================  ==================================
``calendar.events.readonly``                       ``events.list`` / ``events.get``
``calendar.calendarlist.readonly``                 ``calendarList.list`` / ``.get``
=================================================  ==================================

**Why not the single ``calendar.readonly``.** It would cover both and is one line
shorter, but Google describes it as "see and download *any* calendar you can access" --
the whole Calendar surface, settings and ACLs included. The two scopes above are
strictly narrower and are exactly what the four methods in :mod:`.api` need. Google's
own guidance says to use ``calendar.events.readonly`` when an application only displays
events, and that is all this one does.

**Why ``calendarList`` rather than ``calendars``.** The ``Calendars`` resource would
need ``calendar.calendars.readonly`` on top. It is unnecessary: a ``CalendarList`` entry
already carries the id, name, description, timezone, primary flag and access role, which
is the whole of :class:`~jarvis.google.calendar.models.Calendar`. So "get a calendar" is
served from the list the user is subscribed to, and a third scope is not requested.

Both are classified by Google as **sensitive** scopes -- not restricted, which is the
tier Gmail and broad Drive access sit in. Sensitive means a *published* app needs OAuth
verification; an app in Testing works for accounts listed as test users, which is how
this one runs.

:func:`assert_read_only` enforces all of the above at import time, so a future edit that
pastes in ``calendar.events`` (Google names the mutating variant by dropping the suffix)
fails the test suite rather than quietly asking a user to consent to write access.
"""

from __future__ import annotations

_PREFIX = "https://www.googleapis.com/auth/"

#: Read events on the user's calendars. Never create, move, or delete one.
EVENTS_READONLY = f"{_PREFIX}calendar.events.readonly"

#: Read the list of calendars the user is subscribed to, with their names and zones.
CALENDARLIST_READONLY = f"{_PREFIX}calendar.calendarlist.readonly"

#: The complete set. Passed to ``credentials_for`` / ``authenticate``.
CALENDAR_READONLY_SCOPES: tuple[str, ...] = (
    EVENTS_READONLY,
    CALENDARLIST_READONLY,
)

#: Scope suffixes that are read-only in Google's naming. Anything else under
#: ``calendar.`` grants writes.
_ALLOWED = frozenset(CALENDAR_READONLY_SCOPES)

#: Substrings that mark a scope as another product, or as reaching past reading events.
#: ``acls`` and ``settings`` are included even in their ``.readonly`` forms: sharing
#: permissions and account settings are not needed to answer "what do I have tomorrow",
#: and asking for them would be scope creep dressed as read-only.
_FORBIDDEN_MARKERS = (
    "gmail",
    "drive",
    "classroom",
    "contacts",
    "spreadsheets",
    "documents",
    "calendar.acls",
    "calendar.settings",
    "calendar.addons",
    "calendar.app.created",
)


def assert_read_only(scopes: tuple[str, ...] = CALENDAR_READONLY_SCOPES) -> None:
    """Raise unless every scope is one of the two read-only Calendar scopes.

    Called at import and asserted by the test suite. Deliberately an allow-list rather
    than a pattern check: ``calendar.events.owned.readonly`` would pass a "ends with
    .readonly" test while being a scope nobody here decided to ask for, and the point of
    this function is that the set is closed.
    """
    for scope in scopes:
        if not scope.startswith(f"{_PREFIX}calendar."):
            raise ValueError(f"{scope!r} is not a Google Calendar scope")
        if not scope.endswith(".readonly"):
            raise ValueError(
                f"{scope!r} is not read-only. Phase 3C may not request write access."
            )
        lowered = scope.lower()
        for marker in _FORBIDDEN_MARKERS:
            if marker in lowered:
                raise ValueError(
                    f"{scope!r} reaches beyond reading the user's own calendars "
                    f"({marker!r})."
                )
        if scope not in _ALLOWED:
            raise ValueError(
                f"{scope!r} is not one of the two Calendar scopes Phase 3C declared. "
                "Adding a scope is a deliberate decision, not an import-time surprise."
            )


assert_read_only()
