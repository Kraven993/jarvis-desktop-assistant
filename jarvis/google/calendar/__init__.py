"""Google Calendar, read-only.

Phase 3C. JARVIS can answer "what do I have tomorrow?", "anything at 3pm?" and "when's
my next class?" -- and can do nothing else. There is no method here that creates, moves,
edits, deletes or responds to anything, no write scope is requested, and :mod:`.api`
declares a four-method read-only protocol so adding one would be a deliberate act
against a failing test.

Layering, the same as Classroom's:

    GoogleAuthService (Phase 3A)   credentials, scopes, refresh
            |
            v
    CalendarApi                    the only place a Google client is built
            |
            v
    CalendarService                typed operations, windows, filtering, ordering
            |
            v
    calendar_* tools               what the model can call

Authorising Calendar is *additive*: the consent request unions these scopes with
whatever the account already holds, so adding Calendar cannot cost an existing
Classroom grant.
"""

from __future__ import annotations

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
from jarvis.google.calendar.models import (
    AccessRole,
    Calendar,
    CalendarEvent,
    EventStatus,
    EventTime,
    TimeRange,
    day_range,
    days_range,
    humanise_day,
)
from jarvis.google.calendar.scopes import CALENDAR_READONLY_SCOPES, assert_read_only
from jarvis.google.calendar.service import (
    CalendarList,
    CalendarService,
    EventList,
    build_calendar_service,
    calendar_client_available,
)

__all__ = [
    "CALENDAR_READONLY_SCOPES",
    "AccessRole",
    "Calendar",
    "CalendarApiDisabled",
    "CalendarAuthorizationRequired",
    "CalendarError",
    "CalendarEvent",
    "CalendarList",
    "CalendarNotFound",
    "CalendarPermissionDenied",
    "CalendarRateLimited",
    "CalendarService",
    "CalendarTransientError",
    "CalendarUnavailable",
    "EventList",
    "EventStatus",
    "EventTime",
    "TimeRange",
    "assert_read_only",
    "build_calendar_service",
    "calendar_client_available",
    "day_range",
    "days_range",
    "humanise_day",
]
