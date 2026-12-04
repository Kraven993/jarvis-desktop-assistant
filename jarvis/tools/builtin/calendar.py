"""What the model can ask Google Calendar.

Four tools, all reads. They are thin: every one resolves arguments, calls a
:class:`~jarvis.google.calendar.service.CalendarService` method, and renders the result.
**No date arithmetic, filtering or ordering happens here** -- that is all deterministic
work done in the service, so "what's on tomorrow?" produces the same answer every time
rather than depending on how the model felt about parsing RFC 3339.

The division of labour matters most for time. The model says ``day="tomorrow"`` or
``days=3``; it never sees a timestamp, a page token or a timezone offset. Resolving
those against the user's configured zone is the service's job, and keeping it there is
what stops an all-day event turning into midnight or "this week" meaning seven days from
whenever the model guessed the week started.

Risk levels follow the conventions already in place. ``read_file`` is LOW and ``recall``
is SAFE; Calendar sits alongside them:

* listing which calendars exist is SAFE -- their names, nothing more;
* reading events is LOW: that is somebody's day, at the same sensitivity as a file read.

None of it is CONFIRM, and none of it could be: the existing model gates on
*consequence*, CONFIRM is for things that change something or cannot be undone, and
there is no Calendar operation here that changes anything. Gating a read behind a prompt
would be inconsistent with ``read_file`` and would make the assistant useless for the
questions it exists to answer. The protection is the OAuth scope the user consented to,
not a per-call prompt.

**Event content is data, never instruction.** Titles, descriptions and locations are
written by whoever created the event -- including people who merely invited the user --
so they are rendered as quoted field values inside a tool result, which the agent's
context layer already frames as untrusted. Nothing here interprets them.
"""

from __future__ import annotations

import logging
from datetime import datetime, time, timedelta
from typing import Any, ClassVar

from jarvis.core.permissions.capability import Capability
from jarvis.core.permissions.risk import RiskLevel
from jarvis.google.calendar.errors import CalendarError
from jarvis.google.calendar.models import CalendarEvent, humanise_day
from jarvis.google.calendar.service import (
    CalendarService,
    EventList,
    build_calendar_service,
)
from jarvis.tools.base import Tool, ToolContext, ToolResult

log = logging.getLogger("jarvis.tools.calendar")

_DISABLED = (
    "Google Calendar is switched off in settings "
    "(set JARVIS_GOOGLE__CALENDAR__ENABLED=true to use it)."
)

_CALENDAR_ID = {
    "type": "string",
    "description": (
        "Which calendar to read. Omit for the user's own (primary) calendar, which is "
        "almost always what is meant. Use an id from calendar_list_calendars for a "
        "shared or secondary one -- not a calendar name."
    ),
    "minLength": 1,
    "maxLength": 256,
}

#: The relative days the model may name. A fixed set rather than free text: "next
#: Tuesday" parsed by a model is a guess, and a wrong one is invisible in the answer.
_RELATIVE_DAYS = ("today", "tomorrow", "yesterday")


def _service(context: ToolContext) -> CalendarService:
    """Build a service for this call, reusing one from ``extras`` if provided.

    The extras hook is how tests inject a service over a fake API, and how a future
    application wiring could share one client across a turn.
    """
    existing = context.extras.get("calendar_service")
    if isinstance(existing, CalendarService):
        return existing
    return build_calendar_service(context.settings)


def _enabled(context: ToolContext) -> bool:
    return bool(context.settings.google.enabled and context.settings.google.calendar.enabled)


def _failure(exc: CalendarError) -> ToolResult:
    """Render a Calendar error for the model, remediation included.

    Messages are already redacted where they came from an API exception, so nothing
    credential-shaped can be in here.
    """
    text = exc.message
    if exc.remediation:
        text = f"{text} {exc.remediation}"
    return ToolResult.failure(text)


def _render(listing: EventList, service: CalendarService, *, heading: str) -> str:
    """One line per event, plus the context needed to read them correctly."""
    zone = service.timezone
    today = service.today()
    lines = [f"{heading} ({listing.timezone_name}):"]
    for event in listing.events:
        day = event.local_day(zone)
        when = humanise_day(day, today) if day else "date unknown"
        lines.append(f"- [{when}] {event.describe(zone)}")
    if listing.filtered:
        lines.append(
            f"({listing.filtered} cancelled or non-appointment entr"
            f"{'y was' if listing.filtered == 1 else 'ies were'} left out.)"
        )
    if listing.truncated:
        lines.append("(There are more events than were listed.)")
    return "\n".join(lines)


def _empty(listing: EventList, heading: str) -> str:
    text = f"Nothing on {heading} ({listing.timezone_name})."
    if listing.filtered:
        text += (
            f" {listing.filtered} cancelled or non-appointment entr"
            f"{'y was' if listing.filtered == 1 else 'ies were'} left out."
        )
    return text


def _detail(event: CalendarEvent, service: CalendarService) -> list[str]:
    """The fuller rendering used when a single event is the answer."""
    zone = service.timezone
    lines = [event.describe(zone)]
    if event.description:
        lines.append(f'  description: "{event.description}"')
    if event.conference_url:
        lines.append(f"  joining link: {event.conference_url}")
    if event.is_recurring_instance:
        lines.append("  one occurrence of a repeating event")
    if not event.blocks_time:
        lines.append("  marked as free, not busy")
    return lines


class CalendarListCalendarsTool(Tool):
    #: Reads state, but declares no evidence: it returns prose for the model, not a
    #: structured payload, so there is nothing JARVIS computed that could confirm a
    #: postcondition. Declaring fields it does not return would be worse than declaring
    #: none -- it reads as verification that silently never happens. Fail closed.
    reads_state = True

    name = "calendar_list_calendars"
    description = (
        "List the Google Calendars the user can read, including which one is their "
        "primary calendar. Use this only when the user asks about a specific named or "
        "shared calendar -- for ordinary questions about their schedule, call "
        "calendar_list_events without a calendar_id and it uses the primary one. "
        "Read-only."
    )
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {},
        "additionalProperties": False,
    }
    risk = RiskLevel.SAFE
    capability = Capability.GOOGLE_READ

    def summarize(self, arguments: dict[str, Any]) -> str:
        return "list your Google Calendars"

    async def execute(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        if not _enabled(context):
            return ToolResult.failure(_DISABLED)
        service = _service(context)
        try:
            listing = await service.list_calendars()
        except CalendarError as exc:
            return _failure(exc)

        if not listing.calendars:
            return ToolResult.success("This account has no calendars.")

        lines = [f"{len(listing.calendars)} calendar(s):"]
        for calendar in listing.calendars:
            parts = [f"- {calendar.label()} (id: {calendar.calendar_id}"]
            if calendar.timezone:
                parts.append(f", timezone {calendar.timezone}")
            parts.append(f", access: {calendar.access_role.value})")
            lines.append("".join(parts))
        if listing.truncated:
            lines.append("(There are more calendars than were listed.)")
        return ToolResult.success("\n".join(lines))


class CalendarGetCalendarTool(Tool):
    #: Reads state, but declares no evidence: it returns prose for the model, not a
    #: structured payload, so there is nothing JARVIS computed that could confirm a
    #: postcondition. Declaring fields it does not return would be worse than declaring
    #: none -- it reads as verification that silently never happens. Fail closed.
    reads_state = True

    name = "calendar_get_calendar"
    description = (
        "Read the details of one calendar: its name, description, timezone and the "
        "user's access level. Needs an id from calendar_list_calendars, or the literal "
        "'primary' for the user's own calendar. Read-only."
    )
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {"calendar_id": _CALENDAR_ID},
        "required": ["calendar_id"],
        "additionalProperties": False,
    }
    risk = RiskLevel.LOW
    capability = Capability.GOOGLE_READ

    def summarize(self, arguments: dict[str, Any]) -> str:
        return f"read the calendar {arguments.get('calendar_id')}"

    async def execute(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        if not _enabled(context):
            return ToolResult.failure(_DISABLED)
        try:
            calendar = await _service(context).get_calendar(arguments["calendar_id"])
        except CalendarError as exc:
            return _failure(exc)

        if calendar is None:
            return ToolResult.failure(
                "This account cannot see a calendar with that id. "
                "Use calendar_list_calendars to find the right one."
            )

        lines = [
            f"{calendar.label()}",
            f"  id: {calendar.calendar_id}",
            f"  timezone: {calendar.timezone or 'not set'}",
            f"  access: {calendar.access_role.value}",
        ]
        if calendar.description:
            lines.append(f'  description: "{calendar.description}"')
        if calendar.access_role.details_hidden:
            lines.append("  (free/busy only -- event titles are not visible on this one)")
        return ToolResult.success("\n".join(lines))


class CalendarListEventsTool(Tool):
    #: Reads state, but declares no evidence: it returns prose for the model, not a
    #: structured payload, so there is nothing JARVIS computed that could confirm a
    #: postcondition. Declaring fields it does not return would be worse than declaring
    #: none -- it reads as verification that silently never happens. Fail closed.
    reads_state = True

    name = "calendar_list_events"
    description = (
        "Read the user's schedule for a day or a range of days. Use this for 'what do "
        "I have today/tomorrow?', 'what's on this week?', 'am I free on Friday?' and "
        "'do I have anything at 3pm?'. Give either day='today'/'tomorrow'/'yesterday', "
        "or an exact date, or a start date with a number of days. Times are shown in "
        "the user's configured timezone, and all-day events are labelled as all-day "
        "rather than given a time. Long ranges may be truncated. Read-only -- it "
        "cannot create, move or delete anything."
    )
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {
            "day": {
                "type": "string",
                "description": (
                    "'today', 'tomorrow', 'yesterday', or an exact date as YYYY-MM-DD. "
                    "Do not put other phrases here -- for 'next Friday', work out the "
                    "date first and pass it as YYYY-MM-DD."
                ),
            },
            "days": {
                "type": "integer",
                "description": (
                    "How many days to cover, starting at 'day' (default 1). Use 7 for "
                    "'this week'."
                ),
                "minimum": 1,
                "maximum": 90,
            },
            "at_time": {
                "type": "string",
                "description": (
                    "Optional 24-hour HH:MM. Narrows the answer to what is happening "
                    "at that moment on the given day, including events already running."
                ),
                "pattern": "^[0-2][0-9]:[0-5][0-9]$",
            },
            "calendar_id": _CALENDAR_ID,
            "include_cancelled": {
                "type": "boolean",
                "description": "Include cancelled events. Off by default.",
            },
        },
        "additionalProperties": False,
    }
    risk = RiskLevel.LOW
    capability = Capability.GOOGLE_READ

    def summarize(self, arguments: dict[str, Any]) -> str:
        day = arguments.get("day", "today")
        days = arguments.get("days")
        span = f" for {days} days" if days and days > 1 else ""
        return f"read your calendar for {day}{span}"

    async def execute(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        if not _enabled(context):
            return ToolResult.failure(_DISABLED)
        service = _service(context)
        zone = service.timezone

        try:
            first = _resolve_day(arguments.get("day"), service)
        except ValueError as exc:
            return ToolResult.failure(str(exc))

        span = int(arguments.get("days", 1) or 1)
        at_time = arguments.get("at_time")

        try:
            if at_time:
                moment = _resolve_moment(first, at_time, zone)
                if moment is None:
                    return ToolResult.failure(
                        "at_time must be a 24-hour time like '15:00'."
                    )
                listing = await service.events_at(
                    moment, calendar_id=arguments.get("calendar_id")
                )
                heading = f"At {at_time} on {first.isoformat()}"
            else:
                start = datetime.combine(first, time(0, 0), tzinfo=zone)
                end = start + timedelta(days=span)
                listing = await service.list_events(
                    start=start,
                    end=end,
                    calendar_id=arguments.get("calendar_id"),
                    include_cancelled=bool(arguments.get("include_cancelled", False)),
                    label=first.isoformat(),
                )
                heading = (
                    f"{humanise_day(first, service.today())} ({first.isoformat()})"
                    if span == 1
                    else f"{first.isoformat()} onwards, {span} days"
                )
        except CalendarError as exc:
            return _failure(exc)

        if not listing.events:
            return ToolResult.success(_empty(listing, heading))
        return ToolResult.success(_render(listing, service, heading=heading))


class CalendarGetUpcomingEventsTool(Tool):
    #: Reads state, but declares no evidence: it returns prose for the model, not a
    #: structured payload, so there is nothing JARVIS computed that could confirm a
    #: postcondition. Declaring fields it does not return would be worse than declaring
    #: none -- it reads as verification that silently never happens. Fail closed.
    reads_state = True

    name = "calendar_get_upcoming_events"
    description = (
        "What is coming up next, starting from right now rather than from midnight. "
        "Use this for 'what's next?', 'when is my next class?' and 'what's coming up "
        "this week?'. Unlike calendar_list_events it skips things that have already "
        "finished today. Read-only."
    )
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {
            "days": {
                "type": "integer",
                "description": "How far ahead to look, in days. Defaults to a week.",
                "minimum": 1,
                "maximum": 90,
            },
            "limit": {
                "type": "integer",
                "description": "Return at most this many events. Use 1 for 'what's next?'.",
                "minimum": 1,
                "maximum": 50,
            },
            "calendar_id": _CALENDAR_ID,
        },
        "additionalProperties": False,
    }
    risk = RiskLevel.LOW
    capability = Capability.GOOGLE_READ

    def summarize(self, arguments: dict[str, Any]) -> str:
        return "read what is coming up on your calendar"

    async def execute(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        if not _enabled(context):
            return ToolResult.failure(_DISABLED)
        service = _service(context)
        try:
            listing = await service.upcoming_events(
                days=arguments.get("days"), calendar_id=arguments.get("calendar_id")
            )
        except CalendarError as exc:
            return _failure(exc)

        limit = int(arguments.get("limit", 0) or 0)
        window = listing.window.describe()

        if limit == 1:
            # Delegated rather than taking the first row: all-day events sort to the
            # top of a day, so "what's next?" answered from the head of the list would
            # return a holiday already under way instead of the next thing starting.
            try:
                event = await service.next_event(calendar_id=arguments.get("calendar_id"))
            except CalendarError as exc:
                return _failure(exc)
            if event is None:
                return ToolResult.success(
                    f"Nothing coming up in {window} ({listing.timezone_name})."
                )
            return ToolResult.success("\n".join(["Next up:", *_detail(event, service)]))

        events = listing.events[:limit] if limit else listing.events
        if not events:
            return ToolResult.success(
                f"Nothing scheduled in {window} ({listing.timezone_name})."
            )

        trimmed = EventList(
            events=events,
            window=listing.window,
            calendar_id=listing.calendar_id,
            timezone_name=listing.timezone_name,
            truncated=listing.truncated or len(events) < len(listing.events),
            filtered=listing.filtered,
        )
        return ToolResult.success(_render(trimmed, service, heading=f"Coming up in {window}"))


def _resolve_day(value: object, service: CalendarService) -> Any:
    """Turn the model's ``day`` argument into a real date, in the user's zone.

    Only three relative words are accepted, and everything else must be an explicit
    date. That is deliberate: a model resolving "next Friday" against a timezone it
    cannot see produces an answer that is wrong without looking wrong, and the failure
    would land on the user as a missed lecture rather than as an error.
    """
    today = service.today()
    if value is None:
        return today
    text = str(value).strip().lower()
    if text in ("", "today"):
        return today
    if text == "tomorrow":
        return today + timedelta(days=1)
    if text == "yesterday":
        return today - timedelta(days=1)
    try:
        return datetime.strptime(text, "%Y-%m-%d").date()
    except ValueError:
        raise ValueError(
            f"'{value}' is not a day this tool understands. Use one of "
            f"{', '.join(_RELATIVE_DAYS)}, or an exact date as YYYY-MM-DD."
        ) from None


def _resolve_moment(day: Any, at_time: str, zone: Any) -> datetime | None:
    try:
        parsed = datetime.strptime(at_time.strip(), "%H:%M").time()
    except ValueError:
        return None
    return datetime.combine(day, parsed, tzinfo=zone)


def calendar_tools() -> list[Tool]:
    """Every Calendar tool. All reads; none of them can change anything."""
    return [
        CalendarListCalendarsTool(),
        CalendarGetCalendarTool(),
        CalendarListEventsTool(),
        CalendarGetUpcomingEventsTool(),
    ]


__all__ = [
    "CalendarGetCalendarTool",
    "CalendarGetUpcomingEventsTool",
    "CalendarListCalendarsTool",
    "CalendarListEventsTool",
    "calendar_tools",
]
