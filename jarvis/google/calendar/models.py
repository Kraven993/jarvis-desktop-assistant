"""Calendar data, reduced to what JARVIS actually needs.

The raw ``Event`` resource is large and mostly irrelevant here: ``iCalUID``,
``sequence``, ``etag``, ``reminders``, ``gadget``, ``source``, ``attachments``, an
``attendees`` array that can run to hundreds of entries with email addresses attached.
Passing that to a language model wastes context and hands it more of someone's day than
the question needed. So every response is narrowed to one of the dataclasses below at
the boundary, and nothing above the API layer ever sees a dict from Google.

**Two representations, not one.** An event is either

* **timed** -- ``start.dateTime`` / ``end.dateTime``, real instants with offsets; or
* **all-day** -- ``start.date`` / ``end.date``, plain dates with no time at all.

These are kept genuinely distinct. Turning an all-day event into midnight would be a
lie with consequences: "do I have anything at 3pm" would answer no for a day-long
conference, and an all-day event would sort ahead of an 08:00 lecture as though it
happened first.

**``end.date`` is exclusive.** Google represents a one-day all-day event as
``start.date = 2026-09-08``, ``end.date = 2026-09-09``. Storing that end verbatim makes
every all-day event look a day longer than it is and makes a Monday holiday appear to
run into Tuesday. :class:`EventTime` converts it to an inclusive last day on the way in,
and the API layer never sees the difference.

**Timezones.** ``dateTime`` values carry their own offset, so they are absolute and are
parsed as such. The ``timeZone`` field beside them is the zone the event was *authored*
in -- it matters for recurrence expansion, which Google does server-side, and is kept
only for display. Which local day an instant falls on is decided by the caller's zone,
never by the event's.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta, tzinfo
from enum import StrEnum
from typing import Any

#: Event descriptions can be long and can contain HTML. A list view carries a summary;
#: the single-event tool carries more. Neither carries an unbounded string.
DESCRIPTION_PREVIEW_CHARS = 300
DESCRIPTION_FULL_CHARS = 2000


def _text(value: object, limit: int = DESCRIPTION_FULL_CHARS) -> str | None:
    if value is None:
        return None
    out = str(value).strip()
    return out[:limit] or None


def _parse_rfc3339(value: object) -> datetime | None:
    """Parse an RFC 3339 timestamp, tolerating the trailing Z and fractional seconds.

    Returns ``None`` rather than raising: a single malformed timestamp in a page of
    events should cost that event, not the whole answer.
    """
    if not value:
        return None
    text = str(value).strip().replace("Z", "+00:00")
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    # A dateTime without an offset is not something Google sends, but a fixture or a
    # proxy might. Treating it as UTC is the only defensible guess, and it is better
    # than a naive datetime escaping into comparisons that would then raise.
    return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=UTC)


def _parse_date(value: object) -> date | None:
    if not value:
        return None
    try:
        return date.fromisoformat(str(value).strip())
    except ValueError:
        return None


class EventStatus(StrEnum):
    """Google's ``status`` field.

    ``CANCELLED`` on an instance of a recurring event means "this occurrence was
    deleted" -- Google's own guidance is that such an instance "should no longer be
    presented to the user". JARVIS filters them out by default rather than showing a
    meeting that is not happening.
    """

    CONFIRMED = "confirmed"
    TENTATIVE = "tentative"
    CANCELLED = "cancelled"
    UNKNOWN = "unknown"

    @classmethod
    def coerce(cls, value: object) -> EventStatus:
        if value is None:
            # Google documents "confirmed" as the default when the field is absent.
            return cls.CONFIRMED
        try:
            return cls(str(value).strip().lower())
        except ValueError:
            return cls.UNKNOWN

    @property
    def is_cancelled(self) -> bool:
        return self is EventStatus.CANCELLED

    def describe(self) -> str:
        return {
            EventStatus.CONFIRMED: "confirmed",
            EventStatus.TENTATIVE: "tentative",
            EventStatus.CANCELLED: "cancelled",
        }.get(self, "unknown")


class AccessRole(StrEnum):
    """The effective role the signed-in user holds on a calendar.

    ``FREE_BUSY_READER`` is the one worth naming: on such a calendar Google withholds
    titles and descriptions, so an event with no summary is expected rather than
    broken, and JARVIS says "busy" instead of inventing a name for it.
    """

    FREE_BUSY_READER = "freeBusyReader"
    READER = "reader"
    WRITER = "writer"
    WRITER_WITHOUT_PRIVATE_ACCESS = "writerWithoutPrivateAccess"
    OWNER = "owner"
    UNKNOWN = "unknown"

    @classmethod
    def coerce(cls, value: object) -> AccessRole:
        try:
            return cls(str(value).strip())
        except ValueError:
            return cls.UNKNOWN

    @property
    def details_hidden(self) -> bool:
        return self is AccessRole.FREE_BUSY_READER


# --- when ------------------------------------------------------------------


@dataclass(frozen=True)
class EventTime:
    """When an event happens: either an instant, or a span of whole days.

    Exactly one of ``instant`` and ``day`` is set. ``day`` is the *inclusive* date --
    Google's exclusive ``end.date`` has already been converted on the way in, so
    everything above this class can compare and render dates without remembering that
    quirk.
    """

    instant: datetime | None = None
    day: date | None = None
    #: The IANA zone the event was authored in, when Google supplied one. Display only:
    #: an ``instant`` already carries its own offset and needs no help being ordered.
    zone: str | None = None

    @property
    def is_all_day(self) -> bool:
        return self.instant is None and self.day is not None

    @property
    def is_known(self) -> bool:
        return self.instant is not None or self.day is not None

    @classmethod
    def from_api(cls, raw: object, *, is_end: bool = False) -> EventTime:
        """Read a ``start`` or ``end`` object.

        ``is_end`` matters only for all-day events, where Google's ``date`` is the day
        *after* the last one. Converting here means the exclusivity is handled in one
        place instead of at every call site that compares two dates.
        """
        if not isinstance(raw, dict):
            return cls()
        zone = _text(raw.get("timeZone"), 64)
        instant = _parse_rfc3339(raw.get("dateTime"))
        if instant is not None:
            return cls(instant=instant, zone=zone)
        day = _parse_date(raw.get("date"))
        if day is not None and is_end:
            day = day - timedelta(days=1)
        return cls(day=day, zone=zone)

    def local_datetime(self, zone: tzinfo, *, end_of_day: bool = False) -> datetime | None:
        """A comparable instant in ``zone``.

        All-day events are given the boundaries of their day *in the caller's zone*, so
        that a range query includes them. This is a comparison aid and nothing else --
        :attr:`is_all_day` stays true and no renderer ever shows the invented time.
        """
        if self.instant is not None:
            return self.instant.astimezone(zone)
        if self.day is None:
            return None
        moment = time(23, 59, 59) if end_of_day else time(0, 0)
        return datetime.combine(self.day, moment, tzinfo=zone)

    def local_day(self, zone: tzinfo) -> date | None:
        """Which day this falls on, for the reader."""
        if self.day is not None:
            return self.day
        if self.instant is not None:
            return self.instant.astimezone(zone).date()
        return None

    def describe(self, zone: tzinfo, *, with_date: bool = True) -> str:
        """Human phrasing. Never invents a time for an all-day event."""
        if self.day is not None and self.instant is None:
            return self.day.isoformat()
        if self.instant is None:
            return "unknown"
        local = self.instant.astimezone(zone)
        return local.strftime("%Y-%m-%d %H:%M") if with_date else local.strftime("%H:%M")


# --- what ------------------------------------------------------------------


@dataclass(frozen=True)
class Calendar:
    """One entry from the user's calendar list."""

    calendar_id: str
    name: str
    description: str | None = None
    timezone: str | None = None
    primary: bool = False
    access_role: AccessRole = AccessRole.UNKNOWN
    selected: bool = True

    def label(self) -> str:
        return f"{self.name} (primary)" if self.primary else self.name

    @classmethod
    def from_api(cls, raw: object) -> Calendar | None:
        if not isinstance(raw, dict):
            return None
        calendar_id = _text(raw.get("id"), 256)
        if not calendar_id:
            return None
        # summaryOverride is the name the *user* gave the calendar in their own list;
        # it is what they would recognise, so it wins over the owner's title.
        name = _text(raw.get("summaryOverride"), 200) or _text(raw.get("summary"), 200)
        return cls(
            calendar_id=calendar_id,
            name=name or calendar_id,
            description=_text(raw.get("description"), 500),
            timezone=_text(raw.get("timeZone"), 64),
            primary=bool(raw.get("primary", False)),
            access_role=AccessRole.coerce(raw.get("accessRole")),
            selected=bool(raw.get("selected", True)),
        )


@dataclass(frozen=True)
class CalendarEvent:
    """One event, timed or all-day, already normalised."""

    event_id: str
    calendar_id: str
    summary: str | None
    start: EventTime
    end: EventTime
    description: str | None = None
    location: str | None = None
    status: EventStatus = EventStatus.CONFIRMED
    #: Set when this is one occurrence of a repeating event. The id names the series.
    recurring_event_id: str | None = None
    #: Google's ``eventType``: "default", "birthday", "outOfOffice", "focusTime",
    #: "workingLocation", "fromGmail". Kept because a working-location marker is not
    #: an appointment and should not be read out as one.
    event_type: str = "default"
    html_link: str | None = None
    #: Present only when the event carries a Meet or other conference entry point.
    conference_url: str | None = None
    #: How the organiser marked the time. "transparent" means it does not block the
    #: calendar, which is the difference between "busy" and "noted".
    transparency: str = "opaque"

    # --- classification ---------------------------------------------------

    @property
    def is_all_day(self) -> bool:
        return self.start.is_all_day

    @property
    def is_recurring_instance(self) -> bool:
        return self.recurring_event_id is not None

    @property
    def is_cancelled(self) -> bool:
        return self.status.is_cancelled

    @property
    def blocks_time(self) -> bool:
        return self.transparency != "transparent"

    def title(self) -> str:
        """What to call it. A calendar can legitimately have untitled events.

        On a free/busy-only calendar Google withholds the summary entirely, so this is
        the normal case there rather than a defect.
        """
        return self.summary or "(no title)"

    def spans_days(self, zone: tzinfo) -> bool:
        """Whether it runs past the end of the day it started on, in the reader's zone."""
        first = self.start.local_day(zone)
        last = self.end.local_day(zone)
        return first is not None and last is not None and last > first

    def local_day(self, zone: tzinfo) -> date | None:
        return self.start.local_day(zone)

    def sort_key(self, zone: tzinfo) -> tuple[date, int, str]:
        """Deterministic ordering, decided here rather than by the model.

        All-day events sort *before* timed ones on the same day: they frame the day
        rather than occupying a slot in it, which is how a calendar UI shows them and
        how a person reads them out. Ties break on title so the order never wobbles
        between two calls.
        """
        day = self.local_day(zone) or date.max
        if self.is_all_day:
            return (day, -1, self.title().lower())
        moment = self.start.local_datetime(zone)
        minutes = moment.hour * 60 + moment.minute if moment else 0
        return (day, minutes, self.title().lower())

    def occurs_within(self, start: datetime, end: datetime, zone: tzinfo) -> bool:
        """Whether the event overlaps ``[start, end)``.

        Overlap, not containment: a lecture that began before the window and is still
        running is part of "what do I have now", and a conference spanning the week is
        part of every day in it.
        """
        first = self.start.local_datetime(zone)
        last = self.end.local_datetime(zone, end_of_day=True) or first
        if first is None or last is None:
            return False
        return first < end and last >= start

    def describe(self, zone: tzinfo, *, with_date: bool = True) -> str:
        """One line for the model: when, what, and any flag that changes the meaning."""
        first = self.start.day
        if self.is_all_day and first is not None:
            last = self.end.day or first
            when = (
                f"all day {first.isoformat()}"
                if first == last
                else f"all day {first.isoformat()} to {last.isoformat()}"
            )
        else:
            when = self.start.describe(zone, with_date=with_date)
            finish = self.end.describe(zone, with_date=False)
            if finish != "unknown":
                when = f"{when}-{finish}"
            if self.spans_days(zone):
                last_day = self.end.local_day(zone)
                if last_day is not None:
                    when = f"{when} (until {last_day.isoformat()})"

        parts = [when, self.title()]
        if self.location:
            parts.append(f"at {self.location}")
        if self.status is not EventStatus.CONFIRMED:
            parts.append(f"[{self.status.describe()}]")
        if self.is_recurring_instance:
            parts.append("[repeats]")
        if self.event_type not in ("default", "birthday"):
            parts.append(f"[{self.event_type}]")
        return " · ".join(parts)

    # --- parsing ----------------------------------------------------------

    @classmethod
    def from_api(cls, raw: object, calendar_id: str) -> CalendarEvent | None:
        """Narrow one raw event. Returns ``None`` for anything unusable.

        An event with no id, or with neither a start nor an end, cannot be reasoned
        about; dropping it costs one row, whereas letting it through would put a
        half-formed object into every comparison downstream.
        """
        if not isinstance(raw, dict):
            return None
        event_id = _text(raw.get("id"), 1024)
        if not event_id:
            return None
        start = EventTime.from_api(raw.get("start"))
        end = EventTime.from_api(raw.get("end"), is_end=True)
        if not start.is_known and not end.is_known:
            return None

        return cls(
            event_id=event_id,
            calendar_id=calendar_id,
            summary=_text(raw.get("summary"), 300),
            start=start,
            # A zero-length or absent end is normal for a point-in-time event; falling
            # back to the start keeps every range comparison total.
            end=end if end.is_known else start,
            description=_text(raw.get("description")),
            location=_text(raw.get("location"), 300),
            status=EventStatus.coerce(raw.get("status")),
            recurring_event_id=_text(raw.get("recurringEventId"), 1024),
            event_type=_text(raw.get("eventType"), 32) or "default",
            html_link=_text(raw.get("htmlLink"), 500),
            conference_url=_conference_url(raw),
            transparency=_text(raw.get("transparency"), 16) or "opaque",
        )


def _conference_url(raw: dict[str, Any]) -> str | None:
    """The joinable link, from either the modern or the legacy field.

    ``hangoutLink`` is the old flat field; ``conferenceData.entryPoints`` is the current
    one and holds several kinds of entry point, of which only ``video`` is a link a
    person clicks. Phone entry points carry numbers and PINs and are deliberately not
    surfaced.
    """
    legacy = _text(raw.get("hangoutLink"), 500)
    if legacy:
        return legacy
    data = raw.get("conferenceData")
    if not isinstance(data, dict):
        return None
    points = data.get("entryPoints")
    if not isinstance(points, list):
        return None
    for point in points:
        if isinstance(point, dict) and point.get("entryPointType") == "video":
            return _text(point.get("uri"), 500)
    return None


# --- ranges ----------------------------------------------------------------


@dataclass(frozen=True)
class TimeRange:
    """A half-open window ``[start, end)`` in the user's zone.

    Half-open on purpose: back-to-back days must not both claim the midnight boundary,
    or a midnight event would appear twice in "today" and "tomorrow".
    """

    start: datetime
    end: datetime
    label: str = ""

    @property
    def days(self) -> float:
        """How long the window really is.

        Both sides are converted to UTC first, because subtracting two aware datetimes
        that share the same ``tzinfo`` object is wall-clock arithmetic in Python -- a
        spring-forward day would measure 24 hours rather than the 23 that elapsed.
        """
        return (self.end.astimezone(UTC) - self.start.astimezone(UTC)).total_seconds() / 86400.0

    def describe(self) -> str:
        if self.label:
            return self.label
        return f"{self.start.strftime('%Y-%m-%d %H:%M')} to {self.end.strftime('%Y-%m-%d %H:%M')}"


def day_range(day: date, zone: tzinfo, *, label: str = "") -> TimeRange:
    """Midnight to midnight on one local day.

    Built from ``datetime.combine`` with the zone attached rather than by adding 24
    hours, so a day that is 23 or 25 hours long because the clocks changed is still
    exactly one day.
    """
    start = datetime.combine(day, time(0, 0), tzinfo=zone)
    end = datetime.combine(day + timedelta(days=1), time(0, 0), tzinfo=zone)
    return TimeRange(start=start, end=end, label=label or day.isoformat())


def days_range(first: date, count: int, zone: tzinfo, *, label: str = "") -> TimeRange:
    """``count`` whole local days beginning on ``first``."""
    span = max(1, count)
    start = datetime.combine(first, time(0, 0), tzinfo=zone)
    end = datetime.combine(first + timedelta(days=span), time(0, 0), tzinfo=zone)
    return TimeRange(start=start, end=end, label=label or f"{span} day(s) from {first}")


def humanise_day(day: date, today: date) -> str:
    """"today" / "tomorrow" / "yesterday" / a date. What a person would say."""
    delta = (day - today).days
    if delta == 0:
        return "today"
    if delta == 1:
        return "tomorrow"
    if delta == -1:
        return "yesterday"
    if 1 < delta <= 6:
        return day.strftime("%A")
    return day.isoformat()
