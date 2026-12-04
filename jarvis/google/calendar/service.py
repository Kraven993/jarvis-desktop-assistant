"""Calendar, as domain operations rather than API calls.

The questions this exists to answer -- "what do I have tomorrow?", "anything at 3pm?",
"when's my next class?" -- are all the same shape: pick a window, fetch what overlaps
it, drop what should not be shown, order the rest. Every one of those steps is done
here, in Python, deterministically. A language model handed a page of raw Calendar JSON
and asked to sort it by start time would be slower, more expensive, and wrong in ways
nobody could reproduce -- particularly around all-day events, which have no start time
to sort by.

**What is filtered out, and why.**

* **Cancelled events.** Google's own guidance is that a cancelled instance of a
  recurring event "should no longer be presented to the user". Reading out a meeting
  that was called off is worse than saying nothing.
* **``workingLocation`` events.** Google writes these onto the calendar to record where
  someone is working. They are metadata, not appointments, and "you have 3 things
  tomorrow" should not be counting two of them.

Both are choices the caller can reverse, and neither is silent: a listing says what it
excluded.

**Bounded, always.** Every query has an explicit window -- there is no method here that
means "all my events". A range is clamped to ``max_range_days`` and a result to
``max_events``, so "what's on this year" costs a bounded number of requests and returns
a truncated answer that says it is truncated, rather than walking a decade of history.

**Timezone.** ``dateTime`` values from Google carry their own offset and are absolute.
Which *local day* they land on is decided by the user's zone, resolved by
:mod:`jarvis.google.timezones` -- the same source the agent's "current context" prompt
uses, so the model and the tools never disagree about what "tomorrow" is.
"""

from __future__ import annotations

import asyncio
import logging
import time as _time
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta, tzinfo
from typing import Any

from jarvis.config.settings import Settings
from jarvis.google.calendar.api import (
    PRIMARY,
    CalendarApi,
    GoogleCalendarApi,
)
from jarvis.google.calendar.errors import (
    CalendarAuthorizationRequired,
    CalendarError,
    CalendarNotFound,
    CalendarUnavailable,
)
from jarvis.google.calendar.models import (
    Calendar,
    CalendarEvent,
    EventStatus,
    TimeRange,
    day_range,
    days_range,
)
from jarvis.google.calendar.scopes import CALENDAR_READONLY_SCOPES
from jarvis.google.errors import (
    GoogleAuthError,
    GoogleNotConfigured,
    ReauthenticationRequired,
    ScopesMissing,
    reconnect_required,
)
from jarvis.google.pagination import DEFAULT_MAX_PAGES, PagedResult, collect
from jarvis.google.roles import AccountRole
from jarvis.google.service import GoogleAuthService
from jarvis.google.timezones import resolve_timezone

#: Which connected account Calendar reads. The timetable is institutional, so this is
#: the college role -- the same mechanism Gmail and Drive already use. See
#: `CLASSROOM_ROLE` for why resolving without a role was unsafe.
CALENDAR_ROLE = AccountRole.COLLEGE

log = logging.getLogger("jarvis.google.calendar.service")

#: Event types Google writes for its own bookkeeping rather than for the user. A
#: working-location marker is not something you "have on" at 9am.
NON_APPOINTMENT_TYPES: frozenset[str] = frozenset({"workingLocation"})


@dataclass(frozen=True)
class CalendarList:
    calendars: list[Calendar]
    truncated: bool = False

    def primary(self) -> Calendar | None:
        return next((c for c in self.calendars if c.primary), None)


@dataclass(frozen=True)
class EventList:
    """Events in one window, already filtered and ordered."""

    events: list[CalendarEvent]
    window: TimeRange
    calendar_id: str
    timezone_name: str
    truncated: bool = False
    #: How many rows were dropped as cancelled or as non-appointments. Reported rather
    #: than hidden, so "nothing tomorrow" can be distinguished from "nothing I showed".
    filtered: int = 0
    generated_at: datetime = field(default_factory=lambda: datetime.now(UTC))

    def __len__(self) -> int:
        return len(self.events)


class _Cache:
    """A very small TTL cache.

    Deliberately short-lived for Calendar: a meeting that moves should be visible on
    the next question, so this exists only to stop three follow-ups in one breath
    costing three round trips. Not persisted, not clever, dies with the process.
    """

    def __init__(self, ttl_s: float) -> None:
        self._ttl = ttl_s
        self._entries: dict[str, tuple[float, Any]] = {}

    def get(self, key: str) -> Any | None:
        if self._ttl <= 0:
            return None
        entry = self._entries.get(key)
        if entry is None:
            return None
        stored_at, value = entry
        if _time.monotonic() - stored_at > self._ttl:
            self._entries.pop(key, None)
            return None
        return value

    def put(self, key: str, value: Any) -> None:
        if self._ttl > 0:
            self._entries[key] = (_time.monotonic(), value)

    def clear(self) -> None:
        self._entries.clear()


class CalendarService:
    """Read-only Google Calendar, in domain terms.

    ``api`` and ``clock`` are injected so the whole class can be driven without a
    network: the tests build it over a fake :class:`~.api.CalendarApi`.
    """

    def __init__(
        self,
        auth: GoogleAuthService,
        settings: Settings,
        *,
        api: CalendarApi | None = None,
        clock: Any = None,
    ) -> None:
        self._auth = auth
        self._settings = settings
        self._api = api
        self._now = clock or (lambda: datetime.now(UTC))
        cfg = settings.google.calendar
        self._cache = _Cache(cfg.cache_ttl_s)
        self._max_range_days = cfg.max_range_days
        self._max_events = cfg.max_events
        self._lookahead_days = cfg.default_lookahead_days

    # --- time ------------------------------------------------------------

    @property
    def timezone(self) -> tzinfo:
        """The user's zone, for every date decision."""
        return resolve_timezone(
            self._settings.google.calendar.timezone, self._settings.google.timezone
        )

    def now(self) -> datetime:
        """The current instant, in the user's zone."""
        return self._now().astimezone(self.timezone)

    def today(self) -> date:
        return self.now().date()

    # --- authorisation ---------------------------------------------------

    def scopes(self) -> tuple[str, ...]:
        return CALENDAR_READONLY_SCOPES

    async def ensure_api(self) -> CalendarApi:
        """The authenticated client, or a clean explanation of what is missing.

        Credentials come from Phase 3A -- there is no second OAuth implementation here.
        A missing Calendar scope surfaces as ``ReauthenticationRequired`` from
        :meth:`GoogleAuthService.usable_bundle`, and is re-raised naming the exact
        command rather than a generic "log in again".
        """
        if self._api is not None:
            return self._api
        account = self.account_id()
        if account is None:
            raise self._no_account_error()
        try:
            credentials = await self._auth.credentials_for(
                CALENDAR_READONLY_SCOPES, account_id=account
            )
        except ReauthenticationRequired as exc:
            raise self._authorization_error(account, exc) from None
        except GoogleNotConfigured as exc:
            raise CalendarAuthorizationRequired(
                exc.message, remediation=exc.remediation or ""
            ) from None
        except GoogleAuthError as exc:
            raise CalendarError(exc.message, remediation=exc.remediation or "") from None

        return await asyncio.to_thread(GoogleCalendarApi, credentials)

    def account_id(self) -> str | None:
        """Which account this service reads, or ``None`` if the role is unbound.

        ``account_for_role`` is strict: with two accounts connected and neither labelled
        for this role it returns ``None`` rather than picking one. Reading the wrong
        calendar does not raise -- it returns somebody else's day, which looks correct.
        """
        return self._auth.account_for_role(CALENDAR_ROLE)

    def _no_account_error(self) -> CalendarAuthorizationRequired:
        """No usable account for the college role. Covers both shapes of that.

        Either nothing is connected, or something is connected but nothing is bound to
        the college role while more than one account exists. The second is the case that
        used to be papered over by falling back to the first stored account.
        """
        if not self._auth.status().identity:
            return CalendarAuthorizationRequired(
                "no Google account is connected, so there is no calendar to read.",
                remediation="Run `jarvis calendar login` to sign in and grant access.",
            )
        return CalendarAuthorizationRequired(
            "more than one Google account is connected and none is marked as the "
            "college account, so JARVIS will not guess whose calendar to read.",
            remediation=(
                "Run `jarvis google role college <email>` to say which account holds "
                "your timetable."
            ),
        )

    def _authorization_error(
        self, account: str, cause: ReauthenticationRequired
    ) -> CalendarAuthorizationRequired:
        """Say which of the two very different problems this actually is.

        ``usable_bundle`` raises the same exception for "nobody is signed in" and "the
        signed-in account did not grant these scopes". Reporting both as "Calendar
        access was not granted" describes an account that may not exist, and sends
        someone looking for a permissions problem when the sign-in never happened.
        """
        auth_status = self._auth.status(account)
        if auth_status.identity is None:
            return self._no_account_error()
        if not isinstance(cause, ScopesMissing):
            # Not a consent-screen problem: the stored authorization is dead or unusable
            # (`cause` says which), so the answer is a reconnect, not a ticked box.
            message, remediation = reconnect_required(
                auth_status.identity.label(), "Calendar", "jarvis calendar login", cause
            )
            return CalendarAuthorizationRequired(message, remediation=remediation)
        # What the stored credential actually lacks -- not the account row's copy, which
        # can claim more than the credential holds.
        missing = list(cause.missing)
        return CalendarAuthorizationRequired(
            f"{auth_status.identity.label()} is signed in, but "
            f"{len(missing)} of the 2 read-only Calendar permissions were not "
            "approved:\n  " + "\n  ".join(missing),
            remediation=(
                "Run `jarvis calendar login` and tick every permission checkbox on "
                "Google's consent screen -- they are not ticked by default. Existing "
                "access is kept; this only adds Calendar."
            ),
        )

    async def authorize(self, *, login_hint: str = "") -> str:
        """Run the consent flow for the Calendar scopes. Returns the account label.

        The one place Calendar scopes are requested, and it only ever happens because a
        human typed ``jarvis calendar login``. Never called from a tool.

        The request is *additive*: :meth:`GoogleAuthService.authenticate` unions these
        scopes with whatever the account already holds, so authorising Calendar cannot
        cost the user their Classroom access.
        """
        identity = await self._auth.authenticate(
            CALENDAR_READONLY_SCOPES, login_hint=login_hint
        )
        self._cache.clear()
        return identity.label()

    async def status(self) -> dict[str, Any]:
        """A safe summary for the CLI and the doctor. Carries no credential."""
        auth_status = self._auth.status()
        granted = set(auth_status.scopes)
        missing = [s for s in CALENDAR_READONLY_SCOPES if s not in granted]
        return {
            "auth_state": auth_status.state.value,
            "account": auth_status.identity.label() if auth_status.identity else None,
            "client_installed": calendar_client_available(),
            "scopes_granted": [s for s in CALENDAR_READONLY_SCOPES if s in granted],
            "scopes_missing": missing,
            "authorized": bool(
                auth_status.state.is_usable and not missing and calendar_client_available()
            ),
            "timezone": str(self.timezone),
            "workspace_domain": (
                auth_status.identity.hosted_domain if auth_status.identity else None
            ),
        }

    # --- calendars -------------------------------------------------------

    async def list_calendars(self) -> CalendarList:
        """Every calendar the signed-in account is subscribed to."""
        if (cached := self._cache.get("calendars")) is not None:
            return cached

        api = await self.ensure_api()
        result = await asyncio.to_thread(self._collect_calendars, api)
        calendars = [c for c in (Calendar.from_api(raw) for raw in result.items) if c]
        # Primary first -- it is the one the natural-language tools default to, so it
        # should be the one a reader sees first -- then alphabetically.
        calendars.sort(key=lambda c: (not c.primary, c.name.lower()))
        listing = CalendarList(calendars=calendars, truncated=result.truncated)
        self._cache.put("calendars", listing)
        return listing

    def _collect_calendars(self, api: CalendarApi) -> PagedResult:
        from jarvis.google.calendar.api import CALENDAR_LIST_PAGE_SIZE

        return collect(
            lambda token: api.list_calendars(
                page_token=token, page_size=CALENDAR_LIST_PAGE_SIZE
            ),
            max_pages=DEFAULT_MAX_PAGES,
            max_items=self._max_events,
        )

    async def get_calendar(self, calendar_id: str) -> Calendar | None:
        """One calendar by id. ``"primary"`` resolves to the user's own."""
        api = await self.ensure_api()
        try:
            raw = await asyncio.to_thread(api.get_calendar, calendar_id=calendar_id)
        except CalendarNotFound:
            return None
        return Calendar.from_api(raw)

    async def primary_calendar_id(self) -> str:
        """Which calendar the natural-language questions mean.

        ``"primary"`` is Calendar's own literal for "the signed-in user's calendar", so
        it needs no lookup and cannot name anyone else's. Kept as a method rather than a
        constant because a caller that already listed calendars should be able to see
        why this is the answer.
        """
        return PRIMARY

    # --- events ----------------------------------------------------------

    async def list_events(
        self,
        *,
        start: datetime,
        end: datetime,
        calendar_id: str | None = None,
        include_cancelled: bool = False,
        include_non_appointments: bool = False,
        label: str = "",
    ) -> EventList:
        """Events overlapping ``[start, end)`` on one calendar.

        The window is clamped to ``max_range_days`` before anything is fetched, so a
        caller asking for a decade gets a bounded answer with ``truncated`` set rather
        than a long walk through someone's history.
        """
        zone = self.timezone
        window = self._clamp(start, end, label=label)
        target = calendar_id or PRIMARY
        clamped = window.end < end

        key = f"events:{target}:{window.start.isoformat()}:{window.end.isoformat()}"
        cached = self._cache.get(key)
        if isinstance(cached, PagedResult):
            result = cached
        else:
            api = await self.ensure_api()
            result = await asyncio.to_thread(self._collect_events, api, target, window)
            self._cache.put(key, result)

        parsed: list[CalendarEvent] = []
        filtered = 0
        for raw in result.items:
            event = CalendarEvent.from_api(raw, target)
            if event is None:
                filtered += 1
                continue
            if event.is_cancelled and not include_cancelled:
                filtered += 1
                continue
            if event.event_type in NON_APPOINTMENT_TYPES and not include_non_appointments:
                filtered += 1
                continue
            # Google's own overlap filter is inclusive of the boundary in ways that
            # differ from a half-open local window; re-checking here is what keeps a
            # 00:00 event out of yesterday.
            if not event.occurs_within(window.start, window.end, zone):
                filtered += 1
                continue
            parsed.append(event)

        parsed.sort(key=lambda e: e.sort_key(zone))
        truncated = result.truncated or clamped or len(parsed) >= self._max_events
        return EventList(
            events=parsed[: self._max_events],
            window=window,
            calendar_id=target,
            timezone_name=str(zone),
            truncated=truncated,
            filtered=filtered,
        )

    def _collect_events(
        self, api: CalendarApi, calendar_id: str, window: TimeRange
    ) -> PagedResult:
        from jarvis.google.calendar.api import EVENTS_PAGE_SIZE

        return collect(
            lambda token: api.list_events(
                calendar_id=calendar_id,
                time_min=window.start,
                time_max=window.end,
                page_token=token,
                page_size=EVENTS_PAGE_SIZE,
                show_deleted=False,
            ),
            max_pages=DEFAULT_MAX_PAGES,
            max_items=self._max_events,
        )

    def _clamp(self, start: datetime, end: datetime, *, label: str = "") -> TimeRange:
        """Keep a requested range inside the configured ceiling.

        An inverted or empty range becomes a single day rather than an error: a caller
        that got its arithmetic backwards should get today's events and a log line, not
        a stack trace in the middle of a conversation.
        """
        zone = self.timezone
        first = start.astimezone(zone)
        last = end.astimezone(zone)
        if last <= first:
            log.warning("calendar range ended before it began; using one day")
            last = first + timedelta(days=1)
        ceiling = first + timedelta(days=self._max_range_days)
        if last > ceiling:
            log.info("clamped a %.0f-day calendar range to %d days",
                     (last - first).total_seconds() / 86400.0, self._max_range_days)
            last = ceiling
        return TimeRange(start=first, end=last, label=label)

    # --- the questions people actually ask -------------------------------

    async def events_on(
        self, day: date, *, calendar_id: str | None = None, label: str = ""
    ) -> EventList:
        """One local day, midnight to midnight."""
        window = day_range(day, self.timezone, label=label)
        return await self.list_events(
            start=window.start, end=window.end, calendar_id=calendar_id,
            label=window.label,
        )

    async def today_events(self, *, calendar_id: str | None = None) -> EventList:
        return await self.events_on(self.today(), calendar_id=calendar_id, label="today")

    async def tomorrow_events(self, *, calendar_id: str | None = None) -> EventList:
        return await self.events_on(
            self.today() + timedelta(days=1), calendar_id=calendar_id, label="tomorrow"
        )

    async def upcoming_events(
        self, *, days: int | None = None, calendar_id: str | None = None
    ) -> EventList:
        """From *now* forward, not from midnight.

        The difference matters: "what's coming up" asked at 4pm should not lead with
        the 9am lecture that already happened. "What's on today" still starts at
        midnight, because that question is about the day rather than the remainder.
        """
        span = max(1, days if days is not None else self._lookahead_days)
        start = self.now()
        end = start + timedelta(days=span)
        return await self.list_events(
            start=start, end=end, calendar_id=calendar_id,
            label=f"the next {span} day(s)",
        )

    async def week_events(self, *, calendar_id: str | None = None) -> EventList:
        """Today and the following six local days."""
        window = days_range(self.today(), 7, self.timezone, label="this week")
        return await self.list_events(
            start=window.start, end=window.end, calendar_id=calendar_id,
            label=window.label,
        )

    async def next_event(self, *, calendar_id: str | None = None) -> CalendarEvent | None:
        """The next thing that has not started yet, or ``None`` within the horizon.

        Searches the configured lookahead only. Answering "when is my next class" by
        scanning forward indefinitely would be unbounded retrieval wearing a friendly
        name, and an empty answer bounded at a week is more honest than a slow one.
        """
        zone = self.timezone
        now = self.now()
        today = now.date()
        listing = await self.upcoming_events(calendar_id=calendar_id)
        for event in listing.events:
            if event.is_all_day:
                # An all-day event that has already begun is not "next" -- it is
                # happening. Answering "when is my next class?" with today's public
                # holiday, purely because all-day events sort to the top of a day,
                # would be the wrong answer delivered confidently.
                day = event.start.day
                if day is not None and day > today:
                    return event
                continue
            moment = event.start.local_datetime(zone)
            if moment is not None and moment >= now:
                return event
        return None

    async def events_at(
        self, moment: datetime, *, calendar_id: str | None = None
    ) -> EventList:
        """Whatever is happening at one instant -- "do I have anything at 3pm?".

        The window is the containing day and the overlap test does the work, so an
        event that started at 2:30 and runs to 4 is found, not just one that begins
        exactly then.
        """
        zone = self.timezone
        target = moment.astimezone(zone)
        listing = await self.events_on(
            target.date(), calendar_id=calendar_id, label=target.strftime("%Y-%m-%d %H:%M")
        )
        matching = [
            event
            for event in listing.events
            if event.is_all_day
            or event.occurs_within(target, target + timedelta(minutes=1), zone)
        ]
        return EventList(
            events=matching,
            window=listing.window,
            calendar_id=listing.calendar_id,
            timezone_name=listing.timezone_name,
            truncated=listing.truncated,
            filtered=listing.filtered,
        )


def build_calendar_service(
    settings: Settings, auth: GoogleAuthService | None = None, **kwargs: Any
) -> CalendarService:
    """Assemble a service against the real auth stack."""
    if auth is None:
        auth = GoogleAuthService(settings)
    return CalendarService(auth, settings, **kwargs)


def calendar_client_available() -> bool:
    try:
        import googleapiclient  # noqa: F401
    except ImportError:
        return False
    return True


__all__ = [
    "CalendarList",
    "CalendarService",
    "CalendarUnavailable",
    "EventList",
    "EventStatus",
    "build_calendar_service",
    "calendar_client_available",
]
