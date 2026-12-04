"""The Calendar service: windows, filtering, ordering, and staying bounded.

    .venv\\Scripts\\python.exe -m pytest tests/test_calendar_service.py -q

Everything here runs against a fake :class:`~jarvis.google.calendar.api.CalendarApi`,
so there is no network and no Google project. What is being asserted is the part a
language model must never be asked to do: deciding which events overlap a window, which
ones should not be shown at all, and what order they go in.
"""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

import pytest
from pydantic import SecretStr

from jarvis.config.settings import Settings
from jarvis.google.calendar.errors import (
    CalendarAuthorizationRequired,
    CalendarNotFound,
    CalendarPermissionDenied,
)
from jarvis.google.calendar.scopes import CALENDAR_READONLY_SCOPES
from jarvis.google.calendar.service import CalendarService, build_calendar_service
from jarvis.google.pagination import Page
from jarvis.google.service import GoogleAuthService
from jarvis.google.tokenstore import InMemoryTokenStore
from jarvis.google.types import IDENTITY_SCOPES, AccountIdentity, TokenBundle
from jarvis.memory.store import MemoryStore

IST = ZoneInfo("Asia/Kolkata")

#: A Tuesday, 15:00 IST (09:30 UTC). Every "today" in this file is 2026-09-08.
NOW = datetime(2026, 9, 8, 9, 30, tzinfo=UTC)
TODAY = date(2026, 9, 8)


# --- fakes -----------------------------------------------------------------


class FakeApi:
    """A Calendar API that serves fixtures and records what it was asked."""

    def __init__(
        self,
        events: list[dict[str, Any]] | None = None,
        calendars: list[dict[str, Any]] | None = None,
        *,
        event_pages: list[Page] | None = None,
    ) -> None:
        self._events = events or []
        # `is None`, not `or`: an explicitly empty calendar list is a case worth
        # testing, and `or` would silently replace it with the default.
        self._calendars = [
            {
                "id": "primary-id",
                "summary": "student@college.edu",
                "primary": True,
                "timeZone": "Asia/Kolkata",
                "accessRole": "owner",
            }
        ] if calendars is None else calendars
        self._event_pages = event_pages
        self.event_calls: list[dict[str, Any]] = []
        self.calendar_calls = 0

    def list_calendars(self, *, page_token: str | None, page_size: int) -> Page:
        self.calendar_calls += 1
        return Page(items=list(self._calendars), next_page_token=None)

    def get_calendar(self, *, calendar_id: str) -> dict[str, Any]:
        for entry in self._calendars:
            if entry["id"] == calendar_id or (calendar_id == "primary" and entry.get("primary")):
                return entry
        raise CalendarNotFound("no such calendar")

    def list_events(
        self,
        *,
        calendar_id: str,
        time_min: datetime,
        time_max: datetime,
        page_token: str | None,
        page_size: int,
        show_deleted: bool,
    ) -> Page:
        self.event_calls.append(
            {
                "calendar_id": calendar_id,
                "time_min": time_min,
                "time_max": time_max,
                "page_token": page_token,
                "show_deleted": show_deleted,
            }
        )
        if self._event_pages is not None:
            index = 0 if page_token is None else int(page_token)
            return self._event_pages[index]
        return Page(items=list(self._events), next_page_token=None)

    def get_event(self, *, calendar_id: str, event_id: str) -> dict[str, Any]:
        for event in self._events:
            if event.get("id") == event_id:
                return event
        raise CalendarNotFound("no such event")


def timed(
    event_id: str, start: str, end: str, summary: str = "Event", **extra: object
) -> dict[str, Any]:
    return {
        "id": event_id,
        "summary": summary,
        "start": {"dateTime": start},
        "end": {"dateTime": end},
        **extra,
    }


def allday(event_id: str, start: str, end: str, summary: str = "All day", **extra: object):
    return {
        "id": event_id,
        "summary": summary,
        "start": {"date": start},
        "end": {"date": end},
        **extra,
    }


@pytest.fixture()
def configured(settings: Settings) -> Settings:
    settings.google_client_id = "cid.apps.googleusercontent.com"
    settings.google_client_secret = SecretStr("GOCSPX-not-a-real-secret")
    settings.google.calendar.timezone = "Asia/Kolkata"
    settings.google.calendar.cache_ttl_s = 0.0
    return settings


def make(configured: Settings, api: FakeApi) -> CalendarService:
    auth = GoogleAuthService(
        configured, store=MemoryStore(":memory:"), token_store=InMemoryTokenStore()
    )
    return CalendarService(auth, configured, api=api, clock=lambda: NOW)


# --- calendars -------------------------------------------------------------


async def test_calendars_are_listed_with_the_primary_first(configured: Settings) -> None:
    api = FakeApi(
        calendars=[
            {"id": "zeta", "summary": "Zeta", "accessRole": "reader"},
            {"id": "p", "summary": "Mine", "primary": True, "accessRole": "owner"},
            {"id": "alpha", "summary": "Alpha", "accessRole": "reader"},
        ]
    )
    listing = await make(configured, api).list_calendars()
    assert [c.calendar_id for c in listing.calendars] == ["p", "alpha", "zeta"]
    assert listing.primary() is not None
    assert listing.primary().calendar_id == "p"


async def test_an_account_with_no_calendars_is_not_an_error(configured: Settings) -> None:
    listing = await make(configured, FakeApi(calendars=[])).list_calendars()
    assert listing.calendars == []
    assert listing.primary() is None


async def test_getting_an_unknown_calendar_returns_none_rather_than_raising(
    configured: Settings,
) -> None:
    """A stale id copied from somewhere is not an emergency."""
    assert await make(configured, FakeApi()).get_calendar("nope@group") is None


async def test_the_primary_calendar_is_googles_own_literal(configured: Settings) -> None:
    """It needs no lookup and cannot name anyone else's calendar."""
    assert await make(configured, FakeApi()).primary_calendar_id() == "primary"


async def test_ordinary_queries_go_to_the_primary_calendar(configured: Settings) -> None:
    api = FakeApi()
    await make(configured, api).today_events()
    assert api.event_calls[0]["calendar_id"] == "primary"


async def test_a_named_calendar_is_used_when_asked_for(configured: Settings) -> None:
    api = FakeApi()
    await make(configured, api).today_events(calendar_id="other@group.calendar.google.com")
    assert api.event_calls[0]["calendar_id"] == "other@group.calendar.google.com"


# --- windows ---------------------------------------------------------------


async def test_today_is_midnight_to_midnight_in_the_users_zone(
    configured: Settings,
) -> None:
    api = FakeApi()
    listing = await make(configured, api).today_events()
    call = api.event_calls[0]
    assert call["time_min"].astimezone(IST).hour == 0
    assert call["time_min"].astimezone(IST).date() == TODAY
    assert call["time_max"].astimezone(IST).date() == TODAY + timedelta(days=1)
    assert listing.window.label == "today"


async def test_tomorrow_is_the_next_local_day(configured: Settings) -> None:
    api = FakeApi()
    await make(configured, api).tomorrow_events()
    assert api.event_calls[0]["time_min"].astimezone(IST).date() == TODAY + timedelta(days=1)


async def test_upcoming_starts_from_now_not_from_midnight(configured: Settings) -> None:
    """Asked at 3pm, "what's coming up" must not lead with this morning's lecture."""
    api = FakeApi()
    await make(configured, api).upcoming_events()
    assert api.event_calls[0]["time_min"] == NOW.astimezone(IST)


async def test_a_week_covers_seven_local_days(configured: Settings) -> None:
    api = FakeApi()
    await make(configured, api).week_events()
    call = api.event_calls[0]
    assert (call["time_max"] - call["time_min"]).days == 7


async def test_a_named_number_of_days_is_honoured(configured: Settings) -> None:
    api = FakeApi()
    await make(configured, api).upcoming_events(days=3)
    call = api.event_calls[0]
    assert (call["time_max"] - call["time_min"]).days == 3


# --- bounding --------------------------------------------------------------


async def test_an_enormous_range_is_clamped_and_reported(configured: Settings) -> None:
    """"What's on this year" must not become a walk through the whole calendar."""
    configured.google.calendar.max_range_days = 30
    api = FakeApi()
    service = make(configured, api)
    start = datetime(2026, 9, 8, tzinfo=IST)
    listing = await service.list_events(start=start, end=start + timedelta(days=3650))

    call = api.event_calls[0]
    assert (call["time_max"] - call["time_min"]).days == 30
    assert listing.truncated, "a clamped answer must say it is incomplete"


async def test_an_inverted_range_becomes_one_day_rather_than_an_error(
    configured: Settings,
) -> None:
    api = FakeApi()
    start = datetime(2026, 9, 8, tzinfo=IST)
    await make(configured, api).list_events(start=start, end=start - timedelta(days=5))
    call = api.event_calls[0]
    assert call["time_max"] > call["time_min"]


async def test_pagination_is_followed_across_pages(configured: Settings) -> None:
    first = timed("a", "2026-09-08T04:00:00Z", "2026-09-08T05:00:00Z")
    second = timed("b", "2026-09-08T06:00:00Z", "2026-09-08T07:00:00Z")
    api = FakeApi(
        event_pages=[
            Page(items=[first], next_page_token="1"),
            Page(items=[second], next_page_token=None),
        ]
    )
    listing = await make(configured, api).today_events()
    assert [e.event_id for e in listing.events] == ["a", "b"]
    assert len(api.event_calls) == 2
    assert not listing.truncated


async def test_the_item_cap_stops_a_runaway_and_reports_truncation(
    configured: Settings,
) -> None:
    configured.google.calendar.max_events = 3
    many = [
        timed(f"e{i}", f"2026-09-08T{4 + i:02d}:00:00Z", f"2026-09-08T{5 + i:02d}:00:00Z")
        for i in range(10)
    ]
    listing = await make(configured, FakeApi(many)).today_events()
    assert len(listing.events) == 3
    assert listing.truncated


async def test_a_repeated_page_token_does_not_loop_forever(configured: Settings) -> None:
    class Looping(FakeApi):
        def list_events(self, **kwargs: Any) -> Page:
            self.event_calls.append(kwargs)
            return Page(items=[], next_page_token="same")

    listing = await make(configured, Looping()).today_events()
    assert listing.events == []


# --- filtering -------------------------------------------------------------


async def test_cancelled_events_are_left_out_and_counted(configured: Settings) -> None:
    """Google's guidance: a cancelled instance should not be presented to the user."""
    api = FakeApi(
        [
            timed("live", "2026-09-08T04:00:00Z", "2026-09-08T05:00:00Z"),
            timed("dead", "2026-09-08T06:00:00Z", "2026-09-08T07:00:00Z", status="cancelled"),
        ]
    )
    listing = await make(configured, api).today_events()
    assert [e.event_id for e in listing.events] == ["live"]
    assert listing.filtered == 1


async def test_cancelled_events_can_be_asked_for(configured: Settings) -> None:
    api = FakeApi(
        [timed("dead", "2026-09-08T06:00:00Z", "2026-09-08T07:00:00Z", status="cancelled")]
    )
    start = datetime(2026, 9, 8, tzinfo=IST)
    listing = await make(configured, api).list_events(
        start=start, end=start + timedelta(days=1), include_cancelled=True
    )
    assert [e.event_id for e in listing.events] == ["dead"]


async def test_working_location_entries_are_not_counted_as_appointments(
    configured: Settings,
) -> None:
    """"You have 2 things tomorrow" should not be counting where you are sitting."""
    api = FakeApi(
        [
            timed("real", "2026-09-08T04:00:00Z", "2026-09-08T05:00:00Z"),
            allday("wl", "2026-09-08", "2026-09-09", eventType="workingLocation"),
        ]
    )
    listing = await make(configured, api).today_events()
    assert [e.event_id for e in listing.events] == ["real"]
    assert listing.filtered == 1


async def test_a_malformed_event_is_dropped_without_losing_the_rest(
    configured: Settings,
) -> None:
    api = FakeApi(
        [
            {"no": "id"},
            timed("good", "2026-09-08T04:00:00Z", "2026-09-08T05:00:00Z"),
        ]
    )
    listing = await make(configured, api).today_events()
    assert [e.event_id for e in listing.events] == ["good"]
    assert listing.filtered == 1


async def test_an_empty_day_is_reported_as_empty_not_as_an_error(
    configured: Settings,
) -> None:
    listing = await make(configured, FakeApi([])).today_events()
    assert listing.events == []
    assert listing.filtered == 0


# --- ordering and correctness ----------------------------------------------


async def test_events_are_ordered_deterministically(configured: Settings) -> None:
    """The model is never asked to sort; the same input gives the same order."""
    api = FakeApi(
        [
            timed("late", "2026-09-08T12:00:00Z", "2026-09-08T13:00:00Z", "Late"),
            allday("day", "2026-09-08", "2026-09-09", "Holiday"),
            timed("early", "2026-09-08T04:00:00Z", "2026-09-08T05:00:00Z", "Early"),
        ]
    )
    listing = await make(configured, api).today_events()
    assert [e.event_id for e in listing.events] == ["day", "early", "late"]


async def test_a_recurring_series_arrives_already_expanded(configured: Settings) -> None:
    """singleEvents=True means Google sends instances; nothing here parses an RRULE."""
    api = FakeApi(
        [
            timed("i1", "2026-09-08T04:00:00Z", "2026-09-08T05:00:00Z", recurringEventId="s"),
            timed("i2", "2026-09-08T09:00:00Z", "2026-09-08T10:00:00Z", recurringEventId="s"),
        ]
    )
    listing = await make(configured, api).today_events()
    assert len(listing.events) == 2
    assert all(e.is_recurring_instance for e in listing.events)
    assert {e.recurring_event_id for e in listing.events} == {"s"}


async def test_a_cancelled_occurrence_of_a_series_is_hidden(configured: Settings) -> None:
    api = FakeApi(
        [
            timed("i1", "2026-09-08T04:00:00Z", "2026-09-08T05:00:00Z", recurringEventId="s"),
            timed(
                "i2", "2026-09-08T09:00:00Z", "2026-09-08T10:00:00Z",
                recurringEventId="s", status="cancelled",
            ),
        ]
    )
    listing = await make(configured, api).today_events()
    assert [e.event_id for e in listing.events] == ["i1"]


async def test_an_event_crossing_midnight_appears_on_both_days(
    configured: Settings,
) -> None:
    overnight = timed("night", "2026-09-08T22:00:00+05:30", "2026-09-09T01:00:00+05:30")
    service = make(configured, FakeApi([overnight]))
    assert [e.event_id for e in (await service.today_events()).events] == ["night"]
    assert [e.event_id for e in (await service.tomorrow_events()).events] == ["night"]


async def test_a_utc_evening_event_lands_on_the_next_local_day(
    configured: Settings,
) -> None:
    """18:30 UTC is 00:00 the next day in Kolkata -- the whole point of the setting."""
    evening = timed("late", "2026-09-08T18:30:00Z", "2026-09-08T19:30:00Z")
    service = make(configured, FakeApi([evening]))
    assert (await service.today_events()).events == []
    assert [e.event_id for e in (await service.tomorrow_events()).events] == ["late"]


async def test_the_timezone_setting_actually_changes_the_answer(
    configured: Settings,
) -> None:
    evening = timed("late", "2026-09-08T18:30:00Z", "2026-09-08T19:30:00Z")
    configured.google.calendar.timezone = "UTC"
    service = make(configured, FakeApi([evening]))
    assert [e.event_id for e in (await service.today_events()).events] == ["late"]


async def test_the_account_level_timezone_is_used_when_the_service_has_none(
    configured: Settings,
) -> None:
    configured.google.calendar.timezone = ""
    configured.google.timezone = "Asia/Kolkata"
    assert str(make(configured, FakeApi()).timezone) == "Asia/Kolkata"


def test_the_service_setting_overrides_the_account_default(configured: Settings) -> None:
    configured.google.calendar.timezone = "UTC"
    configured.google.timezone = "Asia/Kolkata"
    assert str(make(configured, FakeApi()).timezone) == "UTC"


# --- the questions people ask ----------------------------------------------


async def test_anything_at_a_given_time_finds_an_event_already_running(
    configured: Settings,
) -> None:
    """A 14:30-16:00 lecture is the answer to "do I have anything at 3pm"."""
    api = FakeApi([timed("lec", "2026-09-08T09:00:00Z", "2026-09-08T10:30:00Z", "Lecture")])
    at_three = datetime(2026, 9, 8, 15, 0, tzinfo=IST)
    listing = await make(configured, api).events_at(at_three)
    assert [e.event_id for e in listing.events] == ["lec"]


async def test_nothing_at_a_given_time_is_an_empty_answer(configured: Settings) -> None:
    api = FakeApi([timed("lec", "2026-09-08T02:00:00Z", "2026-09-08T03:00:00Z")])
    at_three = datetime(2026, 9, 8, 15, 0, tzinfo=IST)
    assert (await make(configured, api).events_at(at_three)).events == []


async def test_next_event_skips_what_has_already_finished(configured: Settings) -> None:
    api = FakeApi(
        [
            timed("past", "2026-09-08T02:00:00Z", "2026-09-08T03:00:00Z", "This morning"),
            timed("next", "2026-09-08T12:00:00Z", "2026-09-08T13:00:00Z", "Later"),
        ]
    )
    event = await make(configured, api).next_event()
    assert event is not None and event.event_id == "next"


async def test_next_event_is_none_when_the_horizon_is_empty(configured: Settings) -> None:
    assert await make(configured, FakeApi([])).next_event() is None


async def test_next_event_stays_within_the_configured_horizon(
    configured: Settings,
) -> None:
    """Scanning forward indefinitely would be unbounded retrieval with a friendly name."""
    configured.google.calendar.default_lookahead_days = 2
    api = FakeApi()
    await make(configured, api).next_event()
    call = api.event_calls[0]
    assert (call["time_max"] - call["time_min"]).days == 2


# --- caching ---------------------------------------------------------------


async def test_a_repeated_question_can_be_served_from_cache(configured: Settings) -> None:
    configured.google.calendar.cache_ttl_s = 60.0
    api = FakeApi([timed("a", "2026-09-08T04:00:00Z", "2026-09-08T05:00:00Z")])
    service = make(configured, api)
    await service.today_events()
    await service.today_events()
    assert len(api.event_calls) == 1


async def test_the_cache_can_be_switched_off(configured: Settings) -> None:
    configured.google.calendar.cache_ttl_s = 0.0
    api = FakeApi([])
    service = make(configured, api)
    await service.today_events()
    await service.today_events()
    assert len(api.event_calls) == 2


async def test_different_days_are_cached_separately(configured: Settings) -> None:
    configured.google.calendar.cache_ttl_s = 60.0
    api = FakeApi([])
    service = make(configured, api)
    await service.today_events()
    await service.tomorrow_events()
    assert len(api.event_calls) == 2


# --- authorisation ---------------------------------------------------------


async def test_authorize_requests_only_the_two_calendar_scopes(
    configured: Settings,
) -> None:
    requested: list[tuple[str, ...]] = []

    class RecordingAuth(GoogleAuthService):
        async def authenticate(  # type: ignore[override]
            self, scopes: Any = (), *, login_hint: str = "", additive: bool = True
        ) -> AccountIdentity:
            requested.append(tuple(scopes))
            return AccountIdentity("42", "student@college.edu")

    auth = RecordingAuth(configured, store=MemoryStore(":memory:"))
    service = CalendarService(auth, configured, clock=lambda: NOW)
    label = await service.authorize()

    assert label == "student@college.edu"
    assert requested == [CALENDAR_READONLY_SCOPES]
    assert not any(
        marker in scope
        for scope in requested[0]
        for marker in ("gmail", "drive", "classroom", "acls", "settings")
    )
    assert all(s.endswith(".readonly") for s in requested[0])


async def test_authorization_is_additive_so_classroom_survives(
    configured: Settings,
) -> None:
    """The trap this avoids: a Google token holds one scope set, so consenting to
    Calendar alone would return a credential without Classroom and silently break it."""
    from jarvis.google.classroom.scopes import CLASSROOM_READONLY_SCOPES

    tokens = InMemoryTokenStore()
    tokens.save(
        TokenBundle(
            account_id="42",
            refresh_token="r",
            access_token="a",
            scopes=(*IDENTITY_SCOPES, *CLASSROOM_READONLY_SCOPES),
            expiry=NOW.timestamp() + 3600,
        )
    )

    seen: list[tuple[str, ...]] = []

    class RecordingFlow:
        def authorize(self, scopes: tuple[str, ...]) -> TokenBundle:
            seen.append(scopes)
            return TokenBundle(
                account_id="", refresh_token="r2", access_token="a2",
                scopes=scopes, expiry=NOW.timestamp() + 3600,
            )

    class Identity:
        def identify(self, bundle: TokenBundle) -> AccountIdentity:
            return AccountIdentity("42", "student@college.edu", hosted_domain="college.edu")

    auth = GoogleAuthService(
        configured,
        store=MemoryStore(":memory:"),
        token_store=tokens,
        flow=RecordingFlow(),
        identity_lookup=Identity(),
        clock=lambda: NOW.timestamp(),
    )
    await CalendarService(auth, configured, clock=lambda: NOW).authorize()

    assert seen, "the flow was never run"
    requested = set(seen[0])
    for scope in CLASSROOM_READONLY_SCOPES:
        assert scope in requested, "authorising Calendar must not drop Classroom"
    for scope in CALENDAR_READONLY_SCOPES:
        assert scope in requested
    stored = tokens.load("42")
    assert stored is not None
    assert stored.covers(CLASSROOM_READONLY_SCOPES)
    assert stored.covers(CALENDAR_READONLY_SCOPES)


async def test_authorizing_does_not_create_a_second_account_row(
    configured: Settings,
) -> None:
    store = MemoryStore(":memory:")
    tokens = InMemoryTokenStore()

    class Flow:
        def authorize(self, scopes: tuple[str, ...]) -> TokenBundle:
            return TokenBundle(
                account_id="", refresh_token="r", access_token="a",
                scopes=scopes, expiry=NOW.timestamp() + 3600,
            )

    class Identity:
        def identify(self, bundle: TokenBundle) -> AccountIdentity:
            return AccountIdentity("42", "student@college.edu", hosted_domain="college.edu")

    auth = GoogleAuthService(
        configured, store=store, token_store=tokens, flow=Flow(),
        identity_lookup=Identity(), clock=lambda: NOW.timestamp(),
    )
    service = CalendarService(auth, configured, clock=lambda: NOW)
    await service.authorize()
    await service.authorize()

    rows = store.query("SELECT account_id, hosted_domain FROM google_accounts")
    assert len(rows) == 1
    assert rows[0]["account_id"] == "42"
    assert rows[0]["hosted_domain"] == "college.edu", "workspace identity must survive"


async def test_a_missing_calendar_scope_names_the_command_and_the_scopes(
    configured: Settings,
) -> None:
    from jarvis.google.classroom.scopes import CLASSROOM_READONLY_SCOPES

    tokens = InMemoryTokenStore()
    tokens.save(
        TokenBundle(
            account_id="42", refresh_token="r", access_token="a",
            scopes=(*IDENTITY_SCOPES, *CLASSROOM_READONLY_SCOPES),
            expiry=NOW.timestamp() + 3600,
        )
    )
    store = MemoryStore(":memory:")
    from jarvis.google.accounts import AccountRepository

    AccountRepository(store).upsert(
        AccountIdentity("42", "student@college.edu"),
        (*IDENTITY_SCOPES, *CLASSROOM_READONLY_SCOPES),
    )
    auth = GoogleAuthService(
        configured, store=store, token_store=tokens, clock=lambda: NOW.timestamp()
    )
    service = CalendarService(auth, configured, clock=lambda: NOW)

    with pytest.raises(CalendarAuthorizationRequired) as caught:
        await service.ensure_api()
    message = caught.value.message
    assert "student@college.edu is signed in" in message
    assert "calendar.events.readonly" in message
    assert "jarvis calendar login" in (caught.value.remediation or "")


async def test_no_account_is_reported_differently_from_a_missing_scope(
    configured: Settings,
) -> None:
    auth = GoogleAuthService(
        configured, store=MemoryStore(":memory:"), token_store=InMemoryTokenStore()
    )
    service = CalendarService(auth, configured, clock=lambda: NOW)
    with pytest.raises(CalendarAuthorizationRequired) as caught:
        await service.ensure_api()
    assert "no Google account is connected" in caught.value.message


async def test_status_reports_what_is_missing(configured: Settings) -> None:
    auth = GoogleAuthService(
        configured, store=MemoryStore(":memory:"), token_store=InMemoryTokenStore()
    )
    state = await CalendarService(auth, configured, clock=lambda: NOW).status()
    assert state["authorized"] is False
    assert set(state["scopes_missing"]) == set(CALENDAR_READONLY_SCOPES)
    assert state["timezone"] == "Asia/Kolkata"


async def test_status_when_calendar_is_granted(configured: Settings) -> None:
    from jarvis.google.accounts import AccountRepository

    tokens = InMemoryTokenStore()
    tokens.save(
        TokenBundle(
            account_id="42", refresh_token="r", access_token="a",
            scopes=(*IDENTITY_SCOPES, *CALENDAR_READONLY_SCOPES),
            expiry=NOW.timestamp() + 3600,
        )
    )
    store = MemoryStore(":memory:")
    AccountRepository(store).upsert(
        AccountIdentity("42", "student@college.edu", hosted_domain="college.edu"),
        (*IDENTITY_SCOPES, *CALENDAR_READONLY_SCOPES),
    )
    auth = GoogleAuthService(
        configured, store=store, token_store=tokens, clock=lambda: NOW.timestamp()
    )
    state = await CalendarService(auth, configured, clock=lambda: NOW).status()
    assert state["authorized"] is True
    assert state["scopes_missing"] == []
    assert state["workspace_domain"] == "college.edu"


# --- errors ----------------------------------------------------------------


async def test_a_permission_error_reaches_the_caller_intact(configured: Settings) -> None:
    class Refusing(FakeApi):
        def list_events(self, **kwargs: Any) -> Page:
            raise CalendarPermissionDenied("Google refused", remediation="check access")

    with pytest.raises(CalendarPermissionDenied):
        await make(configured, Refusing()).today_events()


async def test_build_calendar_service_wires_the_real_stack(configured: Settings) -> None:
    service = build_calendar_service(configured)
    assert isinstance(service, CalendarService)
    assert service.scopes() == CALENDAR_READONLY_SCOPES


# --- "what's next" is not "what is happening" ------------------------------


async def test_next_event_is_not_an_all_day_event_already_under_way(
    configured: Settings,
) -> None:
    """The bug this pins: all-day events sort to the top of a day, so "when is my next
    class?" would answer with today's public holiday instead of the afternoon lab."""
    api = FakeApi(
        [
            allday("holiday", "2026-09-08", "2026-09-09", "Founders Day"),
            timed("lab", "2026-09-08T12:00:00Z", "2026-09-08T13:00:00Z", "Physics lab"),
        ]
    )
    event = await make(configured, api).next_event()
    assert event is not None
    assert event.event_id == "lab"


async def test_a_future_all_day_event_can_still_be_next(configured: Settings) -> None:
    """It has not begun, so it genuinely is the next thing."""
    api = FakeApi([allday("exam", "2026-09-10", "2026-09-11", "Exam day")])
    event = await make(configured, api).next_event()
    assert event is not None
    assert event.event_id == "exam"


async def test_an_all_day_event_today_still_appears_in_the_days_listing(
    configured: Settings,
) -> None:
    """Excluding it from "next" must not exclude it from "what do I have today"."""
    api = FakeApi([allday("holiday", "2026-09-08", "2026-09-09", "Founders Day")])
    listing = await make(configured, api).today_events()
    assert [e.event_id for e in listing.events] == ["holiday"]
