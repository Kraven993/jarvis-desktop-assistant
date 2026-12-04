"""The Calendar tools, the CLI, and the doctor row.

    .venv\\Scripts\\python.exe -m pytest tests/test_calendar_tools.py -q

The tools are thin by design, so what is asserted here is mostly about the seam: that a
model's loose argument ("tomorrow", "15:00") turns into the right window, that an
unauthorised Calendar produces a failed result carrying the fix rather than an exception
into the turn, and that nothing renders an all-day event as though it had a time.
"""

from __future__ import annotations

from datetime import UTC, date, datetime
from typing import Any
from zoneinfo import ZoneInfo

import pytest
from pydantic import SecretStr
from typer.testing import CliRunner

from jarvis.config.settings import Settings
from jarvis.google.calendar.errors import (
    CalendarApiDisabled,
    CalendarAuthorizationRequired,
)
from jarvis.google.calendar.service import CalendarService
from jarvis.google.service import GoogleAuthService
from jarvis.google.tokenstore import InMemoryTokenStore
from jarvis.memory.store import MemoryStore
from jarvis.tools.base import ToolContext
from jarvis.tools.builtin import builtin_tools
from jarvis.tools.builtin.calendar import (
    CalendarGetCalendarTool,
    CalendarGetUpcomingEventsTool,
    CalendarListCalendarsTool,
    CalendarListEventsTool,
    calendar_tools,
)
from jarvis.ui import cli as cli_module
from tests.test_calendar_service import FakeApi, allday, timed

IST = ZoneInfo("Asia/Kolkata")
NOW = datetime(2026, 9, 8, 9, 30, tzinfo=UTC)  # 15:00 IST on a Tuesday


@pytest.fixture()
def configured(settings: Settings) -> Settings:
    settings.google_client_id = "cid.apps.googleusercontent.com"
    settings.google_client_secret = SecretStr("GOCSPX-not-a-real-secret")
    settings.google.calendar.timezone = "Asia/Kolkata"
    settings.google.calendar.cache_ttl_s = 0.0
    return settings


def context(configured: Settings, api: FakeApi | None = None) -> ToolContext:
    auth = GoogleAuthService(
        configured, store=MemoryStore(":memory:"), token_store=InMemoryTokenStore()
    )
    service = CalendarService(auth, configured, api=api or FakeApi(), clock=lambda: NOW)
    return ToolContext(
        settings=configured, session_id="s", extras={"calendar_service": service}
    )


DAY = [
    timed("early", "2026-09-08T02:30:00Z", "2026-09-08T04:00:00Z", "Maths lecture"),
    allday("holiday", "2026-09-08", "2026-09-09", "Founders Day"),
    timed("late", "2026-09-08T12:00:00Z", "2026-09-08T13:00:00Z", "Lab"),
]


# --- registration ----------------------------------------------------------


def test_the_calendar_tools_are_registered() -> None:
    names = {tool.name for tool in builtin_tools()}
    assert {
        "calendar_list_calendars",
        "calendar_get_calendar",
        "calendar_list_events",
        "calendar_get_upcoming_events",
    } <= names


def test_there_are_exactly_four_of_them() -> None:
    """A count, so a fifth tool is a decision someone makes on purpose."""
    assert len(calendar_tools()) == 4


def test_every_tool_says_it_is_read_only_in_its_description() -> None:
    """The model should never believe it can change the calendar."""
    for tool in calendar_tools():
        assert "read-only" in tool.description.lower()


def test_the_event_tools_explain_the_timezone_and_all_day_handling() -> None:
    text = CalendarListEventsTool().description.lower()
    assert "timezone" in text
    assert "all-day" in text
    assert "truncated" in text


# --- listing ---------------------------------------------------------------


async def test_listing_calendars_names_the_primary_one(configured: Settings) -> None:
    result = await CalendarListCalendarsTool().execute({}, context(configured))
    assert result.ok
    assert "primary" in result.content
    assert "primary-id" in result.content


async def test_reading_one_calendar_reports_its_zone_and_access(
    configured: Settings,
) -> None:
    result = await CalendarGetCalendarTool().execute(
        {"calendar_id": "primary"}, context(configured)
    )
    assert result.ok
    assert "Asia/Kolkata" in result.content
    assert "owner" in result.content


async def test_an_unknown_calendar_is_a_failure_with_advice(
    configured: Settings,
) -> None:
    result = await CalendarGetCalendarTool().execute(
        {"calendar_id": "nope@group"}, context(configured)
    )
    assert not result.ok
    assert "calendar_list_calendars" in result.content


# --- days ------------------------------------------------------------------


async def test_today_lists_the_days_events_in_order(configured: Settings) -> None:
    result = await CalendarListEventsTool().execute(
        {"day": "today"}, context(configured, FakeApi(DAY))
    )
    assert result.ok
    body = result.content
    assert body.index("Founders Day") < body.index("Maths lecture") < body.index("Lab")


async def test_an_all_day_event_is_labelled_not_given_a_time(
    configured: Settings,
) -> None:
    result = await CalendarListEventsTool().execute(
        {"day": "today"}, context(configured, FakeApi([DAY[1]]))
    )
    assert result.ok
    assert "all day" in result.content
    assert "00:00" not in result.content


async def test_tomorrow_asks_for_the_next_local_day(configured: Settings) -> None:
    api = FakeApi()
    await CalendarListEventsTool().execute({"day": "tomorrow"}, context(configured, api))
    assert api.event_calls[0]["time_min"].astimezone(IST).date() == date(2026, 9, 9)


async def test_an_exact_date_is_accepted(configured: Settings) -> None:
    api = FakeApi()
    await CalendarListEventsTool().execute(
        {"day": "2026-12-25"}, context(configured, api)
    )
    assert api.event_calls[0]["time_min"].astimezone(IST).date() == date(2026, 12, 25)


async def test_a_phrase_the_tool_cannot_resolve_is_refused_not_guessed(
    configured: Settings,
) -> None:
    """A model resolving "next Friday" against a zone it cannot see is wrong invisibly."""
    result = await CalendarListEventsTool().execute(
        {"day": "next friday"}, context(configured)
    )
    assert not result.ok
    assert "YYYY-MM-DD" in result.content


async def test_a_multi_day_span_is_requested_as_one_window(
    configured: Settings,
) -> None:
    api = FakeApi()
    await CalendarListEventsTool().execute(
        {"day": "today", "days": 7}, context(configured, api)
    )
    call = api.event_calls[0]
    assert (call["time_max"] - call["time_min"]).days == 7
    assert len(api.event_calls) == 1, "a week must not be seven requests"


async def test_an_empty_day_says_so_plainly(configured: Settings) -> None:
    result = await CalendarListEventsTool().execute(
        {"day": "today"}, context(configured, FakeApi([]))
    )
    assert result.ok
    assert "Nothing on" in result.content


async def test_filtered_entries_are_accounted_for(configured: Settings) -> None:
    """"Nothing tomorrow" and "nothing I showed you" are different answers."""
    api = FakeApi(
        [timed("x", "2026-09-08T04:00:00Z", "2026-09-08T05:00:00Z", status="cancelled")]
    )
    result = await CalendarListEventsTool().execute(
        {"day": "today"}, context(configured, api)
    )
    assert result.ok
    assert "cancelled" in result.content


# --- a specific time -------------------------------------------------------


async def test_asking_about_a_time_finds_an_event_already_running(
    configured: Settings,
) -> None:
    api = FakeApi([timed("lec", "2026-09-08T09:00:00Z", "2026-09-08T10:30:00Z", "Seminar")])
    result = await CalendarListEventsTool().execute(
        {"day": "today", "at_time": "15:00"}, context(configured, api)
    )
    assert result.ok
    assert "Seminar" in result.content


async def test_asking_about_a_free_time_says_nothing_is_on(
    configured: Settings,
) -> None:
    api = FakeApi([timed("lec", "2026-09-08T02:00:00Z", "2026-09-08T03:00:00Z")])
    result = await CalendarListEventsTool().execute(
        {"day": "today", "at_time": "15:00"}, context(configured, api)
    )
    assert result.ok
    assert "Nothing on" in result.content


async def test_a_malformed_time_is_refused_clearly(configured: Settings) -> None:
    result = await CalendarListEventsTool().execute(
        {"day": "today", "at_time": "25:99"}, context(configured)
    )
    assert not result.ok


# --- upcoming --------------------------------------------------------------


async def test_upcoming_skips_what_has_already_finished(configured: Settings) -> None:
    api = FakeApi(
        [
            timed("past", "2026-09-08T02:00:00Z", "2026-09-08T03:00:00Z", "This morning"),
            timed("next", "2026-09-08T12:00:00Z", "2026-09-08T13:00:00Z", "Later today"),
        ]
    )
    result = await CalendarGetUpcomingEventsTool().execute({}, context(configured, api))
    assert result.ok
    assert "Later today" in result.content
    assert "This morning" not in result.content


async def test_asking_for_one_gives_the_next_thing_in_detail(
    configured: Settings,
) -> None:
    api = FakeApi(
        [
            timed(
                "next", "2026-09-08T12:00:00Z", "2026-09-08T13:00:00Z", "Physics lab",
                location="Block C", description="Bring the worksheet",
            ),
            timed("after", "2026-09-08T14:00:00Z", "2026-09-08T15:00:00Z", "Tutorial"),
        ]
    )
    result = await CalendarGetUpcomingEventsTool().execute(
        {"limit": 1}, context(configured, api)
    )
    assert result.ok
    assert "Physics lab" in result.content
    assert "Block C" in result.content
    assert "Tutorial" not in result.content


async def test_an_empty_horizon_is_reported_not_treated_as_an_error(
    configured: Settings,
) -> None:
    result = await CalendarGetUpcomingEventsTool().execute(
        {}, context(configured, FakeApi([]))
    )
    assert result.ok
    assert "Nothing scheduled" in result.content


# --- failure modes ---------------------------------------------------------


async def test_an_unauthorised_calendar_is_a_failed_result_not_an_exception(
    configured: Settings,
) -> None:
    """An exception here would end the turn; a failed result lets the model explain."""
    auth = GoogleAuthService(
        configured, store=MemoryStore(":memory:"), token_store=InMemoryTokenStore()
    )
    service = CalendarService(auth, configured, clock=lambda: NOW)
    ctx = ToolContext(
        settings=configured, session_id="s", extras={"calendar_service": service}
    )
    result = await CalendarListEventsTool().execute({"day": "today"}, ctx)
    assert not result.ok
    assert "jarvis calendar login" in result.content


async def test_a_disabled_calendar_is_reported_and_nothing_is_called(
    configured: Settings,
) -> None:
    configured.google.calendar.enabled = False
    api = FakeApi()
    result = await CalendarListEventsTool().execute(
        {"day": "today"}, context(configured, api)
    )
    assert not result.ok
    assert "switched off" in result.content
    assert api.event_calls == []


async def test_a_disabled_google_integration_disables_calendar_too(
    configured: Settings,
) -> None:
    configured.google.enabled = False
    result = await CalendarListCalendarsTool().execute({}, context(configured))
    assert not result.ok


async def test_an_api_error_becomes_a_sentence_with_its_remedy(
    configured: Settings,
) -> None:
    class Broken(FakeApi):
        def list_events(self, **kwargs: Any) -> Any:
            raise CalendarApiDisabled(
                "the Google Calendar API is not enabled on this Cloud project.",
                remediation="Enable it in the console.",
            )

    result = await CalendarListEventsTool().execute(
        {"day": "today"}, context(configured, Broken())
    )
    assert not result.ok
    assert "not enabled" in result.content
    assert "Enable it in the console." in result.content


# --- CLI -------------------------------------------------------------------


@pytest.fixture()
def runner() -> CliRunner:
    return CliRunner()


@pytest.fixture()
def cli_calendar(monkeypatch: pytest.MonkeyPatch, configured: Settings):
    """Point the CLI at a service over a fake API."""

    def install(api: FakeApi) -> CalendarService:
        auth = GoogleAuthService(
            configured, store=MemoryStore(":memory:"), token_store=InMemoryTokenStore()
        )
        service = CalendarService(auth, configured, api=api, clock=lambda: NOW)
        monkeypatch.setattr(cli_module, "_calendar_service", lambda: (service, None))
        monkeypatch.setattr(cli_module, "load_settings", lambda **_: configured)
        return service

    return install


def test_cli_lists_calendars(runner: CliRunner, cli_calendar) -> None:
    cli_calendar(FakeApi())
    result = runner.invoke(cli_module.app, ["calendar", "calendars"])
    assert result.exit_code == 0, result.output
    assert "primary-id" in result.output


def test_cli_shows_a_day(runner: CliRunner, cli_calendar) -> None:
    cli_calendar(FakeApi(DAY))
    result = runner.invoke(cli_module.app, ["calendar", "events", "--day", "today"])
    assert result.exit_code == 0, result.output
    assert "Maths lecture" in result.output
    assert "all day" in result.output


def test_cli_reports_an_empty_day(runner: CliRunner, cli_calendar) -> None:
    cli_calendar(FakeApi([]))
    result = runner.invoke(cli_module.app, ["calendar", "events"])
    assert result.exit_code == 0
    assert "Nothing on" in result.output


def test_cli_rejects_a_bad_day_without_a_traceback(
    runner: CliRunner, cli_calendar
) -> None:
    cli_calendar(FakeApi())
    result = runner.invoke(cli_module.app, ["calendar", "events", "--day", "someday"])
    assert result.exit_code != 0
    assert "Traceback" not in result.output


def test_cli_status_reports_the_missing_scopes(runner: CliRunner, cli_calendar) -> None:
    cli_calendar(FakeApi())
    result = runner.invoke(cli_module.app, ["calendar", "status"])
    assert result.exit_code == 0
    assert "scopes missing" in result.output
    assert "jarvis calendar login" in result.output


def test_cli_unauthorised_exits_one_with_the_fix(runner: CliRunner, cli_calendar) -> None:
    auth_only = FakeApi()

    class Unauthorised(FakeApi):
        def list_events(self, **kwargs: Any) -> Any:
            raise CalendarAuthorizationRequired(
                "not granted", remediation="Run `jarvis calendar login`."
            )

    cli_calendar(Unauthorised())
    result = runner.invoke(cli_module.app, ["calendar", "events"])
    assert result.exit_code == 1
    assert "jarvis calendar login" in result.output
    assert "Traceback" not in result.output
    _ = auth_only


def test_cli_login_refuses_before_there_is_an_oauth_client(
    runner: CliRunner, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cli_module, "load_settings", lambda **_: settings)
    result = runner.invoke(cli_module.app, ["calendar", "login"])
    assert result.exit_code == 1
    assert "jarvis google setup" in result.output


def test_cli_login_warns_about_choosing_the_same_account(
    runner: CliRunner, configured: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Picking a different account here would connect a different calendar."""
    from jarvis.google.accounts import AccountRepository
    from jarvis.google.classroom.scopes import CLASSROOM_READONLY_SCOPES
    from jarvis.google.types import IDENTITY_SCOPES, AccountIdentity, TokenBundle

    store = MemoryStore(":memory:")
    tokens = InMemoryTokenStore()
    scopes = (*IDENTITY_SCOPES, *CLASSROOM_READONLY_SCOPES)
    tokens.save(
        TokenBundle(
            account_id="42", refresh_token="r", access_token="a",
            scopes=scopes, expiry=NOW.timestamp() + 3600,
        )
    )
    AccountRepository(store).upsert(AccountIdentity("42", "student@college.edu"), scopes)

    monkeypatch.setattr(cli_module, "load_settings", lambda **_: configured)

    real_init = GoogleAuthService.__init__

    def patched(self, s, **kwargs):  # type: ignore[no-untyped-def]
        kwargs.setdefault("store", store)
        kwargs.setdefault("token_store", tokens)
        real_init(self, s, **kwargs)

    monkeypatch.setattr(GoogleAuthService, "__init__", patched)
    monkeypatch.setattr(
        cli_module, "_run_calendar", lambda *a, **k: "student@college.edu"
    )

    result = runner.invoke(cli_module.app, ["calendar", "login"])
    assert result.exit_code == 0, result.output
    flattened = " ".join(result.output.split())
    assert "student@college.edu again" in flattened
    assert "existing permission" in flattened, "it must say Classroom is being kept"
    assert "checkbox" in flattened


# --- doctor ----------------------------------------------------------------


def test_doctor_distinguishes_unauthorised_from_unconfigured(
    configured: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The whole point of the row: "not configured" would send the user to settings
    when what they need is one consent screen."""
    from jarvis.google.accounts import AccountRepository
    from jarvis.google.types import IDENTITY_SCOPES, AccountIdentity, AuthState, AuthStatus
    from jarvis.ui.doctor import WARN, _check_calendar

    status = AuthStatus(
        state=AuthState.AUTHENTICATED,
        identity=AccountIdentity("42", "student@college.edu"),
        scopes=IDENTITY_SCOPES,
    )
    monkeypatch.setattr(GoogleAuthService, "status", lambda self, account_id=None: status)
    check = _check_calendar(configured)
    assert check.status == WARN
    assert "not granted" in check.detail
    assert "jarvis calendar login" in check.fix
    assert "not configured" not in check.detail.lower()
    _ = AccountRepository


def test_doctor_reports_a_disabled_integration_as_ok(configured: Settings) -> None:
    from jarvis.ui.doctor import OK, _check_calendar

    configured.google.calendar.enabled = False
    check = _check_calendar(configured)
    assert check.status == OK
    assert "disabled" in check.detail


def test_doctor_reports_no_account_as_optional_not_broken(
    configured: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    from jarvis.google.types import AuthState, AuthStatus
    from jarvis.ui.doctor import OK, _check_calendar

    status = AuthStatus(state=AuthState.NOT_AUTHENTICATED)
    monkeypatch.setattr(GoogleAuthService, "status", lambda self, account_id=None: status)
    check = _check_calendar(configured)
    assert check.status == OK
    assert "optional" in check.detail


def test_doctor_reports_an_authorised_calendar_with_its_timezone(
    configured: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    from jarvis.google.calendar.scopes import CALENDAR_READONLY_SCOPES
    from jarvis.google.types import IDENTITY_SCOPES, AccountIdentity, AuthState, AuthStatus
    from jarvis.ui.doctor import OK, _check_calendar

    status = AuthStatus(
        state=AuthState.AUTHENTICATED,
        identity=AccountIdentity("42", "student@college.edu"),
        scopes=(*IDENTITY_SCOPES, *CALENDAR_READONLY_SCOPES),
    )
    monkeypatch.setattr(GoogleAuthService, "status", lambda self, account_id=None: status)
    check = _check_calendar(configured)
    assert check.status == OK
    assert "student@college.edu" in check.detail
    assert "Asia/Kolkata" in check.detail


def test_doctor_never_prints_a_credential(
    configured: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    from jarvis.google.types import AuthState, AuthStatus
    from jarvis.ui.doctor import _check_calendar

    monkeypatch.setattr(
        GoogleAuthService,
        "status",
        lambda self, account_id=None: AuthStatus(state=AuthState.NOT_AUTHENTICATED),
    )
    check = _check_calendar(configured)
    blob = f"{check.detail} {check.fix}"
    assert "GOCSPX" not in blob
    assert "ya29." not in blob


# --- the agent does not remember calendar data -----------------------------


def test_no_calendar_memory_is_written(configured: Settings) -> None:
    """Phase 3C reads live. Storing someone's meetings as durable memories was
    explicitly out of scope, and this is the cheapest way to keep it that way."""
    from jarvis.google.calendar import service as service_module
    from jarvis.tools.builtin import calendar as tools_module

    for module in (service_module, tools_module):
        source = (
            __import__("inspect").getsource(module).replace("\n", " ")
        )
        assert "LongTermMemory" not in source
        assert "remember(" not in source


async def test_what_is_next_skips_a_holiday_already_under_way(
    configured: Settings,
) -> None:
    """limit=1 must agree with next_event, not with the head of the sorted list."""
    api = FakeApi(
        [
            allday("holiday", "2026-09-08", "2026-09-09", "Founders Day"),
            timed("lab", "2026-09-08T12:00:00Z", "2026-09-08T13:00:00Z", "Physics lab"),
        ]
    )
    result = await CalendarGetUpcomingEventsTool().execute(
        {"limit": 1}, context(configured, api)
    )
    assert result.ok
    assert "Physics lab" in result.content
    assert "Founders Day" not in result.content
