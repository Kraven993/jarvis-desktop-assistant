"""Calendar's time model, which is where the sharp edges are.

    .venv\\Scripts\\python.exe -m pytest tests/test_calendar_models.py -q

Three of Google's conventions are counter-intuitive enough that getting them wrong
produces a wrong answer rather than an error, so each has its own tests:

* ``end.date`` on an all-day event is **exclusive** -- a one-day event ends "tomorrow";
* an all-day event has no time at all, and inventing midnight breaks both "anything at
  3pm?" and the ordering of a day;
* ``dateTime`` carries its own offset, so which *local day* an event lands on is the
  reader's question, not the event's.
"""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from zoneinfo import ZoneInfo

import pytest

from jarvis.google.calendar.models import (
    AccessRole,
    Calendar,
    CalendarEvent,
    EventStatus,
    EventTime,
    day_range,
    days_range,
    humanise_day,
)

IST = ZoneInfo("Asia/Kolkata")
NY = ZoneInfo("America/New_York")


def timed(start: str, end: str, **extra: object) -> dict[str, object]:
    return {
        "id": "e1",
        "summary": "Lecture",
        "start": {"dateTime": start},
        "end": {"dateTime": end},
        **extra,
    }


def allday(start: str, end: str, **extra: object) -> dict[str, object]:
    return {
        "id": "a1",
        "summary": "Holiday",
        "start": {"date": start},
        "end": {"date": end},
        **extra,
    }


# --- all-day events --------------------------------------------------------


def test_a_one_day_all_day_event_ends_on_the_day_it_is_on() -> None:
    """Google's end.date is the day *after*. Stored verbatim it would look two days."""
    event = CalendarEvent.from_api(allday("2026-09-08", "2026-09-09"), "primary")
    assert event is not None
    assert event.start.day == date(2026, 9, 8)
    assert event.end.day == date(2026, 9, 8)
    assert not event.spans_days(IST)


def test_a_multi_day_all_day_event_keeps_its_real_last_day() -> None:
    event = CalendarEvent.from_api(allday("2026-09-08", "2026-09-11"), "primary")
    assert event is not None
    assert event.end.day == date(2026, 9, 10)
    assert event.spans_days(IST)


def test_an_all_day_event_is_never_given_a_time() -> None:
    """The failure this prevents: "do I have anything at 3pm" answering yes to a
    holiday, and an all-day event sorting as though it happened at midnight."""
    event = CalendarEvent.from_api(allday("2026-09-08", "2026-09-09"), "primary")
    assert event is not None
    assert event.is_all_day
    assert event.start.instant is None
    rendered = event.describe(IST)
    assert "00:00" not in rendered
    assert "all day" in rendered


def test_an_all_day_event_describes_its_span() -> None:
    event = CalendarEvent.from_api(allday("2026-09-08", "2026-09-11"), "primary")
    assert event is not None
    assert "2026-09-08 to 2026-09-10" in event.describe(IST)


def test_all_day_events_sort_before_timed_ones_on_the_same_day() -> None:
    """How a calendar UI shows them, and how a person reads a day out."""
    holiday = CalendarEvent.from_api(allday("2026-09-08", "2026-09-09"), "primary")
    lecture = CalendarEvent.from_api(
        timed("2026-09-08T02:30:00Z", "2026-09-08T04:00:00Z"), "primary"
    )
    assert holiday is not None and lecture is not None
    assert sorted([lecture, holiday], key=lambda e: e.sort_key(IST))[0] is holiday


# --- timezones -------------------------------------------------------------


def test_an_instant_lands_on_the_local_day_not_the_utc_one() -> None:
    """18:30 UTC is half past midnight the next day in Kolkata."""
    event = CalendarEvent.from_api(
        timed("2026-09-08T18:30:00Z", "2026-09-08T19:30:00Z"), "primary"
    )
    assert event is not None
    assert event.local_day(IST) == date(2026, 9, 9)
    assert event.local_day(UTC) == date(2026, 9, 8)


def test_the_same_event_reads_differently_in_two_zones() -> None:
    event = CalendarEvent.from_api(
        timed("2026-09-08T18:30:00Z", "2026-09-08T19:30:00Z"), "primary"
    )
    assert event is not None
    assert "2026-09-09 00:00" in event.describe(IST)
    assert "2026-09-08 14:30" in event.describe(NY)


def test_an_events_own_timezone_is_kept_but_does_not_decide_the_day() -> None:
    """``timeZone`` is where the event was authored. The reader's zone decides days."""
    raw = timed("2026-09-08T18:30:00Z", "2026-09-08T19:30:00Z")
    raw["start"] = {"dateTime": "2026-09-08T18:30:00Z", "timeZone": "Europe/London"}
    event = CalendarEvent.from_api(raw, "primary")
    assert event is not None
    assert event.start.zone == "Europe/London"
    assert event.local_day(IST) == date(2026, 9, 9)


def test_a_datetime_without_an_offset_is_read_as_utc_rather_than_left_naive() -> None:
    """A naive datetime escaping into a comparison raises; a documented guess does not."""
    event = CalendarEvent.from_api(
        timed("2026-09-08T18:30:00", "2026-09-08T19:30:00"), "primary"
    )
    assert event is not None
    assert event.start.instant is not None
    assert event.start.instant.tzinfo is not None


def elapsed(window: object) -> timedelta:
    """True elapsed time, which is not what subtraction gives here.

    Subtracting two aware datetimes that share the *same* tzinfo object is done by
    Python as wall-clock arithmetic, so a spring-forward day still measures 24 hours
    unless both sides are converted to UTC first. Converting is the only way to ask
    "how much time actually passed".
    """
    return window.end.astimezone(UTC) - window.start.astimezone(UTC)  # type: ignore[attr-defined]


def test_a_spring_forward_day_is_one_calendar_day_of_23_real_hours() -> None:
    """New York's 8 March 2026 loses an hour. The window must still be that one day --
    midnight to midnight -- rather than a fixed 24-hour block ending at 01:00."""
    window = day_range(date(2026, 3, 8), NY)
    assert window.start.date() == date(2026, 3, 8)
    assert window.start.hour == 0
    assert window.end.date() == date(2026, 3, 9)
    assert window.end.hour == 0
    assert elapsed(window) == timedelta(hours=23)


def test_an_autumn_back_day_is_one_calendar_day_of_25_real_hours() -> None:
    window = day_range(date(2026, 11, 1), NY)
    assert window.start.hour == 0 and window.end.hour == 0
    assert elapsed(window) == timedelta(hours=25)


def test_a_zone_without_dst_is_unaffected() -> None:
    assert elapsed(day_range(date(2026, 3, 8), IST)) == timedelta(hours=24)


def test_the_reported_length_of_a_range_is_real_elapsed_days() -> None:
    """TimeRange.days is used for logging a clamp; wall-clock would misreport it."""
    assert day_range(date(2026, 3, 8), NY).days == pytest.approx(23 / 24)
    assert day_range(date(2026, 9, 8), IST).days == pytest.approx(1.0)


def test_a_multi_day_range_crosses_a_dst_boundary_without_drifting() -> None:
    """Adding days to a date, not hours to an instant, is what keeps midnight midnight."""
    window = days_range(date(2026, 3, 7), 3, NY)
    assert window.start.hour == 0
    assert window.end.hour == 0
    assert window.end.date() == date(2026, 3, 10)


# --- status and recurrence -------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("confirmed", EventStatus.CONFIRMED),
        ("tentative", EventStatus.TENTATIVE),
        ("cancelled", EventStatus.CANCELLED),
        ("CONFIRMED", EventStatus.CONFIRMED),
        ("nonsense", EventStatus.UNKNOWN),
    ],
)
def test_status_is_coerced(raw: str, expected: EventStatus) -> None:
    assert EventStatus.coerce(raw) is expected


def test_a_missing_status_means_confirmed() -> None:
    """Google documents confirmed as the default when the field is absent."""
    assert EventStatus.coerce(None) is EventStatus.CONFIRMED
    event = CalendarEvent.from_api(timed("2026-09-08T09:00:00Z", "2026-09-08T10:00:00Z"), "p")
    assert event is not None and event.status is EventStatus.CONFIRMED


def test_a_cancelled_event_says_so() -> None:
    event = CalendarEvent.from_api(
        timed("2026-09-08T09:00:00Z", "2026-09-08T10:00:00Z", status="cancelled"), "p"
    )
    assert event is not None
    assert event.is_cancelled
    assert "cancelled" in event.describe(IST)


def test_a_recurring_instance_is_marked_as_one() -> None:
    event = CalendarEvent.from_api(
        timed("2026-09-08T09:00:00Z", "2026-09-08T10:00:00Z", recurringEventId="series-1"),
        "p",
    )
    assert event is not None
    assert event.is_recurring_instance
    assert event.recurring_event_id == "series-1"
    assert "repeats" in event.describe(IST)


def test_a_one_off_event_is_not_marked_as_recurring() -> None:
    event = CalendarEvent.from_api(timed("2026-09-08T09:00:00Z", "2026-09-08T10:00:00Z"), "p")
    assert event is not None
    assert not event.is_recurring_instance


def test_a_working_location_entry_is_labelled_as_not_an_appointment() -> None:
    event = CalendarEvent.from_api(
        allday("2026-09-08", "2026-09-09", eventType="workingLocation"), "p"
    )
    assert event is not None
    assert event.event_type == "workingLocation"
    assert "workingLocation" in event.describe(IST)


# --- overlap ---------------------------------------------------------------


def test_an_event_already_running_overlaps_the_window() -> None:
    """"What do I have now" must include the lecture that started twenty minutes ago."""
    event = CalendarEvent.from_api(
        timed("2026-09-08T09:00:00Z", "2026-09-08T11:00:00Z"), "p"
    )
    assert event is not None
    now = datetime(2026, 9, 8, 9, 20, tzinfo=UTC)
    assert event.occurs_within(now, now + timedelta(minutes=1), UTC)


def test_an_event_crossing_midnight_belongs_to_both_days() -> None:
    event = CalendarEvent.from_api(
        timed("2026-09-08T22:00:00+05:30", "2026-09-09T01:00:00+05:30"), "p"
    )
    assert event is not None
    assert event.spans_days(IST)
    first = day_range(date(2026, 9, 8), IST)
    second = day_range(date(2026, 9, 9), IST)
    assert event.occurs_within(first.start, first.end, IST)
    assert event.occurs_within(second.start, second.end, IST)


def test_an_event_outside_the_window_does_not_overlap() -> None:
    event = CalendarEvent.from_api(
        timed("2026-09-08T09:00:00Z", "2026-09-08T10:00:00Z"), "p"
    )
    assert event is not None
    window = day_range(date(2026, 9, 10), UTC)
    assert not event.occurs_within(window.start, window.end, UTC)


def test_a_week_long_event_overlaps_every_day_in_it() -> None:
    event = CalendarEvent.from_api(allday("2026-09-07", "2026-09-14"), "p")
    assert event is not None
    for offset in range(7):
        window = day_range(date(2026, 9, 7) + timedelta(days=offset), IST)
        assert event.occurs_within(window.start, window.end, IST), offset


# --- malformed input -------------------------------------------------------


@pytest.mark.parametrize(
    "raw",
    [
        None,
        "a string",
        [],
        {},
        {"summary": "no id"},
        {"id": "x"},
        {"id": "x", "start": {}, "end": {}},
        {"id": "x", "start": {"dateTime": "not-a-date"}, "end": {}},
    ],
)
def test_unusable_events_are_dropped_rather_than_half_parsed(raw: object) -> None:
    """One malformed row should cost that row, not the whole answer."""
    assert CalendarEvent.from_api(raw, "p") is None


def test_an_event_with_no_end_falls_back_to_its_start() -> None:
    """Keeps every range comparison total instead of special-casing None downstream."""
    event = CalendarEvent.from_api(
        {"id": "x", "start": {"dateTime": "2026-09-08T09:00:00Z"}}, "p"
    )
    assert event is not None
    assert event.end.instant == event.start.instant


def test_an_untitled_event_gets_a_placeholder_not_an_empty_string() -> None:
    event = CalendarEvent.from_api(
        {
            "id": "x",
            "start": {"dateTime": "2026-09-08T09:00:00Z"},
            "end": {"dateTime": "2026-09-08T10:00:00Z"},
        },
        "p",
    )
    assert event is not None
    assert event.title() == "(no title)"


def test_long_text_is_bounded() -> None:
    event = CalendarEvent.from_api(
        timed("2026-09-08T09:00:00Z", "2026-09-08T10:00:00Z", description="x" * 50_000),
        "p",
    )
    assert event is not None
    assert event.description is not None
    assert len(event.description) <= 2000


# --- conference links ------------------------------------------------------


def test_a_meet_link_is_found_in_the_modern_field() -> None:
    event = CalendarEvent.from_api(
        timed(
            "2026-09-08T09:00:00Z",
            "2026-09-08T10:00:00Z",
            conferenceData={
                "entryPoints": [
                    {"entryPointType": "more", "uri": "https://tel.meet/x"},
                    {"entryPointType": "video", "uri": "https://meet.google.com/abc"},
                ]
            },
        ),
        "p",
    )
    assert event is not None
    assert event.conference_url == "https://meet.google.com/abc"


def test_a_phone_only_conference_offers_no_link() -> None:
    """Phone entry points carry numbers and PINs; they are not a link to click."""
    event = CalendarEvent.from_api(
        timed(
            "2026-09-08T09:00:00Z",
            "2026-09-08T10:00:00Z",
            conferenceData={
                "entryPoints": [{"entryPointType": "phone", "uri": "tel:+1-555", "pin": "1234"}]
            },
        ),
        "p",
    )
    assert event is not None
    assert event.conference_url is None


def test_the_legacy_hangout_field_still_works() -> None:
    event = CalendarEvent.from_api(
        timed("2026-09-08T09:00:00Z", "2026-09-08T10:00:00Z", hangoutLink="https://g.co/x"),
        "p",
    )
    assert event is not None
    assert event.conference_url == "https://g.co/x"


def test_malformed_conference_data_is_survivable() -> None:
    for bad in ("nope", {"entryPoints": "nope"}, {"entryPoints": ["nope"]}, {}):
        event = CalendarEvent.from_api(
            timed("2026-09-08T09:00:00Z", "2026-09-08T10:00:00Z", conferenceData=bad), "p"
        )
        assert event is not None
        assert event.conference_url is None


# --- calendars -------------------------------------------------------------


def test_a_calendar_is_narrowed_from_its_list_entry() -> None:
    calendar = Calendar.from_api(
        {
            "id": "primary-id",
            "summary": "kathiravan@college.edu",
            "timeZone": "Asia/Kolkata",
            "primary": True,
            "accessRole": "owner",
            "backgroundColor": "#fff",
        }
    )
    assert calendar is not None
    assert calendar.primary
    assert calendar.timezone == "Asia/Kolkata"
    assert calendar.access_role is AccessRole.OWNER
    assert "primary" in calendar.label()


def test_the_users_own_name_for_a_calendar_wins() -> None:
    """summaryOverride is what they renamed it to, and what they would recognise."""
    calendar = Calendar.from_api(
        {"id": "c", "summary": "Owner's title", "summaryOverride": "My timetable"}
    )
    assert calendar is not None
    assert calendar.name == "My timetable"


def test_a_free_busy_calendar_is_flagged_as_hiding_details() -> None:
    calendar = Calendar.from_api({"id": "c", "accessRole": "freeBusyReader"})
    assert calendar is not None
    assert calendar.access_role.details_hidden


@pytest.mark.parametrize("raw", [None, "x", [], {}, {"summary": "no id"}])
def test_unusable_calendars_are_dropped(raw: object) -> None:
    assert Calendar.from_api(raw) is None


# --- phrasing --------------------------------------------------------------


def test_relative_days_are_phrased_the_way_a_person_would() -> None:
    today = date(2026, 9, 8)
    assert humanise_day(today, today) == "today"
    assert humanise_day(today + timedelta(days=1), today) == "tomorrow"
    assert humanise_day(today - timedelta(days=1), today) == "yesterday"
    assert humanise_day(today + timedelta(days=3), today) == "Friday"
    assert humanise_day(today + timedelta(days=30), today) == "2026-10-08"


def test_a_day_range_is_half_open_so_midnight_belongs_to_one_day_only() -> None:
    """Otherwise a midnight event appears in both today and tomorrow."""
    first = day_range(date(2026, 9, 8), IST)
    second = day_range(date(2026, 9, 9), IST)
    assert first.end == second.start
    midnight = CalendarEvent.from_api(
        timed("2026-09-09T00:00:00+05:30", "2026-09-09T01:00:00+05:30"), "p"
    )
    assert midnight is not None
    assert not midnight.occurs_within(first.start, first.end, IST)
    assert midnight.occurs_within(second.start, second.end, IST)


def test_an_event_time_that_is_neither_is_reported_as_unknown() -> None:
    empty = EventTime()
    assert not empty.is_known
    assert empty.describe(IST) == "unknown"
    assert empty.local_day(IST) is None
