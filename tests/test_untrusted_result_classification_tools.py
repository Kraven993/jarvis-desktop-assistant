r"""The same guarantee for the tools that hand back a stranger's text: mail, Drive, Classroom,
Calendar and the browser.

    .venv\Scripts\python.exe -m pytest tests/test_untrusted_result_classification_tools.py -q

``tests/test_untrusted_result_classification.py`` pins it for the file tools. These are the
other families that put somebody else's words into a result: a mail subject or body, a Drive
file name, a Classroom title or brief, a calendar event, a web page's title and text. None of
them may settle a step EMPTY -- "verified: returned nothing" -- because the words happen to
contain "is empty" or "no results". Every case runs the REAL tool against an in-memory fake
(no network, no account, no token) and feeds its REAL result to the classifier.
"""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import SecretStr

from jarvis.config.settings import Settings
from jarvis.core.tasks.runner import _classify_result
from jarvis.core.tasks.state import Outcome
from jarvis.tools.base import ToolContext, ToolResult
from jarvis.tools.builtin.browser import BrowserInspectTool, BrowserNavigateTool
from jarvis.tools.builtin.calendar import CalendarListEventsTool
from jarvis.tools.builtin.classroom import classroom_tools
from jarvis.tools.builtin.drive import DriveGetFileTool, DriveListFilesTool, DriveSearchTool
from jarvis.tools.builtin.gmail import GmailGetMessageTool, GmailGetThreadTool, GmailSearchTool
from tests import test_calendar_tools as cal
from tests import test_drive as drive
from tests import test_gmail as gmail
from tests.test_browser_service import FakeDriver, context_for, service_for
from tests.test_calendar_service import timed
from tests.test_classroom_service import FakeApi as ClassroomApi
from tests.test_classroom_service import _course, _sub, _work
from tests.test_classroom_tools import _ctx as classroom_ctx
from tests.test_classroom_tools import _service as classroom_service

#: Ordinary prose that contains the runner's empty markers. Somebody else wrote it.
BODY = "Reminder: the queue is empty until Friday, and the earlier search returned no results."
#: A title that is, all by itself, an empty marker.
TITLE = "no results"


def _tool(name: str) -> Any:
    return next(t for t in classroom_tools() if t.name == name)


def _ok(result: ToolResult) -> None:
    assert result.ok, result.content
    assert _classify_result(result) is Outcome.OK, result.content[:200]


@pytest.fixture
def google(settings: Settings) -> Settings:
    """Settings for every Google-shaped tool; nothing here can reach a network."""
    settings.google_client_id = "cid.apps.googleusercontent.com"
    settings.google_client_secret = SecretStr("GOCSPX-not-a-real-secret")
    for service in (
        settings.google.gmail, settings.google.drive, settings.google.classroom,
        settings.google.calendar,
    ):
        service.timezone = "Asia/Kolkata"
        service.cache_ttl_s = 0.0
    return settings


# --- Gmail -----------------------------------------------------------------------------------


async def test_a_mail_whose_body_says_the_queue_is_empty_is_still_a_read(google: Settings) -> None:
    ctx = gmail.context(google, gmail.FakeApi([gmail.message(body=BODY)]))
    _ok(await GmailGetMessageTool().execute({"message_id": "m1"}, ctx))


async def test_a_mail_whose_subject_is_an_empty_marker_is_still_a_read(google: Settings) -> None:
    ctx = gmail.context(google, gmail.FakeApi([gmail.message(subject=TITLE)]))
    _ok(await GmailGetMessageTool().execute({"message_id": "m1"}, ctx))


async def test_a_thread_whose_body_says_the_queue_is_empty_is_still_a_read(
    google: Settings,
) -> None:
    ctx = gmail.context(google, gmail.FakeApi([gmail.message(body=BODY)]))
    _ok(await GmailGetThreadTool().execute({"thread_id": "t-m1"}, ctx))


async def test_a_thread_whose_subject_is_an_empty_marker_is_still_a_read(google: Settings) -> None:
    ctx = gmail.context(google, gmail.FakeApi([gmail.message(subject=TITLE)]))
    _ok(await GmailGetThreadTool().execute({"thread_id": "t-m1"}, ctx))


async def test_a_search_that_found_a_mail_with_a_marker_subject_found_something(
    google: Settings,
) -> None:
    ctx = gmail.context(google, gmail.FakeApi([gmail.message(subject=TITLE, body=BODY)]))
    _ok(await GmailSearchTool().execute({}, ctx))


# --- Drive -----------------------------------------------------------------------------------


async def test_a_drive_search_that_found_a_file_named_like_a_marker_found_something(
    google: Settings,
) -> None:
    ctx = drive.context(google, drive.FakeApi([drive.entry(name=f"{TITLE}.pdf")]))
    _ok(await DriveSearchTool().execute({"text": "x"}, ctx))


async def test_a_drive_listing_with_a_file_named_like_a_marker_is_not_empty(
    google: Settings,
) -> None:
    ctx = drive.context(google, drive.FakeApi([drive.entry(name="the list is empty.docx")]))
    _ok(await DriveListFilesTool().execute({}, ctx))


async def test_a_drive_file_named_like_a_marker_is_still_a_read(google: Settings) -> None:
    ctx = drive.context(google, drive.FakeApi([drive.entry("f1", name=f"{TITLE}.pdf")]))
    _ok(await DriveGetFileTool().execute({"file_id": "f1"}, ctx))


# --- Classroom -------------------------------------------------------------------------------


def _classroom(google: Settings, *, title: str, description: str = "") -> ToolContext:
    work = _work("c1", "w1", title, due=(2026, 9, 12))
    if description:
        work["description"] = description
    api = ClassroomApi(
        [_course("c1", "Physics")], {"c1": [work]}, {"c1": [_sub("c1", "w1", "CREATED")]}
    )
    return classroom_ctx(google, classroom_service(google, api))


async def test_a_brief_whose_words_say_the_queue_is_empty_is_still_a_read(
    google: Settings,
) -> None:
    ctx = _classroom(google, title="Lab 4", description=BODY)
    _ok(await _tool("classroom_get_coursework").execute(
        {"course_id": "c1", "coursework_id": "w1"}, ctx))


async def test_an_assignment_whose_title_is_an_empty_marker_is_still_a_read(
    google: Settings,
) -> None:
    ctx = _classroom(google, title=TITLE)
    _ok(await _tool("classroom_get_coursework").execute(
        {"course_id": "c1", "coursework_id": "w1"}, ctx))


async def test_a_class_listing_with_a_marker_titled_assignment_is_not_empty(
    google: Settings,
) -> None:
    ctx = _classroom(google, title=TITLE)
    _ok(await _tool("classroom_list_coursework").execute({"course_id": "c1"}, ctx))


# --- Calendar --------------------------------------------------------------------------------


async def test_a_calendar_day_with_a_marker_titled_event_is_not_empty(google: Settings) -> None:
    api = cal.FakeApi([timed("e1", "2026-09-08T04:00:00Z", "2026-09-08T05:00:00Z", TITLE)])
    _ok(await CalendarListEventsTool().execute({"day": "today"}, cal.context(google, api)))


async def test_an_event_whose_description_says_the_queue_is_empty_is_still_a_read(
    google: Settings,
) -> None:
    api = cal.FakeApi(
        [timed("e1", "2026-09-08T04:00:00Z", "2026-09-08T05:00:00Z", "Lab", description=BODY)]
    )
    _ok(await CalendarListEventsTool().execute({"day": "today"}, cal.context(google, api)))


# --- The browser -----------------------------------------------------------------------------


@pytest.fixture
def browser(settings: Settings) -> Settings:
    settings.browser.enabled = True
    settings.browser.headless = True
    settings.ensure_dirs()
    return settings


async def test_a_page_whose_text_says_the_list_is_empty_is_still_a_read(browser: Settings) -> None:
    service = service_for(browser, FakeDriver(text=BODY))
    ctx = context_for(browser, service)
    await BrowserNavigateTool().execute({"url": "https://example.com"}, ctx)
    _ok(await BrowserInspectTool().execute({}, ctx))


async def test_a_page_titled_like_a_marker_is_still_a_read(browser: Settings) -> None:
    service = service_for(browser, FakeDriver(title="No results found"))
    ctx = context_for(browser, service)
    _ok(await BrowserNavigateTool().execute({"url": "https://example.com"}, ctx))
    _ok(await BrowserInspectTool().execute({}, ctx))
