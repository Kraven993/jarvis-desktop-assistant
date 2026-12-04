r"""Phase 15 regression: httplib2 network errors classify as transient, consistently.

    .venv\Scripts\python.exe -m pytest tests/test_google_network_error_classification.py -q

`httplib2.error.ServerNotFoundError` -- and the rest of the `HttpLib2Error` family --
is not an `OSError` subclass, so a genuine DNS/network hiccup used to fall through every
`_translate()`'s existing `isinstance(exc, OSError)` check into a generic,
permanent-sounding error instead of the existing transient classification. The same
pattern is duplicated identically across all four Google service modules (Classroom,
Calendar, Drive, Gmail), so the fix -- and these tests -- cover all four the same way.

Nothing about HTTP status handling (401/403/404/429/5xx), retries, or any other branch
was touched; these tests prove that as directly as the new one.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import httplib2
import pytest

from jarvis.google.calendar.api import _translate as translate_calendar
from jarvis.google.calendar.errors import (
    CalendarAuthorizationRequired,
    CalendarError,
    CalendarNotFound,
    CalendarRateLimited,
    CalendarTransientError,
)
from jarvis.google.classroom.api import _translate as translate_classroom
from jarvis.google.classroom.errors import (
    ClassroomAuthorizationRequired,
    ClassroomError,
    ClassroomRateLimited,
    ClassroomTransientError,
)
from jarvis.google.drive.api import _translate as translate_drive
from jarvis.google.drive.errors import (
    DriveAuthorizationRequired,
    DriveError,
    DriveNotFound,
    DriveRateLimited,
    DriveTransientError,
)
from jarvis.google.gmail.api import _translate as translate_gmail
from jarvis.google.gmail.errors import (
    GmailAuthorizationRequired,
    GmailError,
    GmailNotFound,
    GmailRateLimited,
    GmailTransientError,
)


@dataclass(frozen=True)
class _Domain:
    name: str
    translate: Callable[[Exception, str], Any]
    transient: type
    generic: type
    auth_required: type
    rate_limited: type
    #: What a 404 becomes -- a dedicated NotFound class for calendar/drive/gmail, but
    #: the base ClassroomError for classroom (a pre-existing divergence, untouched by
    #: this fix and not something these tests are asserting should change).
    not_found: type


DOMAINS = [
    _Domain(
        "classroom", translate_classroom, ClassroomTransientError, ClassroomError,
        ClassroomAuthorizationRequired, ClassroomRateLimited, ClassroomError,
    ),
    _Domain(
        "calendar", translate_calendar, CalendarTransientError, CalendarError,
        CalendarAuthorizationRequired, CalendarRateLimited, CalendarNotFound,
    ),
    _Domain(
        "drive", translate_drive, DriveTransientError, DriveError,
        DriveAuthorizationRequired, DriveRateLimited, DriveNotFound,
    ),
    _Domain(
        "gmail", translate_gmail, GmailTransientError, GmailError,
        GmailAuthorizationRequired, GmailRateLimited, GmailNotFound,
    ),
]


def _with_status(status_code: int, reason: str = "") -> Exception:
    return type(
        "FakeHttpError", (Exception,), {"status_code": status_code, "reason": reason}
    )()


# --- 1 & 5: httplib2's own exception family becomes the existing transient type ----


@pytest.mark.parametrize("domain", DOMAINS, ids=lambda d: d.name)
def test_server_not_found_error_becomes_the_existing_transient_type(domain: _Domain) -> None:
    exc = httplib2.ServerNotFoundError("Unable to find the server at example.googleapis.com")
    result = domain.translate(exc, "list courses")
    assert type(result) is domain.transient
    assert "the network is unavailable" in str(result)


@pytest.mark.parametrize("domain", DOMAINS, ids=lambda d: d.name)
def test_other_httplib2_errors_are_also_transient_not_just_server_not_found(
    domain: _Domain,
) -> None:
    """The whole `HttpLib2Error` family, per the fix's own scope -- not one class."""
    exc = httplib2.ProxiesUnavailableError("Proxy support not installed")
    result = domain.translate(exc, "list courses")
    assert type(result) is domain.transient


# --- 2: existing OSError network failures remain transient, unchanged --------------


@pytest.mark.parametrize("domain", DOMAINS, ids=lambda d: d.name)
def test_existing_oserror_network_failures_remain_transient(domain: _Domain) -> None:
    result = domain.translate(ConnectionResetError("connection reset"), "list courses")
    assert type(result) is domain.transient


# --- 4: an unrelated exception is not swept up by the widened check ----------------


@pytest.mark.parametrize("domain", DOMAINS, ids=lambda d: d.name)
def test_an_unrelated_generic_exception_is_not_reclassified_as_transient(
    domain: _Domain,
) -> None:
    result = domain.translate(ValueError("something else entirely"), "list courses")
    assert type(result) is not domain.transient
    assert type(result) is domain.generic


# --- 3: every existing HTTP-status mapping is untouched ----------------------------


@pytest.mark.parametrize("domain", DOMAINS, ids=lambda d: d.name)
def test_401_still_maps_to_authorization_required(domain: _Domain) -> None:
    result = domain.translate(_with_status(401), "list courses")
    assert type(result) is domain.auth_required


@pytest.mark.parametrize("domain", DOMAINS, ids=lambda d: d.name)
def test_429_still_maps_to_rate_limited(domain: _Domain) -> None:
    result = domain.translate(_with_status(429), "list courses")
    assert type(result) is domain.rate_limited


@pytest.mark.parametrize("domain", DOMAINS, ids=lambda d: d.name)
def test_5xx_still_maps_to_transient_by_status_not_by_exception_type(domain: _Domain) -> None:
    """A 5xx status reaches the transient type through its own, separate branch --
    proving that branch and the widened network-exception branch coexist correctly."""
    result = domain.translate(_with_status(503), "list courses")
    assert type(result) is domain.transient


@pytest.mark.parametrize("domain", DOMAINS, ids=lambda d: d.name)
def test_404_mapping_is_unaffected_by_the_network_classification_change(
    domain: _Domain,
) -> None:
    result = domain.translate(_with_status(404), "list courses")
    assert type(result) is domain.not_found
    assert type(result) is not domain.transient


@pytest.mark.parametrize("domain", DOMAINS, ids=lambda d: d.name)
def test_403_mapping_is_unaffected_by_the_network_classification_change(
    domain: _Domain,
) -> None:
    """A bare 403 (no scope/domain/rate-limit marker in the reason) reaches each
    domain's own permission-denied fallback -- a specific subtype, never the bare
    base error and never the transient type."""
    result = domain.translate(_with_status(403, reason="forbidden"), "list courses")
    assert isinstance(result, domain.generic)
    assert type(result) is not domain.generic
    assert type(result) is not domain.transient
