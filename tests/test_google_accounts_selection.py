"""Signing in as the *right* Google account, when two are in play.

    .venv\\Scripts\\python.exe -m pytest tests/test_google_accounts_selection.py -q

The situation these cover is specific and easy to get wrong: the Google account that
owns the Cloud project is not necessarily the account whose data JARVIS should read. A
personal Gmail can own the OAuth client while a school account owns the Classroom. When
that goes wrong there is no error -- consent succeeds, a token is stored, and the course
list is simply empty. So the account chooser has to be forced, the organisation-managed
case has to be recognised, and a refusal that only an administrator can lift has to say
so instead of suggesting another attempt.
"""

from __future__ import annotations

from typing import Any, ClassVar

import pytest

from jarvis.google.errors import GoogleAuthError
from jarvis.google.flow import (
    InstalledAppAuthorizationFlow,
    consent_failure_remediation,
    looks_like_admin_block,
)
from jarvis.google.identity import identity_from_userinfo
from jarvis.google.types import AccountIdentity

# --- the account chooser ---------------------------------------------------


class RecordingFlow:
    """Stands in for ``InstalledAppFlow``, capturing what run_local_server was given."""

    kwargs: ClassVar[dict[str, Any]] = {}

    @classmethod
    def from_client_config(cls, *_: object, **__: object) -> RecordingFlow:
        return cls()

    def run_local_server(self, **kwargs: Any) -> Any:
        RecordingFlow.kwargs = kwargs
        raise RuntimeError("stop here: the authorization parameters are the subject")


@pytest.fixture()
def captured(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    import jarvis.google.flow as flow_module

    RecordingFlow.kwargs = {}
    monkeypatch.setattr(flow_module, "_require_oauthlib", lambda: RecordingFlow)
    return RecordingFlow.kwargs


def authorize(login_hint: str = "") -> dict[str, Any]:
    flow = InstalledAppAuthorizationFlow({"installed": {}}, login_hint=login_hint)
    # The recording double raises once it has captured the call; the exception is the
    # stop signal, not the subject.
    with pytest.raises(GoogleAuthError):
        flow.authorize(("openid",))
    return RecordingFlow.kwargs


def test_the_account_chooser_is_always_forced(captured: dict[str, Any]) -> None:
    """Without ``select_account`` an already-signed-in browser is taken to be the
    intended account -- and here it usually is not."""
    assert "select_account" in authorize()["prompt"]


def test_consent_is_forced_so_a_refresh_token_comes_back(captured: dict[str, Any]) -> None:
    """Google may omit the refresh token on a repeat authorization; without one, every
    restart would need the browser again."""
    assert "consent" in authorize()["prompt"]


def test_a_hint_preselects_an_account_without_restricting_the_choice(
    captured: dict[str, Any],
) -> None:
    kwargs = authorize("student@college.edu")
    assert kwargs["login_hint"] == "student@college.edu"
    assert "select_account" in kwargs["prompt"]  # the chooser still appears


def test_no_hint_means_no_hint_parameter(captured: dict[str, Any]) -> None:
    assert "login_hint" not in authorize()


def test_the_loopback_redirect_is_still_what_is_used(captured: dict[str, Any]) -> None:
    """Account selection must not have disturbed the redirect Google requires here."""
    kwargs = authorize()
    assert kwargs["host"] == "127.0.0.1"
    assert kwargs["port"] == 0


# --- recognising an organisation account -----------------------------------


def test_a_school_account_is_recognised_as_workspace() -> None:
    identity = identity_from_userinfo(
        {"sub": "1", "email": "student@college.edu", "hd": "college.edu"}
    )
    assert identity.is_workspace
    assert identity.hosted_domain == "college.edu"


def test_a_personal_account_is_not() -> None:
    identity = identity_from_userinfo({"sub": "2", "email": "someone@gmail.com"})
    assert not identity.is_workspace
    assert identity.hosted_domain is None


def test_an_empty_hosted_domain_is_treated_as_absent() -> None:
    assert not identity_from_userinfo({"sub": "3", "hd": "   "}).is_workspace


def test_the_hosted_domain_survives_a_round_trip_through_the_database(tmp_path) -> None:
    """It is stored so ``status`` can explain a refusal without signing in again."""
    from jarvis.google.accounts import AccountRepository
    from jarvis.memory.store import MemoryStore

    store = MemoryStore(":memory:")
    repo = AccountRepository(store)
    repo.upsert(AccountIdentity("1", "student@college.edu", "S", "college.edu"), ("openid",))

    record = repo.get("1")
    assert record is not None
    assert record.hosted_domain == "college.edu"
    assert record.identity.is_workspace


def test_the_account_table_still_holds_no_credential(tmp_path) -> None:
    """Adding a column is exactly the moment to re-assert what must never be in it."""
    from jarvis.memory.store import MemoryStore

    store = MemoryStore(":memory:")
    columns = {
        str(row["name"])
        for row in store.query("SELECT name FROM pragma_table_info('google_accounts')")
    }
    assert "hosted_domain" in columns
    assert not columns & {"token", "access_token", "refresh_token", "client_secret"}


# --- an administrator's refusal --------------------------------------------


@pytest.mark.parametrize(
    "message",
    [
        "Error 400: admin_policy_enforced",
        "access_denied: the request was blocked",
        "This app is blocked by your admin",
        "Error 403: org_internal",
    ],
)
def test_an_administrator_block_is_recognised(message: str) -> None:
    assert looks_like_admin_block(message)


def test_an_ordinary_failure_is_not_mistaken_for_one() -> None:
    assert not looks_like_admin_block("the connection timed out")


def test_an_administrator_block_does_not_tell_the_user_to_try_again() -> None:
    """Nothing on this machine can lift it, so "try again" would waste an evening."""
    advice = consent_failure_remediation("Error 400: admin_policy_enforced")
    assert "administrator" in advice
    assert "try again" not in advice.lower()


def test_the_wrong_client_type_is_named_rather_than_guessed_at() -> None:
    advice = consent_failure_remediation("Error 400: redirect_uri_mismatch")
    assert "Desktop app" in advice
    assert "jarvis google setup" in advice


def test_an_unrecognised_failure_falls_back_to_the_common_cause() -> None:
    assert "test user" in consent_failure_remediation("something else went wrong")


def test_classroom_reports_a_domain_block_as_the_administrators_to_fix() -> None:
    """A 403 from Classroom reads like a permissions bug in JARVIS. Usually it is a
    school Workspace with third-party API access switched off."""
    from jarvis.google.classroom.api import _translate
    from jarvis.google.classroom.errors import ClassroomPermissionDenied

    class Refused(Exception):
        status_code = 403
        reason = "@ClassroomDisabled: Classroom API is disabled for this domain"

    error = _translate(Refused(), "list courses")
    assert isinstance(error, ClassroomPermissionDenied)
    assert "administrator" in str(error)


def test_a_project_with_the_api_switched_off_is_still_reported_separately() -> None:
    """The neighbouring case, which shares wording and shares nothing else: this one is
    a checkbox the owner of the Cloud project can tick themselves."""
    from jarvis.google.classroom.api import _translate
    from jarvis.google.classroom.errors import ClassroomApiDisabled

    class Refused(Exception):
        status_code = 403
        reason = "Google Classroom API has not been used in project 123 before"

    error = _translate(Refused(), "list courses")
    assert isinstance(error, ClassroomApiDisabled)
    assert "console.cloud.google.com" in str(error)
