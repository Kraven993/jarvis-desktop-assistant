"""A consent screen where not every checkbox was ticked.

    .venv\\Scripts\\python.exe -m pytest tests/test_google_partial_grant.py -q

This is a regression suite for a live failure. `jarvis classroom login` completed in the
browser -- Google showed the success page -- and afterwards no account existed at all:
no token file, no ``google_accounts`` row, ``status`` reporting ``not_authenticated``,
and nothing in the log to say why.

The cause was ``oauthlib``, which raises a bare ``Warning`` from inside ``fetch_token``
whenever the granted scope set differs from the requested one, discarding a perfectly
valid credential. Google's consent screen shows each non-identity scope as its own
**checkbox**, so leaving one unticked is an ordinary thing for a person to do -- and it
turned into "sign-in did not complete", with nothing kept and nothing explained.

The behaviour asserted here: keep the credential, keep the account, and say exactly
which permissions were not approved.
"""

from __future__ import annotations

import pytest
from pydantic import SecretStr
from typer.testing import CliRunner

from jarvis.config.settings import Settings
from jarvis.google.classroom.scopes import CLASSROOM_READONLY_SCOPES
from jarvis.google.errors import GoogleAuthError, ScopesNotGranted
from jarvis.google.service import GoogleAuthService
from jarvis.google.tokenstore import InMemoryTokenStore
from jarvis.google.types import IDENTITY_SCOPES, AccountIdentity, AuthState, TokenBundle
from jarvis.memory.store import MemoryStore

COURSES = "https://www.googleapis.com/auth/classroom.courses.readonly"


@pytest.fixture()
def configured(settings: Settings) -> Settings:
    settings.google_client_id = "cid.apps.googleusercontent.com"
    settings.google_client_secret = SecretStr("GOCSPX-not-a-real-secret")
    return settings


class PartialConsentFlow:
    """Google after the user ticked some boxes and not others."""

    def __init__(self, grants: tuple[str, ...]) -> None:
        self.grants = grants
        self.requested: tuple[str, ...] = ()

    def authorize(self, scopes: tuple[str, ...]) -> TokenBundle:
        self.requested = scopes
        return TokenBundle(
            account_id="",
            refresh_token="1//fake",
            access_token="ya29.fake",
            client_id="cid.apps.googleusercontent.com",
            client_secret="GOCSPX-not-a-real-secret",
            scopes=self.grants,
            expiry=2_000_000_000.0,
        )


class CollegeIdentity:
    def identify(self, bundle: TokenBundle) -> AccountIdentity:
        return AccountIdentity("42", "student@college.edu", "Student", "college.edu")


def build(
    settings: Settings, grants: tuple[str, ...]
) -> tuple[GoogleAuthService, PartialConsentFlow, InMemoryTokenStore, MemoryStore]:
    flow = PartialConsentFlow(grants)
    tokens = InMemoryTokenStore()
    store = MemoryStore(":memory:")
    service = GoogleAuthService(
        settings,
        store=store,
        token_store=tokens,
        flow=flow,
        identity_lookup=CollegeIdentity(),
        clock=lambda: 1_600_000_000.0,
    )
    return service, flow, tokens, store


ALL_SIX = (*IDENTITY_SCOPES, *CLASSROOM_READONLY_SCOPES)


# --- the failure that was reported ----------------------------------------


def test_a_partial_grant_is_refused_rather_than_reported_as_success(
    configured: Settings,
) -> None:
    """The command must not say "Classroom authorised" when Classroom was not."""
    service, _, _, _ = build(configured, IDENTITY_SCOPES)
    with pytest.raises(ScopesNotGranted):
        service.authenticate_blocking(CLASSROOM_READONLY_SCOPES)


def test_a_partial_grant_keeps_the_credential(configured: Settings) -> None:
    """The bug: a completed sign-in was thrown away, leaving nothing at all."""
    service, _, tokens, _ = build(configured, IDENTITY_SCOPES)
    with pytest.raises(ScopesNotGranted):
        service.authenticate_blocking(CLASSROOM_READONLY_SCOPES)

    stored = tokens.load("42")
    assert stored is not None, "the credential Google issued must not be discarded"
    assert stored.refresh_token, "without this the retry is a fresh sign-in, not an upgrade"


def test_a_partial_grant_keeps_the_account_association(configured: Settings) -> None:
    """The college account stays connected; only the permissions are short."""
    service, _, _, _ = build(configured, IDENTITY_SCOPES)
    with pytest.raises(ScopesNotGranted):
        service.authenticate_blocking(CLASSROOM_READONLY_SCOPES)

    status = service.status()
    assert status.state is AuthState.AUTHENTICATED
    assert status.identity is not None
    assert status.identity.email == "student@college.edu"
    assert status.identity.is_workspace


def test_the_error_names_the_scopes_that_were_not_approved(configured: Settings) -> None:
    service, _, _, _ = build(configured, (*IDENTITY_SCOPES, COURSES))
    with pytest.raises(ScopesNotGranted) as caught:
        service.authenticate_blocking(CLASSROOM_READONLY_SCOPES)

    error = caught.value
    assert set(error.missing) == set(CLASSROOM_READONLY_SCOPES) - {COURSES}
    assert COURSES in error.granted
    for scope in error.missing:
        assert scope in error.message, "the user has to be told which box to tick"
    assert "checkbox" in (error.remediation or "")


def test_only_the_recorded_scopes_are_the_granted_ones(configured: Settings) -> None:
    """Recording the *requested* set would make a later `covers()` check lie."""
    service, _, tokens, _ = build(configured, (*IDENTITY_SCOPES, COURSES))
    with pytest.raises(ScopesNotGranted):
        service.authenticate_blocking(CLASSROOM_READONLY_SCOPES)

    stored = tokens.load("42")
    assert stored is not None
    assert set(stored.scopes) == {*IDENTITY_SCOPES, COURSES}
    assert not stored.covers(CLASSROOM_READONLY_SCOPES)


def test_a_full_grant_still_succeeds_quietly(configured: Settings) -> None:
    service, flow, tokens, _ = build(configured, ALL_SIX)
    identity = service.authenticate_blocking(CLASSROOM_READONLY_SCOPES)

    assert identity.email == "student@college.edu"
    assert set(flow.requested) == set(ALL_SIX)
    stored = tokens.load("42")
    assert stored is not None and stored.covers(CLASSROOM_READONLY_SCOPES)


def test_google_returning_extra_scopes_is_not_treated_as_a_failure(
    configured: Settings,
) -> None:
    """Google sometimes grants more than was asked. That is not our problem to refuse."""
    service, _, _, _ = build(configured, (*ALL_SIX, "https://www.googleapis.com/auth/drive"))
    identity = service.authenticate_blocking(CLASSROOM_READONLY_SCOPES)
    assert identity.account_id == "42"


def test_retrying_upgrades_the_same_account_in_place(configured: Settings) -> None:
    """The recovery path: consent again, same account, scopes filled in.

    Nothing is deleted in between -- no logout, no token file to remove by hand.
    """
    service, _, tokens, store = build(configured, IDENTITY_SCOPES)
    with pytest.raises(ScopesNotGranted):
        service.authenticate_blocking(CLASSROOM_READONLY_SCOPES)
    first = tokens.load("42")
    assert first is not None

    service._flow = PartialConsentFlow(ALL_SIX)  # the same consent, boxes ticked
    service.authenticate_blocking(CLASSROOM_READONLY_SCOPES)

    rows = store.query("SELECT account_id FROM google_accounts")
    assert len(rows) == 1, "a retry must upgrade the account, not create a second one"
    upgraded = tokens.load("42")
    assert upgraded is not None and upgraded.covers(CLASSROOM_READONLY_SCOPES)


# --- oauthlib's guard, which caused the original loss ----------------------


def test_the_oauthlib_scope_guard_is_relaxed_only_around_the_exchange() -> None:
    """Left set, it would silently weaken every later token exchange in the process."""
    import os

    from jarvis.google.flow import _RELAX_SCOPE_CHECK, _oauthlib_scope_check_relaxed

    assert _RELAX_SCOPE_CHECK not in os.environ
    with _oauthlib_scope_check_relaxed():
        assert os.environ[_RELAX_SCOPE_CHECK] == "1"
    assert _RELAX_SCOPE_CHECK not in os.environ


def test_the_guard_is_restored_even_when_the_exchange_raises() -> None:
    import os

    from jarvis.google.flow import _RELAX_SCOPE_CHECK, _oauthlib_scope_check_relaxed

    with pytest.raises(RuntimeError), _oauthlib_scope_check_relaxed():
        raise RuntimeError("token exchange blew up")
    assert _RELAX_SCOPE_CHECK not in os.environ


def test_a_pre_existing_value_is_put_back(monkeypatch: pytest.MonkeyPatch) -> None:
    import os

    from jarvis.google.flow import _RELAX_SCOPE_CHECK, _oauthlib_scope_check_relaxed

    monkeypatch.setenv(_RELAX_SCOPE_CHECK, "preset")
    with _oauthlib_scope_check_relaxed():
        pass
    assert os.environ[_RELAX_SCOPE_CHECK] == "preset"


def test_oauthlib_would_otherwise_destroy_a_partial_grant() -> None:
    """Pins the upstream behaviour this works around, so a version bump is noticed."""
    from oauthlib.oauth2.rfc6749.parameters import OAuth2Token, validate_token_parameters

    requested = " ".join(ALL_SIX)
    params = OAuth2Token(
        {"access_token": "x", "token_type": "Bearer", "scope": " ".join(IDENTITY_SCOPES)},
        old_scope=requested,
    )
    with pytest.raises(Warning):
        validate_token_parameters(params)


# --- what the user is told ------------------------------------------------


def test_no_account_and_missing_scopes_are_not_described_the_same_way(
    configured: Settings,
) -> None:
    """The reported symptom included a message about "this account" when there was none.

    Two different problems -- nobody signed in, versus signed in without permission --
    sent the user looking in the wrong place.
    """
    import asyncio

    from jarvis.google.classroom.errors import ClassroomAuthorizationRequired
    from jarvis.google.classroom.service import ClassroomService

    empty = GoogleAuthService(
        configured, store=MemoryStore(":memory:"), token_store=InMemoryTokenStore()
    )
    with pytest.raises(ClassroomAuthorizationRequired) as nobody:
        asyncio.run(ClassroomService(empty, configured).ensure_api())
    assert "no Google account is connected" in nobody.value.message

    service, _, _, _ = build(configured, IDENTITY_SCOPES)
    with pytest.raises(ScopesNotGranted):
        service.authenticate_blocking(CLASSROOM_READONLY_SCOPES)
    with pytest.raises(ClassroomAuthorizationRequired) as partial:
        asyncio.run(ClassroomService(service, configured).ensure_api())
    assert "student@college.edu is signed in" in partial.value.message
    assert "classroom.courses.readonly" in partial.value.message


def test_the_browser_tab_does_not_promise_a_connection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """It is rendered before the token exchange, so it cannot know one happened.

    Claiming a connection there is what made the original failure look impossible: the
    browser said it worked and the terminal said nothing at all.
    """
    from typing import Any as _Any

    import jarvis.google.flow as flow_module
    from jarvis.google.flow import InstalledAppAuthorizationFlow

    captured: dict[str, _Any] = {}

    class Recording:
        @classmethod
        def from_client_config(cls, *_: object, **__: object) -> Recording:
            return cls()

        def run_local_server(self, **kwargs: _Any) -> _Any:
            captured.update(kwargs)
            raise RuntimeError("stop: the success message is the subject")

    monkeypatch.setattr(flow_module, "_require_oauthlib", lambda: Recording)
    # The recording double raises once it has captured the call; the wrapper turns that
    # into a GoogleAuthError. The exception is the stop signal, not the subject.
    with pytest.raises(GoogleAuthError):
        InstalledAppAuthorizationFlow({"installed": {}}).authorize(("openid",))

    shown = captured["success_message"]
    assert "connected" not in shown.lower()
    assert "terminal" in shown.lower(), "it must point at where the real answer appears"


def test_classroom_login_reports_a_partial_grant_instead_of_crashing(
    configured: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`ScopesNotGranted` is not a ClassroomError; the CLI must still catch it."""
    from jarvis.google.classroom.service import ClassroomService
    from jarvis.ui import cli as cli_module

    service, _, _, _ = build(configured, IDENTITY_SCOPES)
    classroom = ClassroomService(service, configured)
    monkeypatch.setattr(cli_module, "_classroom_service", lambda: (classroom, None))
    monkeypatch.setattr(
        cli_module, "load_settings", lambda **_: configured, raising=False
    )

    result = CliRunner().invoke(cli_module.app, ["classroom", "login"])
    assert result.exit_code == 1
    assert "Traceback" not in result.output
    # Rich wraps console output, so assert on words rather than on phrases that a line
    # break can split.
    flattened = " ".join(result.output.split())
    assert "were not approved" in flattened
    assert "tick every permission checkbox" in flattened
    assert "classroom.courses.readonly" in flattened


def test_a_failed_sign_in_leaves_a_trace_in_the_log(
    configured: Settings, caplog: pytest.LogCaptureFixture
) -> None:
    """The original failure logged nothing, which is why it needed a code read."""
    service, _, _, _ = build(configured, IDENTITY_SCOPES)
    with caplog.at_level("WARNING", logger="jarvis.google.service"), pytest.raises(
        ScopesNotGranted
    ):
        service.authenticate_blocking(CLASSROOM_READONLY_SCOPES)

    assert any("granted" in record.message for record in caplog.records)


def test_the_log_line_names_no_credential(
    configured: Settings, caplog: pytest.LogCaptureFixture
) -> None:
    service, _, _, _ = build(configured, IDENTITY_SCOPES)
    with caplog.at_level("INFO", logger="jarvis.google.service"), pytest.raises(
        ScopesNotGranted
    ):
        service.authenticate_blocking(CLASSROOM_READONLY_SCOPES)

    blob = " ".join(record.getMessage() for record in caplog.records)
    assert "1//fake" not in blob
    assert "ya29." not in blob
    assert "GOCSPX" not in blob


def test_the_error_message_carries_no_credential(configured: Settings) -> None:
    service, _, _, _ = build(configured, IDENTITY_SCOPES)
    with pytest.raises(ScopesNotGranted) as caught:
        service.authenticate_blocking(CLASSROOM_READONLY_SCOPES)

    blob = f"{caught.value.message} {caught.value.remediation} {caught.value.granted}"
    assert "1//fake" not in blob
    assert "ya29." not in blob
    assert "GOCSPX" not in blob


def test_scopes_are_still_never_widened_beyond_read_only(configured: Settings) -> None:
    """The fix must not have loosened what is asked for."""
    service, flow, _, _ = build(configured, ALL_SIX)
    service.authenticate_blocking(CLASSROOM_READONLY_SCOPES)

    assert set(flow.requested) == set(ALL_SIX)
    assert not any(
        marker in scope
        for scope in flow.requested
        for marker in ("gmail", "drive", "calendar", "coursework.students", "rosters")
    )
    assert all(".readonly" in s or s in IDENTITY_SCOPES for s in flow.requested)
