r"""A dead refresh grant is reported as a dead grant, not as missing permissions.

    .venv\Scripts\python.exe -m pytest tests/test_google_dead_grant_reporting.py -q

Phase 15's first controlled live run stopped at Classroom with *"... is signed in, but 0 of
the 3 read-only Classroom permissions were not approved ... tick every permission
checkbox"*. Every scope was granted. Google had rejected the stored refresh grant
(``invalid_grant``), and each Google service explained any ``ReauthenticationRequired``
as a consent-screen problem -- so the advice was wrong and the count was zero.

Asserted here, for Classroom, Calendar, Drive, Gmail and Drive staging:

* all scopes granted + Google rejects the refresh -> "expired or been revoked", reconnect,
  and never "tick a checkbox";
* scopes genuinely missing -> the existing missing-permission message, unchanged;
* run-scoped mode (``google.persist_refreshed_tokens = false``) writes no token and no
  ``google_accounts`` row while reporting it.

Production code throughout, including the real ``GoogleTokenRefresher`` classifying the
failure: only the consent screen, the identity lookup and google-auth's own network
refresh are replaced. No socket can open.
"""

from __future__ import annotations

import contextlib
import socket
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import pytest
from pydantic import SecretStr

from jarvis.config.settings import Settings
from jarvis.google.calendar.scopes import CALENDAR_READONLY_SCOPES
from jarvis.google.calendar.service import build_calendar_service
from jarvis.google.classroom.scopes import CLASSROOM_READONLY_SCOPES
from jarvis.google.classroom.service import build_classroom_service
from jarvis.google.drive.scopes import DRIVE_READONLY_SCOPES
from jarvis.google.drive.service import build_drive_service
from jarvis.google.drive.staging import build_staging_service
from jarvis.google.drive.staging_scopes import DRIVE_STAGING_SCOPES
from jarvis.google.errors import (
    GoogleAuthError,
    GrantExpiredOrRevoked,
    ReauthenticationRequired,
    ScopesMissing,
    ScopesNotGranted,
)
from jarvis.google.flow import GoogleTokenRefresher
from jarvis.google.gmail.scopes import GMAIL_READONLY_SCOPES
from jarvis.google.gmail.service import build_gmail_service
from jarvis.google.roles import AccountRole
from jarvis.google.service import GoogleAuthService
from jarvis.google.tokenstore import InMemoryTokenStore, RunScopedTokenStore
from jarvis.google.types import IDENTITY_SCOPES, AccountIdentity, TokenBundle
from jarvis.memory.store import MemoryStore

_SIGNED_IN_AT = 1_700_000_000.0
_LATER = _SIGNED_IN_AT + 7_200  # the access token expired an hour ago
_DEAD = "invalid_grant: Token has been expired or revoked."


@dataclass(frozen=True)
class Case:
    name: str
    build: Callable[..., Any]
    scopes: tuple[str, ...]
    role: AccountRole
    login: str


CASES = [
    Case("classroom", build_classroom_service, CLASSROOM_READONLY_SCOPES, AccountRole.COLLEGE,
         "jarvis classroom login"),
    Case("calendar", build_calendar_service, CALENDAR_READONLY_SCOPES, AccountRole.COLLEGE,
         "jarvis calendar login"),
    Case("drive", build_drive_service, DRIVE_READONLY_SCOPES, AccountRole.PERSONAL,
         "jarvis drive login"),
    Case("gmail", build_gmail_service, GMAIL_READONLY_SCOPES, AccountRole.COLLEGE,
         "jarvis gmail login"),
    Case("staging", build_staging_service, DRIVE_STAGING_SCOPES, AccountRole.PERSONAL,
         "jarvis drive stage-login"),
]
IDS = [c.name for c in CASES]


@pytest.fixture(autouse=True)
def _no_network(monkeypatch: pytest.MonkeyPatch) -> Any:
    real_connect = socket.socket.connect

    def refuse(self: socket.socket, address: Any) -> None:
        # Loopback stays open: asyncio's own self-pipe on Windows is a local socket pair.
        host = address[0] if isinstance(address, tuple) else str(address)
        if host not in ("127.0.0.1", "::1", "localhost"):
            raise AssertionError("a test tried to open a network connection")
        real_connect(self, address)

    monkeypatch.setattr(socket.socket, "connect", refuse)
    RunScopedTokenStore.forget_all()
    yield
    RunScopedTokenStore.forget_all()


@pytest.fixture()
def configured(settings: Settings) -> Settings:
    settings.google_client_id = "cid.apps.googleusercontent.com"
    settings.google_client_secret = SecretStr("GOCSPX-not-a-real-secret")
    return settings


class Consent:
    """Google's consent screen. ``grants=None`` means every requested box was ticked."""

    def __init__(self, grants: tuple[str, ...] | None = None) -> None:
        self.grants = grants

    def authorize(self, scopes: tuple[str, ...]) -> TokenBundle:
        return TokenBundle(
            account_id="",
            refresh_token="1//0gRefreshTokenValue",
            access_token="ya29.first",
            client_id="cid.apps.googleusercontent.com",
            client_secret="GOCSPX-not-a-real-secret",
            scopes=self.grants if self.grants is not None else scopes,
            expiry=_SIGNED_IN_AT + 3_600,
        )


class Identity:
    def __init__(self, role: AccountRole) -> None:
        self.role = role

    def identify(self, bundle: TokenBundle) -> AccountIdentity:
        if self.role is AccountRole.COLLEGE:
            return AccountIdentity("42", "student@college.edu", "Student", "college.edu")
        return AccountIdentity("77", "me@example.com", "Me", None)


class CountingStore(InMemoryTokenStore):
    def __init__(self) -> None:
        super().__init__()
        self.saves = 0

    def save(self, bundle: TokenBundle) -> None:
        self.saves += 1
        super().save(bundle)


def _google_rejects_the_grant(monkeypatch: pytest.MonkeyPatch) -> None:
    """google-auth's own refresh, answering as Google does for a dead refresh token."""
    from google.auth.exceptions import RefreshError
    from google.oauth2.credentials import Credentials

    def refresh(self: Any, request: Any) -> None:
        raise RefreshError(_DEAD, {"error": "invalid_grant",
                                   "error_description": "Token has been expired or revoked."})

    monkeypatch.setattr(Credentials, "refresh", refresh)


def _signed_in(settings: Settings, case: Case, *, grants: tuple[str, ...] | None = None,
               ) -> tuple[MemoryStore, CountingStore]:
    """Sign in the normal way, then hand back the stores a later run will read."""
    store, tokens = MemoryStore(":memory:"), CountingStore()
    auth = GoogleAuthService(
        settings, store=store, token_store=tokens, flow=Consent(grants),
        identity_lookup=Identity(case.role), clock=lambda: _SIGNED_IN_AT,
    )
    # A partial grant raises but keeps the credential; that is the state being set up.
    with contextlib.suppress(ScopesNotGranted):
        auth.authenticate_blocking(case.scopes, role=case.role)
    tokens.saves = 0
    return store, tokens


def _service(settings: Settings, case: Case, store: MemoryStore, tokens: CountingStore,
             *, now: float = _LATER) -> Any:
    auth = GoogleAuthService(
        settings, store=store, token_store=tokens, refresher=GoogleTokenRefresher(),
        identity_lookup=Identity(case.role), clock=lambda: now,
    )
    return case.build(settings, auth)


def _raised(service: Any) -> GoogleAuthError:
    import asyncio

    with pytest.raises(GoogleAuthError) as caught:
        asyncio.run(service.ensure_api())
    return caught.value


def _words(error: GoogleAuthError) -> str:
    return " ".join(f"{error.message} {error.remediation or ''}".split())


def _row(store: MemoryStore) -> dict[str, Any]:
    return dict(store.query("SELECT last_refresh_at, last_error, scopes FROM google_accounts")[0])


# =============================================================================================
# The refresher classifies Google's answer
# =============================================================================================


def test_google_rejecting_the_refresh_is_a_dead_grant(monkeypatch: pytest.MonkeyPatch) -> None:
    _google_rejects_the_grant(monkeypatch)
    bundle = Consent().authorize(CLASSROOM_READONLY_SCOPES)

    with pytest.raises(GrantExpiredOrRevoked) as caught:
        GoogleTokenRefresher().refresh(bundle)

    assert isinstance(caught.value, ReauthenticationRequired), "every old handler still applies"


def test_a_transient_refresh_failure_is_not_a_dead_grant(monkeypatch: pytest.MonkeyPatch) -> None:
    from google.auth.exceptions import TransportError
    from google.oauth2.credentials import Credentials

    def refresh(self: Any, request: Any) -> None:
        raise TransportError("Connection reset by peer")

    monkeypatch.setattr(Credentials, "refresh", refresh)
    with pytest.raises(GoogleAuthError) as caught:
        GoogleTokenRefresher().refresh(Consent().authorize(CLASSROOM_READONLY_SCOPES))
    assert not isinstance(caught.value, ReauthenticationRequired)


def test_a_missing_refresh_token_is_reauthentication_but_not_a_dead_grant() -> None:
    bundle = Consent().authorize(CLASSROOM_READONLY_SCOPES)
    bundle = TokenBundle(**{**bundle.__dict__, "refresh_token": None})
    with pytest.raises(ReauthenticationRequired) as caught:
        GoogleTokenRefresher().refresh(bundle)
    assert not isinstance(caught.value, GrantExpiredOrRevoked)


# =============================================================================================
# Every scope granted, Google rejects the refresh -> "expired or revoked, reconnect"
# =============================================================================================


@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_a_dead_grant_with_every_scope_is_reported_as_expired_or_revoked(
    configured: Settings, case: Case, monkeypatch: pytest.MonkeyPatch
) -> None:
    store, tokens = _signed_in(configured, case)
    _google_rejects_the_grant(monkeypatch)

    words = _words(_raised(_service(configured, case, store, tokens)))

    assert "expired or been revoked" in words
    assert "Reconnect the account" in words and f"`{case.login}`" in words
    assert "already granted" in words, "a dead grant proves every scope was granted"
    assert "tick" not in words.lower(), "re-ticking checkboxes cannot fix a dead grant"
    assert "were not approved" not in words and "has not granted" not in words
    assert "0 of the" not in words and "0 scope(s)" not in words


@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_run_scoped_mode_reports_a_dead_grant_without_writing_anything(
    configured: Settings, case: Case, monkeypatch: pytest.MonkeyPatch
) -> None:
    store, tokens = _signed_in(configured, case)
    row_before, bundle_before = _row(store), tokens.load(tokens.list_accounts()[0])
    _google_rejects_the_grant(monkeypatch)
    configured.google.persist_refreshed_tokens = False

    words = _words(_raised(_service(configured, case, store, tokens)))

    assert "expired or been revoked" in words
    assert tokens.saves == 0, "no token was written"
    assert tokens.load(tokens.list_accounts()[0]) == bundle_before
    assert _row(store) == row_before, "the google_accounts row was not updated"
    assert RunScopedTokenStore(tokens).held_accounts() == [], "nothing held in memory either"


@pytest.mark.parametrize("case", [c for c in CASES if c.name != "staging"],
                         ids=[c.name for c in CASES if c.name != "staging"])
def test_a_dead_grant_is_named_even_when_the_account_row_lists_fewer_scopes(
    configured: Settings, case: Case, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The row and the token can disagree: a refresh updates the token's scopes, not the
    row's. The refresh was only attempted because the *token* covers every scope, so a
    dead grant is a dead grant whatever a stale row says."""
    import json

    store, tokens = _signed_in(configured, case)
    store.execute("UPDATE google_accounts SET scopes = ?", (json.dumps(list(IDENTITY_SCOPES)),))
    _google_rejects_the_grant(monkeypatch)

    words = _words(_raised(_service(configured, case, store, tokens)))

    assert "expired or been revoked" in words
    assert "tick" not in words.lower()


def test_the_ordinary_mode_still_records_the_dead_grant(
    configured: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Unchanged behaviour: persisting mode marks the row so `status` shows reauth."""
    case = CASES[0]
    store, tokens = _signed_in(configured, case)
    _google_rejects_the_grant(monkeypatch)

    _raised(_service(configured, case, store, tokens))

    assert _row(store)["last_error"], "the dead grant is recorded, as before"
    assert tokens.saves == 0


@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_no_refresh_token_asks_for_a_reconnect_not_a_ticked_box(
    configured: Settings, case: Case
) -> None:
    """Not a dead grant, not a consent problem: say what is actually wrong, and do not
    claim the permissions are granted -- nothing here proves it."""
    store, tokens = _signed_in(configured, case)
    account = tokens.list_accounts()[0]
    held = tokens.load(account)
    assert held is not None
    tokens.save(TokenBundle(**{**held.__dict__, "refresh_token": None}))

    words = _words(_raised(_service(configured, case, store, tokens)))

    assert "no refresh token" in words
    assert "Reconnect the account" in words and f"`{case.login}`" in words
    assert "tick" not in words.lower() and "0 of the" not in words
    assert "already granted" not in words
    assert "has not granted" not in words, "staging used to say this for any cause"


@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_no_stored_credential_never_says_tick_or_already_granted(
    configured: Settings, case: Case
) -> None:
    """The account row is there; the credential file is not."""
    store, tokens = _signed_in(configured, case)
    tokens.delete(tokens.list_accounts()[0])

    words = _words(_raised(_service(configured, case, store, tokens)))

    assert "tick" not in words.lower()
    assert "already granted" not in words and "has not granted" not in words
    if case.name == "staging":
        assert "no stored credential" in words
        assert "Reconnect the account" in words and f"`{case.login}`" in words


@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_a_saved_scope_list_broader_than_the_token_names_what_the_token_lacks(
    configured: Settings, case: Case
) -> None:
    """The row says every permission is held; the credential Google honours does not.
    The answer is the missing-permission message, never "already granted"."""
    import json

    store, tokens = _signed_in(configured, case, grants=IDENTITY_SCOPES)
    store.execute("UPDATE google_accounts SET scopes = ?",
                  (json.dumps(sorted({*IDENTITY_SCOPES, *case.scopes})),))

    words = _words(_raised(_service(configured, case, store, tokens, now=_SIGNED_IN_AT)))

    assert "tick" in words.lower(), "ticking the box is exactly the fix here"
    assert "already granted" not in words and "cannot be used" not in words
    assert "expired or been revoked" not in words
    if case.name in ("classroom", "calendar"):
        assert f"{len(case.scopes)} of the {len(case.scopes)}" in words
        assert all(s in words for s in case.scopes), "named from the token, not the row"
    elif case.name in ("drive", "gmail"):
        assert f"({len(case.scopes)} scope(s) missing)" in words


def test_the_scope_check_reports_exactly_what_the_credential_lacks(configured: Settings) -> None:
    case = CASES[0]
    store, tokens = _signed_in(configured, case, grants=IDENTITY_SCOPES)
    auth = GoogleAuthService(configured, store=store, token_store=tokens,
                             clock=lambda: _SIGNED_IN_AT)

    with pytest.raises(ScopesMissing) as caught:
        auth.usable_bundle(case.scopes, tokens.list_accounts()[0])

    assert isinstance(caught.value, ReauthenticationRequired), "every old handler still applies"
    assert caught.value.missing == tuple(sorted(case.scopes))


# =============================================================================================
# Scopes genuinely missing -> the existing message, unchanged
# =============================================================================================


@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_genuinely_missing_scopes_still_get_the_missing_permission_message(
    configured: Settings, case: Case, monkeypatch: pytest.MonkeyPatch
) -> None:
    store, tokens = _signed_in(configured, case, grants=IDENTITY_SCOPES)
    # Even with a dead grant behind it: the scope check comes first, and re-consenting
    # (ticking the boxes) is what fixes both.
    _google_rejects_the_grant(monkeypatch)

    words = _words(_raised(_service(configured, case, store, tokens, now=_SIGNED_IN_AT)))

    assert "tick" in words.lower(), "the consent-screen advice is right here"
    assert "expired or been revoked" not in words
    if case.name in ("classroom", "calendar"):
        assert f"{len(case.scopes)} of the {len(case.scopes)}" in words
        assert all(s in words for s in case.scopes), "each missing permission is named"
    elif case.name in ("drive", "gmail"):
        assert f"({len(case.scopes)} scope(s) missing)" in words
