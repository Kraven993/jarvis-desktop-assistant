"""GoogleAuthService: configuration, states, sign-in, refresh, logout.

Run:  .venv\\Scripts\\python.exe -m pytest tests/test_google_service.py

Nothing here opens a browser or touches the network. The authorization flow, the
refresher, the identity lookup and the clock are all injected, which is the point of
the seams in :mod:`jarvis.google.flow` and :mod:`jarvis.google.identity`.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from jarvis.config.settings import Settings
from jarvis.google.errors import (
    GoogleAuthError,
    GoogleNotConfigured,
    ReauthenticationRequired,
    TokenStoreError,
)
from jarvis.google.service import GoogleAuthService
from jarvis.google.tokenstore import InMemoryTokenStore
from jarvis.google.types import (
    IDENTITY_SCOPES,
    AccountIdentity,
    AuthState,
    TokenBundle,
)
from jarvis.memory.store import MemoryStore

_NOW = 1_700_000_000.0
_IDENTITY = AccountIdentity(
    account_id="109876543210", email="kath@example.com", display_name="Kathiravan"
)


# --- doubles -------------------------------------------------------------


class FakeFlow:
    """Stands in for the browser consent step."""

    def __init__(self, bundle: TokenBundle | None = None, error: Exception | None = None) -> None:
        self._bundle = bundle
        self._error = error
        self.requested_scopes: tuple[str, ...] = ()
        self.calls = 0

    def authorize(self, scopes: tuple[str, ...]) -> TokenBundle:
        self.calls += 1
        self.requested_scopes = scopes
        if self._error is not None:
            raise self._error
        return self._bundle or TokenBundle(
            account_id="",
            refresh_token="1//fresh-refresh-token-value",
            access_token="ya29.fresh-access-token",
            client_id="cid",
            client_secret="GOCSPX-secret",
            scopes=scopes,
            expiry=_NOW + 3600,
        )


class FakeRefresher:
    def __init__(self, error: Exception | None = None) -> None:
        self._error = error
        self.calls = 0
        self.revoked: list[str] = []

    def refresh(self, bundle: TokenBundle) -> TokenBundle:
        self.calls += 1
        if self._error is not None:
            raise self._error
        return TokenBundle(
            account_id=bundle.account_id,
            refresh_token=None,  # Google often omits it; the service must keep the old one
            access_token="ya29.refreshed-access-token",
            client_id=bundle.client_id,
            client_secret=bundle.client_secret,
            scopes=bundle.scopes,
            expiry=_NOW + 3600,
        )

    def revoke(self, bundle: TokenBundle) -> bool:
        self.revoked.append(bundle.account_id)
        return True


class FakeIdentity:
    def __init__(self, identity: AccountIdentity = _IDENTITY) -> None:
        self._identity = identity

    def identify(self, bundle: TokenBundle) -> AccountIdentity:
        return self._identity


# --- fixtures ------------------------------------------------------------


@pytest.fixture
def configured(settings: Settings) -> Settings:
    settings.google_client_id = "123-abc.apps.googleusercontent.com"
    from pydantic import SecretStr

    settings.google_client_secret = SecretStr("GOCSPX-test-secret")
    return settings


@pytest.fixture
def store() -> MemoryStore:
    return MemoryStore(":memory:")


def _service(
    settings: Settings,
    store: MemoryStore,
    *,
    tokens: InMemoryTokenStore | None = None,
    flow: object | None = None,
    refresher: object | None = None,
    now: float = _NOW,
) -> GoogleAuthService:
    return GoogleAuthService(
        settings,
        store=store,
        token_store=tokens or InMemoryTokenStore(),
        flow=flow or FakeFlow(),  # type: ignore[arg-type]
        refresher=refresher or FakeRefresher(),  # type: ignore[arg-type]
        identity_lookup=FakeIdentity(),
        clock=lambda: now,
    )


# --- configuration ------------------------------------------------------


def test_missing_credentials_is_not_configured(settings: Settings, store: MemoryStore) -> None:
    service = _service(settings, store)
    assert service.is_configured() is False
    assert service.status().state is AuthState.NOT_CONFIGURED


def test_the_not_configured_message_says_how_to_fix_it(
    settings: Settings, store: MemoryStore
) -> None:
    with pytest.raises(GoogleNotConfigured) as caught:
        _service(settings, store).client_config()
    assert "Desktop app" in (caught.value.remediation or "")


def test_environment_credentials_are_used(configured: Settings, store: MemoryStore) -> None:
    config = _service(configured, store).client_config()
    assert config["installed"]["client_id"] == "123-abc.apps.googleusercontent.com"
    assert config["installed"]["token_uri"] == "https://oauth2.googleapis.com/token"


def test_a_client_secrets_file_is_used(settings: Settings, store: MemoryStore) -> None:
    path = settings.paths.home / "client_secret.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"installed": {"client_id": "from-file", "client_secret": "s"}}),
        encoding="utf-8",
    )
    settings.google.client_secrets_file = Path("client_secret.json")  # relative to home
    assert _service(settings, store).client_config()["installed"]["client_id"] == "from-file"


def test_a_missing_client_secrets_file_is_not_configured(
    settings: Settings, store: MemoryStore
) -> None:
    settings.google.client_secrets_file = Path("nowhere.json")
    assert _service(settings, store).status().state is AuthState.NOT_CONFIGURED


def test_a_web_client_json_is_rejected_with_an_explanation(
    settings: Settings, store: MemoryStore
) -> None:
    path = settings.paths.home / "client_secret.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"web": {"client_id": "x"}}), encoding="utf-8")
    settings.google.client_secrets_file = path

    status = _service(settings, store).status()
    assert status.state is AuthState.ERROR
    assert "Desktop app" in status.remediation


@pytest.mark.parametrize("content", ["not json", "[]", '{"installed": {}}'])
def test_malformed_client_json_fails_safely(
    settings: Settings, store: MemoryStore, content: str
) -> None:
    path = settings.paths.home / "client_secret.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    settings.google.client_secrets_file = path

    status = _service(settings, store).status()  # must not raise
    assert status.state is AuthState.ERROR


def test_disabled_integration_reports_disabled(configured: Settings, store: MemoryStore) -> None:
    configured.google.enabled = False
    service = _service(configured, store)
    assert service.status().state is AuthState.DISABLED
    with pytest.raises(GoogleAuthError):
        service.authenticate_blocking()


# --- signing in ---------------------------------------------------------


def test_login_stores_the_credential_and_the_account(
    configured: Settings, store: MemoryStore
) -> None:
    tokens = InMemoryTokenStore()
    service = _service(configured, store, tokens=tokens)

    identity = service.authenticate_blocking()

    assert identity == _IDENTITY
    stored = tokens.load("109876543210")
    assert stored is not None and stored.refresh_token == "1//fresh-refresh-token-value"
    rows = store.query("SELECT * FROM google_accounts")
    assert len(rows) == 1
    assert rows[0]["email"] == "kath@example.com"


def test_the_database_row_holds_no_token(configured: Settings, store: MemoryStore) -> None:
    """The security property migration 3 exists to guarantee."""
    _service(configured, store).authenticate_blocking()
    row = dict(store.query("SELECT * FROM google_accounts")[0])
    blob = json.dumps(row)
    assert "1//fresh-refresh-token-value" not in blob
    assert "ya29" not in blob
    assert not any("token" in key for key in row if key not in {"last_refresh_at"})


def test_only_identity_scopes_are_requested_by_default(
    configured: Settings, store: MemoryStore
) -> None:
    flow = FakeFlow()
    _service(configured, store, flow=flow).authenticate_blocking()
    assert flow.requested_scopes == IDENTITY_SCOPES
    assert not any("classroom" in s or "gmail" in s or "drive" in s
                   for s in flow.requested_scopes)


def test_a_caller_chooses_the_scopes(configured: Settings, store: MemoryStore) -> None:
    flow = FakeFlow()
    service = _service(configured, store, flow=flow)
    service.authenticate_blocking(("https://example.test/some.scope",))
    # Identity scopes are always added -- without `sub` there is no key to store under.
    assert "https://example.test/some.scope" in flow.requested_scopes
    assert "openid" in flow.requested_scopes


def test_a_failed_login_raises_a_clean_error(configured: Settings, store: MemoryStore) -> None:
    flow = FakeFlow(error=GoogleAuthError("consent was declined"))
    with pytest.raises(GoogleAuthError):
        _service(configured, store, flow=flow).authenticate_blocking()
    assert store.query("SELECT * FROM google_accounts") == []


# --- states -------------------------------------------------------------


def test_configured_but_not_signed_in(configured: Settings, store: MemoryStore) -> None:
    status = _service(configured, store).status()
    assert status.state is AuthState.NOT_AUTHENTICATED
    assert "login" in status.remediation


def test_authenticated_state(configured: Settings, store: MemoryStore) -> None:
    tokens = InMemoryTokenStore()
    service = _service(configured, store, tokens=tokens)
    service.authenticate_blocking()

    status = service.status()
    assert status.state is AuthState.AUTHENTICATED
    assert status.connected is True
    assert status.identity is not None and status.identity.email == "kath@example.com"
    assert status.scopes == tuple(sorted(IDENTITY_SCOPES))


def test_expired_token_state(configured: Settings, store: MemoryStore) -> None:
    tokens = InMemoryTokenStore()
    _service(configured, store, tokens=tokens).authenticate_blocking()

    later = _service(configured, store, tokens=tokens, now=_NOW + 7200)
    status = later.status()
    assert status.state is AuthState.TOKEN_EXPIRED
    assert status.connected is True  # recoverable without a human


def test_expired_with_no_refresh_token_needs_reauth(
    configured: Settings, store: MemoryStore
) -> None:
    tokens = InMemoryTokenStore()
    tokens.save(
        TokenBundle(account_id="109876543210", refresh_token=None,
                    access_token="ya29.old", scopes=IDENTITY_SCOPES, expiry=_NOW - 10)
    )
    assert _service(configured, store, tokens=tokens).status().state is AuthState.REAUTH_REQUIRED


def test_a_recorded_error_surfaces_as_reauth_required(
    configured: Settings, store: MemoryStore
) -> None:
    tokens = InMemoryTokenStore()
    service = _service(configured, store, tokens=tokens)
    service.authenticate_blocking()
    from jarvis.google.accounts import AccountRepository

    AccountRepository(store).mark_error("109876543210", "Google revoked this authorisation.")

    status = service.status()
    assert status.state is AuthState.REAUTH_REQUIRED
    assert "login" in status.remediation


def test_an_unreadable_token_file_is_an_error_state(
    configured: Settings, store: MemoryStore
) -> None:
    class BrokenStore(InMemoryTokenStore):
        def load(self, account_id: str) -> TokenBundle | None:
            raise TokenStoreError("could not be read", remediation="log out and in")

        def list_accounts(self) -> list[str]:
            return ["109876543210"]

    service = _service(configured, store, tokens=BrokenStore())
    assert service.status().state is AuthState.ERROR  # not a crash


# --- refresh ------------------------------------------------------------


def test_a_valid_token_is_not_refreshed(configured: Settings, store: MemoryStore) -> None:
    tokens, refresher = InMemoryTokenStore(), FakeRefresher()
    service = _service(configured, store, tokens=tokens, refresher=refresher)
    service.authenticate_blocking()

    service.usable_bundle()
    assert refresher.calls == 0


def test_an_expired_token_is_refreshed_and_persisted(
    configured: Settings, store: MemoryStore
) -> None:
    tokens, refresher = InMemoryTokenStore(), FakeRefresher()
    _service(configured, store, tokens=tokens).authenticate_blocking()

    later = _service(configured, store, tokens=tokens, refresher=refresher, now=_NOW + 7200)
    bundle = later.usable_bundle()

    assert refresher.calls == 1
    assert bundle.access_token == "ya29.refreshed-access-token"
    # A refresh response without a new refresh token must not lose the old one.
    assert bundle.refresh_token == "1//fresh-refresh-token-value"
    assert tokens.load("109876543210") == bundle


def test_the_refresh_margin_refreshes_early(configured: Settings, store: MemoryStore) -> None:
    tokens, refresher = InMemoryTokenStore(), FakeRefresher()
    _service(configured, store, tokens=tokens).authenticate_blocking()

    # Token expires at _NOW+3600; margin is 300, so at +3400 it should refresh.
    soon = _service(configured, store, tokens=tokens, refresher=refresher, now=_NOW + 3400)
    soon.usable_bundle()
    assert refresher.calls == 1


def test_a_revoked_grant_requires_reauthentication_and_is_not_retried(
    configured: Settings, store: MemoryStore
) -> None:
    tokens = InMemoryTokenStore()
    _service(configured, store, tokens=tokens).authenticate_blocking()

    refresher = FakeRefresher(error=ReauthenticationRequired("revoked"))
    later = _service(configured, store, tokens=tokens, refresher=refresher, now=_NOW + 7200)

    with pytest.raises(ReauthenticationRequired):
        later.usable_bundle()

    # The failure is recorded, so status reports it without another network call.
    assert later.status().state is AuthState.REAUTH_REQUIRED
    assert refresher.calls == 1


def test_a_transient_refresh_failure_does_not_poison_the_account(
    configured: Settings, store: MemoryStore
) -> None:
    tokens = InMemoryTokenStore()
    _service(configured, store, tokens=tokens).authenticate_blocking()

    offline = FakeRefresher(error=GoogleAuthError("connection reset"))
    later = _service(configured, store, tokens=tokens, refresher=offline, now=_NOW + 7200)
    with pytest.raises(GoogleAuthError):
        later.usable_bundle()

    # Still merely expired -- a retry when the network returns is legitimate.
    assert later.status().state is AuthState.TOKEN_EXPIRED


def test_credentials_are_refused_when_scopes_are_missing(
    configured: Settings, store: MemoryStore
) -> None:
    tokens = InMemoryTokenStore()
    service = _service(configured, store, tokens=tokens)
    service.authenticate_blocking()

    with pytest.raises(ReauthenticationRequired) as caught:
        service.usable_bundle(("https://example.test/not.granted",))
    assert "scope" in str(caught.value)


def test_credentials_without_an_account_ask_for_a_login(
    configured: Settings, store: MemoryStore
) -> None:
    with pytest.raises(ReauthenticationRequired):
        _service(configured, store).usable_bundle()


# --- logout -------------------------------------------------------------


def test_logout_revokes_and_removes_everything_google(
    configured: Settings, store: MemoryStore
) -> None:
    tokens, refresher = InMemoryTokenStore(), FakeRefresher()
    service = _service(configured, store, tokens=tokens, refresher=refresher)
    service.authenticate_blocking()

    assert service.logout_blocking() is True
    assert refresher.revoked == ["109876543210"]
    assert tokens.load("109876543210") is None
    assert store.query("SELECT * FROM google_accounts") == []
    assert service.status().state is AuthState.NOT_AUTHENTICATED


def test_logout_leaves_unrelated_jarvis_data_alone(
    configured: Settings, store: MemoryStore
) -> None:
    """Signing out of Google must not touch conversations, memories or the audit log."""
    store.execute(
        "INSERT INTO sessions (id, started_at) VALUES (?, ?)", ("s1", _NOW)
    )
    store.execute(
        "INSERT INTO turns (session_id, role, content, created_at) VALUES (?,?,?,?)",
        ("s1", "user", "hello", _NOW),
    )
    store.execute(
        "INSERT INTO memories (id, content, created_at, updated_at) VALUES (?,?,?,?)",
        ("m1", "The user prefers Python.", _NOW, _NOW),
    )
    service = _service(configured, store)
    service.authenticate_blocking()

    service.logout_blocking()

    assert len(store.query("SELECT * FROM turns")) == 1
    assert len(store.query("SELECT * FROM memories")) == 1
    assert len(store.query("SELECT * FROM sessions")) == 1


def test_logout_with_nothing_connected_is_a_no_op(
    configured: Settings, store: MemoryStore
) -> None:
    assert _service(configured, store).logout_blocking() is False


def test_logout_removes_locally_even_if_revocation_fails(
    configured: Settings, store: MemoryStore
) -> None:
    class FailingRevoke(FakeRefresher):
        def revoke(self, bundle: TokenBundle) -> bool:
            raise OSError("no network")

    tokens = InMemoryTokenStore()
    service = _service(configured, store, tokens=tokens, refresher=FailingRevoke())
    service.authenticate_blocking()

    assert service.logout_blocking() is True
    assert tokens.load("109876543210") is None


def test_logout_can_skip_revocation(configured: Settings, store: MemoryStore) -> None:
    tokens, refresher = InMemoryTokenStore(), FakeRefresher()
    service = _service(configured, store, tokens=tokens, refresher=refresher)
    service.authenticate_blocking()

    service.logout_blocking(revoke=False)
    assert refresher.revoked == []
    assert tokens.load("109876543210") is None


# --- multi-account shape ------------------------------------------------


def test_a_second_account_does_not_evict_the_first(
    configured: Settings, store: MemoryStore
) -> None:
    tokens = InMemoryTokenStore()
    _service(configured, store, tokens=tokens).authenticate_blocking()

    other = AccountIdentity(account_id="222", email="other@example.com")
    second = GoogleAuthService(
        configured,
        store=store,
        token_store=tokens,
        flow=FakeFlow(),  # type: ignore[arg-type]
        refresher=FakeRefresher(),  # type: ignore[arg-type]
        identity_lookup=FakeIdentity(other),
        clock=lambda: _NOW,
    )
    second.authenticate_blocking()

    assert sorted(tokens.list_accounts()) == ["109876543210", "222"]
    assert len(store.query("SELECT * FROM google_accounts")) == 2
    # The FIRST sign-in keeps the default, and both remain addressable.
    #
    # This reverses what this test used to assert. Letting the most recent sign-in take
    # the default made connecting a second Google account silently re-point every
    # service that resolves through it -- authorise Drive on a personal account and
    # coursework questions start reading a personal mailbox, with no error anywhere.
    # Services now resolve by role (see jarvis.google.roles); the default is only a
    # fallback for a single-account install, and a fallback that moves under you is
    # worse than no fallback at all.
    assert second.status().identity.account_id == "109876543210"  # type: ignore[union-attr]
    assert second.status("222").identity.email == "other@example.com"  # type: ignore[union-attr]


def test_the_configured_default_account_wins(configured: Settings, store: MemoryStore) -> None:
    tokens = InMemoryTokenStore()
    service = _service(configured, store, tokens=tokens)
    service.authenticate_blocking()
    configured.google.default_account = "109876543210"
    assert service.status().identity.account_id == "109876543210"  # type: ignore[union-attr]


# --- async wrappers -----------------------------------------------------


async def test_authenticate_runs_off_the_event_loop(
    configured: Settings, store: MemoryStore
) -> None:
    """The GUI must keep painting while a browser consent screen is up."""
    import threading

    loop_thread = threading.get_ident()
    seen: list[int] = []

    class ThreadRecordingFlow(FakeFlow):
        def authorize(self, scopes: tuple[str, ...]) -> TokenBundle:
            seen.append(threading.get_ident())
            return super().authorize(scopes)

    service = _service(configured, store, flow=ThreadRecordingFlow())
    await service.authenticate()

    assert seen and seen[0] != loop_thread


async def test_logout_is_awaitable(configured: Settings, store: MemoryStore) -> None:
    service = _service(configured, store)
    await service.authenticate()
    assert await service.logout() is True
