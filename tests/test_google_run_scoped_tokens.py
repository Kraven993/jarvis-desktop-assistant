r"""Refreshing an expired Google token in memory only -- the stored credential is never rewritten.

    .venv\Scripts\python.exe -m pytest tests/test_google_run_scoped_tokens.py -q

Phase 15's first real run. The college account's access token had expired; the user authorised a
refresh for that one run but not a rewrite of the stored credential file. With
``google.persist_refreshed_tokens = false`` the auth service wraps its real store in
``RunScopedTokenStore``: reads go through to the encrypted file, refreshed bundles stay in this
process's memory, and neither the token file nor the account row (an UPDATE) is touched.

Production code throughout -- the real encrypted store on disk, the real database -- with only
the browser consent and the Google refresh endpoint faked.
"""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import Any

import pytest
from pydantic import SecretStr

from jarvis.config.settings import Settings
from jarvis.google.errors import GoogleAuthError, ReauthenticationRequired, TokenStoreError
from jarvis.google.service import GoogleAuthService
from jarvis.google.tokenstore import EncryptedFileTokenStore, RunScopedTokenStore
from jarvis.google.types import AccountIdentity, TokenBundle
from jarvis.memory.service import MemoryService

_NOW = 1_700_000_000.0
_LATER = _NOW + 7_200  # the stored access token expired an hour ago
_ACCOUNT = "109876543210"
_IDENTITY = AccountIdentity(_ACCOUNT, "kath@example.com", "Kathiravan")
_FIRST = "ya29.first-access-token"
_SECOND = "ya29.second-access-token"


class ConsentFlow:
    def authorize(self, scopes: tuple[str, ...]) -> TokenBundle:
        return TokenBundle(
            account_id="", refresh_token="1//0gRefreshTokenValue", access_token=_FIRST,
            client_id="cid.apps.googleusercontent.com", client_secret="GOCSPX-secret",
            scopes=scopes, expiry=_NOW + 3600,
        )


class UserInfo:
    def identify(self, bundle: TokenBundle) -> AccountIdentity:
        return _IDENTITY


class Refresher:
    def __init__(self, error: Exception | None = None) -> None:
        self.calls = 0
        self.revokes = 0
        self._error = error

    def refresh(self, bundle: TokenBundle) -> TokenBundle:
        self.calls += 1
        if self._error is not None:
            raise self._error
        return TokenBundle(
            account_id=bundle.account_id, refresh_token=None, access_token=_SECOND,
            client_id=bundle.client_id, client_secret=bundle.client_secret,
            scopes=bundle.scopes, expiry=_LATER + 3600,
        )

    def revoke(self, bundle: TokenBundle) -> bool:
        self.revokes += 1
        return True


class SpyStore(EncryptedFileTokenStore):
    """The real encrypted store, counting writes."""

    def __init__(self, directory: Path) -> None:
        super().__init__(directory)
        self.saves = 0
        self.deletes = 0

    def save(self, bundle: TokenBundle) -> None:
        self.saves += 1
        super().save(bundle)

    def delete(self, account_id: str) -> bool:
        self.deletes += 1
        return super().delete(account_id)


@pytest.fixture(autouse=True)
def _no_overlay_leaks() -> Any:
    RunScopedTokenStore.forget_all()
    yield
    RunScopedTokenStore.forget_all()


@pytest.fixture
def configured(settings: Settings) -> Settings:
    settings.ensure_dirs()
    settings.google_client_id = "cid.apps.googleusercontent.com"
    settings.google_client_secret = SecretStr("GOCSPX-secret")
    return settings


@pytest.fixture
def signed_in(configured: Settings) -> tuple[Settings, MemoryService]:
    """An account signed in the normal way: a real token file and a real account row."""
    memory = MemoryService.open(configured.paths.db_path, settings=configured)
    service = GoogleAuthService(
        configured, store=memory.store,
        token_store=EncryptedFileTokenStore(configured.paths.google_dir),
        flow=ConsentFlow(), refresher=Refresher(), identity_lookup=UserInfo(),
        clock=lambda: _NOW,
    )
    import asyncio

    asyncio.run(service.authenticate())
    return configured, memory


def _fingerprint(directory: Path) -> dict[str, tuple[str, int]]:
    return {
        p.name: (hashlib.sha256(p.read_bytes()).hexdigest(), p.stat().st_mtime_ns)
        for p in sorted(directory.glob("*.token"))
    }


def _run_scoped(settings: Settings, memory: MemoryService | None, refresher: Refresher,
                token_store: Any = None, now: float = _LATER) -> GoogleAuthService:
    settings.google.persist_refreshed_tokens = False
    return GoogleAuthService(
        settings, store=memory.store if memory is not None else None,
        token_store=token_store or EncryptedFileTokenStore(settings.paths.google_dir),
        refresher=refresher, identity_lookup=UserInfo(), clock=lambda: now,
    )


def _account_row(memory: MemoryService) -> dict[str, Any]:
    return dict(memory.store.query(
        "SELECT last_refresh_at, last_error FROM google_accounts WHERE account_id = ?",
        (_ACCOUNT,),
    )[0])


# =============================================================================================
# The run-scoped mode
# =============================================================================================


def test_an_expired_token_is_refreshed_and_the_refresh_is_kept_in_memory_only(
    signed_in: tuple[Settings, MemoryService],
) -> None:
    settings, memory = signed_in
    before = _fingerprint(settings.paths.google_dir)
    row_before = _account_row(memory)
    spy = SpyStore(settings.paths.google_dir)
    refresher = Refresher()
    service = _run_scoped(settings, memory, refresher, token_store=spy)

    bundle = service.usable_bundle()

    assert service.run_scoped_tokens is True
    assert refresher.calls == 1, "the expired access token was refreshed"
    assert bundle.access_token == _SECOND
    assert spy.saves == 0, "the real store's save was never called"
    assert _fingerprint(settings.paths.google_dir) == before, "token files unchanged (bytes, mtime)"
    assert _account_row(memory) == row_before, "the account row was not updated"


def test_the_refreshed_token_serves_later_requests_without_refreshing_again(
    signed_in: tuple[Settings, MemoryService],
) -> None:
    settings, memory = signed_in
    refresher = Refresher()
    service = _run_scoped(settings, memory, refresher)

    first = service.usable_bundle()
    second = service.usable_bundle()
    # Another service built in the same run -- as each Google sub-service builds its own.
    other_refresher = Refresher()
    other = _run_scoped(settings, memory, other_refresher)
    third = other.usable_bundle()

    assert refresher.calls == 1 and other_refresher.calls == 0
    assert first.access_token == second.access_token == third.access_token == _SECOND


def test_a_refresh_failure_stops_cleanly_and_writes_nothing(
    signed_in: tuple[Settings, MemoryService],
) -> None:
    settings, memory = signed_in
    before = _fingerprint(settings.paths.google_dir)
    row_before = _account_row(memory)
    service = _run_scoped(settings, memory, Refresher(GoogleAuthError("offline")))

    with pytest.raises(GoogleAuthError):
        service.usable_bundle()

    assert _fingerprint(settings.paths.google_dir) == before
    assert _account_row(memory) == row_before
    store = RunScopedTokenStore(EncryptedFileTokenStore(settings.paths.google_dir))
    assert store.held_accounts() == [], "nothing was kept, even in memory"


def test_a_dead_grant_is_raised_without_marking_the_account_row(
    signed_in: tuple[Settings, MemoryService],
) -> None:
    """Normal mode records the dead grant with an UPDATE; run-scoped mode only raises."""
    settings, memory = signed_in
    before = _fingerprint(settings.paths.google_dir)
    service = _run_scoped(settings, memory, Refresher(ReauthenticationRequired("revoked")))

    with pytest.raises(ReauthenticationRequired):
        service.usable_bundle()

    assert _account_row(memory)["last_error"] is None
    assert _fingerprint(settings.paths.google_dir) == before


def test_signing_in_and_removing_credentials_are_refused_in_run_scoped_mode(
    signed_in: tuple[Settings, MemoryService],
) -> None:
    import asyncio

    settings, memory = signed_in
    before = _fingerprint(settings.paths.google_dir)
    service = _run_scoped(settings, memory, Refresher())

    with pytest.raises(GoogleAuthError, match="signing in is not available"):
        asyncio.run(service.authenticate())
    with pytest.raises(TokenStoreError):
        service._tokens.delete(_ACCOUNT)

    assert _fingerprint(settings.paths.google_dir) == before


def test_signing_out_is_refused_before_the_grant_is_revoked(
    signed_in: tuple[Settings, MemoryService],
) -> None:
    """Revocation is a change to the stored grant at Google; it must not happen first."""
    settings, memory = signed_in
    before = _fingerprint(settings.paths.google_dir)
    row_before = _account_row(memory)
    refresher = Refresher()
    service = _run_scoped(settings, memory, refresher)

    with pytest.raises(GoogleAuthError, match="signing out is not available"):
        service.logout_blocking(_ACCOUNT, revoke=True)

    assert refresher.revokes == 0, "Google was never asked to revoke"
    assert _fingerprint(settings.paths.google_dir) == before
    assert _account_row(memory) == row_before


# =============================================================================================
# The overlay is isolated by store and by account
# =============================================================================================


def _bundle(account_id: str, access_token: str) -> TokenBundle:
    return TokenBundle(
        account_id=account_id, refresh_token="1//0gRefreshTokenValue", access_token=access_token,
        client_id="cid.apps.googleusercontent.com", client_secret="GOCSPX-secret",
        scopes=("openid",), expiry=_LATER + 3600,
    )


def test_a_refresh_for_one_account_is_never_served_for_another(tmp_path: Path) -> None:
    inner = EncryptedFileTokenStore(tmp_path / "google")
    inner.save(_bundle("acct-a", "ya29.a-stored"))
    inner.save(_bundle("acct-b", "ya29.b-stored"))
    store = RunScopedTokenStore(inner)

    store.save(_bundle("acct-a", "ya29.a-refreshed"))

    a, b = store.load("acct-a"), store.load("acct-b")
    assert a is not None and a.access_token == "ya29.a-refreshed"
    assert b is not None and b.access_token == "ya29.b-stored", "b reads its own stored file"
    assert store.load("acct-c") is None
    assert store.held_accounts() == ["acct-a"]


def test_a_refresh_under_one_home_is_never_served_under_another(tmp_path: Path) -> None:
    """Two JARVIS homes in one process -- e.g. an isolated check beside the real one."""
    first = EncryptedFileTokenStore(tmp_path / "home-1" / "google")
    second = EncryptedFileTokenStore(tmp_path / "home-2" / "google")
    first.save(_bundle("acct-a", "ya29.home1-stored"))
    second.save(_bundle("acct-a", "ya29.home2-stored"))

    RunScopedTokenStore(first).save(_bundle("acct-a", "ya29.home1-refreshed"))

    one, two = RunScopedTokenStore(first).load("acct-a"), RunScopedTokenStore(second).load("acct-a")
    assert one is not None and one.access_token == "ya29.home1-refreshed"
    assert two is not None and two.access_token == "ya29.home2-stored"
    assert RunScopedTokenStore(second).held_accounts() == []


def test_an_ordinary_service_in_the_same_process_never_sees_a_held_token(
    signed_in: tuple[Settings, MemoryService],
) -> None:
    settings, memory = signed_in
    _run_scoped(settings, memory, Refresher()).usable_bundle()  # holds _SECOND in memory

    settings.google.persist_refreshed_tokens = True
    ordinary = GoogleAuthService(
        settings, store=memory.store,
        token_store=EncryptedFileTokenStore(settings.paths.google_dir),
        refresher=Refresher(), identity_lookup=UserInfo(), clock=lambda: _NOW,
    )
    assert ordinary.usable_bundle().access_token == _FIRST, "reads the stored file, not memory"


def test_forgetting_drops_every_held_token(tmp_path: Path) -> None:
    inner = EncryptedFileTokenStore(tmp_path / "google")
    inner.save(_bundle("acct-a", "ya29.a-stored"))
    store = RunScopedTokenStore(inner)
    store.save(_bundle("acct-a", "ya29.a-refreshed"))

    RunScopedTokenStore.forget_all()

    held = store.load("acct-a")
    assert held is not None and held.access_token == "ya29.a-stored"
    assert store.held_accounts() == []


def test_no_token_material_reaches_the_log(
    signed_in: tuple[Settings, MemoryService], caplog: pytest.LogCaptureFixture
) -> None:
    settings, memory = signed_in
    caplog.set_level(logging.DEBUG)
    _run_scoped(settings, memory, Refresher()).usable_bundle()

    assert "(in memory only; nothing persisted)" in caplog.text
    for secret in (_FIRST, _SECOND, "1//0gRefreshTokenValue", "GOCSPX-secret"):
        assert secret not in caplog.text


# =============================================================================================
# Ordinary runs are unchanged
# =============================================================================================


def test_the_default_still_persists_a_refresh_and_records_it(
    signed_in: tuple[Settings, MemoryService],
) -> None:
    settings, memory = signed_in
    assert settings.google.persist_refreshed_tokens is True, "the default is to persist"
    before = _fingerprint(settings.paths.google_dir)
    spy = SpyStore(settings.paths.google_dir)
    service = GoogleAuthService(
        settings, store=memory.store, token_store=spy, refresher=Refresher(),
        identity_lookup=UserInfo(), clock=lambda: _LATER,
    )

    service.usable_bundle()

    assert service.run_scoped_tokens is False
    assert spy.saves == 1
    assert _fingerprint(settings.paths.google_dir) != before
    assert _account_row(memory)["last_refresh_at"] is not None
    assert not isinstance(service._tokens, RunScopedTokenStore)


def test_the_mode_is_only_ever_switched_on_explicitly(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("JARVIS_GOOGLE__PERSIST_REFRESHED_TOKENS", raising=False)
    assert Settings(_env_file=None).google.persist_refreshed_tokens is True  # type: ignore[call-arg]
    monkeypatch.setenv("JARVIS_GOOGLE__PERSIST_REFRESHED_TOKENS", "false")
    assert Settings(_env_file=None).google.persist_refreshed_tokens is False  # type: ignore[call-arg]


def test_a_store_that_was_never_wrapped_is_used_as_given(configured: Settings) -> None:
    """The wrap is added once, never twice, and only in run-scoped mode."""
    real = EncryptedFileTokenStore(configured.paths.google_dir)
    assert GoogleAuthService(configured, token_store=real)._tokens is real
    configured.google.persist_refreshed_tokens = False
    wrapped = GoogleAuthService(configured, token_store=real)._tokens
    assert isinstance(wrapped, RunScopedTokenStore) and wrapped.inner is real
    again = GoogleAuthService(configured, token_store=wrapped)._tokens
    assert again is wrapped
