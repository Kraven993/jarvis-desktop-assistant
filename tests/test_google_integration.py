"""The whole path, with the real store and the real database.

Run:  .venv\\Scripts\\python.exe -m pytest tests/test_google_integration.py

login -> encrypted token store -> SQLite metadata -> refresh -> authenticated
credentials -> identity -> status, and again after a "restart". Only the browser
consent step and the identity HTTP call are faked; everything else is production code.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import SecretStr

from jarvis.config.settings import Settings
from jarvis.google.service import GoogleAuthService
from jarvis.google.tokenstore import EncryptedFileTokenStore
from jarvis.google.types import IDENTITY_SCOPES, AccountIdentity, AuthState, TokenBundle
from jarvis.memory.service import MemoryService

_NOW = 1_700_000_000.0
_IDENTITY = AccountIdentity("109876543210", "kath@example.com", "Kathiravan")
_REFRESH = "1//0gIntegrationRefreshTokenValue"


class ConsentFlow:
    """What a completed browser consent hands back."""

    def authorize(self, scopes: tuple[str, ...]) -> TokenBundle:
        return TokenBundle(
            account_id="",
            refresh_token=_REFRESH,
            access_token="ya29.first-access-token",
            client_id="cid.apps.googleusercontent.com",
            client_secret="GOCSPX-secret",
            scopes=scopes,
            expiry=_NOW + 3600,
        )


class UserInfo:
    def identify(self, bundle: TokenBundle) -> AccountIdentity:
        return _IDENTITY


class Refresher:
    def __init__(self) -> None:
        self.calls = 0

    def refresh(self, bundle: TokenBundle) -> TokenBundle:
        self.calls += 1
        return TokenBundle(
            account_id=bundle.account_id,
            refresh_token=None,
            access_token="ya29.second-access-token",
            client_id=bundle.client_id,
            client_secret=bundle.client_secret,
            scopes=bundle.scopes,
            # An hour from the moment of refresh, as Google actually grants.
            expiry=_NOW + 10_800,
        )

    def revoke(self, bundle: TokenBundle) -> bool:
        return True


@pytest.fixture
def configured(settings: Settings) -> Settings:
    settings.ensure_dirs()
    settings.google_client_id = "cid.apps.googleusercontent.com"
    settings.google_client_secret = SecretStr("GOCSPX-secret")
    return settings


def _build(settings: Settings, memory: MemoryService, refresher: Refresher, now: float):
    return GoogleAuthService(
        settings,
        store=memory.store,
        token_store=EncryptedFileTokenStore(settings.paths.google_dir),
        flow=ConsentFlow(),
        refresher=refresher,
        identity_lookup=UserInfo(),
        clock=lambda: now,
    )


async def test_the_full_path_end_to_end(configured: Settings) -> None:
    memory = MemoryService.open(configured.paths.db_path, settings=configured)
    refresher = Refresher()
    service = _build(configured, memory, refresher, _NOW)

    # 1. Sign in.
    assert service.status().state is AuthState.NOT_AUTHENTICATED
    identity = await service.authenticate()
    assert identity == _IDENTITY

    # 2. The credential is on disk, encrypted, outside the database.
    token_file = configured.paths.google_dir / "109876543210.token"
    assert token_file.exists()
    assert _REFRESH.encode() not in token_file.read_bytes()

    # 3. The database has the metadata and none of the secret.
    rows = memory.store.query("SELECT * FROM google_accounts")
    assert len(rows) == 1 and rows[0]["email"] == "kath@example.com"
    assert _REFRESH not in str(dict(rows[0]))

    # 4. Status reports it.
    status = service.status()
    assert status.state is AuthState.AUTHENTICATED
    assert status.identity == _IDENTITY
    assert status.scopes == tuple(sorted(IDENTITY_SCOPES))

    # 5. Usable credentials, without a refresh while the token is fresh.
    creds = await service.credentials_for()
    assert creds.token == "ya29.first-access-token"
    assert refresher.calls == 0
    memory.close()


async def test_credentials_survive_a_restart(configured: Settings) -> None:
    """A new process, a new database connection, a new service -- same account."""
    first_memory = MemoryService.open(configured.paths.db_path, settings=configured)
    await _build(configured, first_memory, Refresher(), _NOW).authenticate()
    first_memory.close()

    second_memory = MemoryService.open(configured.paths.db_path, settings=configured)
    refresher = Refresher()
    reborn = _build(configured, second_memory, refresher, _NOW)

    status = reborn.status()
    assert status.state is AuthState.AUTHENTICATED
    assert status.identity is not None and status.identity.email == "kath@example.com"

    creds = await reborn.credentials_for()
    assert creds.refresh_token == _REFRESH
    second_memory.close()


async def test_a_restart_after_expiry_refreshes_and_persists(configured: Settings) -> None:
    memory = MemoryService.open(configured.paths.db_path, settings=configured)
    await _build(configured, memory, Refresher(), _NOW).authenticate()

    refresher = Refresher()
    later = _build(configured, memory, refresher, _NOW + 7200)
    creds = await later.credentials_for()

    assert refresher.calls == 1
    assert creds.token == "ya29.second-access-token"
    # The refreshed token replaced the old one on disk...
    assert later.status().state is AuthState.AUTHENTICATED
    # ...and the refresh token was carried forward, not lost.
    assert creds.refresh_token == _REFRESH
    memory.close()


async def test_credentials_for_returns_a_real_google_credentials_object(
    configured: Settings,
) -> None:
    """What a Phase 3B service adapter would actually be handed."""
    from google.oauth2.credentials import Credentials

    memory = MemoryService.open(configured.paths.db_path, settings=configured)
    service = _build(configured, memory, Refresher(), _NOW)
    await service.authenticate()

    creds = await service.credentials_for()
    assert isinstance(creds, Credentials)
    assert set(creds.scopes or ()) >= set(IDENTITY_SCOPES)
    memory.close()


async def test_logout_then_status_is_a_clean_round_trip(configured: Settings) -> None:
    memory = MemoryService.open(configured.paths.db_path, settings=configured)
    service = _build(configured, memory, Refresher(), _NOW)
    await service.authenticate()

    assert await service.logout() is True

    assert not (configured.paths.google_dir / "109876543210.token").exists()
    assert memory.store.query("SELECT * FROM google_accounts") == []
    assert service.status().state is AuthState.NOT_AUTHENTICATED
    memory.close()


async def test_signing_in_twice_updates_rather_than_duplicates(configured: Settings) -> None:
    memory = MemoryService.open(configured.paths.db_path, settings=configured)
    service = _build(configured, memory, Refresher(), _NOW)

    await service.authenticate()
    await service.authenticate()

    assert len(memory.store.query("SELECT * FROM google_accounts")) == 1
    assert len(list(configured.paths.google_dir.glob("*.token"))) == 1
    memory.close()


def test_the_token_directory_is_under_jarvis_home_not_the_repo(configured: Settings) -> None:
    google_dir = configured.paths.google_dir
    assert google_dir.parent == configured.paths.home
    repo_root = Path(__file__).resolve().parents[1]
    assert repo_root not in google_dir.parents


async def test_the_agent_never_receives_a_credential(configured: Settings) -> None:
    """A full turn runs with Google connected and nothing token-shaped reaches the LLM."""
    from jarvis.core.agent.context import ContextBuilder
    from jarvis.core.agent.loop import AgentLoop
    from jarvis.core.audit.log import AuditLog
    from jarvis.memory.working import WorkingMemory
    from jarvis.providers.llm.protocol import LLMResponse
    from jarvis.providers.llm.scripted import ScriptedLLM
    from jarvis.tools.builtin import builtin_tools
    from jarvis.tools.registry import ToolRegistry
    from tests.conftest import make_executor

    memory = MemoryService.open(configured.paths.db_path, settings=configured)
    await _build(configured, memory, Refresher(), _NOW).authenticate()

    registry = ToolRegistry()
    registry.register_all(builtin_tools())
    audit = AuditLog(store=memory.store, jsonl_path=None)
    llm = ScriptedLLM([LLMResponse(text="Good evening.")])
    agent = AgentLoop(
        llm=llm,
        registry=registry,
        executor=make_executor(registry, audit, configured, answers=[]),
        context_builder=ContextBuilder(WorkingMemory(3000)),
        settings=configured,
        memory=memory,
    )

    await agent.run("what do you know about my google account?", "s1")

    everything_sent = " ".join(m.content or "" for m in llm.calls[0])
    assert _REFRESH not in everything_sent
    assert "ya29" not in everything_sent
    assert "GOCSPX" not in everything_sent
    memory.close()
