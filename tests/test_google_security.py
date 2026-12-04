"""The security properties, asserted rather than assumed.

Run:  .venv\\Scripts\\python.exe -m pytest tests/test_google_security.py

A credential must not reach: a log line, an exception message, the LLM's context, the
memory store, or a tool result. Each of those is a separate path and each gets its own
test, because "we are careful" is not a control.
"""

from __future__ import annotations

import logging
from dataclasses import replace
from pathlib import Path

import pytest
from pydantic import SecretStr

from jarvis.config.settings import Settings
from jarvis.google.errors import GoogleAuthError
from jarvis.google.identity import identity_from_userinfo
from jarvis.google.redact import SECRET_FILTER, SecretRedactingFilter, redact
from jarvis.google.service import GoogleAuthService
from jarvis.google.tokenstore import InMemoryTokenStore
from jarvis.google.types import AccountIdentity, AuthState, TokenBundle
from jarvis.memory.store import MemoryStore

_REFRESH = "1//0gSuperSecretRefreshTokenValue"
_ACCESS = "ya29.a0SuperSecretAccessTokenValue"
_CLIENT_SECRET = "GOCSPX-supersecretclientvalue"


def _bundle() -> TokenBundle:
    return TokenBundle(
        account_id="42",
        refresh_token=_REFRESH,
        access_token=_ACCESS,
        client_id="cid.apps.googleusercontent.com",
        client_secret=_CLIENT_SECRET,
        scopes=("openid",),
        expiry=1_700_000_000.0,
    )


# --- pattern redaction ---------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        f"refresh_token={_REFRESH}&grant_type=refresh_token",
        f'{{"access_token": "{_ACCESS}", "expires_in": 3599}}',
        f"POST https://oauth2.googleapis.com/token?client_secret={_CLIENT_SECRET}",
        f"here is a bare token {_ACCESS} in prose",
        f"and a bare refresh {_REFRESH} too",
    ],
)
def test_credential_shapes_are_scrubbed(text: str) -> None:
    scrubbed = redact(text)
    assert _REFRESH not in scrubbed
    assert _ACCESS not in scrubbed
    assert _CLIENT_SECRET not in scrubbed
    assert "[redacted]" in scrubbed


def test_redaction_leaves_ordinary_text_alone() -> None:
    message = "could not reach accounts.google.com: connection timed out"
    assert redact(message) == message


def test_redact_accepts_any_object() -> None:
    assert "[redacted]" in redact(RuntimeError(f"boom access_token={_ACCESS}"))


# --- the logging filter --------------------------------------------------


def test_a_registered_secret_never_reaches_a_log_record() -> None:
    """The net under the tightrope: a shape the patterns do not know."""
    weird = "an-unusual-credential-shape-12345"
    log_filter = SecretRedactingFilter()
    log_filter.add_secret(weird)

    record = logging.LogRecord(
        "jarvis.test", logging.INFO, __file__, 1, "token was %s", (weird,), None
    )
    log_filter.filter(record)
    assert weird not in record.getMessage()
    assert "[redacted]" in record.getMessage()


def test_the_filter_scrubs_the_message_itself() -> None:
    log_filter = SecretRedactingFilter()
    log_filter.add_secret(_REFRESH)
    record = logging.LogRecord(
        "jarvis.test", logging.INFO, __file__, 1, f"got {_REFRESH}", None, None
    )
    log_filter.filter(record)
    assert _REFRESH not in record.getMessage()


def test_the_filter_preserves_argument_types() -> None:
    """A regression guard: stringifying every arg breaks `log.info("...%d", n)`.

    The first version of this filter did exactly that and turned an existing
    "schema migrated to version %d" line into a TypeError at runtime.
    """
    log_filter = SecretRedactingFilter()
    log_filter.add_secret(_REFRESH)

    record = logging.LogRecord(
        "jarvis.test", logging.INFO, __file__, 1, "version %d of %s", (3, "x"), None
    )
    log_filter.filter(record)
    assert record.args == (3, "x")
    assert record.getMessage() == "version 3 of x"


def test_the_filter_still_scrubs_a_string_argument() -> None:
    log_filter = SecretRedactingFilter()
    log_filter.add_secret(_REFRESH)
    record = logging.LogRecord(
        "jarvis.test", logging.INFO, __file__, 1, "got %s (%d)", (_REFRESH, 1), None
    )
    log_filter.filter(record)
    assert _REFRESH not in record.getMessage()
    assert record.getMessage().endswith("(1)")


def test_short_values_are_not_registered() -> None:
    """Registering "abc" would blank the letters out of every log line in the process."""
    log_filter = SecretRedactingFilter()
    log_filter.add_secret("abc")
    record = logging.LogRecord(
        "jarvis.test", logging.INFO, __file__, 1, "abc is fine here", None, None
    )
    log_filter.filter(record)
    assert record.getMessage() == "abc is fine here"


def test_forgetting_a_secret_stops_scrubbing_it() -> None:
    log_filter = SecretRedactingFilter()
    log_filter.add_secret(_REFRESH)
    log_filter.forget(_REFRESH)
    record = logging.LogRecord("jarvis.test", logging.INFO, __file__, 1, "x", None, None)
    assert log_filter.filter(record) is True


def test_the_filter_is_installed_on_the_real_handlers(tmp_path: Path) -> None:
    from jarvis.runtime.logging import configure_logging, reset_logging

    reset_logging()
    try:
        configure_logging("INFO", tmp_path / "logs")
        root = logging.getLogger("jarvis")
        assert root.handlers
        for handler in root.handlers:
            assert SECRET_FILTER in handler.filters, f"{handler} is missing the filter"
    finally:
        reset_logging()


# --- nothing leaks through the objects we hand around -------------------


def test_the_token_bundle_repr_hides_everything() -> None:
    text = f"{_bundle()!r} {_bundle()!s}"
    assert _REFRESH not in text
    assert _ACCESS not in text
    assert _CLIENT_SECRET not in text
    assert "redacted" in text


def test_auth_status_carries_no_credential(settings: Settings) -> None:
    """Everything `google status` and the doctor print comes from AuthStatus."""
    settings.google_client_id = "cid"
    settings.google_client_secret = SecretStr(_CLIENT_SECRET)
    store = MemoryStore(":memory:")
    tokens = InMemoryTokenStore()
    tokens.save(_bundle())

    service = GoogleAuthService(
        settings,
        store=store,
        token_store=tokens,
        identity_lookup=_FixedIdentity(),
        clock=lambda: 1_600_000_000.0,
    )
    status = service.status("42")
    blob = repr(status)
    assert _REFRESH not in blob
    assert _ACCESS not in blob
    assert _CLIENT_SECRET not in blob
    assert status.state is AuthState.AUTHENTICATED


def test_an_oauth_exception_is_sanitised_before_it_escapes(settings: Settings) -> None:
    """OAuth libraries raise with the whole token response attached."""
    from jarvis.google.flow import InstalledAppAuthorizationFlow

    leaky = RuntimeError(
        f'(invalid_grant) {{"refresh_token": "{_REFRESH}", "access_token": "{_ACCESS}"}}'
    )

    class Exploding:
        @staticmethod
        def from_client_config(*args: object, **kwargs: object) -> object:
            raise leaky

    flow = InstalledAppAuthorizationFlow({"installed": {}})
    import jarvis.google.flow as flow_module

    original = flow_module._require_oauthlib
    flow_module._require_oauthlib = lambda: Exploding  # type: ignore[assignment]
    try:
        with pytest.raises(GoogleAuthError) as caught:
            flow.authorize(("openid",))
    finally:
        flow_module._require_oauthlib = original  # type: ignore[assignment]

    message = str(caught.value)
    assert _REFRESH not in message
    assert _ACCESS not in message
    assert "[redacted]" in message


def test_a_failed_refresh_message_carries_no_token() -> None:
    from jarvis.google.flow import GoogleTokenRefresher

    refresher = GoogleTokenRefresher()
    bundle = _bundle()

    import jarvis.google.flow as flow_module

    original = flow_module.credentials_from_bundle

    class Boom:
        def refresh(self, request: object) -> None:
            raise RuntimeError(f"server said: refresh_token={_REFRESH}")

    flow_module.credentials_from_bundle = lambda b: Boom()  # type: ignore[assignment]
    try:
        with pytest.raises(GoogleAuthError) as caught:
            refresher.refresh(bundle)
    finally:
        flow_module.credentials_from_bundle = original  # type: ignore[assignment]

    assert _REFRESH not in str(caught.value)


# --- credentials never enter the model's world --------------------------


def test_no_google_tool_is_registered() -> None:
    """Phase 3A deliberately exposes no OAuth operation to the LLM."""
    from jarvis.tools.builtin import builtin_tools

    names = {tool.name for tool in builtin_tools()}
    for forbidden in ("google_login", "google_logout", "google_auth", "google_token"):
        assert forbidden not in names
    assert not any("oauth" in name or "credential" in name for name in names)


def test_no_tool_can_read_the_token_directory(settings: Settings, tmp_path: Path) -> None:
    """The filesystem sandbox must not hand ~/.jarvis/google to a read_file call."""
    from jarvis.tools.fs_sandbox import Sandbox, SandboxError

    settings.filesystem.roots = {"docs": tmp_path}
    settings.filesystem.include_project_root = False
    sandbox = Sandbox.from_settings(settings)

    with pytest.raises(SandboxError):
        sandbox.resolve(str(settings.paths.google_dir / "42.token"))


def test_no_tool_can_read_the_dotenv_file(settings: Settings) -> None:
    """``.env`` holds the Gemini key, and ``include_project_root`` -- which is on by
    default -- puts the repository inside the sandbox. Without a denial, "read .env" is
    an ordinary tool call that hands the model a live credential."""
    from pathlib import Path

    from jarvis.tools.fs_sandbox import Sandbox, SandboxError

    settings.filesystem.include_project_root = True
    sandbox = Sandbox.from_settings(settings)
    project_root = Path(__file__).resolve().parents[1]

    with pytest.raises(SandboxError):
        sandbox.resolve(str(project_root / ".env"))
    # The repository itself stays readable: reading the source is why it is a root.
    assert sandbox.resolve(str(project_root / "pyproject.toml")) is not None


def test_the_default_sandbox_does_not_expose_the_jarvis_home(settings: Settings) -> None:
    """With stock settings, ~/.jarvis (and so the token store) is not a permitted root."""
    from jarvis.tools.fs_sandbox import Sandbox

    labels = Sandbox.from_settings(settings).labels
    roots = [Sandbox.from_settings(settings).root_for(label) for label in labels]
    home = settings.paths.home.resolve()
    for root in roots:
        assert root is not None
        assert home != root and home not in root.parents


def test_a_token_never_enters_memory(settings: Settings) -> None:
    """Credentials must not be reachable through the memory the model can query."""
    from jarvis.memory.service import MemoryService

    memory = MemoryService(MemoryStore(":memory:"), settings=settings)
    tokens = InMemoryTokenStore()
    settings.google_client_id = "cid"
    settings.google_client_secret = SecretStr(_CLIENT_SECRET)
    service = GoogleAuthService(
        settings,
        store=memory.store,
        token_store=tokens,
        flow=_FixedFlow(),
        refresher=_NoopRefresher(),
        identity_lookup=_FixedIdentity(),
        clock=lambda: 1_600_000_000.0,
    )
    service.authenticate_blocking()

    assert memory.list_memories() == []
    assert memory.all_facts() == []
    assert memory.recall("google token refresh access") == []
    # And nothing token-shaped anywhere in the database the model can reach.
    for table in ("memories", "turns", "facts", "audit"):
        rows = memory.store.query(f"SELECT * FROM {table}")
        blob = " ".join(str(dict(row)) for row in rows)
        assert _REFRESH not in blob and _ACCESS not in blob


def test_identity_keeps_only_the_minimum(settings: Settings) -> None:
    """Google returns far more than JARVIS has any use for."""
    identity = identity_from_userinfo(
        {
            "sub": "42",
            "email": "kath@example.com",
            "name": "Kathiravan",
            "picture": "https://lh3.googleusercontent.com/a/secret-photo",
            "locale": "en-GB",
            "hd": "school.edu",
            "given_name": "Kath",
            "family_name": "M",
        }
    )
    # `hd` is kept deliberately -- it is the only reliable "this account is
    # administered by an organisation" signal, and it changes how a refusal is
    # explained. The picture URL, locale and name split are not kept.
    assert identity == AccountIdentity(
        "42", "kath@example.com", "Kathiravan", hosted_domain="school.edu"
    )
    assert identity.is_workspace
    assert "picture" not in repr(identity)
    assert "googleusercontent.com/a/secret-photo" not in repr(identity)
    assert "en-GB" not in repr(identity)


def test_identity_without_a_subject_is_refused() -> None:
    with pytest.raises(GoogleAuthError):
        identity_from_userinfo({"email": "someone@example.com"})


def test_identity_tolerates_withheld_fields() -> None:
    identity = identity_from_userinfo({"sub": "42"})
    assert identity.account_id == "42"
    assert identity.email is None
    assert identity.label() == "42"


# --- doubles -------------------------------------------------------------


class _FixedIdentity:
    def identify(self, bundle: TokenBundle) -> AccountIdentity:
        return AccountIdentity("42", "kath@example.com", "Kathiravan")


class _FixedFlow:
    def authorize(self, scopes: tuple[str, ...]) -> TokenBundle:
        # Echoes the requested scopes, as Google does when every checkbox is ticked.
        # A double that returned a fixed narrower set would now trip the partial-grant
        # check, and would be modelling a consent screen nobody agreed to.
        return replace(_bundle(), scopes=scopes)


class _NoopRefresher:
    def refresh(self, bundle: TokenBundle) -> TokenBundle:
        return bundle

    def revoke(self, bundle: TokenBundle) -> bool:
        return True
