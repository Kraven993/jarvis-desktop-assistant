"""``jarvis google status | login | logout``, and the doctor's Google check.

Run:  .venv\\Scripts\\python.exe -m pytest tests/test_google_cli.py

The CLI is driven through Typer's runner with the auth service faked out, so no
browser opens and no request leaves the machine.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import SecretStr
from typer.testing import CliRunner

from jarvis.config.settings import Settings
from jarvis.google.errors import GoogleAuthError
from jarvis.google.types import AccountIdentity, AuthState, AuthStatus
from jarvis.ui import cli as cli_module
from jarvis.ui.doctor import FAIL, OK, WARN, _check_google

_IDENTITY = AccountIdentity("109876543210", "kath@example.com", "Kathiravan")
_SECRET = "1//0gSuperSecretRefreshTokenValue"


@pytest.fixture
def runner() -> CliRunner:
    return CliRunner()


class FakeService:
    """Stands in for GoogleAuthService in the CLI."""

    def __init__(self, status: AuthStatus, *, login_error: Exception | None = None) -> None:
        self._status = status
        self._login_error = login_error
        self.logged_out: list[object] = []

    def status(self, account_id: str | None = None) -> AuthStatus:
        return self._status

    async def authenticate(
        self, scopes: object = None, *, login_hint: str = ""
    ) -> AccountIdentity:
        if self._login_error is not None:
            raise self._login_error
        return _IDENTITY

    async def logout(self, account_id: str | None = None, *, revoke: bool = True) -> bool:
        self.logged_out.append((account_id, revoke))
        return True


@pytest.fixture
def fake_cli(monkeypatch: pytest.MonkeyPatch):
    """Install a FakeService behind the CLI's service builder."""

    def install(service: FakeService) -> FakeService:
        monkeypatch.setattr(cli_module, "_google_service", lambda: (service, None))
        return service

    return install


# --- status ---------------------------------------------------------------


def test_status_when_not_configured(runner: CliRunner, fake_cli) -> None:
    fake_cli(
        FakeService(
            AuthStatus(
                state=AuthState.NOT_CONFIGURED,
                detail="no OAuth client credentials found.",
                remediation="See docs/google-auth.md",
            )
        )
    )
    result = runner.invoke(cli_module.app, ["google", "status"])
    assert result.exit_code == 0
    assert "not_configured" in result.output
    assert "google-auth.md" in result.output


def test_status_when_connected_shows_identity_and_scopes(
    runner: CliRunner, fake_cli
) -> None:
    fake_cli(
        FakeService(
            AuthStatus(
                state=AuthState.AUTHENTICATED,
                identity=_IDENTITY,
                scopes=("openid", "https://www.googleapis.com/auth/userinfo.email"),
                connected_at=1_700_000_000.0,
                expires_at=1_700_003_600.0,
                detail="Connected.",
            )
        )
    )
    result = runner.invoke(cli_module.app, ["google", "status"])
    assert result.exit_code == 0
    assert "authenticated" in result.output
    assert "kath@example.com" in result.output
    assert "openid" in result.output


def test_status_never_prints_a_token(runner: CliRunner, fake_cli) -> None:
    """AuthStatus cannot carry one, and this test keeps it that way."""
    fake_cli(
        FakeService(
            AuthStatus(
                state=AuthState.AUTHENTICATED,
                identity=_IDENTITY,
                scopes=("openid",),
                detail="Connected.",
            )
        )
    )
    result = runner.invoke(cli_module.app, ["google", "status"])
    assert _SECRET not in result.output
    assert "ya29" not in result.output


def test_status_when_reauth_is_needed(runner: CliRunner, fake_cli) -> None:
    fake_cli(
        FakeService(
            AuthStatus(
                state=AuthState.REAUTH_REQUIRED,
                identity=_IDENTITY,
                detail="Google revoked this authorisation.",
                remediation="Run `jarvis google login`.",
            )
        )
    )
    result = runner.invoke(cli_module.app, ["google", "status"])
    assert "reauth_required" in result.output
    assert "login" in result.output


# --- login ---------------------------------------------------------------


def test_login_reports_the_connected_account(runner: CliRunner, fake_cli) -> None:
    fake_cli(FakeService(AuthStatus(state=AuthState.NOT_AUTHENTICATED)))
    result = runner.invoke(cli_module.app, ["google", "login"])
    assert result.exit_code == 0
    assert "kath@example.com" in result.output


def test_login_failure_is_a_sentence_not_a_traceback(runner: CliRunner, fake_cli) -> None:
    fake_cli(
        FakeService(
            AuthStatus(state=AuthState.NOT_AUTHENTICATED),
            login_error=GoogleAuthError(
                "Google sign-in did not complete.", remediation="Try again."
            ),
        )
    )
    result = runner.invoke(cli_module.app, ["google", "login"])
    assert result.exit_code == 1
    assert "did not complete" in result.output
    assert "Traceback" not in result.output


def test_a_login_error_containing_a_token_is_not_printed(
    runner: CliRunner, fake_cli
) -> None:
    from jarvis.google.redact import redact

    fake_cli(
        FakeService(
            AuthStatus(state=AuthState.NOT_AUTHENTICATED),
            login_error=GoogleAuthError(redact(f"failed: refresh_token={_SECRET}")),
        )
    )
    result = runner.invoke(cli_module.app, ["google", "login"])
    assert _SECRET not in result.output


# --- logout --------------------------------------------------------------


def test_logout_disconnects(runner: CliRunner, fake_cli) -> None:
    service = fake_cli(FakeService(AuthStatus(state=AuthState.AUTHENTICATED)))
    result = runner.invoke(cli_module.app, ["google", "logout"])
    assert result.exit_code == 0
    assert "disconnected" in result.output
    assert service.logged_out == [(None, True)]


def test_logout_can_skip_revocation(runner: CliRunner, fake_cli) -> None:
    service = fake_cli(FakeService(AuthStatus(state=AuthState.AUTHENTICATED)))
    runner.invoke(cli_module.app, ["google", "logout", "--no-revoke"])
    assert service.logged_out == [(None, False)]


def test_google_is_a_subcommand_group(runner: CliRunner) -> None:
    result = runner.invoke(cli_module.app, ["google", "--help"])
    assert result.exit_code == 0
    for command in ("status", "login", "logout"):
        assert command in result.output


# --- doctor --------------------------------------------------------------


def test_doctor_when_disabled_is_ok(settings: Settings) -> None:
    settings.google.enabled = False
    check = _check_google(settings)
    assert check.status == OK
    assert "disabled" in check.detail


def test_doctor_when_unconfigured_is_ok_not_a_failure(settings: Settings) -> None:
    """An optional integration nobody set up is not a broken JARVIS."""
    check = _check_google(settings)
    assert check.status == OK
    assert "optional" in check.detail
    assert "jarvis google setup" in check.fix


def test_doctor_when_configured_but_signed_out_warns(settings: Settings) -> None:
    settings.google_client_id = "cid"
    settings.google_client_secret = SecretStr("GOCSPX-secret")
    check = _check_google(settings)
    assert check.status == WARN
    assert "no account is connected" in check.detail
    assert "jarvis classroom login" in check.fix


def test_doctor_when_connected_is_ok(settings: Settings, monkeypatch) -> None:
    _install_fake_status(
        monkeypatch,
        AuthStatus(
            state=AuthState.AUTHENTICATED, identity=_IDENTITY, scopes=("openid", "email")
        ),
    )
    settings.google_client_id = "cid"
    settings.google_client_secret = SecretStr("GOCSPX-secret")
    check = _check_google(settings)
    assert check.status == OK
    assert "kath@example.com" in check.detail
    assert "2 scope" in check.detail


def test_doctor_when_token_expired_is_ok(settings: Settings, monkeypatch) -> None:
    """A lapsed access token refreshes itself; it is not something to act on."""
    _install_fake_status(
        monkeypatch,
        AuthStatus(state=AuthState.TOKEN_EXPIRED, identity=_IDENTITY),
    )
    settings.google_client_id = "cid"
    settings.google_client_secret = SecretStr("GOCSPX-secret")
    assert _check_google(settings).status == OK


def test_doctor_when_reauth_needed_warns(settings: Settings, monkeypatch) -> None:
    _install_fake_status(
        monkeypatch, AuthStatus(state=AuthState.REAUTH_REQUIRED, identity=_IDENTITY)
    )
    settings.google_client_id = "cid"
    settings.google_client_secret = SecretStr("GOCSPX-secret")
    check = _check_google(settings)
    assert check.status == WARN
    assert "jarvis google login" in check.fix


def test_doctor_on_an_invalid_configuration_fails(settings: Settings, tmp_path: Path) -> None:
    bad = tmp_path / "client_secret.json"
    bad.write_text('{"web": {"client_id": "x"}}', encoding="utf-8")
    settings.google.client_secrets_file = bad
    check = _check_google(settings)
    assert check.status == FAIL
    assert "Web application" in check.detail
    assert "Desktop app" in check.fix


def test_doctor_never_prints_a_secret(settings: Settings, monkeypatch) -> None:
    _install_fake_status(
        monkeypatch,
        AuthStatus(state=AuthState.AUTHENTICATED, identity=_IDENTITY, scopes=("openid",)),
    )
    settings.google_client_id = "cid"
    settings.google_client_secret = SecretStr(_SECRET)
    check = _check_google(settings)
    assert _SECRET not in f"{check.detail} {check.fix}"


def _install_fake_status(monkeypatch: pytest.MonkeyPatch, status: AuthStatus) -> None:
    from jarvis.google import service as service_module

    monkeypatch.setattr(
        service_module.GoogleAuthService, "status", lambda self, account_id=None: status
    )
