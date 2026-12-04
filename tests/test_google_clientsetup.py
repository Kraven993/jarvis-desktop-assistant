"""Installing the OAuth client, and the two accounts that must not be confused.

    .venv\\Scripts\\python.exe -m pytest tests/test_google_clientsetup.py -q

The setup path handles the one file in this project that is unambiguously a secret at
rest and is nonetheless handled by a command that prints things. So most of what is
asserted here is about what does *not* come out: no secret in any rendered field, no
search outside three named directories, no silent acceptance of a client that cannot
work.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from jarvis.config.settings import Settings, load_settings
from jarvis.google import clientsetup
from jarvis.google.errors import GoogleAuthError
from jarvis.ui import cli as cli_module

SECRET = "GOCSPX-a-secret-nobody-should-see"
CLIENT_ID = "123456789012-abcdefghijklmnop.apps.googleusercontent.com"


def desktop_client(secret: str = SECRET) -> dict[str, object]:
    """What the Cloud console hands you for a "Desktop app" client."""
    return {
        "installed": {
            "client_id": CLIENT_ID,
            "project_id": "jarvis-personal-project",
            "auth_uri": "https://accounts.google.com/o/oauth2/auth",
            "token_uri": "https://oauth2.googleapis.com/token",
            "client_secret": secret,
            "redirect_uris": ["http://localhost"],
        }
    }


@pytest.fixture()
def settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Settings:
    monkeypatch.setenv("JARVIS_HOME", str(tmp_path / "home"))
    loaded = load_settings()
    loaded.ensure_dirs()
    return loaded


def write(path: Path, payload: object) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


# --- validation ------------------------------------------------------------


def test_a_desktop_client_is_accepted(tmp_path: Path) -> None:
    described = clientsetup.describe_file(write(tmp_path / "c.json", desktop_client()))
    assert described.valid
    assert described.client_type == "installed"
    assert described.project_id == "jarvis-personal-project"
    assert described.project_number == "123456789012"
    assert described.has_secret


def test_a_web_client_is_refused_with_the_reason(tmp_path: Path) -> None:
    """The failure it prevents is a redirect_uri_mismatch mid-consent, which reads as
    "sign-in is broken" rather than "you made the wrong kind of client"."""
    payload = {"web": {"client_id": CLIENT_ID, "client_secret": SECRET}}
    described = clientsetup.describe_file(write(tmp_path / "c.json", payload))
    assert not described.valid
    assert "Desktop app" in described.summary()


@pytest.mark.parametrize(
    ("payload", "expected"),
    [
        ({"installed": {"client_secret": SECRET}}, "client_id"),
        ({"installed": {"client_id": CLIENT_ID}}, "client_secret"),
        ({"installed": {"client_id": "nonsense", "client_secret": SECRET}}, "client id"),
        ({"nothing": {}}, "OAuth client download"),
        ([], "JSON object"),
    ],
)
def test_broken_clients_are_refused(payload: object, expected: str, tmp_path: Path) -> None:
    described = clientsetup.describe_file(write(tmp_path / "c.json", payload))
    assert not described.valid
    assert expected in described.summary()


def test_a_file_that_is_not_json_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "c.json"
    path.write_text("not json at all", encoding="utf-8")
    assert "not valid JSON" in clientsetup.describe_file(path).summary()


def test_a_missing_file_is_refused_rather_than_raising(tmp_path: Path) -> None:
    assert not clientsetup.describe_file(tmp_path / "absent.json").valid


# --- secrecy ---------------------------------------------------------------


def test_no_rendered_field_carries_the_secret(tmp_path: Path) -> None:
    """The whole point of the description type: every field on it is printable."""
    described = clientsetup.describe_file(write(tmp_path / "c.json", desktop_client()))
    rendered = " ".join(
        str(value) for value in vars(described).values() if value is not None
    )
    assert SECRET not in rendered
    assert "GOCSPX" not in rendered


def test_the_client_id_is_masked_but_still_identifies_the_project() -> None:
    masked = clientsetup.mask_client_id(CLIENT_ID)
    assert "abcdefghijklmnop" not in masked
    assert "123456789012" in masked  # which project is asking is the useful half


def test_masking_survives_a_client_id_that_is_not_one() -> None:
    assert clientsetup.mask_client_id("") == ""
    assert clientsetup.mask_client_id("garbage") == "***"


# --- discovery -------------------------------------------------------------


def test_discovery_looks_in_exactly_three_places(settings: Settings) -> None:
    """A setup helper that trawled a home directory for things resembling keys would be
    a worse problem than the one it solves."""
    locations = clientsetup.search_locations(settings)
    assert len(locations) == 3
    assert settings.paths.google_dir in locations
    assert settings.paths.home in locations
    assert locations[-1].name == "Downloads"


def test_discovery_finds_a_download_by_googles_own_filename(
    settings: Settings, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    downloads = tmp_path / "Downloads"
    write(
        downloads / "client_secret_123456789012-abc.apps.googleusercontent.com.json",
        desktop_client(),
    )
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    found = clientsetup.discover(settings).found
    assert found is not None and found.parent == downloads


def test_discovery_ignores_files_that_merely_look_secret(
    settings: Settings, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    downloads = tmp_path / "Downloads"
    downloads.mkdir(parents=True)
    (downloads / "my_passwords.json").write_text(json.dumps(desktop_client()), "utf-8")
    (downloads / "secrets.txt").write_text(SECRET, "utf-8")
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    assert clientsetup.discover(settings).found is None


def test_an_installed_client_wins_over_a_fresh_download(
    settings: Settings, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    write(settings.paths.google_dir / clientsetup.INSTALLED_NAME, desktop_client())
    write(
        tmp_path / "Downloads" / "client_secret_9-z.apps.googleusercontent.com.json",
        desktop_client(),
    )
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    found = clientsetup.discover(settings).found
    assert found == settings.paths.google_dir / clientsetup.INSTALLED_NAME


def test_an_invalid_candidate_is_skipped_not_returned(
    settings: Settings, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    downloads = tmp_path / "Downloads"
    write(
        downloads / "client_secret_1-bad.apps.googleusercontent.com.json",
        {"web": {"client_id": CLIENT_ID, "client_secret": SECRET}},
    )
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    discovery = clientsetup.discover(settings)
    assert discovery.found is None
    assert discovery.candidates  # it was seen, and rejected for a reportable reason


# --- installing ------------------------------------------------------------


def test_install_puts_the_credential_where_tools_cannot_reach_it(
    settings: Settings, tmp_path: Path
) -> None:
    """The token directory is the one path the filesystem sandbox denies outright."""
    source = write(tmp_path / "downloaded.json", desktop_client())
    target, described = clientsetup.install(settings, source)
    assert target.parent == settings.paths.google_dir
    assert described.valid
    assert json.loads(target.read_text("utf-8"))["installed"]["client_secret"] == SECRET


def test_the_installed_client_is_denied_by_the_filesystem_sandbox(
    settings: Settings, tmp_path: Path
) -> None:
    from jarvis.tools.fs_sandbox import Sandbox, SandboxError

    target, _ = clientsetup.install(settings, write(tmp_path / "c.json", desktop_client()))
    # Deliberately hostile: point a sandbox root straight at the JARVIS home, which is
    # the configuration in which the denial is the only thing standing in the way.
    sandbox = Sandbox({"home": settings.paths.home}, denied=[settings.paths.google_dir])
    with pytest.raises(SandboxError):
        sandbox.resolve(str(target))


def test_install_refuses_a_client_that_cannot_work(settings: Settings, tmp_path: Path) -> None:
    source = write(tmp_path / "c.json", {"web": {"client_id": CLIENT_ID, "client_secret": "s"}})
    with pytest.raises(GoogleAuthError) as caught:
        clientsetup.install(settings, source)
    assert "Desktop app" in str(caught.value)
    assert not (settings.paths.google_dir / clientsetup.INSTALLED_NAME).exists()


def test_reinstalling_the_already_installed_file_is_a_no_op(
    settings: Settings, tmp_path: Path
) -> None:
    target, _ = clientsetup.install(settings, write(tmp_path / "c.json", desktop_client()))
    again, described = clientsetup.install(settings, target)
    assert again == target
    assert described.valid


# --- .env wiring -----------------------------------------------------------


def test_env_gets_one_line_and_keeps_everything_else(tmp_path: Path) -> None:
    env = tmp_path / ".env"
    env.write_text("# a comment\nGEMINI_API_KEY=abc\n", encoding="utf-8")
    assert clientsetup.point_env_at_client(env)

    text = env.read_text(encoding="utf-8")
    assert "# a comment" in text and "GEMINI_API_KEY=abc" in text
    assert f"{clientsetup.ENV_KEY}={clientsetup.ENV_VALUE}" in text


def test_the_env_line_never_contains_a_secret(tmp_path: Path) -> None:
    """The credential stays in the token directory; .env only says where to look."""
    env = tmp_path / ".env"
    clientsetup.point_env_at_client(env)
    assert SECRET not in env.read_text(encoding="utf-8")
    assert "GOCSPX" not in env.read_text(encoding="utf-8")


def test_wiring_env_twice_changes_nothing_the_second_time(tmp_path: Path) -> None:
    env = tmp_path / ".env"
    assert clientsetup.point_env_at_client(env)
    before = env.read_text(encoding="utf-8")
    assert not clientsetup.point_env_at_client(env)
    assert env.read_text(encoding="utf-8") == before


def test_a_stale_pointer_is_corrected_rather_than_duplicated(tmp_path: Path) -> None:
    env = tmp_path / ".env"
    env.write_text(f"{clientsetup.ENV_KEY}=somewhere/old.json\n", encoding="utf-8")
    assert clientsetup.point_env_at_client(env)
    text = env.read_text(encoding="utf-8")
    assert text.count(clientsetup.ENV_KEY) == 1
    assert "old.json" not in text


def test_an_env_written_by_setup_is_actually_read_back(
    settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """End to end: install, wire, reload settings, and the service is configured.

    This is the assertion that would have caught a correct-looking file written to a
    key nothing reads.
    """
    from jarvis.google.service import GoogleAuthService

    clientsetup.install(settings, write(tmp_path / "c.json", desktop_client()))
    monkeypatch.chdir(tmp_path)
    clientsetup.point_env_at_client(tmp_path / ".env")

    reloaded = load_settings()
    assert GoogleAuthService(reloaded).is_configured()


# --- the command -----------------------------------------------------------


@pytest.fixture()
def runner() -> CliRunner:
    return CliRunner()


def test_setup_reports_the_project_and_never_the_secret(
    settings: Settings, tmp_path: Path, runner: CliRunner, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = write(tmp_path / "downloaded.json", desktop_client())
    monkeypatch.chdir(tmp_path)
    result = runner.invoke(cli_module.app, ["google", "setup", "--from", str(source)])

    assert result.exit_code == 0, result.output
    assert SECRET not in result.output
    assert "GOCSPX" not in result.output
    assert "abcdefghijklmnop" not in result.output  # the client id's random half
    assert "jarvis-personal-project" in result.output


def test_setup_says_which_account_to_sign_in_as(
    settings: Settings, tmp_path: Path, runner: CliRunner, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The project owner and the account being read are routinely different people's
    idea of "my Google account", and getting it wrong fails silently."""
    source = write(tmp_path / "downloaded.json", desktop_client())
    monkeypatch.chdir(tmp_path)
    result = runner.invoke(cli_module.app, ["google", "setup", "--from", str(source)])
    assert "Cloud project" in result.output
    assert "classroom login" in result.output


def test_setup_with_nothing_to_find_explains_where_it_looked(
    settings: Settings, tmp_path: Path, runner: CliRunner, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    monkeypatch.chdir(tmp_path)
    result = runner.invoke(cli_module.app, ["google", "setup"])
    assert result.exit_code == 1
    assert "Desktop app" in result.output
    assert "Looked in" in result.output


def test_setup_check_validates_without_writing_anything(
    settings: Settings, tmp_path: Path, runner: CliRunner, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = write(tmp_path / "downloaded.json", desktop_client())
    monkeypatch.chdir(tmp_path)
    result = runner.invoke(
        cli_module.app, ["google", "setup", "--from", str(source), "--check"]
    )
    assert result.exit_code == 0
    assert not (settings.paths.google_dir / clientsetup.INSTALLED_NAME).exists()
    assert not (tmp_path / ".env").exists()


def test_setup_check_fails_on_a_bad_client(
    settings: Settings, tmp_path: Path, runner: CliRunner, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = write(tmp_path / "c.json", {"web": {"client_id": CLIENT_ID, "client_secret": "s"}})
    monkeypatch.chdir(tmp_path)
    result = runner.invoke(
        cli_module.app, ["google", "setup", "--from", str(source), "--check"]
    )
    assert result.exit_code == 1


def test_setup_on_a_missing_path_is_a_sentence_not_a_traceback(
    settings: Settings, tmp_path: Path, runner: CliRunner
) -> None:
    result = runner.invoke(
        cli_module.app, ["google", "setup", "--from", str(tmp_path / "nope.json")]
    )
    assert result.exit_code == 1
    assert "No file at" in result.output
    assert "Traceback" not in result.output


def test_classroom_login_refuses_before_there_is_a_client(
    settings: Settings, runner: CliRunner
) -> None:
    """Opening a browser for a sign-in that cannot succeed wastes the one step that
    actually needs a human."""
    result = runner.invoke(cli_module.app, ["classroom", "login"])
    assert result.exit_code == 1
    assert "jarvis google setup" in result.output
