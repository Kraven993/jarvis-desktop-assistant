"""Installing the OAuth *client* -- the one part of Google setup a human must fetch.

There is a hard boundary here worth naming, because it is the reason this module is
small and the setup instructions are short. Google exposes no API for creating an
OAuth 2.0 client of type **Desktop app**: their programmatic client-creation API
covers Identity-Aware Proxy clients only, and explicitly does not operate on clients
made in the Cloud console. So the download is genuinely manual. *Everything after the
download is not*, and that is what this module automates.

Two things it deliberately does **not** do:

* **It never prints a client secret**, not even partially. :func:`describe` reports the
  shape of a credential -- type, project, whether the pieces are present -- and the
  client id only ever appears masked. A setup command that echoed the secret would
  undo the point of having a token store.
* **It never searches for secrets at large.** :func:`discover` looks in exactly three
  places: the directory JARVIS already keeps credentials in, the JARVIS home, and the
  browser's download folder matched against Google's own literal filename pattern
  (``client_secret_*.apps.googleusercontent.com.json``). Anything else is the user's
  business, and a tool that trawled a home directory for things that look like keys
  would be a worse problem than the one it solved.

Installed credentials land in ``~/.jarvis/google/`` -- the same directory as the token
store, which :class:`jarvis.tools.fs_sandbox.Sandbox` refuses to resolve, so no
``read_file`` the model can propose will ever reach one.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import stat
from dataclasses import dataclass, field
from pathlib import Path

from jarvis.config.settings import Settings
from jarvis.google.errors import GoogleAuthError

log = logging.getLogger("jarvis.google.clientsetup")

#: What the Cloud console names the file it hands you. Matched literally rather than
#: with a loose "*secret*" glob, so a download folder is inspected for one known
#: artefact and nothing else.
DOWNLOAD_PATTERN = "client_secret_*.apps.googleusercontent.com.json"

#: Where an imported credential is kept. Beside the tokens, inside the directory the
#: filesystem sandbox denies outright.
INSTALLED_NAME = "client_secret.json"

#: The settings key that points at it, written into ``.env`` on import. Relative to the
#: JARVIS home, which is how ``GoogleSettings.client_secrets_file`` resolves it.
ENV_KEY = "JARVIS_GOOGLE__CLIENT_SECRETS_FILE"
ENV_VALUE = "google/client_secret.json"


@dataclass(frozen=True)
class ClientDescription:
    """What a client-secret file is, said without saying what it contains.

    ``problems`` being empty is the whole test: a credential with no problems is one
    ``InstalledAppFlow.from_client_config`` will accept and Google will honour for a
    loopback redirect.
    """

    path: Path | None
    client_type: str = ""
    project_number: str = ""
    project_id: str = ""
    masked_client_id: str = ""
    has_secret: bool = False
    problems: tuple[str, ...] = ()

    @property
    def valid(self) -> bool:
        return not self.problems

    def summary(self) -> str:
        """One line, safe to print anywhere."""
        if not self.valid:
            return "; ".join(self.problems)
        where = f"project {self.project_id or self.project_number or '(unknown)'}"
        return f"Desktop app client, {where}"


# --- reading ---------------------------------------------------------------


def describe_payload(payload: object, path: Path | None = None) -> ClientDescription:
    """Validate a parsed client-secret document. Never raises, never echoes a secret.

    The console offers several client types and only one of them works here. A "Web
    application" client rejects the loopback redirect with ``redirect_uri_mismatch``
    at consent time -- a failure that reads as "sign-in is broken" rather than "wrong
    client type", which is precisely the kind of confusion worth catching early.
    """
    if not isinstance(payload, dict):
        return ClientDescription(path=path, problems=("the file is not a JSON object.",))

    if "installed" in payload:
        section = payload.get("installed")
        client_type = "installed"
    elif "web" in payload:
        section = payload.get("web")
        client_type = "web"
    else:
        return ClientDescription(
            path=path,
            problems=(
                "the file has neither an 'installed' nor a 'web' section, so it is not "
                "an OAuth client download.",
            ),
        )

    if not isinstance(section, dict):
        return ClientDescription(
            path=path, client_type=client_type, problems=("the client section is malformed.",)
        )

    problems: list[str] = []
    if client_type != "installed":
        problems.append(
            "this is a 'Web application' client; a desktop loopback sign-in needs one "
            "created with application type 'Desktop app'."
        )

    client_id = str(section.get("client_id") or "").strip()
    secret = str(section.get("client_secret") or "").strip()
    if not client_id:
        problems.append("there is no client_id in the file.")
    elif not client_id.endswith(".apps.googleusercontent.com"):
        problems.append("the client_id is not a Google OAuth client id.")
    if not secret:
        problems.append("there is no client_secret in the file.")

    return ClientDescription(
        path=path,
        client_type=client_type,
        project_number=project_number_of(client_id),
        project_id=str(section.get("project_id") or "").strip(),
        masked_client_id=mask_client_id(client_id),
        has_secret=bool(secret),
        problems=tuple(problems),
    )


def describe_file(path: Path) -> ClientDescription:
    """Read and validate a client-secret file from disk."""
    try:
        raw = path.read_text(encoding="utf-8-sig")
    except OSError as exc:
        return ClientDescription(path=path, problems=(f"the file could not be read: {exc}",))
    try:
        payload = json.loads(raw)
    except ValueError:
        return ClientDescription(path=path, problems=("the file is not valid JSON.",))
    return describe_payload(payload, path)


def project_number_of(client_id: str) -> str:
    """The Cloud project number, which is the numeric prefix of every client id.

    Not a secret -- it is visible in the consent URL and on the consent screen itself.
    It is the one field that says *which Cloud project* is asking, which is exactly the
    distinction to draw when the project owner and the signing-in account differ.
    """
    head = client_id.split("-", 1)[0]
    return head if head.isdigit() else ""


def mask_client_id(client_id: str) -> str:
    """A client id with its random half hidden.

    The id is not strictly a secret, but printing it in full invites pasting it into
    places it does not belong. The project number and the shape are what a human needs
    to confirm they are looking at the right client.
    """
    if not client_id:
        return ""
    number = project_number_of(client_id)
    if not number:
        return "***"
    return f"{number}-….apps.googleusercontent.com"


# --- finding ---------------------------------------------------------------


@dataclass(frozen=True)
class Discovery:
    """Where a credential was looked for and what turned up."""

    found: Path | None
    searched: tuple[Path, ...] = ()
    candidates: tuple[Path, ...] = field(default=())


def search_locations(settings: Settings) -> tuple[Path, ...]:
    """The only directories :func:`discover` will look in. Deliberately three."""
    home = settings.paths.home
    return (
        settings.paths.google_dir,
        home,
        Path.home() / "Downloads",
    )


def discover(settings: Settings) -> Discovery:
    """Look for a downloaded OAuth client in the three places it is ever put.

    Ordered by intent: an already-installed credential wins over one sitting in the
    JARVIS home, which wins over a fresh download. Within a directory the newest file
    wins, because re-downloading is how a person replaces a client they rotated.
    """
    searched: list[Path] = []
    candidates: list[Path] = []
    for directory in search_locations(settings):
        searched.append(directory)
        try:
            if not directory.is_dir():
                continue
            here = sorted(
                (
                    *directory.glob(INSTALLED_NAME),
                    *directory.glob(DOWNLOAD_PATTERN),
                ),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
        except OSError:
            continue
        candidates.extend(dict.fromkeys(here))

    for candidate in candidates:
        if describe_file(candidate).valid:
            return Discovery(
                found=candidate, searched=tuple(searched), candidates=tuple(candidates)
            )
    return Discovery(found=None, searched=tuple(searched), candidates=tuple(candidates))


# --- installing ------------------------------------------------------------


def install(settings: Settings, source: Path) -> tuple[Path, ClientDescription]:
    """Copy a validated client into the token directory and lock it down.

    Refuses an invalid file rather than storing it: a credential that cannot work
    should fail here, at a moment a human is watching, and not four steps later in the
    middle of a browser redirect.
    """
    description = describe_file(source)
    if not description.valid:
        raise GoogleAuthError(
            f"that file is not a usable OAuth client: {description.summary()}",
            remediation=(
                "Download the JSON for an OAuth client of type 'Desktop app' from "
                "console.cloud.google.com > APIs & Services > Credentials."
            ),
        )

    target_dir = settings.paths.google_dir
    target = target_dir / INSTALLED_NAME
    try:
        target_dir.mkdir(parents=True, exist_ok=True)
        # Importing the already-installed file is a no-op, not a copy onto itself.
        if not (target.exists() and source.resolve() == target.resolve()):
            target.write_bytes(source.read_bytes())
        _restrict(target)
    except OSError as exc:
        raise GoogleAuthError(
            f"the OAuth client could not be stored at {target}: {exc}",
            remediation="Check the directory is writable, or set JARVIS_HOME elsewhere.",
        ) from None

    log.info("installed a Google OAuth client for project %s", description.project_number)
    return target, describe_file(target)


def _restrict(path: Path) -> None:
    """Owner-only permissions, best effort.

    On Windows this sets the read-only-ish POSIX bits Python emulates, which is not an
    ACL and does not pretend to be one; the real protection is DPAPI on the tokens and
    the sandbox denial on the directory. On a POSIX machine it is a genuine 0600.
    """
    with contextlib.suppress(OSError):  # filesystem dependent; not worth failing over
        os.chmod(path, stat.S_IRUSR | stat.S_IWUSR)


# --- wiring it into .env ---------------------------------------------------


def env_line_present(env_path: Path) -> bool:
    """Whether ``.env`` already points at the installed credential."""
    try:
        text = env_path.read_text(encoding="utf-8-sig")
    except OSError:
        return False
    return any(
        line.strip().startswith(f"{ENV_KEY}=") and line.strip().endswith(ENV_VALUE)
        for line in text.splitlines()
    )


def point_env_at_client(env_path: Path) -> bool:
    """Add (or correct) the one ``.env`` line that finds the installed credential.

    Rewrites only lines beginning with :data:`ENV_KEY`; everything else in the file is
    copied through byte for byte, including comments and the user's own ordering. A
    setup command that reformatted someone's ``.env`` would be a poor trade for saving
    them one line of typing.

    Returns whether the file changed.
    """
    if env_line_present(env_path):
        return False

    desired = f"{ENV_KEY}={ENV_VALUE}"
    try:
        existing = env_path.read_text(encoding="utf-8-sig") if env_path.exists() else ""
    except OSError as exc:
        raise GoogleAuthError(
            f"{env_path} could not be read: {exc}",
            remediation=f"Add this line to it by hand:  {desired}",
        ) from None

    lines = existing.splitlines()
    replaced = False
    for index, line in enumerate(lines):
        if line.strip().startswith(f"{ENV_KEY}="):
            lines[index] = desired
            replaced = True
    if not replaced:
        if lines and lines[-1].strip():
            lines.append("")
        lines.append("# Written by `jarvis google setup`. The credential itself lives in")
        lines.append("# ~/.jarvis/google/, never here and never in the repository.")
        lines.append(desired)

    try:
        env_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    except OSError as exc:
        raise GoogleAuthError(
            f"{env_path} could not be written: {exc}",
            remediation=f"Add this line to it by hand:  {desired}",
        ) from None
    return True
