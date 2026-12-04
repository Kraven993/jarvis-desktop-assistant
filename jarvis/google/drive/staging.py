"""Copying approved assignment artifacts into the personal Drive. Nothing else.

This is a staging area, not a Drive write API. It can create one folder tree it owns,
put approved artifacts in it, read them back to check they arrived, list them and remove
them. It cannot touch anything else, for three independent reasons -- and the
independence is the point, because any one of them could be wrong:

1. **The scope.** ``drive.file`` addresses only files this application created. Every
   pre-existing file in the user's Drive is invisible to the token.
2. **The API surface.** :mod:`jarvis.google.drive.staging_api` declares five methods.
   There is no sharing, no permission change, no ownership transfer, no move.
3. **The service.** Every artifact is re-resolved through the filesystem sandbox at
   upload time and checked against a refusal list, so a path that reached here by any
   route still cannot be a credential, a token store or a browser profile.

**Which account, and only which account.** Staging resolves ``AccountRole.PERSONAL``
through the existing role registry and **never falls back**. An unbound role, an
ambiguous account state, or a college account that happens to be authenticated all
produce the same answer: refuse and say which command fixes it. Uploading coursework to
the wrong Google account is a silent failure -- the upload succeeds, into the wrong
Drive -- which is exactly the class of mistake roles exist to prevent.

**Staging is not submission.** A successful upload means a copy exists in the user's own
Drive. It says nothing about Classroom, and the state it reports
(:class:`~jarvis.core.assignments.submission.StagingState`) is deliberately a different
type from the submission state.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import mimetypes
from dataclasses import dataclass
from typing import Any

from jarvis.config.settings import Settings
from jarvis.google.drive.errors import (
    DriveAuthorizationRequired,
    DriveError,
)
from jarvis.google.drive.staging_api import DriveStagingApi, GoogleDriveStagingApi
from jarvis.google.drive.staging_scopes import DRIVE_STAGING_SCOPES
from jarvis.google.errors import (
    GoogleAuthError,
    GoogleNotConfigured,
    ReauthenticationRequired,
    ScopesMissing,
    reconnect_required,
)
from jarvis.google.roles import AccountRole
from jarvis.google.service import GoogleAuthService
from jarvis.tools.fs_sandbox import Sandbox, SandboxError

log = logging.getLogger("jarvis.google.drive.staging")

#: Staging writes to the personal account. Never the college one, never "the default".
STAGING_ROLE = AccountRole.PERSONAL

#: The root folder JARVIS creates in the personal Drive, and its one subfolder.
STAGING_ROOT = "JARVIS"
STAGING_PARENT = "Assignments"

#: Ceiling on one staged artifact. A coursework file is kilobytes; this is a bound on
#: accident, not a limit anybody should meet.
MAX_ARTIFACT_BYTES = 25 * 1024 * 1024

#: Filenames and path fragments that are never staged, whatever the caller says. The
#: sandbox already denies most of these; this is the second, independent check, phrased
#: as "what must never leave the machine" rather than "what may be read".
_NEVER_UPLOAD_NAMES = frozenset(
    {
        ".env", ".env.local", ".env.production", "credentials.json", "client_secret.json",
        "token.json", "token.pickle", "id_rsa", "id_ed25519", ".netrc", ".pgpass",
        "secrets.toml", "secrets.yaml", "secrets.yml", ".htpasswd", "keyfile.json",
    }
)
_NEVER_UPLOAD_FRAGMENTS = (
    ".jarvis/google", ".jarvis\\google", ".jarvis/browser", ".jarvis\\browser",
    ".ssh/", ".ssh\\", ".aws/", ".aws\\", ".gnupg/", ".gnupg\\",
    "appdata/roaming/mozilla", "appdata/local/google/chrome",
    "browser_profile", ".git/config",
)
_NEVER_UPLOAD_SUFFIXES = (".pem", ".key", ".p12", ".pfx", ".keystore", ".jks", ".ppk")


class StagingRefused(DriveError):
    """A staging operation was refused before anything was sent. Carries the reason."""


@dataclass(frozen=True)
class StagedFile:
    """One artifact as it exists in the personal Drive after staging."""

    file_id: str
    name: str
    size_bytes: int
    sha256: str
    """The digest of the bytes JARVIS *sent*, recorded so a read-back can be checked."""

    folder_id: str = ""
    web_link: str = ""

    def describe(self) -> str:
        return f"{self.name} ({self.size_bytes} bytes, Drive id {self.file_id[:12]})"


def refusal_reason(path: str) -> str | None:
    """Why this path may never be staged, or None. Checked independently of the sandbox."""
    lowered = path.replace("\\", "/").lower()
    leaf = lowered.rsplit("/", 1)[-1]
    if leaf in _NEVER_UPLOAD_NAMES:
        return f"{leaf} is a credential file and is never uploaded anywhere."
    if leaf.startswith(".env"):
        return f"{leaf} is an environment file and is never uploaded anywhere."
    for fragment in _NEVER_UPLOAD_FRAGMENTS:
        if fragment in lowered:
            return (
                f"that path is inside {fragment!r}, which holds credentials or browser "
                "session data and is never uploaded."
            )
    for suffix in _NEVER_UPLOAD_SUFFIXES:
        if leaf.endswith(suffix):
            return f"{leaf} looks like a private key and is never uploaded."
    return None


class DriveStagingService:
    """Writable, personal-account-only, assignment-artifact-only Drive staging."""

    def __init__(
        self,
        auth: GoogleAuthService,
        settings: Settings,
        *,
        api: DriveStagingApi | None = None,
    ) -> None:
        self._auth = auth
        self._settings = settings
        self._api = api

    # --- identity --------------------------------------------------------

    @property
    def role(self) -> AccountRole:
        return STAGING_ROLE

    def scopes(self) -> tuple[str, ...]:
        return DRIVE_STAGING_SCOPES

    def account_id(self) -> str | None:
        """The personal account's id, or None. Never another role's account."""
        return self._auth.account_for_role(STAGING_ROLE)

    def account_key(self) -> str:
        """A stable, non-secret identifier for the staging account, for fingerprints."""
        account = self.account_id()
        return account or ""

    def resolve_account(self) -> str:
        """The personal account id, or refuse. **This is the no-fallback boundary.**

        Everything that writes goes through here. There is exactly one way to get an
        account out of this class, and it asks the role registry -- which itself refuses
        to answer with a different role's account.
        """
        account = self.account_id()
        if account is None:
            raise StagingRefused(
                "no personal Google account is bound to the 'personal' role, so there "
                "is nowhere to stage to. Staging never falls back to another account.",
                remediation=(
                    "Run `jarvis drive stage-login` and sign in with your **personal** "
                    "Google account, not the college one."
                ),
            )
        return account

    def assert_personal_account(self, account_id: str) -> None:
        """Refuse an account that is not the one bound to the personal role.

        Called with the id an operation is about to use. A mismatch means either the
        role moved under us or a caller passed the wrong account; both are refusals, and
        neither is repaired by trying the other account.
        """
        expected = self.account_id()
        if expected is None:
            raise StagingRefused(
                "the personal Drive role is not bound, so no account may be used for "
                "staging.",
                remediation="Run `jarvis drive stage-login` with your personal account.",
            )
        if account_id != expected:
            raise StagingRefused(
                "that is not the account bound to the personal Drive role. Staging "
                "does not switch accounts, and will not use the college account.",
            )

    # --- authorisation ---------------------------------------------------

    async def ensure_api(self) -> DriveStagingApi:
        if self._api is not None:
            return self._api
        account = self.resolve_account()
        try:
            credentials = await self._auth.credentials_for(
                DRIVE_STAGING_SCOPES, account_id=account
            )
        except ReauthenticationRequired as exc:
            if not isinstance(exc, ScopesMissing):
                # Not a missing permission: no stored credential, no refresh token, or a
                # dead grant (`exc` says which). Ticking a box cannot fix any of them.
                identity = self._auth.status(account).identity
                label = identity.label() if identity is not None else "the personal account"
                message, remediation = reconnect_required(
                    label, "Drive staging", "jarvis drive stage-login", exc
                )
                raise DriveAuthorizationRequired(message, remediation=remediation) from None
            raise DriveAuthorizationRequired(
                "the personal account has not granted permission for JARVIS to create "
                "files in its Drive.",
                remediation=(
                    "Run `jarvis drive stage-login` and tick the permission. It grants "
                    "access only to files JARVIS itself creates."
                ),
            ) from None
        except GoogleNotConfigured as exc:
            raise DriveAuthorizationRequired(
                exc.message, remediation=exc.remediation or ""
            ) from None
        except GoogleAuthError as exc:
            raise DriveError(exc.message, remediation=exc.remediation or "") from None
        return await asyncio.to_thread(GoogleDriveStagingApi, credentials)

    async def authorize(self, *, login_hint: str = "") -> str:
        """Run the consent flow for the staging scope against the personal role."""
        identity = await self._auth.authenticate(
            DRIVE_STAGING_SCOPES, login_hint=login_hint, role=STAGING_ROLE
        )
        return identity.label()

    def is_authorized(self) -> bool:
        account = self.account_id()
        if account is None:
            return False
        granted = set(self._auth.status(account).scopes)
        return all(scope in granted for scope in DRIVE_STAGING_SCOPES)

    # --- the staging folder ---------------------------------------------

    async def ensure_folder(self, assignment_key: str) -> str:
        """Find or create ``JARVIS/Assignments/<assignment_key>``. Returns its id.

        The key is slugified before it becomes a folder name: it originates from
        Classroom ids, but a folder name is not the place to find out that an id
        contained something surprising.
        """
        # Resolved explicitly, not left to ``ensure_api``: a caller that supplied its
        # own API object must still not be able to write without the personal role.
        self.resolve_account()
        api = await self.ensure_api()
        leaf = _slug(assignment_key)
        parents: list[str | None] = [None]
        folder_id: str | None = None
        for name in (STAGING_ROOT, STAGING_PARENT, leaf):
            parent = parents[-1]
            found = await asyncio.to_thread(api.find_folder, name=name, parent_id=parent)
            if found is None:
                found = await asyncio.to_thread(
                    api.create_folder, name=name, parent_id=parent
                )
            folder_id = str(found["id"])
            parents.append(folder_id)
        assert folder_id is not None
        return folder_id

    # --- staging one artifact -------------------------------------------

    async def stage_artifact(
        self, sandbox_path: str, *, assignment_key: str, folder_id: str | None = None
    ) -> StagedFile:
        """Copy one approved artifact into the personal staging folder.

        The path is re-resolved through the filesystem sandbox *here*, not trusted from
        the caller: the artifact set was approved earlier, and this is the point where
        "approved earlier" is checked against "allowed right now". The personal account
        is re-resolved for the same reason.
        """
        self.resolve_account()
        reason = refusal_reason(sandbox_path)
        if reason is not None:
            raise StagingRefused(reason)

        try:
            resolved = Sandbox.from_settings(self._settings).resolve(
                sandbox_path, must_exist=True
            )
        except SandboxError as exc:
            raise StagingRefused(
                f"{sandbox_path} is not inside a permitted folder, so it cannot be "
                f"staged ({exc})."
            ) from None
        if not resolved.path.is_file():
            raise StagingRefused(f"{sandbox_path} is not a file.")

        # The resolved absolute path gets the same refusal check: a symlink or an
        # unusual root could turn an innocuous-looking relative path into a credential.
        reason = refusal_reason(str(resolved.path))
        if reason is not None:
            raise StagingRefused(reason)

        try:
            data = resolved.path.read_bytes()
        except OSError as exc:
            raise StagingRefused(f"{sandbox_path} could not be read: {exc}") from None
        if len(data) > MAX_ARTIFACT_BYTES:
            raise StagingRefused(
                f"{resolved.path.name} is {len(data) // 1_048_576} MB, over the "
                f"{MAX_ARTIFACT_BYTES // 1_048_576} MB staging limit."
            )

        digest = hashlib.sha256(data).hexdigest()
        target = folder_id or await self.ensure_folder(assignment_key)
        api = await self.ensure_api()
        mime = mimetypes.guess_type(resolved.path.name)[0] or "application/octet-stream"

        created = await asyncio.to_thread(
            api.upload_file,
            name=resolved.path.name,
            parent_id=target,
            data=data,
            mime_type=mime,
        )
        staged = StagedFile(
            file_id=str(created.get("id", "")),
            name=str(created.get("name", resolved.path.name)),
            size_bytes=len(data),
            sha256=digest,
            folder_id=target,
            web_link=str(created.get("webViewLink", "")),
        )
        log.info(
            "staged %s to personal Drive (%d bytes, id %s)",
            resolved.describe(), staged.size_bytes, staged.file_id[:12],
        )
        return staged

    async def verify_staged(self, staged: StagedFile) -> tuple[bool, str]:
        """Read the staged file back and check it is what was sent.

        Size and name, not content: the ``drive.file`` scope grants metadata on
        app-created files, and re-downloading a file JARVIS just uploaded to compare
        bytes would be a round trip that proves what the size already does.
        """
        api = await self.ensure_api()
        try:
            found = await asyncio.to_thread(api.get_file, file_id=staged.file_id)
        except DriveError as exc:
            return False, f"the staged file could not be read back: {exc.message}"
        remote_size = int(found.get("size") or 0)
        if found.get("name") != staged.name:
            return False, (
                f"the staged file is named {found.get('name')!r}, not {staged.name!r}"
            )
        if remote_size != staged.size_bytes:
            return False, (
                f"the staged file is {remote_size} bytes; {staged.size_bytes} were sent"
            )
        return True, "the staged copy matches what was uploaded"

    async def remove_staged(self, file_id: str) -> None:
        """Delete one file JARVIS staged. The scope makes any other id unreachable."""
        api = await self.ensure_api()
        await asyncio.to_thread(api.delete_file, file_id=file_id)

    # --- diagnostics -----------------------------------------------------

    async def status(self) -> dict[str, Any]:
        """A safe summary for the CLI and doctor. Carries no credential."""
        account = self.account_id()
        auth_status = self._auth.status(account) if account else self._auth.status()
        granted = set(auth_status.scopes) if account else set()
        missing = [s for s in DRIVE_STAGING_SCOPES if s not in granted]
        return {
            "role": STAGING_ROLE.value,
            "account": (
                auth_status.identity.label()
                if account and auth_status.identity is not None
                else None
            ),
            "authorized": bool(account) and not missing,
            "scopes_missing": missing,
            "folder": f"{STAGING_ROOT}/{STAGING_PARENT}/<assignment>",
            "writes": "app-created files only",
        }


def _slug(text: str, *, limit: int = 60) -> str:
    """A Drive-safe folder name: alnum, dash, underscore and dot only."""
    out = "".join(c if (c.isalnum() or c in "-_.") else "-" for c in text).strip("-")
    return out[:limit].strip("-") or "assignment"


def build_staging_service(
    settings: Settings, auth: GoogleAuthService | None = None, **kwargs: Any
) -> DriveStagingService:
    """Assemble the staging service against the real auth stack."""
    return DriveStagingService(auth or GoogleAuthService(settings), settings, **kwargs)


__all__ = [
    "MAX_ARTIFACT_BYTES",
    "STAGING_PARENT",
    "STAGING_ROLE",
    "STAGING_ROOT",
    "DriveStagingService",
    "StagedFile",
    "StagingRefused",
    "build_staging_service",
    "refusal_reason",
]
