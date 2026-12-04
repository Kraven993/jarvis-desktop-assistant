"""Drive, as domain operations rather than API calls.

The questions this answers -- "find my quantum computing notes", "what's in my
assignments folder", "the PDF I uploaded last week" -- are all searches with a shape,
and the shape is built here rather than by the model.

**Which account.** Drive reads the ``personal`` role's account, resolved through
:mod:`jarvis.google.roles`. This is the whole reason roles exist: the college account
and the personal account both have a Drive, and reading the wrong one returns an empty
list rather than an error. So the role is required, never inferred from "whoever was
connected last", and never falls back.

**Bounded and shallow.** No method here walks a folder tree. "What's in my assignments
folder" lists that folder's immediate children -- recursing would turn one question into
an unbounded crawl of somebody's whole Drive, and the answer to "where are my notes" is
a search, not a traversal.

**Metadata only.** Nothing downloads or exports a file. The scope forbids it, the API
layer has no method for it, and a Google Doc is reported as a Google Doc rather than
being opened.
"""

from __future__ import annotations

import asyncio
import logging
import time as _time
from datetime import UTC, datetime, timedelta, tzinfo
from typing import Any

from jarvis.config.settings import Settings
from jarvis.google.drive.api import DriveApi, GoogleDriveApi
from jarvis.google.drive.errors import (
    DriveAuthorizationRequired,
    DriveError,
    DriveNotFound,
    DriveUnavailable,
)
from jarvis.google.drive.models import FOLDER_MIME, DriveFile, FileList
from jarvis.google.drive.query import FileQuery, InvalidQuery, name_search, validate
from jarvis.google.drive.scopes import DRIVE_READONLY_SCOPES
from jarvis.google.errors import (
    GoogleAuthError,
    GoogleNotConfigured,
    ReauthenticationRequired,
    ScopesMissing,
    reconnect_required,
)
from jarvis.google.pagination import DEFAULT_MAX_PAGES, collect
from jarvis.google.roles import AccountRole
from jarvis.google.service import GoogleAuthService
from jarvis.google.timezones import resolve_timezone

log = logging.getLogger("jarvis.google.drive.service")

#: Which of the user's Google accounts holds the Drive JARVIS reads.
DRIVE_ROLE = AccountRole.PERSONAL

#: Drive's sort keys, allow-listed. A model-supplied ``orderBy`` reaching the API
#: unchecked would be a small injection surface for no benefit.
ORDER_BY = {
    "recent": "modifiedTime desc",
    "oldest": "modifiedTime",
    "name": "name_natural",
    "created": "createdTime desc",
    "size": "quotaBytesUsed desc",
}
DEFAULT_ORDER = "recent"


class _Cache:
    """A very small TTL cache. Not persisted, dies with the process."""

    def __init__(self, ttl_s: float) -> None:
        self._ttl = ttl_s
        self._entries: dict[str, tuple[float, Any]] = {}

    def get(self, key: str) -> Any | None:
        if self._ttl <= 0:
            return None
        entry = self._entries.get(key)
        if entry is None:
            return None
        stored_at, value = entry
        if _time.monotonic() - stored_at > self._ttl:
            self._entries.pop(key, None)
            return None
        return value

    def put(self, key: str, value: Any) -> None:
        if self._ttl > 0:
            self._entries[key] = (_time.monotonic(), value)

    def clear(self) -> None:
        self._entries.clear()


class DriveService:
    """Read-only Google Drive, in domain terms."""

    def __init__(
        self,
        auth: GoogleAuthService,
        settings: Settings,
        *,
        api: DriveApi | None = None,
        clock: Any = None,
    ) -> None:
        self._auth = auth
        self._settings = settings
        self._api = api
        self._now = clock or (lambda: datetime.now(UTC))
        cfg = settings.google.drive
        self._cache = _Cache(cfg.cache_ttl_s)
        self._max_results = cfg.max_results

    # --- context ---------------------------------------------------------

    @property
    def timezone(self) -> tzinfo:
        return resolve_timezone(
            self._settings.google.drive.timezone, self._settings.google.timezone
        )

    def scopes(self) -> tuple[str, ...]:
        return DRIVE_READONLY_SCOPES

    @property
    def role(self) -> AccountRole:
        return DRIVE_ROLE

    def account_id(self) -> str | None:
        """Which account this service reads, or ``None`` if the role is unbound."""
        return self._auth.account_for_role(DRIVE_ROLE)

    # --- authorisation ---------------------------------------------------

    async def ensure_api(self) -> DriveApi:
        if self._api is not None:
            return self._api
        account = self.account_id()
        if account is None:
            raise self._no_account_error()
        try:
            credentials = await self._auth.credentials_for(
                DRIVE_READONLY_SCOPES, account_id=account
            )
        except ReauthenticationRequired as exc:
            raise self._authorization_error(account, exc) from None
        except GoogleNotConfigured as exc:
            raise DriveAuthorizationRequired(
                exc.message, remediation=exc.remediation or ""
            ) from None
        except GoogleAuthError as exc:
            raise DriveError(exc.message, remediation=exc.remediation or "") from None

        return await asyncio.to_thread(GoogleDriveApi, credentials)

    def _no_account_error(self) -> DriveAuthorizationRequired:
        return DriveAuthorizationRequired(
            "no personal Google account is connected, so there is no Drive to read.",
            remediation=(
                "Run `jarvis drive login` and sign in with your **personal** Google "
                "account -- not the college one. They have separate Drives, and the "
                "college account cannot see personal files."
            ),
        )

    def _authorization_error(
        self, account: str, cause: ReauthenticationRequired
    ) -> DriveAuthorizationRequired:
        status = self._auth.status(account)
        if status.identity is None:
            return self._no_account_error()
        if not isinstance(cause, ScopesMissing):
            # Not a consent-screen problem: the stored authorization is dead or unusable
            # (`cause` says which), so the answer is a reconnect, not a ticked box.
            message, remediation = reconnect_required(
                status.identity.label(), "Drive", "jarvis drive login", cause
            )
            return DriveAuthorizationRequired(message, remediation=remediation)
        # What the stored credential actually lacks -- not the account row's copy, which
        # can claim more than the credential holds.
        missing = list(cause.missing)
        return DriveAuthorizationRequired(
            f"{status.identity.label()} is signed in, but has not granted permission to "
            f"read Drive ({len(missing)} scope(s) missing).",
            remediation=(
                "Run `jarvis drive login` and tick the Drive permission on Google's "
                "consent screen -- it is not ticked by default."
            ),
        )

    async def authorize(self, *, login_hint: str = "") -> str:
        """Run the consent flow for the Drive scope. Returns the account label.

        Role-scoped to ``personal``, which does two things: the additive union carries
        forward that account's scopes rather than the college account's, and signing in
        as the college account is refused instead of quietly rebinding the role and
        overwriting a working credential.
        """
        identity = await self._auth.authenticate(
            DRIVE_READONLY_SCOPES, login_hint=login_hint, role=DRIVE_ROLE
        )
        self._cache.clear()
        return identity.label()

    async def status(self) -> dict[str, Any]:
        """A safe summary for the CLI and the doctor. Carries no credential."""
        account = self.account_id()
        auth_status = self._auth.status(account) if account else self._auth.status()
        granted = set(auth_status.scopes) if account else set()
        missing = [s for s in DRIVE_READONLY_SCOPES if s not in granted]
        return {
            "role": DRIVE_ROLE.value,
            "account": (
                auth_status.identity.label()
                if account and auth_status.identity
                else None
            ),
            "account_id": account,
            "auth_state": auth_status.state.value if account else "not_authenticated",
            "client_installed": drive_client_available(),
            "scopes_granted": [s for s in DRIVE_READONLY_SCOPES if s in granted],
            "scopes_missing": missing,
            "authorized": bool(
                account
                and auth_status.state.is_usable
                and not missing
                and drive_client_available()
            ),
            "timezone": str(self.timezone),
            "workspace_domain": (
                auth_status.identity.hosted_domain
                if account and auth_status.identity
                else None
            ),
        }

    # --- reading ---------------------------------------------------------

    async def list_files(
        self,
        query: FileQuery | None = None,
        *,
        raw_query: str | None = None,
        order: str = DEFAULT_ORDER,
        limit: int | None = None,
    ) -> FileList:
        """Files matching a query, bounded and ordered."""
        try:
            built = (
                validate(raw_query)
                if raw_query is not None
                else (query or FileQuery()).build()
            )
        except InvalidQuery as exc:
            raise DriveError(str(exc)) from None

        wanted = max(1, min(limit or self._max_results, self._max_results))
        order_by = ORDER_BY.get(order, ORDER_BY[DEFAULT_ORDER])
        key = f"files:{built}:{order_by}:{wanted}"
        if (cached := self._cache.get(key)) is not None:
            return cached

        api = await self.ensure_api()
        result = await asyncio.to_thread(self._collect, api, built, order_by, wanted)
        files = [f for f in (DriveFile.from_api(raw) for raw in result.items) if f]
        listing = FileList(
            files=files[:wanted],
            truncated=result.truncated or len(files) > wanted,
            query=built,
        )
        self._cache.put(key, listing)
        return listing

    def _collect(self, api: DriveApi, query: str, order_by: str, wanted: int) -> Any:
        from jarvis.google.drive.api import FILES_PAGE_SIZE

        return collect(
            lambda token: api.list_files(
                query=query,
                order_by=order_by,
                page_token=token,
                page_size=min(FILES_PAGE_SIZE, wanted),
            ),
            max_pages=DEFAULT_MAX_PAGES,
            max_items=wanted,
        )

    async def search(
        self, text: str, *, limit: int | None = None, include_trashed: bool = False
    ) -> FileList:
        """"Find my quantum computing notes" -- name and contents, newest first."""
        return await self.list_files(
            raw_query=name_search(text, include_trashed=include_trashed), limit=limit
        )

    async def get_file(self, file_id: str) -> DriveFile | None:
        """Metadata for one file. Never its content."""
        api = await self.ensure_api()
        try:
            raw = await asyncio.to_thread(api.get_file, file_id=file_id)
        except DriveNotFound:
            return None
        return DriveFile.from_api(raw)

    async def list_folder(
        self, folder_id: str, *, limit: int | None = None
    ) -> FileList:
        """The immediate children of one folder.

        Immediate, deliberately. Recursing would turn "what's in my assignments folder"
        into a crawl of everything beneath it, which is unbounded retrieval with a
        friendly name.
        """
        return await self.list_files(
            FileQuery(parent_folder_id=folder_id), order="name", limit=limit
        )

    async def find_folders(self, name: str, *, limit: int | None = None) -> FileList:
        """Folders whose name contains ``name`` -- how you find a folder id to list."""
        return await self.list_files(
            FileQuery(name_contains=name, folders_only=True), order="name", limit=limit
        )

    async def recent_files(
        self, *, days: int | None = None, limit: int | None = None
    ) -> FileList:
        """Recently modified files. ``days`` narrows it to a window."""
        query = FileQuery(files_only=True)
        if days:
            cutoff = self._now().astimezone(UTC) - timedelta(days=max(1, days))
            query = FileQuery(
                files_only=True,
                modified_after=cutoff.replace(microsecond=0).isoformat(),
            )
        return await self.list_files(query, order="recent", limit=limit)

    async def files_of_type(
        self, mime_type: str, *, limit: int | None = None
    ) -> FileList:
        return await self.list_files(FileQuery(mime_type=mime_type), limit=limit)

    async def drive_owner(self) -> str | None:
        """Whose Drive this is, according to Google rather than to our own records."""
        api = await self.ensure_api()
        about = await asyncio.to_thread(api.get_about)
        user = about.get("user")
        if isinstance(user, dict):
            address = user.get("emailAddress")
            return str(address) if address else None
        return None


def build_drive_service(
    settings: Settings, auth: GoogleAuthService | None = None, **kwargs: Any
) -> DriveService:
    """Assemble a service against the real auth stack."""
    if auth is None:
        auth = GoogleAuthService(settings)
    return DriveService(auth, settings, **kwargs)


def drive_client_available() -> bool:
    try:
        import googleapiclient  # noqa: F401
    except ImportError:
        return False
    return True


__all__ = [
    "DRIVE_ROLE",
    "FOLDER_MIME",
    "DriveService",
    "DriveUnavailable",
    "build_drive_service",
    "drive_client_available",
]
