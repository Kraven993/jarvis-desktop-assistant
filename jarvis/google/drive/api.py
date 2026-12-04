"""The only place a Drive client object exists.

Everything above this file works in :mod:`.models` dataclasses. Everything below is
``googleapiclient``.

**No write is possible, structurally.** This protocol declares three methods and all
three are ``list`` or ``get``. There is no ``create``, ``update``, ``copy``, ``delete``,
``emptyTrash``, ``permissions``, ``comments``, ``revisions`` or ``drives`` mutation
anywhere. The discovery client offers every one of them; nothing here calls them.

**No content is fetched, structurally twice over.** ``files.get`` is called for metadata
only -- ``alt=media`` and ``files.export`` do not appear in this file -- and the OAuth
scope (``drive.metadata.readonly``) would refuse them if they did. Belt and braces, on
the reasoning that a scope is the only guarantee that survives a future edit.

The ``fields`` mask is explicit rather than ``*``: it is the difference between a
response carrying eighty fields per file and one carrying the twelve that get used, and
it means a new field Google adds cannot silently start flowing into a model's context.
"""

from __future__ import annotations

import logging
from typing import Any, Protocol

from jarvis.google.drive.errors import (
    DriveApiDisabled,
    DriveAuthorizationRequired,
    DriveError,
    DriveNotFound,
    DrivePermissionDenied,
    DriveRateLimited,
    DriveTransientError,
    DriveUnavailable,
)
from jarvis.google.pagination import Page
from jarvis.google.redact import redact

log = logging.getLogger("jarvis.google.drive.api")

#: Drive caps a page at 1000. 100 is plenty for a question a person asked out loud.
FILES_PAGE_SIZE = 100

#: Exactly the metadata this integration uses. Not ``*``.
FILE_FIELDS = (
    "id, name, mimeType, modifiedTime, createdTime, size, parents, "
    "owners(emailAddress, displayName), shared, starred, trashed, description, "
    "webViewLink, shortcutDetails(targetId, targetMimeType)"
)


class DriveApi(Protocol):
    """Read-only access to Drive. Three methods, all of them reads."""

    def list_files(
        self, *, query: str, order_by: str, page_token: str | None, page_size: int
    ) -> Page: ...

    def get_file(self, *, file_id: str) -> dict[str, Any]: ...

    def get_about(self) -> dict[str, Any]: ...


class GoogleDriveApi:
    """The real one: Google's discovery client, wrapped and narrowed."""

    def __init__(self, credentials: Any) -> None:
        try:
            from googleapiclient.discovery import build
        except ImportError as exc:
            raise DriveUnavailable(
                "the Google API client is not installed.",
                remediation='Install it with: pip install -e ".[drive]"',
            ) from exc

        try:
            self._service = build(
                "drive", "v3", credentials=credentials, cache_discovery=False
            )
        except Exception as exc:
            raise _translate(exc, "could not connect to Google Drive") from None

    def list_files(
        self,
        *,
        query: str,
        order_by: str = "modifiedTime desc",
        page_token: str | None = None,
        page_size: int = FILES_PAGE_SIZE,
    ) -> Page:
        request = self._service.files().list(
            q=query or None,
            orderBy=order_by or None,
            pageSize=min(page_size, 1000),
            pageToken=page_token,
            fields=f"nextPageToken, files({FILE_FIELDS})",
            # The user's own Drive plus anything shared with them, including files on
            # shared drives -- both flags are required together for shared drives to
            # appear at all, and omitting them silently hides an entire corpus.
            corpora="allDrives",
            includeItemsFromAllDrives=True,
            supportsAllDrives=True,
            spaces="drive",
        )
        payload = self._execute(request, "search your Drive")
        return Page(
            items=payload.get("files") or [],
            next_page_token=payload.get("nextPageToken"),
        )

    def get_file(self, *, file_id: str) -> dict[str, Any]:
        """Metadata for one file. Never its content -- see the module docstring."""
        request = self._service.files().get(
            fileId=file_id, fields=FILE_FIELDS, supportsAllDrives=True
        )
        return self._execute(request, "read that file's details")

    def get_about(self) -> dict[str, Any]:
        """Whose Drive this is, according to Google. Confirms the account binding."""
        request = self._service.about().get(fields="user(emailAddress, displayName)")
        return self._execute(request, "read your Drive account details")

    def _execute(self, request: Any, what: str) -> dict[str, Any]:
        try:
            result = request.execute()
        except Exception as exc:
            raise _translate(exc, f"could not {what}") from None
        return result if isinstance(result, dict) else {}


def _translate(exc: Exception, what: str) -> DriveError:
    """Turn a Google client exception into something a user can act on.

    ``httplib2`` is imported lazily: by the time this runs, ``googleapiclient.
    discovery.build`` has already succeeded once (it is what constructs the client
    this module wraps), so ``httplib2`` -- its own transitive dependency -- is
    guaranteed importable here. A module-level import would instead make merely
    *importing* this file require the optional extra, which the constructor's own
    lazy import of ``googleapiclient`` deliberately does not.
    """
    import httplib2

    status = getattr(exc, "status_code", None)
    detail = redact(getattr(exc, "reason", None) or exc)
    lowered = str(detail).lower()

    if status == 401:
        return DriveAuthorizationRequired(
            "Google rejected the stored credentials.",
            remediation="Run `jarvis drive login` to authorise again.",
        )
    if status == 403:
        rate_markers = ("rate limit", "ratelimit", "user rate", "quota exceeded", "userratelimit")
        if any(marker in lowered for marker in rate_markers):
            return DriveRateLimited(
                "Google is rate-limiting Drive requests.",
                remediation="Wait a minute and try again.",
            )
        if "insufficient" in lowered and ("scope" in lowered or "permission" in lowered):
            return DriveAuthorizationRequired(
                "the signed-in account has not granted Drive access.",
                remediation="Run `jarvis drive login` and approve the request.",
            )
        domain_markers = ("admin_policy_enforced", "disabled for this domain", "org_internal")
        if any(marker in lowered for marker in domain_markers):
            return DrivePermissionDenied(
                "the account's Google Workspace administrator has not allowed this app "
                "to read Drive.",
                remediation=(
                    "Drive's read scopes are *restricted* scopes, which administrators "
                    "commonly block. Only a Workspace administrator can change it, in "
                    "the Admin console under Security > Access and data control > API "
                    "controls. A personal Google account has no such restriction."
                ),
            )
        disabled_markers = ("has not been used", "is disabled", "accessnotconfig")
        if any(marker in lowered for marker in disabled_markers):
            return DriveApiDisabled(
                "the Google Drive API is not enabled on this Cloud project.",
                remediation=(
                    "Enable it at console.cloud.google.com > APIs & Services > Library "
                    "> Google Drive API, then try again."
                ),
            )
        return DrivePermissionDenied(
            f"Google refused the request: {detail}",
            remediation=(
                "The signed-in account may not have access to that file. Check which "
                "account Drive is using with `jarvis drive status`."
            ),
        )
    if status == 404:
        return DriveNotFound(
            f"{what}: no such file for this account.",
            remediation=(
                "The file may belong to a different Google account. `jarvis drive "
                "status` shows which one Drive is reading."
            ),
        )
    if status == 429:
        return DriveRateLimited(
            "Google is rate-limiting Drive requests.",
            remediation="Wait a minute and try again.",
        )
    if status is not None and 500 <= int(status) < 600:
        return DriveTransientError(f"Google Drive is having trouble ({status}).")
    if isinstance(exc, (OSError, httplib2.HttpLib2Error)):
        # httplib2 raises its own exception family (ServerNotFoundError on a DNS
        # failure, ProxiesUnavailableError, ...) for exactly the network conditions
        # OSError already covers -- none of them are OSError subclasses, so without
        # this a transient DNS hiccup fell through to the generic, permanent-sounding
        # DriveError below instead of the transient one.
        return DriveTransientError(f"{what}: the network is unavailable.")
    return DriveError(f"{what}: {detail}")
