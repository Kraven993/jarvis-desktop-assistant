"""The only place in JARVIS a write-capable Drive client exists.

Five methods. Four of them are the minimum an assignment staging folder needs, and the
fifth is a read-back so an upload can be verified rather than assumed.

**What is deliberately absent.** The discovery client offers ``permissions``, ``drives``,
``revisions``, ``comments``, ``changes``, ``files.copy``, ``files.export``,
``files.emptyTrash``, ``files.watch`` and the rest. None of them appear in this file. In
particular there is no sharing, no permission change, no ownership transfer and no
public-link creation: staging copies a file into the user's own Drive, and who can see
it is not something an assistant should be able to alter.

**Deleting is narrowed twice.** :meth:`delete_file` exists so JARVIS can clear up its own
staging folder, and the service above it refuses any id that is not one this application
created. The ``drive.file`` scope narrows it again from the other side -- the token
cannot address a file JARVIS did not create, so even a wrong id fails at Google rather
than deleting somebody's dissertation.

Uploads are bounded by size at the service layer before they reach here, and the
``fields`` masks are explicit so a new field Google adds cannot start flowing into
anything's context.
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
from jarvis.google.redact import redact

log = logging.getLogger("jarvis.google.drive.staging_api")

#: The metadata a staged file reports back. Not ``*``.
STAGED_FIELDS = "id, name, mimeType, size, md5Checksum, parents, createdTime, webViewLink"

#: The folder MIME type, for creating and finding the staging tree.
FOLDER_MIME = "application/vnd.google-apps.folder"


class DriveStagingApi(Protocol):
    """The narrow write surface. Nothing here can touch a file JARVIS did not create."""

    def find_folder(self, *, name: str, parent_id: str | None) -> dict[str, Any] | None: ...

    def create_folder(self, *, name: str, parent_id: str | None) -> dict[str, Any]: ...

    def upload_file(
        self, *, name: str, parent_id: str, data: bytes, mime_type: str
    ) -> dict[str, Any]: ...

    def get_file(self, *, file_id: str) -> dict[str, Any]: ...

    def delete_file(self, *, file_id: str) -> None: ...


class GoogleDriveStagingApi:
    """The real one: Google's discovery client, narrowed to five calls."""

    def __init__(self, credentials: Any) -> None:
        try:
            from googleapiclient.discovery import build
        except ImportError as exc:  # pragma: no cover - depends on the optional extra
            raise DriveUnavailable(
                "the Google API client is not installed, so Drive staging cannot run.",
                remediation='Install it with: pip install -e ".[google]"',
            ) from exc
        self._files = build(
            "drive", "v3", credentials=credentials, cache_discovery=False
        ).files()

    # --- folders -------------------------------------------------------

    def find_folder(self, *, name: str, parent_id: str | None) -> dict[str, Any] | None:
        """One folder by exact name under a parent, or None.

        Under ``drive.file`` this only ever sees folders this application created, which
        is what makes "find or create the staging folder" idempotent without risking a
        collision with a folder the user made themselves.
        """
        escaped = name.replace("\\", "\\\\").replace("'", "\\'")
        clauses = [
            f"name = '{escaped}'",
            f"mimeType = '{FOLDER_MIME}'",
            "trashed = false",
        ]
        clauses.append(f"'{parent_id}' in parents" if parent_id else "'root' in parents")
        try:
            response = self._files.list(
                q=" and ".join(clauses),
                spaces="drive",
                fields="files(id, name, parents)",
                pageSize=2,
                supportsAllDrives=False,
            ).execute()
        except Exception as exc:
            raise _translate(exc, f"looking for the {name!r} folder") from exc
        found = response.get("files") or []
        return dict(found[0]) if found else None

    def create_folder(self, *, name: str, parent_id: str | None) -> dict[str, Any]:
        body: dict[str, Any] = {"name": name, "mimeType": FOLDER_MIME}
        if parent_id:
            body["parents"] = [parent_id]
        try:
            created = self._files.create(
                body=body, fields="id, name, parents, webViewLink"
            ).execute()
        except Exception as exc:
            raise _translate(exc, f"creating the {name!r} folder") from exc
        return dict(created)

    # --- files ---------------------------------------------------------

    def upload_file(
        self, *, name: str, parent_id: str, data: bytes, mime_type: str
    ) -> dict[str, Any]:
        """Create one file from bytes already held in memory.

        In-memory rather than a path: the caller has read the file through the
        filesystem sandbox, so what is uploaded is what the sandbox approved, and no
        second path resolution happens down here where the containment rules are absent.
        """
        try:
            from googleapiclient.http import MediaInMemoryUpload
        except ImportError as exc:  # pragma: no cover
            raise DriveUnavailable(
                "the Google API client is not installed, so Drive staging cannot run.",
                remediation='Install it with: pip install -e ".[google]"',
            ) from exc
        media = MediaInMemoryUpload(data, mimetype=mime_type or "application/octet-stream")
        try:
            created = self._files.create(
                body={"name": name, "parents": [parent_id]},
                media_body=media,
                fields=STAGED_FIELDS,
            ).execute()
        except Exception as exc:
            raise _translate(exc, f"uploading {name!r}") from exc
        return dict(created)

    def get_file(self, *, file_id: str) -> dict[str, Any]:
        try:
            found = self._files.get(fileId=file_id, fields=STAGED_FIELDS).execute()
        except Exception as exc:
            raise _translate(exc, "reading a staged file") from exc
        return dict(found)

    def delete_file(self, *, file_id: str) -> None:
        try:
            self._files.delete(fileId=file_id).execute()
        except Exception as exc:
            raise _translate(exc, "removing a staged file") from exc


def _translate(exc: Exception, doing: str) -> DriveError:
    """Turn a googleapiclient failure into a JARVIS error, with the token scrubbed."""
    status = getattr(getattr(exc, "resp", None), "status", None)
    message = redact(str(exc))
    if status == 401:
        return DriveAuthorizationRequired(
            f"Drive refused the credentials while {doing}.",
            remediation="Run `jarvis drive stage-login` and grant the staging permission.",
        )
    if status == 403:
        lowered = message.lower()
        if "accessnotconfigured" in lowered or "has not been used" in lowered:
            return DriveApiDisabled(
                f"the Drive API is not enabled for this project ({doing}).",
                remediation="Enable the Drive API in the Google Cloud console.",
            )
        if "ratelimit" in lowered or "quota" in lowered:
            return DriveRateLimited(f"Drive rate-limited the request while {doing}.")
        return DrivePermissionDenied(
            f"Drive refused the operation while {doing}. Staging can only touch files "
            "JARVIS created."
        )
    if status == 404:
        return DriveNotFound(f"Drive could not find that item while {doing}.")
    if status in (429, 500, 502, 503, 504):
        return DriveTransientError(f"Drive was briefly unavailable while {doing}.")
    log.debug("unmapped Drive staging error while %s: %s", doing, message)
    return DriveError(f"Drive failed while {doing}: {message}")


__all__ = [
    "FOLDER_MIME",
    "STAGED_FIELDS",
    "DriveStagingApi",
    "GoogleDriveStagingApi",
]
