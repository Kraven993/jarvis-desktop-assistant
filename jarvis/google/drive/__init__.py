"""Google Drive, read-only metadata.

JARVIS can find files and report what they are — and can do nothing else. No write scope
is requested, :mod:`.api` declares a three-method read-only protocol, and the scope
chosen (``drive.metadata.readonly``) cannot download or export a file even in principle.

    GoogleAuthService   credentials, scopes, refresh, account roles
            |
            v
    DriveApi            the only place a Drive client is built
            |
            v
    DriveService        search, folders, bounded listings
            |
            v
    drive_* tools       what the model can call

Drive reads the **personal** account. That is the point of roles: both of the user's
Google accounts have a Drive, and reading the wrong one returns an empty list rather
than an error.
"""

from __future__ import annotations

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
from jarvis.google.drive.models import (
    FOLDER_MIME,
    SHORTCUT_MIME,
    DriveFile,
    FileKind,
    FileList,
    describe_mime,
    format_size,
)
from jarvis.google.drive.query import FileQuery, InvalidQuery, escape, name_search, validate
from jarvis.google.drive.scopes import DRIVE_READONLY_SCOPES, assert_read_only
from jarvis.google.drive.service import (
    DRIVE_ROLE,
    ORDER_BY,
    DriveService,
    build_drive_service,
    drive_client_available,
)

__all__ = [
    "DRIVE_READONLY_SCOPES",
    "DRIVE_ROLE",
    "FOLDER_MIME",
    "ORDER_BY",
    "SHORTCUT_MIME",
    "DriveApiDisabled",
    "DriveAuthorizationRequired",
    "DriveError",
    "DriveFile",
    "DriveNotFound",
    "DrivePermissionDenied",
    "DriveRateLimited",
    "DriveService",
    "DriveTransientError",
    "DriveUnavailable",
    "FileKind",
    "FileList",
    "FileQuery",
    "InvalidQuery",
    "assert_read_only",
    "build_drive_service",
    "describe_mime",
    "drive_client_available",
    "escape",
    "format_size",
    "name_search",
    "validate",
]
