"""What can go wrong reading Drive, in terms a user can act on.

Every message here has been through :func:`jarvis.google.redact.redact` before it
leaves the package.
"""

from __future__ import annotations

from jarvis.google.errors import GoogleAuthError


class DriveError(GoogleAuthError):
    """Reading Google Drive failed."""


class DriveUnavailable(DriveError):
    """The Google API client is not installed. Optional, like the voice extras."""


class DriveAuthorizationRequired(DriveError):
    """The account has not granted the Drive scope, or no account is connected."""


class DriveApiDisabled(DriveError):
    """The Drive API is not enabled on the Google Cloud project."""


class DrivePermissionDenied(DriveError):
    """Google refused the request for this account.

    Either a file the account cannot see, or -- on a managed account -- an
    administrator policy. Drive's read scopes are *restricted*, which administrators
    block more readily than a calendar scope.
    """


class DriveNotFound(DriveError):
    """No such file or folder for this account.

    Routinely not an emergency: a stale id, a file since deleted, or a file that
    belongs to the *other* Google account.
    """


class DriveRateLimited(DriveError):
    """Google is asking us to slow down. Transient."""


class DriveTransientError(DriveError):
    """A network blip or a 5xx. Worth retrying, not worth reporting as broken."""
