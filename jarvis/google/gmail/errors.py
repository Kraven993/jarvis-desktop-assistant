"""What can go wrong reading Gmail, in terms a user can act on.

Every message here has been through :func:`jarvis.google.redact.redact` before it
leaves the package: an ``HttpError`` stringifies with the request URI, and a request URI
can carry a token.
"""

from __future__ import annotations

from jarvis.google.errors import GoogleAuthError


class GmailError(GoogleAuthError):
    """Reading Gmail failed."""


class GmailUnavailable(GmailError):
    """The Google API client is not installed. Optional, like the voice extras."""


class GmailAuthorizationRequired(GmailError):
    """The account has not granted the Gmail scope, or no account is connected."""


class GmailApiDisabled(GmailError):
    """The Gmail API is not enabled on the Google Cloud project.

    A checkbox the owner of the Cloud project can tick -- distinct from the domain
    block below, which they cannot.
    """


class GmailPermissionDenied(GmailError):
    """Google refused the request for this account.

    On a school or work account this is usually an administrator policy. Gmail's
    read-only scope is *restricted*, which Workspace administrators block far more
    often than they block a calendar scope, so it is worth naming explicitly.
    """


class GmailNotFound(GmailError):
    """No such message, thread or label for this account."""


class GmailRateLimited(GmailError):
    """Google is asking us to slow down. Transient; retrying later is reasonable."""


class GmailTransientError(GmailError):
    """A network blip or a 5xx. Worth retrying, not worth reporting as broken."""
