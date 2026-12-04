"""What can go wrong reading Classroom, in terms a user can act on.

Every message here has been through :func:`jarvis.google.redact.redact` before it
leaves the package, for the same reason Phase 3A does it: an ``HttpError`` from the
discovery client carries the request URL, and a URL can carry a token.
"""

from __future__ import annotations

from jarvis.google.errors import GoogleAuthError


class ClassroomError(GoogleAuthError):
    """Reading Google Classroom failed."""


class ClassroomUnavailable(ClassroomError):
    """The Classroom client library is not installed.

    Optional, like the voice extras: JARVIS runs fine without it and says so rather
    than failing to start.
    """


class ClassroomAuthorizationRequired(ClassroomError):
    """The signed-in account has not granted the Classroom scopes.

    Distinct from a generic auth failure because the cure is specific and the user
    should be told it exactly: run ``jarvis classroom login`` and approve. Scopes are
    never broadened silently mid-conversation.
    """


class ClassroomApiDisabled(ClassroomError):
    """The Classroom API is not enabled on the Google Cloud project."""


class ClassroomPermissionDenied(ClassroomError):
    """Google refused the request for this account.

    Usually a personal ``@gmail.com`` account (Classroom needs a school account), or a
    course the user is not enrolled in.
    """


class ClassroomRateLimited(ClassroomError):
    """Google is asking us to slow down. Transient; retrying later is reasonable."""


class ClassroomTransientError(ClassroomError):
    """A network blip or a 5xx from Google. Worth retrying, not worth reporting as broken."""
