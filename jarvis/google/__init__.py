"""Signing in to a Google account.

Phase 3A: **authentication only**. This package obtains and maintains OAuth
credentials for a Google account and hands them to whatever wants them. It knows
nothing about Classroom, Gmail, Calendar or Drive, and it never decides which scopes
to ask for -- the caller does that, so a future Classroom adapter can request
Classroom scopes and nothing else.

Layout:

  ``types``      the states, the identity record, the credential bundle
  ``errors``     one exception family, with sanitised messages
  ``redact``     scrubbing secrets out of text before it is logged or shown
  ``tokenstore`` where credentials live: encrypted, per account, outside the repo
  ``accounts``   non-secret account metadata, in the existing SQLite database
  ``flow``       the OAuth loopback flow, behind an injectable protocol
  ``identity``   who the token belongs to, from the OpenID userinfo endpoint
  ``service``    :class:`GoogleAuthService`, the only thing callers should need

Nothing here is exposed to the language model. Authorising and revoking access is an
application/CLI decision, never a tool call.
"""

from __future__ import annotations

from jarvis.google.errors import (
    GoogleAuthError,
    GoogleNotConfigured,
    ReauthenticationRequired,
)
from jarvis.google.service import GoogleAuthService
from jarvis.google.types import (
    IDENTITY_SCOPES,
    AccountIdentity,
    AuthState,
    AuthStatus,
    TokenBundle,
)

__all__ = [
    "IDENTITY_SCOPES",
    "AccountIdentity",
    "AuthState",
    "AuthStatus",
    "GoogleAuthError",
    "GoogleAuthService",
    "GoogleNotConfigured",
    "ReauthenticationRequired",
    "TokenBundle",
]
