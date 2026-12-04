"""The vocabulary of Google authentication: states, identity, credentials.

Kept apart from the service so the CLI, the doctor and the tests can talk about
authentication state without importing an OAuth library -- which matters, because the
OAuth library is an optional dependency and ``jarvis doctor`` has to work without it.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import StrEnum

#: The only scopes Phase 3A ever asks for: enough to learn who signed in, nothing more.
#: A future service adapter passes its own scopes to ``authenticate``; there is no
#: "everything Google" token here by design.
IDENTITY_SCOPES: tuple[str, ...] = (
    "openid",
    "https://www.googleapis.com/auth/userinfo.email",
    "https://www.googleapis.com/auth/userinfo.profile",
)

#: OpenID Connect UserInfo. The supported way to learn who a token belongs to; it
#: needs no extra client library, just an authorised HTTP GET.
USERINFO_ENDPOINT = "https://openidconnect.googleapis.com/v1/userinfo"

#: Google's token revocation endpoint.
REVOKE_ENDPOINT = "https://oauth2.googleapis.com/revoke"


class AuthState(StrEnum):
    """What the rest of JARVIS needs to know, without knowing any OAuth."""

    DISABLED = "disabled"
    """Turned off in configuration. Not a problem, not a capability."""

    NOT_CONFIGURED = "not_configured"
    """No OAuth client credentials. The integration has not been set up."""

    NOT_AUTHENTICATED = "not_authenticated"
    """Configured, but nobody has signed in."""

    AUTHENTICATED = "authenticated"
    """A usable credential is held."""

    TOKEN_EXPIRED = "token_expired"
    """The access token has lapsed but a refresh token is held; recoverable silently."""

    REAUTH_REQUIRED = "reauth_required"
    """The refresh token is gone, revoked, or rejected. Only a fresh consent fixes it."""

    ERROR = "error"
    """Something else went wrong -- unreadable token file, malformed client config."""

    @property
    def is_usable(self) -> bool:
        """Whether a caller can expect to get credentials without user interaction."""
        return self in (AuthState.AUTHENTICATED, AuthState.TOKEN_EXPIRED)


@dataclass(frozen=True)
class AccountIdentity:
    """The minimum useful metadata about a signed-in account.

    Deliberately narrow. Google's userinfo response also offers a picture URL, a locale
    and a given/family name split; none of it helps JARVIS do anything, so none of it is
    kept. ``account_id`` is the OpenID ``sub`` claim -- the stable identifier -- not the
    email address, which a user can change.

    ``hosted_domain`` is the exception to that narrowness, and earns its place: it is
    the ``hd`` claim, present only when the account belongs to a Google Workspace or
    Cloud organisation. That single fact decides whether a failure is something the user
    can fix. A school account's administrator can refuse third-party apps outright, and
    "ask your administrator" is a useless thing to say to someone on a personal Gmail
    and the only useful thing to say to someone on a school one.
    """

    account_id: str
    email: str | None = None
    display_name: str | None = None
    hosted_domain: str | None = None

    @property
    def is_workspace(self) -> bool:
        """Whether this account is administered by an organisation."""
        return bool(self.hosted_domain)

    def label(self) -> str:
        """How to name this account in output."""
        if self.email:
            return self.email
        return self.display_name or self.account_id


@dataclass(frozen=True)
class TokenBundle:
    """A credential, as persisted. **Every field but the timestamps is a secret.**

    Never log this, never put it in a ToolResult, never hand it to the model. It is a
    plain dataclass rather than a pydantic model on purpose -- no validators that might
    echo a value into an error message.
    """

    account_id: str
    refresh_token: str | None
    access_token: str | None = None
    token_uri: str = "https://oauth2.googleapis.com/token"
    client_id: str | None = None
    client_secret: str | None = None
    scopes: tuple[str, ...] = ()
    expiry: float | None = None  # POSIX seconds
    id_token: str | None = None

    def __repr__(self) -> str:
        """Show the account and the scopes; never the credential material."""
        return (
            f"TokenBundle(account_id={self.account_id!r}, "
            f"scopes={len(self.scopes)}, expiry={self.expiry!r}, secrets=[redacted])"
        )

    __str__ = __repr__

    def is_expired(self, *, margin_s: float = 0.0, now: float | None = None) -> bool:
        """Whether the access token is past (or within ``margin_s`` of) its expiry."""
        if self.expiry is None:
            return self.access_token is None
        return (now if now is not None else time.time()) >= (self.expiry - margin_s)

    def covers(self, scopes: tuple[str, ...] | list[str]) -> bool:
        """Whether this credential was granted every scope in ``scopes``."""
        held = set(self.scopes)
        return all(scope in held for scope in scopes)

    def secret_values(self) -> tuple[str, ...]:
        """Everything in here that must never appear in a log line."""
        return tuple(
            v
            for v in (self.refresh_token, self.access_token, self.client_secret, self.id_token)
            if v
        )


@dataclass(frozen=True)
class AuthStatus:
    """The answer to "is Google connected?", safe to print.

    Carries no credential material at all, so the CLI, the doctor and any future UI
    surface can render it without a redaction step.
    """

    state: AuthState
    identity: AccountIdentity | None = None
    scopes: tuple[str, ...] = ()
    connected_at: float | None = None
    last_refresh_at: float | None = None
    expires_at: float | None = None
    detail: str = ""
    remediation: str = ""
    accounts: tuple[str, ...] = field(default_factory=tuple)

    @property
    def connected(self) -> bool:
        return self.state.is_usable
