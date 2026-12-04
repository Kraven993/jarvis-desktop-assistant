"""What can go wrong signing in, and how it is reported.

Every message that leaves this package has been through
:func:`jarvis.google.redact.redact`. That is not paranoia: OAuth libraries are
generous with detail, and an ``oauthlib`` or ``requests`` exception raised mid-exchange
can carry the full token endpoint response -- refresh token included -- or a URL with
``client_secret=`` still in the query string. Those exceptions get logged, printed to
the console, and shown in ``jarvis google status``. Wrapping and scrubbing them at the
boundary is the only place it can be done once.
"""

from __future__ import annotations

from jarvis.runtime.errors import JarvisError


class GoogleAuthError(JarvisError):
    """Signing in, refreshing, or revoking failed."""


class GoogleNotConfigured(GoogleAuthError):
    """No OAuth client credentials are available.

    Distinct from a failure: nothing is wrong, the integration simply has not been set
    up. Callers use this to stay quiet rather than to complain.
    """


class ReauthenticationRequired(GoogleAuthError):
    """The stored credentials can no longer be refreshed.

    Raised when the refresh token has been revoked, expired, or had its grant removed.
    The only cure is a fresh consent, so retrying is pointless and the service stops
    trying rather than hammering Google with a credential it knows is dead.
    """


class GrantExpiredOrRevoked(ReauthenticationRequired):
    """Google rejected the stored refresh grant: it has expired or been revoked.

    Not the same problem as a grant that is missing a scope. A refresh is only attempted
    once the stored grant covers every scope the caller asked for, so here every
    permission *was* granted -- the authorisation itself is dead, and re-ticking consent
    checkboxes cannot help. Only reconnecting the account can. A subclass, so every
    ``except ReauthenticationRequired`` handles it exactly as before; the difference is
    only in how it is explained.
    """


class ScopesMissing(ReauthenticationRequired):
    """The stored credential does not hold every scope the caller asked for.

    Raised from the credential itself -- what Google will actually honour -- so
    ``missing`` is exactly the scopes it lacks, whatever the account row's convenience
    copy claims. The one cause that ticking a consent-screen checkbox fixes; every other
    ``ReauthenticationRequired`` (no stored credential, no refresh token, a dead grant)
    needs a reconnect instead.
    """

    def __init__(
        self, message: str, *, missing: tuple[str, ...], remediation: str | None = None
    ) -> None:
        super().__init__(message, remediation=remediation)
        self.missing = missing


def reconnect_required(
    label: str, product: str, login_command: str, cause: ReauthenticationRequired
) -> tuple[str, str]:
    """Message and remediation for a connected account whose stored authorisation cannot
    be used. Never says to re-tick a checkbox, and only claims the permissions are
    granted when the cause proves it: a dead grant is only ever reached after the
    credential was checked to cover every scope."""
    if isinstance(cause, GrantExpiredOrRevoked):
        message = (
            f"{label} is connected and has granted every {product} permission JARVIS "
            "needs, but Google rejected the stored authorization: it has expired or "
            "been revoked."
        )
        remediation = (
            f"Reconnect the account: run `{login_command}` and sign in as {label}. The "
            "permissions are already granted; signing in again replaces the stored "
            "authorization."
        )
    else:
        message = (
            f"{label} is connected, but its stored Google authorization cannot be "
            f"used: {cause.message}"
        )
        remediation = (
            f"Reconnect the account: run `{login_command}` and sign in as {label}, so "
            "JARVIS has a fresh authorization to use."
        )
    return message, remediation


class ScopesNotGranted(GoogleAuthError):
    """Consent completed, but Google did not grant everything that was asked for.

    Its own class because it is the one sign-in failure that is not a failure of
    sign-in. Google's consent screen shows non-identity scopes as **individual
    checkboxes**, and leaving them unticked is a normal thing for a person to do while
    reading a list of permissions. What comes back is a perfectly valid credential for
    a smaller set of scopes.

    So the credential is kept and the account stays connected -- throwing it away would
    turn "you missed a checkbox" into "sign in from scratch" -- and this names exactly
    which scopes are missing. Retrying consent then upgrades the existing account in
    place rather than starting again.
    """

    def __init__(
        self,
        message: str,
        *,
        remediation: str | None = None,
        granted: tuple[str, ...] = (),
        missing: tuple[str, ...] = (),
    ) -> None:
        super().__init__(message, remediation=remediation)
        self.granted = granted
        self.missing = missing


class WrongAccount(GoogleAuthError):
    """Consent completed as a different Google account than the role expects.

    The mistake this catches is silent and expensive. Someone runs ``jarvis drive
    login``, Google's chooser offers the account they used last, they click it without
    reading, and a *college* credential is stored under the *personal* role. Nothing
    fails: Drive then reads an empty college Drive, coursework questions start hitting
    the wrong mailbox, and the only symptom is answers that are quietly wrong.

    So the sign-in is refused **before anything is written** -- no token saved, no role
    moved, no scopes changed on either account -- and the message names both accounts so
    the user can see which one they picked by mistake.
    """

    def __init__(
        self,
        message: str,
        *,
        remediation: str | None = None,
        expected: str = "",
        actual: str = "",
    ) -> None:
        super().__init__(message, remediation=remediation)
        self.expected = expected
        self.actual = actual


class AccountNotConnected(GoogleAuthError):
    """No Google account is bound to the role a service needs.

    Distinct from "nobody is signed in": another account may well be connected, and
    using it would be the wrong answer rather than a missing one. Falling back is
    exactly what roles exist to prevent, so this refuses and names the command.
    """


class TokenStoreError(GoogleAuthError):
    """Credentials could not be read from or written to the token store."""
