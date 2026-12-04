"""Obtaining and refreshing credentials: the OAuth part, behind a seam.

Two protocols -- :class:`AuthorizationFlow` and :class:`TokenRefresher` -- so the
service can be exercised end to end without a browser, a network, or a Google project.
The real implementations sit behind them.

**Which flow, and why.** Google's current *OAuth 2.0 for Mobile & Desktop Apps*
guidance leaves one option for a Windows desktop application: a **loopback IP
redirect** (``http://127.0.0.1:<port>``) with **PKCE**. The manual copy/paste
out-of-band method (``urn:ietf:wg:oauth:2.0:oob``) has not been supported since 2022,
and custom URI schemes are for mobile. So this uses
``google_auth_oauthlib.flow.InstalledAppFlow.run_local_server``, which is Google's own
implementation of exactly that: it stands up a listener on the loopback interface,
opens the browser, takes the authorization code off the redirect, and exchanges it.

Two details worth stating:

* ``port=0`` asks the OS for a free ephemeral port, so there is nothing to configure,
  nothing to collide with, and no firewall rule to add. The listener exists only for
  the seconds the browser round-trip takes.
* ``127.0.0.1`` rather than ``localhost``: Google's guidance notes that the hostname
  form can trip client firewalls.

There is no publicly hosted server anywhere in this, and the browser is the user's own.
"""

from __future__ import annotations

import contextlib
import logging
import os
from collections.abc import Iterator
from typing import Any, Protocol

from jarvis.google.errors import GoogleAuthError, GrantExpiredOrRevoked, ReauthenticationRequired
from jarvis.google.redact import redact
from jarvis.google.types import TokenBundle

log = logging.getLogger("jarvis.google.flow")

#: Substrings Google returns when a refresh token is dead rather than merely unlucky.
#: Matched case-insensitively against the (redacted) error text.
_DEAD_GRANT_MARKERS = (
    "invalid_grant",
    "token has been expired or revoked",
    "account has been deleted",
    "invalid_client",
    "unauthorized_client",
)


class AuthorizationFlow(Protocol):
    """Runs the interactive consent step and returns a credential."""

    def authorize(self, scopes: tuple[str, ...]) -> TokenBundle: ...


class TokenRefresher(Protocol):
    """Exchanges a refresh token for a new access token."""

    def refresh(self, bundle: TokenBundle) -> TokenBundle: ...

    def revoke(self, bundle: TokenBundle) -> bool: ...


def looks_like_dead_grant(message: str) -> bool:
    """Whether an error means "this refresh token will never work again"."""
    lowered = message.lower()
    return any(marker in lowered for marker in _DEAD_GRANT_MARKERS)


#: Google's wording when a Workspace administrator, rather than the user, is refusing.
#: Worth separating out because the cure is not something the user can perform: no
#: amount of retrying, re-consenting or reconfiguring fixes an app the organisation has
#: not trusted, and telling someone to "try again" in that state wastes their evening.
_ADMIN_BLOCK_MARKERS = (
    "admin_policy_enforced",
    "org_internal",
    "blocked by your admin",
    "access_denied",
)


def looks_like_admin_block(message: str) -> bool:
    """Whether consent failed because an organisation policy refused it."""
    lowered = message.lower()
    return any(marker in lowered for marker in _ADMIN_BLOCK_MARKERS)


def consent_failure_remediation(message: str) -> str:
    """What to tell someone whose browser consent did not complete.

    Three genuinely different situations wear the same "sign-in failed" hat, and the
    right next step differs completely between them, so they are separated here rather
    than covered by one paragraph that is mostly irrelevant whichever one you hit.
    """
    if looks_like_admin_block(message):
        return (
            "Your Google Workspace administrator has not allowed this app. A school "
            "account is usually restricted to admin-approved apps: ask them to trust "
            "the OAuth client (Admin console > Security > Access and data control > "
            "API controls > Manage Third-Party App Access). Nothing on this machine "
            "can override that."
        )
    if "redirect_uri_mismatch" in message.lower():
        return (
            "The OAuth client is the wrong type. A loopback sign-in needs one created "
            "with application type 'Desktop app'; a 'Web application' client rejects "
            "it. Create a Desktop app client, then run `jarvis google setup`."
        )
    return (
        "If the consent screen is still in Testing, add the account you are signing in "
        "with as a test user, then run `jarvis classroom login` again."
    )


# --- the real implementations -------------------------------------------


#: oauthlib refuses a token whose granted scopes differ *in any way* from the requested
#: ones -- it raises a bare ``Warning`` from inside ``fetch_token`` and the credential is
#: lost. That guard is wrong for this application in both directions.
#:
#: Google's consent screen presents each non-identity scope as its own checkbox, so a
#: user who leaves one unticked gets a valid credential for a smaller set. Google may
#: also *add* scopes it considers implied. Neither is a security problem, and neither is
#: worth discarding a completed sign-in over: the failure surfaces as an unexplained
#: "sign-in did not complete" with nothing stored, which is the least actionable outcome
#: available.
#:
#: So the exchange runs with oauthlib's check relaxed and JARVIS checks the granted
#: scopes itself -- which is stricter, because it also refuses a *stored* credential
#: that lacks what a caller needs, and far more useful, because it can say which scopes
#: are missing instead of just refusing.
_RELAX_SCOPE_CHECK = "OAUTHLIB_RELAX_TOKEN_SCOPE"


@contextlib.contextmanager
def _oauthlib_scope_check_relaxed() -> Iterator[None]:
    """Relax oauthlib's all-or-nothing scope guard for the token exchange only.

    The switch is an environment variable read at exchange time, so it is process-wide
    while it is set. That is acceptable here and nowhere near a race: consent is an
    interactive flow a person drives one at a time, and the window is the few
    milliseconds of a single HTTP round trip. The previous value is restored either way.
    """
    previous = os.environ.get(_RELAX_SCOPE_CHECK)
    os.environ[_RELAX_SCOPE_CHECK] = "1"
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(_RELAX_SCOPE_CHECK, None)
        else:
            os.environ[_RELAX_SCOPE_CHECK] = previous


def _require_oauthlib() -> Any:
    try:
        from google_auth_oauthlib.flow import InstalledAppFlow
    except ImportError as exc:  # pragma: no cover - exercised by the doctor check
        raise GoogleAuthError(
            "the Google OAuth libraries are not installed.",
            remediation='Install them with: pip install -e ".[google]"',
        ) from exc
    return InstalledAppFlow


class InstalledAppAuthorizationFlow:
    """The loopback + PKCE flow, via Google's own ``InstalledAppFlow``.

    Blocking: it opens a browser and waits for a human. Callers run it off the event
    loop (:meth:`jarvis.google.service.GoogleAuthService.authenticate` does this with
    ``asyncio.to_thread``), so the Qt loop keeps painting while consent is on screen.
    """

    def __init__(
        self,
        client_config: dict[str, Any],
        *,
        host: str = "127.0.0.1",
        port: int = 0,
        timeout_s: float = 180.0,
        open_browser: bool = True,
        login_hint: str = "",
    ) -> None:
        self._client_config = client_config
        self._host = host
        self._port = port
        self._timeout_s = timeout_s
        self._open_browser = open_browser
        self._login_hint = login_hint.strip()

    def _authorization_parameters(self) -> dict[str, str]:
        """Extra query parameters for the authorization URL.

        ``prompt="select_account consent"`` is the part that matters, and it is set
        deliberately rather than left to Google's default:

        * **select_account** forces the account chooser to appear every time. Without
          it, a browser already signed in to one Google account is silently taken to be
          the intended one -- which is exactly wrong here, because the account that owns
          the Cloud project is routinely *not* the account whose Classroom you want to
          read. Skipping the chooser turns that mistake into a token stored under the
          wrong identity, and the symptom is an empty course list rather than an error.
        * **consent** guarantees a refresh token comes back. Google issues one on the
          first authorization and may omit it on later ones; without a refresh token
          every restart would need the browser again.

        ``login_hint`` pre-selects an account when the user has said which one they
        mean. It is a hint, not a restriction -- the chooser still appears, so a typo
        costs nothing.
        """
        params = {"prompt": "select_account consent"}
        if self._login_hint:
            params["login_hint"] = self._login_hint
        return params

    def authorize(self, scopes: tuple[str, ...]) -> TokenBundle:
        installed_app_flow = _require_oauthlib()
        try:
            flow = installed_app_flow.from_client_config(
                self._client_config,
                scopes=list(scopes),
                # PKCE. Google's docs mark it "recommended" for installed apps; there
                # is no reason for a new client not to use it.
                autogenerate_code_verifier=True,
            )
            with _oauthlib_scope_check_relaxed():
                credentials = flow.run_local_server(
                    host=self._host,
                    port=self._port,
                    open_browser=self._open_browser,
                    timeout_seconds=self._timeout_s,
                    authorization_prompt_message=(
                        "JARVIS is opening your browser to sign in to Google.\n"
                        "If it does not open, visit:\n  {url}"
                    ),
                    # Deliberately not "JARVIS is connected": at the moment this is
                    # rendered the browser's part is done but the token exchange has
                    # not happened yet, so it cannot promise a connection. Saying so
                    # in the tab is what stops a later failure looking impossible.
                    success_message=(
                        "Permissions received. You can close this tab -- "
                        "JARVIS will confirm in the terminal."
                    ),
                    # Passed through to the authorization URL by google-auth-oauthlib.
                    **self._authorization_parameters(),
                )
        except Exception as exc:
            # OAuth libraries raise with the token endpoint's full response attached.
            # Never let that reach a log line or the console unscrubbed.
            message = redact(exc)
            raise GoogleAuthError(
                f"Google sign-in did not complete: {message}",
                remediation=consent_failure_remediation(message),
            ) from None
        if credentials is None:
            raise GoogleAuthError("Google sign-in was cancelled or timed out.")
        return bundle_from_credentials(credentials, granted_scopes=scopes)


class GoogleTokenRefresher:
    """Refresh and revoke, using ``google-auth``'s own transport."""

    def refresh(self, bundle: TokenBundle) -> TokenBundle:
        if not bundle.refresh_token:
            raise ReauthenticationRequired(
                "there is no refresh token for this account.",
                remediation="Run `jarvis google login`.",
            )
        credentials = credentials_from_bundle(bundle)
        try:
            from google.auth.transport.requests import Request

            credentials.refresh(Request())
        except Exception as exc:
            message = redact(exc)
            if looks_like_dead_grant(message):
                raise GrantExpiredOrRevoked(
                    "Google has revoked or expired this authorisation.",
                    remediation="Run `jarvis google login` to sign in again.",
                ) from None
            raise GoogleAuthError(f"could not refresh the Google token: {message}") from None
        return bundle_from_credentials(credentials, granted_scopes=bundle.scopes, base=bundle)

    def revoke(self, bundle: TokenBundle) -> bool:
        """Ask Google to invalidate the grant. Best effort.

        A failure here is reported but does not stop the local credential being
        deleted: a user who says "log out" should end up logged out locally even if
        the machine is offline.
        """
        token = bundle.refresh_token or bundle.access_token
        if not token:
            return False
        try:
            import requests

            from jarvis.google.types import REVOKE_ENDPOINT

            response = requests.post(
                REVOKE_ENDPOINT,
                params={"token": token},
                headers={"content-type": "application/x-www-form-urlencoded"},
                timeout=10,
            )
            return bool(response.ok)
        except Exception as exc:
            log.warning("could not revoke the Google token remotely: %s", redact(exc))
            return False


# --- conversion between google-auth Credentials and TokenBundle --------


def credentials_from_bundle(bundle: TokenBundle) -> Any:
    """Build a ``google.oauth2.credentials.Credentials`` from stored state."""
    try:
        from google.oauth2.credentials import Credentials
    except ImportError as exc:  # pragma: no cover
        raise GoogleAuthError(
            "google-auth is not installed.",
            remediation='Install it with: pip install -e ".[google]"',
        ) from exc

    expiry = None
    if bundle.expiry is not None:
        from datetime import UTC, datetime

        # google-auth compares expiry against a naive UTC datetime.
        expiry = datetime.fromtimestamp(bundle.expiry, tz=UTC).replace(tzinfo=None)

    return Credentials(
        token=bundle.access_token,
        refresh_token=bundle.refresh_token,
        token_uri=bundle.token_uri,
        client_id=bundle.client_id,
        client_secret=bundle.client_secret,
        scopes=list(bundle.scopes) or None,
        expiry=expiry,
    )


def bundle_from_credentials(
    credentials: Any, *, granted_scopes: tuple[str, ...] = (), base: TokenBundle | None = None
) -> TokenBundle:
    """Capture a ``Credentials`` object back into a storable bundle.

    ``base`` carries forward the account id and the refresh token, because a refresh
    response does not always include a new refresh token -- and losing the old one
    would silently turn a working account into a re-login.
    """
    expiry = getattr(credentials, "expiry", None)
    expiry_ts: float | None = None
    if expiry is not None:
        from datetime import UTC

        naive_or_aware = expiry if expiry.tzinfo else expiry.replace(tzinfo=UTC)
        expiry_ts = naive_or_aware.timestamp()

    scopes = tuple(getattr(credentials, "scopes", None) or granted_scopes)
    return TokenBundle(
        account_id=base.account_id if base else "",
        refresh_token=getattr(credentials, "refresh_token", None)
        or (base.refresh_token if base else None),
        access_token=getattr(credentials, "token", None),
        token_uri=getattr(credentials, "token_uri", None)
        or (base.token_uri if base else "https://oauth2.googleapis.com/token"),
        client_id=getattr(credentials, "client_id", None) or (base.client_id if base else None),
        client_secret=getattr(credentials, "client_secret", None)
        or (base.client_secret if base else None),
        scopes=scopes,
        expiry=expiry_ts,
        id_token=getattr(credentials, "id_token", None) or (base.id_token if base else None),
    )
