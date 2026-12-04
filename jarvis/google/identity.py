"""Who does this credential belong to?

Answered by Google's OpenID Connect **UserInfo** endpoint, which is the supported way
to identify the holder of an access token and needs no extra client library -- just an
authorised HTTP GET. That is why ``google-api-python-client`` is not a dependency of
this project.

Only four fields are kept: the ``sub`` claim (the stable account id, which is *not* the
email address -- a user can change that), the email, the display name, and ``hd``, the
hosted domain. Google also returns a picture URL, a locale and a given/family name
split; none of it would make JARVIS more useful, so none of it is stored.

``hd`` is kept for one reason: it is the only reliable signal that an account is
administered by an organisation, and that changes what a permission failure means. On a
school account an administrator can block the app no matter what the user consents to,
and that is worth saying plainly instead of suggesting they sign in again.
"""

from __future__ import annotations

import logging
from typing import Any, Protocol

from jarvis.google.errors import GoogleAuthError
from jarvis.google.redact import redact
from jarvis.google.types import USERINFO_ENDPOINT, AccountIdentity, TokenBundle

log = logging.getLogger("jarvis.google.identity")


class IdentityLookup(Protocol):
    """Resolves a credential to an account identity. Injectable for tests."""

    def identify(self, bundle: TokenBundle) -> AccountIdentity: ...


class UserInfoIdentityLookup:
    """The real one: an authorised GET against the OpenID userinfo endpoint."""

    def __init__(self, timeout_s: float = 15.0) -> None:
        self._timeout_s = timeout_s

    def identify(self, bundle: TokenBundle) -> AccountIdentity:
        from jarvis.google.flow import credentials_from_bundle

        try:
            from google.auth.transport.requests import AuthorizedSession
        except ImportError as exc:  # pragma: no cover
            raise GoogleAuthError(
                "google-auth is not installed.",
                remediation='Install it with: pip install -e ".[google]"',
            ) from exc

        try:
            session = AuthorizedSession(credentials_from_bundle(bundle))
            response = session.get(USERINFO_ENDPOINT, timeout=self._timeout_s)
            response.raise_for_status()
            payload: Any = response.json()
        except Exception as exc:
            raise GoogleAuthError(
                f"could not read the Google account identity: {redact(exc)}"
            ) from None

        return identity_from_userinfo(payload)


def identity_from_userinfo(payload: object) -> AccountIdentity:
    """Map a userinfo response onto :class:`AccountIdentity`, tolerating omissions.

    Google is explicit that users and their organisations may withhold fields, so
    everything except ``sub`` is optional -- and a response without ``sub`` is not
    usable, because there would be nothing stable to key the account on.
    """
    if not isinstance(payload, dict):
        raise GoogleAuthError("the Google account identity response was not an object.")
    subject = payload.get("sub")
    if not subject:
        raise GoogleAuthError(
            "the Google account identity response had no subject claim.",
            remediation="Ensure the 'openid' scope is requested.",
        )
    return AccountIdentity(
        account_id=str(subject),
        email=_optional_str(payload.get("email")),
        display_name=_optional_str(payload.get("name")),
        hosted_domain=_optional_str(payload.get("hd")),
    )


def _optional_str(value: object) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None
