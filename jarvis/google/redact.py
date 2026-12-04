"""Keeping credentials out of text that gets logged, printed, or shown.

Two layers, because there are two ways a token escapes:

* **Structural** -- something formats a dict or a URL that happens to contain a token.
  :func:`redact` catches the well-known shapes (``refresh_token=...``,
  ``"access_token": "..."``, ``client_secret=...``, a bare ``ya29.`` access token) and
  replaces the value.
* **Known values** -- a token we are holding right now appears verbatim in a message.
  :class:`SecretRedactingFilter` is installed on the logging handlers and is told the
  exact strings to blank out, so even an unrecognised shape cannot get through.

Neither is a substitute for not logging secrets in the first place. They are the net
under the tightrope: OAuth libraries raise exceptions carrying token-endpoint
responses, and those exceptions get logged by code that has no idea what is in them.
"""

from __future__ import annotations

import logging
import re
import threading

_PLACEHOLDER = "[redacted]"

#: Google access tokens start ya29.; refresh tokens start 1// . Both are matched on
#: their own so a bare token in a message is caught without any surrounding key name.
_VALUE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"ya29\.[A-Za-z0-9._\-]{10,}"),
    re.compile(r"\b1//[A-Za-z0-9._\-]{10,}"),
    # A Google OAuth desktop client secret, as issued (GOCSPX-...).
    re.compile(r"\bGOCSPX-[A-Za-z0-9._\-]{5,}"),
)

#: key=value in a query string or form body.
_PAIR_PATTERN = re.compile(
    r"\b(access_token|refresh_token|id_token|client_secret|code_verifier|code|"
    r"assertion|token)\b(\s*[=:]\s*)(\"?)([^\s&\"',}]+)(\"?)",
    re.IGNORECASE,
)


def redact(text: object) -> str:
    """Return ``text`` with anything credential-shaped replaced.

    Accepts any object so it can wrap ``str(exc)`` at a call site that has no idea
    what type it is holding.
    """
    out = str(text)
    for pattern in _VALUE_PATTERNS:
        out = pattern.sub(_PLACEHOLDER, out)
    return _PAIR_PATTERN.sub(
        lambda m: f"{m.group(1)}{m.group(2)}{m.group(3)}{_PLACEHOLDER}{m.group(5)}", out
    )


class SecretRedactingFilter(logging.Filter):
    """Blanks known secret values out of every log record.

    Registered on the ``jarvis`` logger's handlers at startup. Values are added as they
    become known -- when a token is loaded or minted -- so this catches the case
    :func:`redact` cannot: a token in a shape nobody anticipated.

    Mutating the record's ``msg``/``args`` is deliberate. Formatting first and setting
    ``record.msg`` to the result would be simpler, but it breaks handlers that format
    lazily, and this filter runs on every log line in the process.
    """

    def __init__(self) -> None:
        super().__init__()
        self._lock = threading.Lock()
        self._secrets: set[str] = set()

    def add_secret(self, value: str | None) -> None:
        """Register a value that must never appear in a log line."""
        if not value or len(value) < 8:
            return  # too short to be a credential, and too likely to hit real words
        with self._lock:
            self._secrets.add(value)

    def forget(self, value: str | None) -> None:
        if not value:
            return
        with self._lock:
            self._secrets.discard(value)

    def clear(self) -> None:
        with self._lock:
            self._secrets.clear()

    def _scrub(self, text: str) -> str:
        with self._lock:
            secrets = tuple(self._secrets)
        for secret in secrets:
            if secret in text:
                text = text.replace(secret, _PLACEHOLDER)
        return text

    def _scrub_arg(self, value: object) -> object:
        """Scrub one format argument, **preserving its type when it is clean**.

        Returning ``str(value)`` unconditionally would be simpler and wrong: it turns
        an int into a string and breaks every ``log.info("...%d", n)`` call in the
        process. Only an argument that actually contains a registered secret is
        replaced -- and an int cannot contain one.
        """
        text = value if isinstance(value, str) else str(value)
        scrubbed = self._scrub(text)
        return scrubbed if scrubbed != text else value

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = self._scrub(record.msg)
        if record.args:
            if isinstance(record.args, dict):
                record.args = {k: self._scrub_arg(v) for k, v in record.args.items()}
            elif isinstance(record.args, tuple):
                record.args = tuple(self._scrub_arg(a) for a in record.args)
        if record.exc_text:
            record.exc_text = self._scrub(record.exc_text)
        return True


#: The process-wide instance. One filter, shared by every handler, so a secret only
#: has to be registered once.
SECRET_FILTER = SecretRedactingFilter()
