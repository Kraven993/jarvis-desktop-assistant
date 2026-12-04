"""Exactly which Gmail access JARVIS asks for.

One scope: ``gmail.readonly``.

**It is a RESTRICTED scope, and there is no way around that.** Google puts Gmail scopes
in three tiers, and the read-only ones sit in the strictest:

===============================  ============  =====================================
``gmail.labels``                 non-sensitive labels only, no messages
``gmail.metadata``               restricted    headers and labels, **no body**, and
                                               ``q`` search is refused outright
``gmail.readonly``               restricted    read messages, threads, labels
``gmail.modify`` / ``compose``   restricted    write access -- never requested here
===============================  ============  =====================================

``gmail.metadata`` looks like the narrower choice and was considered first. It is not
usable: Google documents that the ``q`` parameter "cannot be used when accessing the API
using the gmail.metadata scope", which removes search entirely -- no "unread from my
professor", no "anything about the assignment" -- and it never returns a body, so a
message could be listed but not read. An integration that can neither search nor read is
not the narrower version of this one; it is a different, useless one.

So ``gmail.readonly`` is the narrowest scope that supports the actual requirement. What
"restricted" means in practice:

* a **published** app needs restricted-scope OAuth verification, which involves a
  security assessment;
* an app in **Testing** works for accounts listed as test users, which is how this one
  runs -- no verification, capped at 100 users, and refresh tokens expire after 7 days;
* a Workspace administrator can block restricted scopes for the whole domain
  independently of anything on this machine.

All three are worth knowing before you sign in, which is why they are written down here
rather than discovered later.

:func:`assert_read_only` enforces the set at import, so a future edit that reaches for
``gmail.modify`` on the way to fixing something else fails the test suite.
"""

from __future__ import annotations

_PREFIX = "https://www.googleapis.com/auth/"

#: Read messages, threads and labels. Cannot send, modify, label, archive or delete.
GMAIL_READONLY = f"{_PREFIX}gmail.readonly"

#: The complete set. Passed to ``credentials_for`` / ``authenticate``.
GMAIL_READONLY_SCOPES: tuple[str, ...] = (GMAIL_READONLY,)

#: The closed set of what may be requested. An allow-list rather than a suffix check:
#: ``gmail.settings.basic`` contains no write verb in its name and grants filters,
#: forwarding and vacation settings.
_ALLOWED = frozenset(GMAIL_READONLY_SCOPES)

#: Scope fragments that are mutations, other products, or reach past reading mail.
_FORBIDDEN_MARKERS = (
    "gmail.send",
    "gmail.compose",
    "gmail.insert",
    "gmail.modify",
    "gmail.settings",
    "gmail.addons",
    "mail.google.com",
    "drive",
    "calendar",
    "classroom",
    "contacts",
)


def assert_read_only(scopes: tuple[str, ...] = GMAIL_READONLY_SCOPES) -> None:
    """Raise unless every scope is the one read-only Gmail scope.

    Called at import and asserted by the test suite. ``https://mail.google.com/`` is
    called out explicitly because it is the full-mailbox scope and, uniquely among
    Google's scopes, its string contains neither a product path nor a verb -- a naive
    "does it end in .readonly" check would not catch it, and it grants deletion.
    """
    for scope in scopes:
        lowered = scope.lower()
        for marker in _FORBIDDEN_MARKERS:
            if marker in lowered:
                raise ValueError(
                    f"{scope!r} reaches beyond reading the user's own mail ({marker!r})."
                )
        if not scope.startswith(f"{_PREFIX}gmail."):
            raise ValueError(f"{scope!r} is not a Gmail scope")
        if not scope.endswith(".readonly"):
            raise ValueError(
                f"{scope!r} is not read-only. This phase may not request write access."
            )
        if scope not in _ALLOWED:
            raise ValueError(
                f"{scope!r} is not the Gmail scope this phase declared. Adding one is a "
                "deliberate decision, not an import-time surprise."
            )


assert_read_only()
