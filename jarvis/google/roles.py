"""Which Google account a service should use, named rather than guessed.

One person routinely has two Google accounts that mean different things: a school or
work account that owns their coursework and timetable, and a personal one that owns
their files. JARVIS has to read from both, and the *only* dangerous way to decide which
is "whichever was connected last".

That is what a role fixes. A service declares the role it reads from -- Gmail, Classroom
and Calendar read the ``college`` account; Drive reads the ``personal`` one -- and the
account bound to that role is the account used. Signing in to a second Google account
cannot re-point the first one's services, because nothing resolves through "the default"
any more.

**The failure this exists to prevent is silent.** Reading the wrong mailbox does not
raise; it returns an empty list, or somebody else's inbox, and the answer looks fine.
So the rules here are deliberately strict:

* a role with an account bound to it resolves to that account and nothing else;
* a role with no account bound refuses, naming the command that fixes it, rather than
  falling back to another account;
* the one exception is a single-account install, where there is no ambiguity to get
  wrong -- the sole account answers for any role, and says in the log that it did.

The labels are the user's vocabulary, not a taxonomy. They are arbitrary strings with
stable meaning, stored on the account row.
"""

from __future__ import annotations

import logging
from enum import StrEnum

log = logging.getLogger("jarvis.google.roles")


class AccountRole(StrEnum):
    """What a connected Google account is *for*."""

    COLLEGE = "college"
    """The school or work account: coursework, timetable, institutional mail."""

    PERSONAL = "personal"
    """The everyday account: personal files and mail."""

    @classmethod
    def coerce(cls, value: object) -> AccountRole | None:
        """Read a role from configuration or a database row, tolerating rubbish."""
        if value is None:
            return None
        text = str(value).strip().lower()
        if not text:
            return None
        try:
            return cls(text)
        except ValueError:
            log.warning("unknown Google account role %r; ignoring it", text)
            return None

    def describe(self) -> str:
        return {
            AccountRole.COLLEGE: "college / work account",
            AccountRole.PERSONAL: "personal account",
        }[self]


def infer_role(hosted_domain: str | None) -> AccountRole:
    """Guess a role from the OpenID ``hd`` claim.

    Used in exactly two places: backfilling accounts that predate roles, and choosing a
    default at sign-in when the caller did not say. An account administered by an
    organisation is the college one; anything else is personal. It is a guess, it is
    recorded as one, and it can be overridden -- but it is right often enough that it
    saves the user a decision they should not have to think about.
    """
    return AccountRole.COLLEGE if (hosted_domain or "").strip() else AccountRole.PERSONAL
