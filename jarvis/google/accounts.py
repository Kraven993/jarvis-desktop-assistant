"""Non-secret metadata about connected Google accounts.

This is the half of the account record that is safe to keep in ``jarvis.db``: who
signed in, which scopes they granted, when it last refreshed, what went wrong last
time. It exists so ``jarvis google status`` and ``jarvis doctor`` can answer their
questions without touching -- or decrypting -- a credential.

The credential itself lives in :mod:`jarvis.google.tokenstore`. There is no token
column in this table and there will not be one.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import time
from dataclasses import dataclass

from jarvis.google.roles import AccountRole
from jarvis.google.types import AccountIdentity
from jarvis.memory.store import MemoryStore

log = logging.getLogger("jarvis.google.accounts")


@dataclass(frozen=True)
class AccountRecord:
    """One row of ``google_accounts``. Contains nothing secret."""

    account_id: str
    email: str | None
    display_name: str | None
    scopes: tuple[str, ...]
    connected_at: float
    last_refresh_at: float | None
    last_error: str | None
    is_default: bool
    hosted_domain: str | None = None
    role: AccountRole | None = None

    @property
    def identity(self) -> AccountIdentity:
        return AccountIdentity(
            account_id=self.account_id,
            email=self.email,
            display_name=self.display_name,
            hosted_domain=self.hosted_domain,
        )


class AccountRepository:
    """Reads and writes ``google_accounts`` in the existing database."""

    def __init__(self, store: MemoryStore) -> None:
        self._store = store

    def upsert(
        self,
        identity: AccountIdentity,
        scopes: tuple[str, ...],
        *,
        make_default: bool = True,
        role: AccountRole | None = None,
    ) -> AccountRecord:
        now = time.time()
        self._store.execute(
            """
            INSERT INTO google_accounts
                (account_id, email, display_name, scopes, connected_at, last_refresh_at,
                 last_error, is_default, hosted_domain, role)
            VALUES (?, ?, ?, ?, ?, ?, NULL, ?, ?, ?)
            ON CONFLICT(account_id) DO UPDATE SET
                email = excluded.email,
                display_name = excluded.display_name,
                scopes = excluded.scopes,
                last_refresh_at = excluded.last_refresh_at,
                hosted_domain = excluded.hosted_domain,
                -- COALESCE, not excluded.role: re-authorising an account must never
                -- clear the role it already has just because the caller did not repeat
                -- it. A role changes only when someone sets it deliberately.
                role = COALESCE(excluded.role, google_accounts.role),
                last_error = NULL
            """,
            (
                identity.account_id,
                identity.email,
                identity.display_name,
                json.dumps(sorted(scopes)),
                now,
                now,
                1 if make_default else 0,
                identity.hosted_domain,
                role.value if role else None,
            ),
        )
        if make_default:
            self.set_default(identity.account_id)
        record = self.get(identity.account_id)
        assert record is not None  # just written
        return record

    def get(self, account_id: str) -> AccountRecord | None:
        rows = self._store.query(
            "SELECT * FROM google_accounts WHERE account_id = ?", (account_id,)
        )
        return _to_record(rows[0]) if rows else None

    def all(self) -> list[AccountRecord]:
        rows = self._store.query(
            "SELECT * FROM google_accounts ORDER BY is_default DESC, connected_at DESC"
        )
        return [_to_record(row) for row in rows]

    def default(self) -> AccountRecord | None:
        rows = self._store.query(
            "SELECT * FROM google_accounts WHERE is_default = 1 LIMIT 1"
        )
        if rows:
            return _to_record(rows[0])
        remaining = self.all()
        return remaining[0] if remaining else None

    def for_role(self, role: AccountRole) -> AccountRecord | None:
        """The account bound to a role, or ``None``.

        Ordered by ``connected_at`` so that if two rows somehow carry the same role,
        the most recently connected wins deterministically rather than by table order.
        """
        rows = self._store.query(
            "SELECT * FROM google_accounts WHERE role = ? ORDER BY connected_at DESC",
            (role.value,),
        )
        return _to_record(rows[0]) if rows else None

    def set_role(self, account_id: str, role: AccountRole) -> None:
        """Bind an account to a role, releasing any other account holding it.

        A role names one account. Leaving two rows claiming ``personal`` would put the
        resolution back into "whichever the database returns first", which is the
        ambiguity roles exist to remove.
        """
        self._store.execute(
            "UPDATE google_accounts SET role = NULL WHERE role = ? AND account_id != ?",
            (role.value, account_id),
        )
        self._store.execute(
            "UPDATE google_accounts SET role = ? WHERE account_id = ?",
            (role.value, account_id),
        )

    def set_default(self, account_id: str) -> None:
        self._store.execute("UPDATE google_accounts SET is_default = 0")
        self._store.execute(
            "UPDATE google_accounts SET is_default = 1 WHERE account_id = ?", (account_id,)
        )

    def mark_refreshed(self, account_id: str) -> None:
        self._store.execute(
            "UPDATE google_accounts SET last_refresh_at = ?, last_error = NULL "
            "WHERE account_id = ?",
            (time.time(), account_id),
        )

    def mark_error(self, account_id: str, message: str) -> None:
        """Record why the last attempt failed. ``message`` must already be redacted."""
        self._store.execute(
            "UPDATE google_accounts SET last_error = ? WHERE account_id = ?",
            (message[:500], account_id),
        )

    def remove(self, account_id: str) -> bool:
        cursor = self._store.execute(
            "DELETE FROM google_accounts WHERE account_id = ?", (account_id,)
        )
        return cursor.rowcount > 0


def _to_record(row: sqlite3.Row) -> AccountRecord:
    try:
        scopes = tuple(str(s) for s in json.loads(row["scopes"] or "[]"))
    except (ValueError, TypeError):
        scopes = ()
    return AccountRecord(
        account_id=str(row["account_id"]),
        email=row["email"],
        display_name=row["display_name"],
        scopes=scopes,
        connected_at=float(row["connected_at"]),
        last_refresh_at=(
            float(row["last_refresh_at"]) if row["last_refresh_at"] is not None else None
        ),
        last_error=row["last_error"],
        is_default=bool(row["is_default"]),
        hosted_domain=_column(row, "hosted_domain"),
        role=AccountRole.coerce(_column(row, "role")),
    )


def _column(row: sqlite3.Row, name: str) -> str | None:
    """Read a column that a hand-built row may not carry.

    Migrations run before any query, so against the real database this never misses.
    A row assembled by a fixture need not carry every optional column, and a status
    listing is not worth crashing over one.
    """
    try:
        value = row[name]
    except (IndexError, KeyError):
        return None
    return str(value) if value else None
