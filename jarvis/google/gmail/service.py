"""Gmail, as domain operations rather than API calls.

Gmail's list endpoint returns *ids only*, so "show me my unread mail" is really two
round trips per message unless someone is careful about it. That is the main thing this
layer does: search once, then hydrate a bounded number of results with a metadata fetch
rather than a full one, because pulling twenty bodies to render twenty subject lines
would cost twenty times what the answer is worth.

**Bounded everywhere.** A mailbox is the largest thing JARVIS can reach, and "search my
email" is the easiest way to accidentally download all of it. So: a page cap, an item
cap, a per-message body cap applied at parse time, and a thread cap. Every result says
whether it was truncated.

**Which account.** Gmail reads the ``college`` role's account, resolved through
:mod:`jarvis.google.roles`. It does not fall back to another account when that role is
unbound -- reading the wrong mailbox returns a plausible answer rather than an error,
which is the one failure mode worth refusing outright.

**Everything read here is untrusted.** Subjects, senders, bodies and filenames are
written by whoever sent the mail. Nothing in this module interprets them, and the tools
above pass them through the agent's existing untrusted-content frame.
"""

from __future__ import annotations

import asyncio
import logging
import time as _time
from dataclasses import dataclass
from datetime import UTC, datetime, tzinfo
from typing import Any

from jarvis.config.settings import Settings
from jarvis.google.errors import (
    GoogleAuthError,
    GoogleNotConfigured,
    ReauthenticationRequired,
    ScopesMissing,
    reconnect_required,
)
from jarvis.google.gmail.api import GmailApi, GoogleGmailApi
from jarvis.google.gmail.errors import (
    GmailAuthorizationRequired,
    GmailError,
    GmailNotFound,
    GmailUnavailable,
)
from jarvis.google.gmail.models import Label, Message, MessageList, Thread
from jarvis.google.gmail.query import InvalidQuery, SearchTerms, validate
from jarvis.google.gmail.scopes import GMAIL_READONLY_SCOPES
from jarvis.google.pagination import DEFAULT_MAX_PAGES, collect
from jarvis.google.roles import AccountRole
from jarvis.google.service import GoogleAuthService
from jarvis.google.timezones import resolve_timezone

log = logging.getLogger("jarvis.google.gmail.service")

#: Which of the user's Google accounts holds the mail JARVIS reads.
GMAIL_ROLE = AccountRole.COLLEGE


@dataclass(frozen=True)
class LabelList:
    labels: list[Label]


class _Cache:
    """A very small TTL cache. Not persisted, not clever, dies with the process."""

    def __init__(self, ttl_s: float) -> None:
        self._ttl = ttl_s
        self._entries: dict[str, tuple[float, Any]] = {}

    def get(self, key: str) -> Any | None:
        if self._ttl <= 0:
            return None
        entry = self._entries.get(key)
        if entry is None:
            return None
        stored_at, value = entry
        if _time.monotonic() - stored_at > self._ttl:
            self._entries.pop(key, None)
            return None
        return value

    def put(self, key: str, value: Any) -> None:
        if self._ttl > 0:
            self._entries[key] = (_time.monotonic(), value)

    def clear(self) -> None:
        self._entries.clear()


class GmailService:
    """Read-only Gmail, in domain terms.

    ``api`` and ``clock`` are injected so the whole class can be driven without a
    network: the tests build it over a fake :class:`~.api.GmailApi`.
    """

    def __init__(
        self,
        auth: GoogleAuthService,
        settings: Settings,
        *,
        api: GmailApi | None = None,
        clock: Any = None,
    ) -> None:
        self._auth = auth
        self._settings = settings
        self._api = api
        self._now = clock or (lambda: datetime.now(UTC))
        cfg = settings.google.gmail
        self._cache = _Cache(cfg.cache_ttl_s)
        self._max_results = cfg.max_results
        self._max_thread_messages = cfg.max_thread_messages

    # --- context ---------------------------------------------------------

    @property
    def timezone(self) -> tzinfo:
        return resolve_timezone(
            self._settings.google.gmail.timezone, self._settings.google.timezone
        )

    def scopes(self) -> tuple[str, ...]:
        return GMAIL_READONLY_SCOPES

    @property
    def role(self) -> AccountRole:
        return GMAIL_ROLE

    def account_id(self) -> str | None:
        """Which account this service reads, or ``None`` if the role is unbound."""
        return self._auth.account_for_role(GMAIL_ROLE)

    # --- authorisation ---------------------------------------------------

    async def ensure_api(self) -> GmailApi:
        """The authenticated client, or a clean explanation of what is missing."""
        if self._api is not None:
            return self._api
        account = self.account_id()
        if account is None:
            raise self._no_account_error()
        try:
            credentials = await self._auth.credentials_for(
                GMAIL_READONLY_SCOPES, account_id=account
            )
        except ReauthenticationRequired as exc:
            raise self._authorization_error(account, exc) from None
        except GoogleNotConfigured as exc:
            raise GmailAuthorizationRequired(
                exc.message, remediation=exc.remediation or ""
            ) from None
        except GoogleAuthError as exc:
            raise GmailError(exc.message, remediation=exc.remediation or "") from None

        return await asyncio.to_thread(GoogleGmailApi, credentials)

    def _no_account_error(self) -> GmailAuthorizationRequired:
        return GmailAuthorizationRequired(
            "no Google account is connected for mail.",
            remediation=(
                "Run `jarvis gmail login` and sign in with the account whose mail you "
                "want JARVIS to read."
            ),
        )

    def _authorization_error(
        self, account: str, cause: ReauthenticationRequired
    ) -> GmailAuthorizationRequired:
        """Distinguish "not signed in" from "signed in without the Gmail scope"."""
        status = self._auth.status(account)
        if status.identity is None:
            return self._no_account_error()
        if not isinstance(cause, ScopesMissing):
            # Not a consent-screen problem: the stored authorization is dead or unusable
            # (`cause` says which), so the answer is a reconnect, not a ticked box.
            message, remediation = reconnect_required(
                status.identity.label(), "Gmail", "jarvis gmail login", cause
            )
            return GmailAuthorizationRequired(message, remediation=remediation)
        # What the stored credential actually lacks -- not the account row's copy, which
        # can claim more than the credential holds.
        missing = list(cause.missing)
        return GmailAuthorizationRequired(
            f"{status.identity.label()} is signed in, but has not granted permission to "
            f"read mail ({len(missing)} scope(s) missing).",
            remediation=(
                "Run `jarvis gmail login` and tick the mail permission on Google's "
                "consent screen -- it is not ticked by default. Existing access to "
                "Classroom and Calendar is kept."
            ),
        )

    async def authorize(self, *, login_hint: str = "") -> str:
        """Run the consent flow for the Gmail scope. Returns the account label.

        Additive and role-scoped: the request unions the Gmail scope with whatever the
        *college* account already holds, so authorising mail cannot cost the user their
        Classroom or Calendar access, and signing in as a different account is refused
        rather than silently rebinding the role.
        """
        identity = await self._auth.authenticate(
            GMAIL_READONLY_SCOPES, login_hint=login_hint, role=GMAIL_ROLE
        )
        self._cache.clear()
        return identity.label()

    async def status(self) -> dict[str, Any]:
        """A safe summary for the CLI and the doctor. Carries no credential."""
        account = self.account_id()
        auth_status = self._auth.status(account) if account else self._auth.status()
        granted = set(auth_status.scopes) if account else set()
        missing = [s for s in GMAIL_READONLY_SCOPES if s not in granted]
        return {
            "role": GMAIL_ROLE.value,
            "account": (
                auth_status.identity.label()
                if account and auth_status.identity
                else None
            ),
            "account_id": account,
            "auth_state": auth_status.state.value if account else "not_authenticated",
            "client_installed": gmail_client_available(),
            "scopes_granted": [s for s in GMAIL_READONLY_SCOPES if s in granted],
            "scopes_missing": missing,
            "authorized": bool(
                account
                and auth_status.state.is_usable
                and not missing
                and gmail_client_available()
            ),
            "timezone": str(self.timezone),
            "workspace_domain": (
                auth_status.identity.hosted_domain
                if account and auth_status.identity
                else None
            ),
        }

    # --- reading ---------------------------------------------------------

    async def search(
        self,
        terms: SearchTerms | None = None,
        *,
        query: str | None = None,
        limit: int | None = None,
        with_bodies: bool = False,
    ) -> MessageList:
        """Find messages. Ids from Gmail, then a bounded hydration pass.

        ``with_bodies`` is off by default and should stay that way for list views: a
        full fetch per hit turns one question into twenty round trips and fills a turn
        with quoted reply chains.
        """
        try:
            built = validate(query) if query is not None else (terms or SearchTerms()).build()
        except InvalidQuery as exc:
            raise GmailError(str(exc)) from None

        wanted = max(1, min(limit or self._max_results, self._max_results))
        key = f"search:{built}:{wanted}:{with_bodies}"
        if (cached := self._cache.get(key)) is not None:
            return cached

        api = await self.ensure_api()
        result = await asyncio.to_thread(self._collect_ids, api, built, wanted)

        ids = [
            str(item["id"])
            for item in result.items[:wanted]
            if isinstance(item, dict) and item.get("id")
        ]
        messages = await asyncio.to_thread(self._hydrate, api, ids, with_bodies)
        listing = MessageList(
            messages=messages,
            truncated=result.truncated or len(result.items) > wanted,
            query=built,
        )
        self._cache.put(key, listing)
        return listing

    def _collect_ids(self, api: GmailApi, query: str, wanted: int) -> Any:
        from jarvis.google.gmail.api import MESSAGES_PAGE_SIZE

        return collect(
            lambda token: api.list_messages(
                query=query, page_token=token, page_size=min(MESSAGES_PAGE_SIZE, wanted)
            ),
            max_pages=DEFAULT_MAX_PAGES,
            max_items=wanted,
        )

    def _hydrate(self, api: GmailApi, ids: list[str], with_bodies: bool) -> list[Message]:
        """Fetch each id. One malformed message costs that message, not the search."""
        out: list[Message] = []
        for message_id in ids:
            try:
                raw = api.get_message(message_id=message_id, full=with_bodies)
            except GmailNotFound:
                continue
            message = Message.from_api(raw)
            if message is not None:
                out.append(message)
        # Newest first, which is what every question about mail means. Messages with no
        # date sort last rather than being dropped.
        out.sort(
            key=lambda m: m.received_at or datetime.min.replace(tzinfo=UTC), reverse=True
        )
        return out

    async def get_message(self, message_id: str) -> Message | None:
        """One message in full, body included and bounded."""
        api = await self.ensure_api()
        try:
            raw = await asyncio.to_thread(api.get_message, message_id=message_id, full=True)
        except GmailNotFound:
            return None
        return Message.from_api(raw)

    async def get_thread(self, thread_id: str) -> Thread | None:
        """A conversation, capped at ``max_thread_messages``.

        A long thread is mostly the same text quoted repeatedly, so the cap costs very
        little and stops one question consuming a whole context window.
        """
        api = await self.ensure_api()
        try:
            raw = await asyncio.to_thread(api.get_thread, thread_id=thread_id)
        except GmailNotFound:
            return None
        if not isinstance(raw, dict):
            return None

        entries = raw.get("messages") or []
        parsed = [m for m in (Message.from_api(e) for e in entries) if m is not None]
        parsed.sort(key=lambda m: m.received_at or datetime.min.replace(tzinfo=UTC))
        capped = parsed[: self._max_thread_messages]
        return Thread(
            thread_id=str(raw.get("id") or thread_id),
            messages=capped,
            truncated=len(parsed) > len(capped),
        )

    async def list_labels(self) -> LabelList:
        """Every label, user-created and system."""
        if (cached := self._cache.get("labels")) is not None:
            return cached
        api = await self.ensure_api()
        raw = await asyncio.to_thread(api.list_labels)
        labels = [label for label in (Label.from_api(entry) for entry in raw) if label]
        # User labels first -- they are the ones a person means -- then alphabetical.
        labels.sort(key=lambda label: (label.is_system, label.name.lower()))
        listing = LabelList(labels=labels)
        self._cache.put("labels", listing)
        return listing

    async def mailbox_address(self) -> str | None:
        """Which mailbox this actually is, according to Google.

        Worth having as a separate check: it is the one answer that comes from the API
        rather than from JARVIS's own records, so it confirms the role binding really
        does point where the account row claims.
        """
        api = await self.ensure_api()
        profile = await asyncio.to_thread(api.get_profile)
        address = profile.get("emailAddress")
        return str(address) if address else None

    # --- the questions people ask ----------------------------------------

    async def unread(self, *, limit: int | None = None) -> MessageList:
        return await self.search(SearchTerms(unread_only=True), limit=limit)

    async def recent(self, *, days: int = 7, limit: int | None = None) -> MessageList:
        return await self.search(SearchTerms(newer_than_days=days), limit=limit)

    async def from_sender(
        self, sender: str, *, unread_only: bool = False, limit: int | None = None
    ) -> MessageList:
        return await self.search(
            SearchTerms(sender=sender, unread_only=unread_only), limit=limit
        )


def build_gmail_service(
    settings: Settings, auth: GoogleAuthService | None = None, **kwargs: Any
) -> GmailService:
    """Assemble a service against the real auth stack."""
    if auth is None:
        auth = GoogleAuthService(settings)
    return GmailService(auth, settings, **kwargs)


def gmail_client_available() -> bool:
    try:
        import googleapiclient  # noqa: F401
    except ImportError:
        return False
    return True


__all__ = [
    "GMAIL_ROLE",
    "GmailService",
    "GmailUnavailable",
    "LabelList",
    "build_gmail_service",
    "gmail_client_available",
]
