"""The only place a Gmail client object exists.

Everything above this file works in :mod:`.models` dataclasses. Everything below is
``googleapiclient``. That line is the point of the module: a small, fully mockable
surface (:class:`GmailApi`), so the service and tool layers can be tested end to end
without a network, and exactly one file to read when asking "can JARVIS send mail?".

**The answer is no, structurally.** This protocol declares five methods and all five are
``list`` or ``get``. There is no ``send``, ``insert``, ``modify``, ``trash``, ``untrash``,
``delete``, ``batchModify``, ``drafts``, ``settings``, ``filters``, ``forwardingAddresses``
or ``sendAs`` anywhere -- not commented out, not behind a flag. The discovery client
makes every one of those available on the resource object it builds; nothing here calls
them, and adding one would mean adding a method to a protocol whose docstring says it
must not exist.

Two more structural points:

* **The user is always the literal ``"me"``.** There is no parameter, on any method
  here, that could name another mailbox. Even with a scope that permitted it, this
  layer could not ask for someone else's mail.
* **Spam and trash are excluded at the API call**, not filtered afterwards, so they are
  never fetched at all. The query validator refuses the operators that would reach them;
  this is the second of the two locks.
"""

from __future__ import annotations

import logging
from typing import Any, Protocol

from jarvis.google.gmail.errors import (
    GmailApiDisabled,
    GmailAuthorizationRequired,
    GmailError,
    GmailNotFound,
    GmailPermissionDenied,
    GmailRateLimited,
    GmailTransientError,
    GmailUnavailable,
)
from jarvis.google.pagination import Page
from jarvis.google.redact import redact

log = logging.getLogger("jarvis.google.gmail.api")

#: Gmail's literal for "whoever is holding this token". The only mailbox identifier
#: this module will ever send.
ME = "me"

#: Gmail caps a message list page at 500. 100 is its default and is more than any
#: question here needs in one round trip.
MESSAGES_PAGE_SIZE = 100

#: ``format`` values for messages.get. ``full`` returns the parsed MIME tree;
#: ``metadata`` returns headers only and is what a list view is enriched with, because
#: fetching bodies for twenty search hits would cost twenty times what it is worth.
FORMAT_FULL = "full"
FORMAT_METADATA = "metadata"


class GmailApi(Protocol):
    """Read-only access to Gmail. Five methods, all of them reads."""

    def list_messages(
        self, *, query: str, page_token: str | None, page_size: int
    ) -> Page: ...

    def get_message(self, *, message_id: str, full: bool) -> dict[str, Any]: ...

    def get_thread(self, *, thread_id: str) -> dict[str, Any]: ...

    def list_labels(self) -> list[dict[str, Any]]: ...

    def get_profile(self) -> dict[str, Any]: ...


class GoogleGmailApi:
    """The real one: Google's discovery client, wrapped and narrowed.

    Blocking. Callers run it through ``asyncio.to_thread`` -- the same boundary the TTS,
    command, Classroom and Calendar layers use -- so the Qt loop keeps painting while a
    request is in flight.
    """

    def __init__(self, credentials: Any) -> None:
        try:
            from googleapiclient.discovery import build
        except ImportError as exc:
            raise GmailUnavailable(
                "the Google API client is not installed.",
                remediation='Install it with: pip install -e ".[gmail]"',
            ) from exc

        try:
            self._service = build(
                "gmail", "v1", credentials=credentials, cache_discovery=False
            )
        except Exception as exc:
            raise _translate(exc, "could not connect to Gmail") from None

    # --- messages --------------------------------------------------------

    def list_messages(
        self, *, query: str, page_token: str | None, page_size: int = MESSAGES_PAGE_SIZE
    ) -> Page:
        """Message ids matching a search. Ids only -- Gmail's list does not return bodies."""
        request = self._service.users().messages().list(
            userId=ME,
            q=query or None,
            maxResults=min(page_size, 500),
            pageToken=page_token,
            # Never fetch spam or deleted mail. The query validator refuses the
            # operators that would reach them; this makes it impossible rather than
            # merely disallowed.
            includeSpamTrash=False,
        )
        payload = self._execute(request, "search your mail")
        return Page(
            items=payload.get("messages") or [],
            next_page_token=payload.get("nextPageToken"),
        )

    def get_message(self, *, message_id: str, full: bool = True) -> dict[str, Any]:
        request = self._service.users().messages().get(
            userId=ME,
            id=message_id,
            format=FORMAT_FULL if full else FORMAT_METADATA,
        )
        return self._execute(request, "read that message")

    def get_thread(self, *, thread_id: str) -> dict[str, Any]:
        request = self._service.users().threads().get(
            userId=ME, id=thread_id, format=FORMAT_FULL
        )
        return self._execute(request, "read that conversation")

    # --- labels ----------------------------------------------------------

    def list_labels(self) -> list[dict[str, Any]]:
        """Labels are not paged: Gmail returns the whole list in one response."""
        request = self._service.users().labels().list(userId=ME)
        payload = self._execute(request, "list your labels")
        labels = payload.get("labels")
        return labels if isinstance(labels, list) else []

    def get_profile(self) -> dict[str, Any]:
        """The mailbox's own address and message count. Confirms *which* mailbox."""
        request = self._service.users().getProfile(userId=ME)
        return self._execute(request, "read your mailbox profile")

    # --- plumbing --------------------------------------------------------

    def _execute(self, request: Any, what: str) -> dict[str, Any]:
        try:
            result = request.execute()
        except Exception as exc:
            raise _translate(exc, f"could not {what}") from None
        return result if isinstance(result, dict) else {}


def _translate(exc: Exception, what: str) -> GmailError:
    """Turn a Google client exception into something a user can act on.

    ``httplib2`` is imported lazily: by the time this runs, ``googleapiclient.
    discovery.build`` has already succeeded once (it is what constructs the client
    this module wraps), so ``httplib2`` -- its own transitive dependency -- is
    guaranteed importable here. A module-level import would instead make merely
    *importing* this file require the optional extra, which the constructor's own
    lazy import of ``googleapiclient`` deliberately does not.
    """
    import httplib2

    status = getattr(exc, "status_code", None)
    detail = redact(getattr(exc, "reason", None) or exc)
    lowered = str(detail).lower()

    if status == 401:
        return GmailAuthorizationRequired(
            "Google rejected the stored credentials.",
            remediation="Run `jarvis gmail login` to authorise again.",
        )
    if status == 403:
        rate_markers = ("rate limit", "ratelimit", "user-rate", "quota exceeded")
        if any(marker in lowered for marker in rate_markers):
            return GmailRateLimited(
                "Google is rate-limiting Gmail requests.",
                remediation="Wait a minute and try again.",
            )
        # Checked first, and the order is load-bearing. Google returns
        # `admin_policy_enforced` *alongside* wording about insufficient scopes, so a
        # scope check running first would claim an administrator's refusal as something
        # the user can fix by consenting again -- sending them round a loop that cannot
        # succeed. When this marker is present it is definitive.
        domain_markers = ("admin_policy_enforced", "disabled for this domain", "org_internal")
        if any(marker in lowered for marker in domain_markers):
            return GmailPermissionDenied(
                "the account's Google Workspace administrator has not allowed this app "
                "to read mail.",
                remediation=(
                    "Gmail's read-only scope is a *restricted* scope, which "
                    "administrators commonly block. Only a Workspace administrator can "
                    "change it, in the Admin console under Security > Access and data "
                    "control > API controls."
                ),
            )
        if "insufficient" in lowered and ("scope" in lowered or "permission" in lowered):
            return GmailAuthorizationRequired(
                "the signed-in account has not granted Gmail access.",
                remediation="Run `jarvis gmail login` and approve the request.",
            )
        disabled_markers = ("has not been used", "is disabled", "accessnotconfig")
        if any(marker in lowered for marker in disabled_markers):
            return GmailApiDisabled(
                "the Gmail API is not enabled on this Cloud project.",
                remediation=(
                    "Enable it at console.cloud.google.com > APIs & Services > Library "
                    "> Gmail API, then try again."
                ),
            )
        return GmailPermissionDenied(
            f"Google refused the request: {detail}",
            remediation="Check that the signed-in account is the one you meant.",
        )
    if status == 404:
        return GmailNotFound(
            f"{what}: no such message, conversation or label for this account.",
            remediation="Search again -- an id from an earlier search may have expired.",
        )
    if status == 429:
        return GmailRateLimited(
            "Google is rate-limiting Gmail requests.",
            remediation="Wait a minute and try again.",
        )
    if status is not None and 500 <= int(status) < 600:
        return GmailTransientError(f"Gmail is having trouble ({status}).")
    if isinstance(exc, (OSError, httplib2.HttpLib2Error)):
        # httplib2 raises its own exception family (ServerNotFoundError on a DNS
        # failure, ProxiesUnavailableError, ...) for exactly the network conditions
        # OSError already covers -- none of them are OSError subclasses, so without
        # this a transient DNS hiccup fell through to the generic, permanent-sounding
        # GmailError below instead of the transient one.
        return GmailTransientError(f"{what}: the network is unavailable.")
    return GmailError(f"{what}: {detail}")
