"""Gmail, read-only.

JARVIS can search and read the mail of one nominated account — and can do nothing else.
No write scope is requested, :mod:`.api` declares a five-method read-only protocol, and
there is no send, draft, label, archive, trash or settings method anywhere.

    GoogleAuthService   credentials, scopes, refresh, account roles
            |
            v
    GmailApi            the only place a Gmail client is built
            |
            v
    GmailService        search, bounded hydration, threads, labels
            |
            v
    gmail_* tools       what the model can call

Gmail reads the **college** account. The role is resolved through
:mod:`jarvis.google.roles` and never falls back to another account, because reading the
wrong mailbox produces a plausible answer rather than an error.
"""

from __future__ import annotations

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
from jarvis.google.gmail.models import (
    Attachment,
    EmailAddress,
    Label,
    Message,
    MessageList,
    Thread,
)
from jarvis.google.gmail.query import PRESETS, InvalidQuery, SearchTerms, validate
from jarvis.google.gmail.scopes import GMAIL_READONLY_SCOPES, assert_read_only
from jarvis.google.gmail.service import (
    GMAIL_ROLE,
    GmailService,
    LabelList,
    build_gmail_service,
    gmail_client_available,
)

__all__ = [
    "GMAIL_READONLY_SCOPES",
    "GMAIL_ROLE",
    "PRESETS",
    "Attachment",
    "EmailAddress",
    "GmailApiDisabled",
    "GmailAuthorizationRequired",
    "GmailError",
    "GmailNotFound",
    "GmailPermissionDenied",
    "GmailRateLimited",
    "GmailService",
    "GmailTransientError",
    "GmailUnavailable",
    "InvalidQuery",
    "Label",
    "LabelList",
    "Message",
    "MessageList",
    "SearchTerms",
    "Thread",
    "assert_read_only",
    "build_gmail_service",
    "gmail_client_available",
    "validate",
]
