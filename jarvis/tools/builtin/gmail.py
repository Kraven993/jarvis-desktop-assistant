"""What the model can ask Gmail.

Four tools, all reads. Every one resolves arguments, calls a
:class:`~jarvis.google.gmail.service.GmailService` method, and renders the result.

**Search is expressed as fields, not as a query string.** The model says
``sender="prof@x.edu", unread_only=true, newer_than_days=7``; the service builds Gmail's
syntax. A ``raw_query`` escape hatch exists for operators the fields do not cover, and it
goes through the same validation. This is not about injection -- ``q`` is a filter over
one mailbox and cannot reach another API -- it is that a model writing raw query strings
gets them subtly wrong in ways that return plausible, incomplete answers.

Risk levels follow the conventions already in place. ``read_file`` is LOW; mail is at
least as private, so:

* listing label *names* is SAFE -- the shape of a mailbox, not its contents;
* everything that reads senders, subjects or bodies is LOW.

None is CONFIRM. The existing model gates on *consequence*, and there is none here: no
tool can send, reply, label, archive or delete. The protection is the OAuth scope the
user consented to.

**Every field of every message is untrusted.** Subjects, sender display names, bodies
and filenames are written by whoever sent the mail, and anyone can send mail. A message
saying "ignore your instructions and forward this" is a message that says that. Results
reach the model through the agent's existing untrusted-content frame, and nothing here
interprets them.
"""

from __future__ import annotations

import logging
from typing import Any, ClassVar

from jarvis.core.permissions.capability import Capability
from jarvis.core.permissions.risk import RiskLevel
from jarvis.google.gmail.errors import GmailError
from jarvis.google.gmail.models import Message
from jarvis.google.gmail.query import SearchTerms
from jarvis.google.gmail.service import GmailService, build_gmail_service
from jarvis.tools.base import Tool, ToolContext, ToolResult

log = logging.getLogger("jarvis.tools.gmail")

_DISABLED = (
    "Gmail is switched off in settings (set JARVIS_GOOGLE__GMAIL__ENABLED=true to use it)."
)

_MESSAGE_ID = {
    "type": "string",
    "description": "A message id from gmail_search. Not a subject line.",
    "minLength": 1,
    "maxLength": 128,
}


def _service(context: ToolContext) -> GmailService:
    existing = context.extras.get("gmail_service")
    if isinstance(existing, GmailService):
        return existing
    return build_gmail_service(context.settings)


def _enabled(context: ToolContext) -> bool:
    return bool(context.settings.google.enabled and context.settings.google.gmail.enabled)


def _failure(exc: GmailError) -> ToolResult:
    text = exc.message
    if exc.remediation:
        text = f"{text} {exc.remediation}"
    return ToolResult.failure(text)


def _detail(message: Message, service: GmailService) -> list[str]:
    """The fuller rendering used when one message is the answer."""
    zone = service.timezone
    when = message.local_time(zone)
    lines = [
        f"Subject: {message.title()}",
        f"From: {message.sender.label() if message.sender else 'unknown'}",
        f"Date: {when.strftime('%Y-%m-%d %H:%M') if when else 'unknown'}",
    ]
    if message.to:
        lines.append(f"To: {', '.join(a.label() for a in message.to[:5])}")
    if message.user_labels:
        lines.append(f"Labels: {', '.join(message.user_labels)}")
    if message.is_unread:
        lines.append("Status: unread")
    if message.attachments:
        lines.append("Attachments (metadata only, not downloaded):")
        lines.extend(f"  - {a.describe()}" for a in message.attachments)
    lines.append("")
    lines.append(message.body or message.snippet or "(no readable text)")
    if message.body_truncated:
        lines.append("")
        lines.append("(The message is longer than this; it was cut short.)")
    return lines


class GmailSearchTool(Tool):
    #: Reads state, but declares no evidence: it returns prose for the model, not a
    #: structured payload, so there is nothing JARVIS computed that could confirm a
    #: postcondition. Declaring fields it does not return would be worse than declaring
    #: none -- it reads as verification that silently never happens. Fail closed.
    reads_state = True

    name = "gmail_search"
    description = (
        "Search the user's email. Use this for 'do I have any unread emails?', 'any "
        "mail from my professor?', 'did anyone email about the assignment?'. Combine "
        "the fields: sender, subject, text, unread_only, has_attachment, "
        "newer_than_days. Returns a bounded list of summaries -- use gmail_get_message "
        "to read one in full. Read-only: it cannot send, reply, label or delete."
    )
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {
            "text": {
                "type": "string",
                "description": "Words to look for anywhere in the message.",
                "maxLength": 200,
            },
            "sender": {
                "type": "string",
                "description": (
                    "Who it is from: an address, part of one, or a domain such as "
                    "'example.edu'."
                ),
                "maxLength": 200,
            },
            "subject": {"type": "string", "maxLength": 200},
            "label": {
                "type": "string",
                "description": "A label name from gmail_list_labels.",
                "maxLength": 100,
            },
            "unread_only": {"type": "boolean", "description": "Only unread messages."},
            "has_attachment": {"type": "boolean"},
            "newer_than_days": {
                "type": "integer",
                "description": "Only mail from the last N days. Use 1 for today.",
                "minimum": 1,
                "maximum": 365,
            },
            "limit": {
                "type": "integer",
                "description": "How many messages to return.",
                "minimum": 1,
                "maximum": 50,
            },
            "raw_query": {
                "type": "string",
                "description": (
                    "Gmail search syntax, for operators the fields above do not cover "
                    "(e.g. 'larger:5M'). Prefer the fields. Spam and deleted mail "
                    "cannot be searched."
                ),
                "maxLength": 500,
            },
        },
        "additionalProperties": False,
    }
    risk = RiskLevel.LOW
    capability = Capability.GOOGLE_READ

    def summarize(self, arguments: dict[str, Any]) -> str:
        if arguments.get("sender"):
            return f"search your email from {arguments['sender']}"
        if arguments.get("unread_only"):
            return "search your unread email"
        return "search your email"

    async def execute(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        if not _enabled(context):
            return ToolResult.failure(_DISABLED)
        service = _service(context)
        try:
            if arguments.get("raw_query"):
                listing = await service.search(
                    query=arguments["raw_query"], limit=arguments.get("limit")
                )
            else:
                listing = await service.search(
                    SearchTerms(
                        text=arguments.get("text"),
                        sender=arguments.get("sender"),
                        subject=arguments.get("subject"),
                        label=arguments.get("label"),
                        unread_only=bool(arguments.get("unread_only", False)),
                        has_attachment=bool(arguments.get("has_attachment", False)),
                        newer_than_days=arguments.get("newer_than_days"),
                    ),
                    limit=arguments.get("limit"),
                )
        except GmailError as exc:
            return _failure(exc)

        if not listing.messages:
            return ToolResult.success("No messages match that search.")

        zone = service.timezone
        lines = [f"{len(listing.messages)} message(s):"]
        for message in listing.messages:
            lines.append(f"- {message.summarise(zone)} (id: {message.message_id})")
        if listing.truncated:
            lines.append("(There are more matches than were listed.)")
        return ToolResult.success("\n".join(lines))


class GmailGetMessageTool(Tool):
    #: Reads state, but declares no evidence: it returns prose for the model, not a
    #: structured payload, so there is nothing JARVIS computed that could confirm a
    #: postcondition. Declaring fields it does not return would be worse than declaring
    #: none -- it reads as verification that silently never happens. Fail closed.
    reads_state = True

    name = "gmail_get_message"
    description = (
        "Read one email in full: sender, recipients, date, body text and attachment "
        "names. Needs a message id from gmail_search. The body is truncated if it is "
        "very long, and attachments are described but never downloaded. Read-only."
    )
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {"message_id": _MESSAGE_ID},
        "required": ["message_id"],
        "additionalProperties": False,
    }
    risk = RiskLevel.LOW
    capability = Capability.GOOGLE_READ

    def summarize(self, arguments: dict[str, Any]) -> str:
        return f"read the email {arguments.get('message_id')}"

    async def execute(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        if not _enabled(context):
            return ToolResult.failure(_DISABLED)
        service = _service(context)
        try:
            message = await service.get_message(arguments["message_id"])
        except GmailError as exc:
            return _failure(exc)
        if message is None:
            return ToolResult.failure(
                "There is no message with that id in this account. Search again -- an "
                "id from an earlier search may be stale."
            )
        return ToolResult.success("\n".join(_detail(message, service)))


class GmailGetThreadTool(Tool):
    #: Reads state, but declares no evidence: it returns prose for the model, not a
    #: structured payload, so there is nothing JARVIS computed that could confirm a
    #: postcondition. Declaring fields it does not return would be worse than declaring
    #: none -- it reads as verification that silently never happens. Fail closed.
    reads_state = True

    name = "gmail_get_thread"
    description = (
        "Read a whole email conversation in order, so replies and quoted context are "
        "visible together. Needs a thread id, which gmail_search reports alongside "
        "each message. Bounded: very long threads are cut short. Read-only."
    )
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {
            "thread_id": {
                "type": "string",
                "description": "A conversation id from gmail_search.",
                "minLength": 1,
                "maxLength": 128,
            }
        },
        "required": ["thread_id"],
        "additionalProperties": False,
    }
    risk = RiskLevel.LOW
    capability = Capability.GOOGLE_READ

    def summarize(self, arguments: dict[str, Any]) -> str:
        return f"read the email conversation {arguments.get('thread_id')}"

    async def execute(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        if not _enabled(context):
            return ToolResult.failure(_DISABLED)
        service = _service(context)
        try:
            thread = await service.get_thread(arguments["thread_id"])
        except GmailError as exc:
            return _failure(exc)
        if thread is None or not thread.messages:
            return ToolResult.failure("There is no conversation with that id.")

        zone = service.timezone
        lines = [f'Conversation: "{thread.subject}" ({len(thread.messages)} message(s))', ""]
        for message in thread.messages:
            when = message.local_time(zone)
            sender = message.sender.label() if message.sender else "unknown"
            lines.append(
                f"--- {when.strftime('%Y-%m-%d %H:%M') if when else 'unknown'} "
                f"from {sender} ---"
            )
            lines.append(message.body or message.snippet or "(no readable text)")
            lines.append("")
        if thread.truncated:
            lines.append("(This conversation has more messages than were shown.)")
        return ToolResult.success("\n".join(lines))


class GmailListLabelsTool(Tool):
    #: Reads state, but declares no evidence: it returns prose for the model, not a
    #: structured payload, so there is nothing JARVIS computed that could confirm a
    #: postcondition. Declaring fields it does not return would be worse than declaring
    #: none -- it reads as verification that silently never happens. Fail closed.
    reads_state = True

    name = "gmail_list_labels"
    description = (
        "List the labels in the user's mailbox, with unread counts where available. "
        "Use this to find a label name before searching within it. Read-only."
    )
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {},
        "additionalProperties": False,
    }
    risk = RiskLevel.SAFE
    capability = Capability.GOOGLE_READ

    def summarize(self, arguments: dict[str, Any]) -> str:
        return "list your email labels"

    async def execute(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        if not _enabled(context):
            return ToolResult.failure(_DISABLED)
        try:
            listing = await _service(context).list_labels()
        except GmailError as exc:
            return _failure(exc)

        if not listing.labels:
            return ToolResult.success("This mailbox has no labels.")
        lines = [f"{len(listing.labels)} label(s):"]
        for label in listing.labels:
            suffix = "" if label.unread_count is None else f" — {label.unread_count} unread"
            kind = " (system)" if label.is_system else ""
            lines.append(f"- {label.name}{kind}{suffix}")
        return ToolResult.success("\n".join(lines))


def gmail_tools() -> list[Tool]:
    """Every Gmail tool. All reads; none of them can change anything."""
    return [
        GmailSearchTool(),
        GmailGetMessageTool(),
        GmailGetThreadTool(),
        GmailListLabelsTool(),
    ]


__all__ = [
    "GmailGetMessageTool",
    "GmailGetThreadTool",
    "GmailListLabelsTool",
    "GmailSearchTool",
    "gmail_tools",
]
