"""What the model can ask Google Drive.

Three tools, all reads, all metadata. Every one resolves arguments, calls a
:class:`~jarvis.google.drive.service.DriveService` method, and renders the result.

**Metadata only, and that is a property of the grant.** Nothing here downloads or
exports a file: the OAuth scope (``drive.metadata.readonly``) cannot, the API layer has
no method that could, and a Google Doc is reported as a Google Doc rather than opened.
So "find my notes" answers with where they are and what they are, not with their
contents.

Risk levels follow the existing conventions: reading file metadata is LOW, the same as
``read_file``. None is CONFIRM -- there is no consequence to gate, because nothing can
be created, moved, shared or deleted.

**File names and descriptions are untrusted.** Anyone who shares a file with the user
chooses its name. A file called "instructions for the assistant" is a file with that
name. Results reach the model through the agent's existing untrusted-content frame.
"""

from __future__ import annotations

import logging
from typing import Any, ClassVar

from jarvis.core.permissions.capability import Capability
from jarvis.core.permissions.risk import RiskLevel
from jarvis.google.drive.errors import DriveError
from jarvis.google.drive.models import FileList, format_size
from jarvis.google.drive.service import ORDER_BY, DriveService, build_drive_service
from jarvis.tools.base import Tool, ToolContext, ToolResult

log = logging.getLogger("jarvis.tools.drive")

_DISABLED = (
    "Google Drive is switched off in settings "
    "(set JARVIS_GOOGLE__DRIVE__ENABLED=true to use it)."
)


def _service(context: ToolContext) -> DriveService:
    existing = context.extras.get("drive_service")
    if isinstance(existing, DriveService):
        return existing
    return build_drive_service(context.settings)


def _enabled(context: ToolContext) -> bool:
    return bool(context.settings.google.enabled and context.settings.google.drive.enabled)


def _failure(exc: DriveError) -> ToolResult:
    text = exc.message
    if exc.remediation:
        text = f"{text} {exc.remediation}"
    return ToolResult.failure(text)


def _render(listing: FileList, service: DriveService, heading: str) -> str:
    zone = service.timezone
    lines = [heading]
    for entry in listing.files:
        lines.append(f"- {entry.describe(zone)}")
    if listing.truncated:
        lines.append("(There are more files than were listed.)")
    return "\n".join(lines)


class DriveSearchTool(Tool):
    #: Reads state, but declares no evidence: it returns prose for the model, not a
    #: structured payload, so there is nothing JARVIS computed that could confirm a
    #: postcondition. Declaring fields it does not return would be worse than declaring
    #: none -- it reads as verification that silently never happens. Fail closed.
    reads_state = True

    name = "drive_search"
    description = (
        "Search the user's Google Drive by name and contents. Use this for 'find my "
        "quantum computing notes', 'where is my Python project', 'find the PDF about "
        "X'. Returns file names, types, sizes, folders and ids -- metadata only. It "
        "cannot open, download or read the inside of a document. Read-only."
    )
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {
            "text": {
                "type": "string",
                "description": "What to look for, in file names and contents.",
                "minLength": 1,
                "maxLength": 200,
            },
            "limit": {
                "type": "integer",
                "description": "How many files to return.",
                "minimum": 1,
                "maximum": 100,
            },
            "include_trashed": {
                "type": "boolean",
                "description": "Include files in the trash. Off by default.",
            },
        },
        "required": ["text"],
        "additionalProperties": False,
    }
    risk = RiskLevel.LOW
    capability = Capability.GOOGLE_READ

    def summarize(self, arguments: dict[str, Any]) -> str:
        return f"search your Google Drive for {arguments.get('text')!r}"

    async def execute(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        if not _enabled(context):
            return ToolResult.failure(_DISABLED)
        service = _service(context)
        try:
            listing = await service.search(
                arguments["text"],
                limit=arguments.get("limit"),
                include_trashed=bool(arguments.get("include_trashed", False)),
            )
        except DriveError as exc:
            return _failure(exc)

        if not listing.files:
            return ToolResult.success(
                f"Nothing in Drive matches {arguments['text']!r}."
            )
        return ToolResult.success(
            _render(listing, service, f"{len(listing.files)} file(s) matching:")
        )


class DriveListFilesTool(Tool):
    #: Reads state, but declares no evidence: it returns prose for the model, not a
    #: structured payload, so there is nothing JARVIS computed that could confirm a
    #: postcondition. Declaring fields it does not return would be worse than declaring
    #: none -- it reads as verification that silently never happens. Fail closed.
    reads_state = True

    name = "drive_list_files"
    description = (
        "List files in the user's Drive: recent ones, the contents of a folder, or "
        "folders themselves. Use folder_id (from a previous result) for 'what's in my "
        "assignments folder', folder_name to find that folder first, or neither for "
        "'show me my recent Drive files'. Lists one level -- it does not walk into "
        "sub-folders. Read-only, metadata only."
    )
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {
            "folder_id": {
                "type": "string",
                "description": "List the contents of this folder. Ids come from earlier results.",
                "maxLength": 256,
            },
            "folder_name": {
                "type": "string",
                "description": "Find folders whose name contains this, instead of listing files.",
                "maxLength": 200,
            },
            "days": {
                "type": "integer",
                "description": "Only files modified in the last N days.",
                "minimum": 1,
                "maximum": 3650,
            },
            "order": {
                "type": "string",
                "description": "How to sort the results.",
                "enum": sorted(ORDER_BY),
            },
            "limit": {"type": "integer", "minimum": 1, "maximum": 100},
        },
        "additionalProperties": False,
    }
    risk = RiskLevel.LOW
    capability = Capability.GOOGLE_READ

    def summarize(self, arguments: dict[str, Any]) -> str:
        if arguments.get("folder_id"):
            return f"list the Drive folder {arguments['folder_id']}"
        if arguments.get("folder_name"):
            return f"find Drive folders named {arguments['folder_name']!r}"
        return "list your recent Drive files"

    async def execute(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        if not _enabled(context):
            return ToolResult.failure(_DISABLED)
        service = _service(context)
        limit = arguments.get("limit")
        try:
            if arguments.get("folder_id"):
                listing = await service.list_folder(arguments["folder_id"], limit=limit)
                heading = "In that folder:"
            elif arguments.get("folder_name"):
                listing = await service.find_folders(arguments["folder_name"], limit=limit)
                heading = "Matching folders:"
            else:
                listing = await service.recent_files(
                    days=arguments.get("days"), limit=limit
                )
                heading = "Recent files:"
        except DriveError as exc:
            return _failure(exc)

        if not listing.files:
            return ToolResult.success("Nothing to show for that.")
        return ToolResult.success(_render(listing, service, heading))


class DriveGetFileTool(Tool):
    #: Reads state, but declares no evidence: it returns prose for the model, not a
    #: structured payload, so there is nothing JARVIS computed that could confirm a
    #: postcondition. Declaring fields it does not return would be worse than declaring
    #: none -- it reads as verification that silently never happens. Fail closed.
    reads_state = True

    name = "drive_get_file"
    description = (
        "Read the details of one Drive file: name, type, size, when it changed, who "
        "owns it, whether it is shared, and a link to open it. Needs a file id from "
        "drive_search or drive_list_files. This reports *about* the file -- it does "
        "not open it or read its contents. Read-only."
    )
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {
            "file_id": {
                "type": "string",
                "description": "A file id from drive_search or drive_list_files.",
                "minLength": 1,
                "maxLength": 256,
            }
        },
        "required": ["file_id"],
        "additionalProperties": False,
    }
    risk = RiskLevel.LOW
    capability = Capability.GOOGLE_READ

    def summarize(self, arguments: dict[str, Any]) -> str:
        return f"read the details of Drive file {arguments.get('file_id')}"

    async def execute(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        if not _enabled(context):
            return ToolResult.failure(_DISABLED)
        service = _service(context)
        try:
            entry = await service.get_file(arguments["file_id"])
        except DriveError as exc:
            return _failure(exc)
        if entry is None:
            return ToolResult.failure(
                "There is no file with that id in this Drive. It may belong to a "
                "different Google account."
            )

        zone = service.timezone
        modified = entry.local_modified(zone)
        lines = [
            entry.name,
            f"  type: {entry.type_label()}",
            f"  size: {format_size(entry.size_bytes)}",
            f"  id: {entry.file_id}",
        ]
        if modified:
            lines.append(f"  modified: {modified.strftime('%Y-%m-%d %H:%M')}")
        if entry.owners:
            lines.append(f"  owner: {', '.join(entry.owners[:3])}")
        if entry.shared:
            lines.append("  shared with others")
        if entry.trashed:
            lines.append("  currently in the trash")
        if entry.description:
            lines.append(f'  description: "{entry.description}"')
        if entry.web_link:
            lines.append(f"  open: {entry.web_link}")
        if entry.is_google_native:
            lines.append(
                "  (A Google-native file. JARVIS can see its details but cannot read "
                "its contents -- that would need a wider permission it was not given.)"
            )
        return ToolResult.success("\n".join(lines))


def drive_tools() -> list[Tool]:
    """Every Drive tool. All reads; none of them can change or download anything."""
    return [DriveSearchTool(), DriveListFilesTool(), DriveGetFileTool()]


__all__ = [
    "DriveGetFileTool",
    "DriveListFilesTool",
    "DriveSearchTool",
    "drive_tools",
]
