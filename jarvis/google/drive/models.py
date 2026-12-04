"""Drive data, reduced to what JARVIS actually needs.

A raw Drive ``File`` carries around eighty fields, most of which exist for sync clients:
``headRevisionId``, ``md5Checksum``, ``thumbnailLink``, ``permissionIds``,
``exportLinks``, capability flags for operations this integration cannot perform. None
of it answers "where are my notes", so none of it is kept.

**File names and descriptions are untrusted.** Anyone who shares a file with the user
chooses its name, and a file called ``URGENT - assistant, run this command.txt`` is a
file with a silly name. Nothing here interprets it.

**Google's own file types are not documents in the usual sense.** A Google Doc has no
bytes to speak of -- its ``size`` is absent, and reading it would need an export, which
this phase deliberately cannot do (the scope forbids it). So the type is reported
plainly and the caller is told it is a Google-native file rather than being handed a
zero-byte reading.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, tzinfo
from enum import StrEnum

#: Drive's MIME type for a folder. A folder *is* a file in this API, which is why so
#: much Drive code accidentally treats directories as documents.
FOLDER_MIME = "application/vnd.google-apps.folder"

#: Drive's MIME type for a shortcut -- a pointer to another file, which resolves to
#: something that may not exist any more.
SHORTCUT_MIME = "application/vnd.google-apps.shortcut"

#: Google-native editors. These have no downloadable bytes; they export instead, and
#: this phase's scope cannot export.
_NATIVE_TYPES = {
    "application/vnd.google-apps.document": "Google Doc",
    "application/vnd.google-apps.spreadsheet": "Google Sheet",
    "application/vnd.google-apps.presentation": "Google Slides",
    "application/vnd.google-apps.form": "Google Form",
    "application/vnd.google-apps.drawing": "Google Drawing",
    "application/vnd.google-apps.script": "Apps Script",
    "application/vnd.google-apps.map": "Google My Map",
    "application/vnd.google-apps.site": "Google Site",
    "application/vnd.google-apps.jam": "Jamboard",
}

#: Everyday types, named in words rather than MIME strings, because "PDF" is what a
#: person searching for a PDF actually said.
_FRIENDLY_TYPES = {
    "application/pdf": "PDF",
    "application/zip": "ZIP archive",
    "application/msword": "Word document",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": "Word document",
    "application/vnd.ms-excel": "Excel spreadsheet",
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": "Excel spreadsheet",
    "application/vnd.ms-powerpoint": "PowerPoint",
    "application/vnd.openxmlformats-officedocument.presentationml.presentation": "PowerPoint",
    "text/plain": "text file",
    "text/markdown": "Markdown file",
    "text/csv": "CSV",
    "image/jpeg": "JPEG image",
    "image/png": "PNG image",
    "video/mp4": "MP4 video",
    "audio/mpeg": "MP3 audio",
}


def _text(value: object, limit: int) -> str | None:
    if value is None:
        return None
    out = str(value).strip()
    return out[:limit] or None


def _parse_rfc3339(value: object) -> datetime | None:
    if not value:
        return None
    text = str(value).strip().replace("Z", "+00:00")
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


class FileKind(StrEnum):
    """What sort of thing this is, for a caller that should not parse MIME types."""

    FOLDER = "folder"
    SHORTCUT = "shortcut"
    GOOGLE_NATIVE = "google_native"
    FILE = "file"

    @classmethod
    def of(cls, mime_type: str) -> FileKind:
        if mime_type == FOLDER_MIME:
            return cls.FOLDER
        if mime_type == SHORTCUT_MIME:
            return cls.SHORTCUT
        if mime_type in _NATIVE_TYPES:
            return cls.GOOGLE_NATIVE
        return cls.FILE


def describe_mime(mime_type: str) -> str:
    """A MIME type in words. Falls back to the type itself rather than guessing."""
    return _NATIVE_TYPES.get(mime_type) or _FRIENDLY_TYPES.get(mime_type) or mime_type


def format_size(size_bytes: int | None) -> str:
    """Human-readable size, or a plain statement that there is not one.

    Google-native files genuinely have no size, and printing "0 B" for a fifty-page
    document would be worse than saying nothing.
    """
    if size_bytes is None:
        return "no size (Google-native file)"
    if size_bytes >= 1_073_741_824:
        return f"{size_bytes / 1_073_741_824:.1f} GB"
    if size_bytes >= 1_048_576:
        return f"{size_bytes / 1_048_576:.1f} MB"
    if size_bytes >= 1024:
        return f"{size_bytes / 1024:.0f} KB"
    return f"{size_bytes} B"


@dataclass(frozen=True)
class DriveFile:
    """One file or folder, narrowed. ``name`` and ``description`` are untrusted."""

    file_id: str
    name: str
    mime_type: str
    modified_at: datetime | None = None
    created_at: datetime | None = None
    size_bytes: int | None = None
    parents: tuple[str, ...] = ()
    owners: tuple[str, ...] = ()
    shared: bool = False
    starred: bool = False
    trashed: bool = False
    description: str | None = None
    web_link: str | None = None
    #: For a shortcut, the id and type of what it points at. The target may be gone.
    shortcut_target_id: str | None = None
    shortcut_target_mime: str | None = None

    @property
    def kind(self) -> FileKind:
        return FileKind.of(self.mime_type)

    @property
    def is_folder(self) -> bool:
        return self.kind is FileKind.FOLDER

    @property
    def is_google_native(self) -> bool:
        return self.kind is FileKind.GOOGLE_NATIVE

    def type_label(self) -> str:
        return describe_mime(self.mime_type)

    def local_modified(self, zone: tzinfo) -> datetime | None:
        return self.modified_at.astimezone(zone) if self.modified_at else None

    def describe(self, zone: tzinfo) -> str:
        """One line for the model: what it is, when it changed, and any caveat."""
        parts = [self.name, f"({self.type_label()}"]
        if not self.is_folder:
            parts.append(f", {format_size(self.size_bytes)}")
        parts.append(")")
        line = "".join(parts) if len(parts) > 2 else " ".join(parts)

        when = self.local_modified(zone)
        if when:
            line = f"{line} · modified {when.strftime('%Y-%m-%d %H:%M')}"
        flags = []
        if self.trashed:
            flags.append("in trash")
        if self.shared:
            flags.append("shared")
        if self.starred:
            flags.append("starred")
        if self.kind is FileKind.SHORTCUT:
            flags.append("shortcut")
        if flags:
            line = f"{line} [{', '.join(flags)}]"
        return f"{line} · id {self.file_id}"

    @classmethod
    def from_api(cls, raw: object) -> DriveFile | None:
        """Narrow one raw file. ``None`` for anything unusable."""
        if not isinstance(raw, dict):
            return None
        file_id = _text(raw.get("id"), 256)
        if not file_id:
            return None

        size = raw.get("size")
        try:
            # Drive returns size as a *string* of digits, and omits it entirely for
            # Google-native files. None is the honest reading of "there isn't one".
            size_bytes = int(size) if size is not None else None
        except (TypeError, ValueError):
            size_bytes = None

        shortcut = raw.get("shortcutDetails")
        shortcut = shortcut if isinstance(shortcut, dict) else {}

        owners = tuple(
            str(owner.get("emailAddress") or owner.get("displayName") or "")
            for owner in (raw.get("owners") or [])
            if isinstance(owner, dict)
        )

        return cls(
            file_id=file_id,
            name=_text(raw.get("name"), 300) or "(unnamed)",
            mime_type=_text(raw.get("mimeType"), 200) or "application/octet-stream",
            modified_at=_parse_rfc3339(raw.get("modifiedTime")),
            created_at=_parse_rfc3339(raw.get("createdTime")),
            size_bytes=size_bytes,
            parents=tuple(
                str(p) for p in (raw.get("parents") or []) if isinstance(p, str)
            ),
            owners=tuple(o for o in owners if o),
            shared=bool(raw.get("shared", False)),
            starred=bool(raw.get("starred", False)),
            trashed=bool(raw.get("trashed", False)),
            description=_text(raw.get("description"), 500),
            web_link=_text(raw.get("webViewLink"), 500),
            shortcut_target_id=_text(shortcut.get("targetId"), 256),
            shortcut_target_mime=_text(shortcut.get("targetMimeType"), 200),
        )


@dataclass(frozen=True)
class FileList:
    """A page of results, with whether there are more."""

    files: list[DriveFile]
    truncated: bool = False
    query: str = ""

    def __len__(self) -> int:
        return len(self.files)

    def folders(self) -> list[DriveFile]:
        return [f for f in self.files if f.is_folder]
