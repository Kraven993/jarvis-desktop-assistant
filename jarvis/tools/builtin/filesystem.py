"""Filesystem tools: the first thing JARVIS can do to the machine beyond talk.

Every tool here goes through :class:`~jarvis.tools.fs_sandbox.Sandbox` for containment
and the executor's gate for permission. The split is deliberate:

  * the **sandbox** answers "is this path allowed at all?" -- and a no comes back as a
    failed result, before anyone is asked to approve anything;
  * the **gate** answers "should this write happen?" -- reads are SAFE/LOW and run
    silently, writes are CONFIRM and prompt.

Design choices worth knowing:

  * **Reads are capped.** ``read_file`` returns at most ``filesystem.max_read_bytes``
    and ``max_read_lines``, and says so when it truncates. A model cannot pull a
    500 MB log into its context by accident.
  * **Delete is a move, not an unlink.** ``delete_file`` relocates the target into a
    ``.jarvis-trash`` folder at the root of its sandbox. Still CONFIRM-gated, but
    recoverable -- "JARVIS deleted the wrong file" should be annoying, not permanent.
  * **Results are compact structured text.** A directory listing is a few lines, not a
    JSON dump; ``data`` carries the machine-readable form for anything that wants it.
  * **Nothing leaks.** Paths are reported relative to their sandbox root
    ("downloads/reports/q3.pdf"), never as the full absolute path with a username in it.
"""

from __future__ import annotations

import contextlib
import fnmatch
import hashlib
import os
import shutil
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Any, ClassVar

from jarvis.core.permissions.capability import Capability
from jarvis.core.permissions.risk import RiskLevel
from jarvis.tools.base import Tool, ToolContext, ToolResult
from jarvis.tools.builtin.pdf import ReadPdfTool
from jarvis.tools.fs_sandbox import ResolvedPath, Sandbox, SandboxError

#: A deleted item lands here, under the root it was deleted from, rather than vanishing.
_TRASH_DIRNAME = ".jarvis-trash"

#: The path-argument schema fragment, shared by every tool so the model gets one
#: consistent story about how to name a path.
_PATH_ARG: dict[str, Any] = {
    "type": "string",
    "description": (
        "A path that starts with a permitted folder name, e.g. 'downloads' or "
        "'documents/College/notes.txt'. If unsure which folders exist, call "
        "list_directory with no path first."
    ),
    "minLength": 1,
    "maxLength": 1024,
}


def _sandbox(context: ToolContext) -> Sandbox:
    return Sandbox.from_settings(context.settings)


def _fmt_size(num: int) -> str:
    """A short human size: 812 B, 4.2 KB, 1.1 GB."""
    size = float(num)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{int(size)} B" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024
    return f"{int(size)} B"  # pragma: no cover - GB branch already returns


def _fault(message: str) -> ToolResult:
    """A failed call that is a plain fault of the tool's own -- and says so in ``data``.

    These messages quote a name JARVIS did not choose (a file in a shared folder, a download),
    and the task runner reads a failure's words to tell a refusal from an error: a file called
    ``declined.pdf`` read as the user saying no. ``Permission denied reading ...`` -- JARVIS's own
    sentence for an operating-system refusal -- read as a human denial the same way, and a denial
    cancels the whole task. ``tool_error`` makes the verdict come from here, not from the text.
    Sandbox refusals are not built with this: those are policy, and are meant to read as policy.
    """
    return ToolResult(ok=False, content=message, error=message, data={"tool_error": True})


def _describe_entry(entry: Path) -> tuple[str, dict[str, Any]]:
    """One line of a listing, plus its structured form."""
    try:
        if entry.is_dir():
            return f"[dir]  {entry.name}", {"name": entry.name, "kind": "dir", "size_bytes": None}
        size = entry.stat().st_size
        return (
            f"[file] {entry.name}  ({_fmt_size(size)})",
            {"name": entry.name, "kind": "file", "size_bytes": size},
        )
    except OSError:
        return f"[?]    {entry.name}  (unreadable)", {"name": entry.name, "kind": "unknown"}


# --- read-only ---------------------------------------------------------------


class ListDirectoryTool(Tool):
    reads_state = True
    evidence_fields = ("path",)
    identity_arguments = ("path",)

    name = "list_directory"
    description = (
        "List the files and sub-folders directly inside a folder. Call with no path to "
        "see which top-level folders JARVIS is permitted to use. Distinguishes files "
        "from directories and shows file sizes. Read-only."
    )
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {
            "path": {
                **_PATH_ARG,
                "description": "The folder to list. Omit to list the permitted roots.",
            }
        },
        "additionalProperties": False,
    }
    risk = RiskLevel.SAFE
    capability = Capability.READ_FILES

    def summarize(self, arguments: dict[str, Any]) -> str:
        return f"list the contents of {arguments.get('path') or 'the permitted folders'}"

    async def execute(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        sandbox = _sandbox(context)
        raw = arguments.get("path")

        if not raw:
            roots = sandbox.labels
            if not roots:
                return ToolResult.failure(
                    "No folders are configured, so JARVIS cannot browse the filesystem."
                )
            body = "\n".join(f"[dir]  {label}" for label in roots)
            return ToolResult.success(
                content="Permitted folders:\n" + body, data={"roots": roots}
            )

        try:
            resolved = sandbox.resolve(raw, must_exist=True)
        except SandboxError as exc:
            return ToolResult.failure(str(exc))

        if not resolved.path.is_dir():
            return _fault(
                f"{resolved.describe()} is a file, not a folder. Use read_file or "
                "file_metadata for it."
            )

        try:
            entries = sorted(
                resolved.path.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower())
            )
        except PermissionError:
            return _fault(f"Permission denied reading {resolved.describe()}.")
        except OSError as exc:
            return _fault(f"Could not read {resolved.describe()}: {exc}")

        rows: list[str] = []
        structured: list[dict[str, Any]] = []
        for entry in entries:
            if entry.name == _TRASH_DIRNAME:
                continue
            line, item = _describe_entry(entry)
            rows.append(line)
            structured.append(item)

        if not structured:
            return ToolResult.success(
                content=f"{resolved.describe()} is empty.",
                data={"path": resolved.describe(), "entries": [], "empty": True},
            )

        count = len(structured)
        header = f"{resolved.describe()} ({count} item{'s' if count != 1 else ''}):"
        return ToolResult.success(
            content=header + "\n" + "\n".join(rows),
            data={"path": resolved.describe(), "entries": structured},
        )


#: Files larger than this are not hashed on write. The resolved path and the size
#: still bind the identity; hashing a very large artefact on every write is not worth
#: the IO, and a missing fact is honest where a guessed one would not be.
_HASHABLE_BYTES = 8 * 1024 * 1024


def post_state(resolved: ResolvedPath) -> dict[str, Any]:
    """The observable state of a path, read back off the filesystem after a write.

    This is what makes a filesystem write verifiable (Phase 8E). The tool does not say
    "created successfully" and expect to be believed -- it reports *this exact resolved
    path now exists, is this many bytes, and hashes to this*. A sentence can be written
    by anything, including a document JARVIS merely read; these values are measured here
    by JARVIS's own code immediately after the operation, which is the difference.
    """
    path = resolved.path
    state: dict[str, Any] = {"path": resolved.describe(), "exists": path.exists()}
    if not state["exists"]:
        return state
    try:
        state["is_file"] = path.is_file()
        if not path.is_file():
            return state
        stat = path.stat()
    except OSError:
        return state
    state["size_bytes"] = stat.st_size
    if stat.st_size <= _HASHABLE_BYTES:
        with contextlib.suppress(OSError):
            state["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    return state


class FileMetadataTool(Tool):
    #: The canonical independent read-back: it observes a path it did not create.
    reads_state = True
    evidence_fields = ("path", "kind", "size_bytes")
    identity_arguments = ("path",)

    name = "file_metadata"
    description = (
        "Get the type, size, and modification time of a single file or folder without "
        "reading its contents. Read-only."
    )
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {"path": _PATH_ARG},
        "required": ["path"],
        "additionalProperties": False,
    }
    risk = RiskLevel.SAFE
    capability = Capability.READ_FILES

    def summarize(self, arguments: dict[str, Any]) -> str:
        return f"check details of {arguments.get('path')}"

    async def execute(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        try:
            resolved = _sandbox(context).resolve(arguments["path"], must_exist=True)
        except SandboxError as exc:
            return ToolResult.failure(str(exc))

        try:
            stat = resolved.path.stat()
        except OSError as exc:
            return _fault(f"Could not read {resolved.describe()}: {exc}")

        is_dir = resolved.path.is_dir()
        modified = datetime.fromtimestamp(stat.st_mtime).astimezone()
        data: dict[str, Any] = {
            "path": resolved.describe(),
            "kind": "directory" if is_dir else "file",
            "size_bytes": None if is_dir else stat.st_size,
            "modified": modified.isoformat(timespec="seconds"),
        }
        lines = [resolved.describe(), f"  type: {data['kind']}"]
        if not is_dir:
            lines.append(f"  size: {_fmt_size(stat.st_size)}")
        lines.append(f"  modified: {modified.strftime('%Y-%m-%d %H:%M')}")
        return ToolResult.success(content="\n".join(lines), data=data)


class FindFilesTool(Tool):
    #: Reads state, but declares no evidence: it returns a list of matches, not a fact
    #: about one path, so there is nothing a verification could bind to. Fail closed.
    reads_state = True
    identity_arguments = ("path",)

    name = "find_files"
    description = (
        "Search for files by name or glob pattern within a permitted folder and its "
        "sub-folders. Use for requests like 'find my physics assignment' or 'the PDF I "
        "downloaded yesterday'. Returns matching paths, not file contents. Bounded."
    )
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {
            "pattern": {
                "type": "string",
                "description": (
                    "A filename glob, e.g. '*.pdf', '*physics*', 'report-2024*.docx'. "
                    "Case-insensitive. Matched against the file name only."
                ),
                "minLength": 1,
                "maxLength": 200,
            },
            "path": {
                **_PATH_ARG,
                "description": "The folder to search under. Omit to search every permitted root.",
            },
            "max_results": {
                "type": "integer",
                "description": "Cap on how many matches to return.",
                "minimum": 1,
                "maximum": 500,
            },
        },
        "required": ["pattern"],
        "additionalProperties": False,
    }
    risk = RiskLevel.LOW
    capability = Capability.READ_FILES

    def summarize(self, arguments: dict[str, Any]) -> str:
        where = arguments.get("path") or "all permitted folders"
        return f"search {where} for {arguments.get('pattern')!r}"

    async def execute(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        sandbox = _sandbox(context)
        fs = context.settings.filesystem
        pattern = arguments["pattern"].lower()
        cap = min(int(arguments.get("max_results", fs.max_find_results)), fs.max_find_results)
        excluded = {name.lower() for name in fs.find_exclude_dirs}

        raw = arguments.get("path")
        if raw:
            try:
                bases = [sandbox.resolve(raw, must_exist=True)]
            except SandboxError as exc:
                return ToolResult.failure(str(exc))
            if not bases[0].path.is_dir():
                return _fault(f"{bases[0].describe()} is not a folder.")
        else:
            bases = sandbox.resolved_roots()
            if not bases:
                return ToolResult.failure("No folders are configured to search.")

        hits: list[dict[str, Any]] = []
        truncated = False
        for base in bases:
            for dirpath, dirnames, filenames in os.walk(base.path):
                dirnames[:] = [
                    d for d in dirnames if d.lower() not in excluded and d != _TRASH_DIRNAME
                ]
                for filename in sorted(filenames):
                    if not fnmatch.fnmatch(filename.lower(), pattern):
                        continue
                    full = Path(dirpath) / filename
                    display = f"{base.root_label}/{full.relative_to(base.root).as_posix()}"
                    try:
                        size = full.stat().st_size
                    except OSError:
                        size = None
                    hits.append({"path": display, "size_bytes": size})
                    if len(hits) >= cap:
                        truncated = True
                        break
                if truncated:
                    break
            if truncated:
                break

        if not hits:
            return ToolResult.success(
                content=f"No files matching {arguments['pattern']!r} were found.",
                data={"matches": [], "truncated": False, "empty": True},
            )

        note = f" (stopped at the {cap}-result limit)" if truncated else ""
        listing = "\n".join(str(hit["path"]) for hit in hits)
        return ToolResult.success(
            content=f"{len(hits)} match(es){note}:\n{listing}",
            data={"matches": hits, "truncated": truncated},
        )


class ReadFileTool(Tool):
    #: A reader, and its `path` is JARVIS-resolved. Note what is deliberately *not*
    #: declared: the file's contents. A file that says "created successfully"
    #: contributes nothing, because that text never becomes a fact.
    reads_state = True
    evidence_fields = ("path",)
    identity_arguments = ("path",)

    name = "read_file"
    description = (
        "Read the text content of a file inside a permitted folder. Output is capped -- "
        "large files are truncated and the tool says so. Not for binary files. Reads "
        "only; changes nothing."
    )
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {
            "path": _PATH_ARG,
            "max_bytes": {
                "type": "integer",
                "description": "Optional tighter cap on how much to read.",
                "minimum": 1,
            },
        },
        "required": ["path"],
        "additionalProperties": False,
    }
    risk = RiskLevel.LOW
    capability = Capability.READ_FILES

    def summarize(self, arguments: dict[str, Any]) -> str:
        return f"read the file {arguments.get('path')}"

    async def execute(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        fs = context.settings.filesystem
        try:
            resolved = _sandbox(context).resolve(arguments["path"], must_exist=True)
        except SandboxError as exc:
            return ToolResult.failure(str(exc))

        if resolved.path.is_dir():
            return _fault(f"{resolved.describe()} is a folder. Use list_directory for it.")

        limit = fs.max_read_bytes
        if "max_bytes" in arguments:
            limit = min(int(arguments["max_bytes"]), limit)

        try:
            with resolved.path.open("rb") as handle:
                raw = handle.read(limit + 1)
        except PermissionError:
            return _fault(f"Permission denied reading {resolved.describe()}.")
        except OSError as exc:
            return _fault(f"Could not read {resolved.describe()}: {exc}")

        over_bytes = len(raw) > limit
        raw = raw[:limit]

        is_pdf = raw.startswith(b"%PDF-")
        if is_pdf or b"\x00" in raw[:8192]:
            # A PDF is binary by definition, whether or not a NUL happens to fall in the first
            # 8 KB, so it is recognised by its header too -- and pointed at the tool that reads it.
            hint = " It is a PDF: use read_pdf to read its text." if is_pdf else ""
            return _fault(
                f"{resolved.describe()} looks like a binary file; read_file only handles text."
                f"{hint}"
            )

        text = raw.decode("utf-8", errors="replace")
        lines = text.splitlines()
        over_lines = len(lines) > fs.max_read_lines
        if over_lines:
            lines = lines[: fs.max_read_lines]
            text = "\n".join(lines)

        notes: list[str] = []
        if over_bytes:
            notes.append(f"truncated at {_fmt_size(limit)}")
        if over_lines:
            notes.append(f"truncated at {fs.max_read_lines} lines")
        suffix = f"\n\n[{'; '.join(notes)}]" if notes else ""

        return ToolResult.success(
            content=f"{resolved.describe()}:\n\n{text}{suffix}",
            data={
                "path": resolved.describe(),
                "bytes_read": len(raw),
                "truncated": over_bytes or over_lines,
            },
        )


# --- writes (all CONFIRM) --------------------------------------------------


class CreateDirectoryTool(Tool):
    #: A directory has no size or hash, and `post_state` returns early for one, so only
    #: these two are ever present. Declaring the others would be declaring fields that
    #: can never appear.
    changes_state = True
    evidence_fields = ("path", "exists")
    identity_arguments = ("path",)

    name = "create_directory"
    description = (
        "Create a new folder (and any missing parent folders) inside a permitted "
        "location. For requests like 'make a College folder in Documents'."
    )
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {"path": _PATH_ARG},
        "required": ["path"],
        "additionalProperties": False,
    }
    risk = RiskLevel.CONFIRM
    capability = Capability.WRITE_FILES
    write_path_arguments = ("path",)

    def summarize(self, arguments: dict[str, Any]) -> str:
        return f"create the folder {arguments.get('path')}"

    async def execute(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        try:
            resolved = _sandbox(context).resolve(arguments["path"])
        except SandboxError as exc:
            return ToolResult.failure(str(exc))

        if resolved.path.exists():
            kind = "folder" if resolved.path.is_dir() else "file"
            return ToolResult.failure(f"{resolved.describe()} already exists (as a {kind}).")

        try:
            resolved.path.mkdir(parents=True, exist_ok=False)
        except OSError as exc:
            return ToolResult.failure(f"Could not create {resolved.describe()}: {exc}")

        return ToolResult.success(
            content=f"Created the folder {resolved.describe()}.",
            data=post_state(resolved),
        )


class CreateFileTool(Tool):
    changes_state = True
    evidence_fields = ("path", "exists", "is_file", "size_bytes", "sha256")
    identity_arguments = ("path",)

    name = "create_file"
    description = (
        "Create a new text file with the given content inside a permitted folder. "
        "Refuses to overwrite an existing file. Missing parent folders are created."
    )
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {
            "path": _PATH_ARG,
            "content": {
                "type": "string",
                "description": "The text to write. Use an empty string for an empty file.",
                "maxLength": 200_000,
            },
        },
        "required": ["path", "content"],
        "additionalProperties": False,
    }
    risk = RiskLevel.CONFIRM
    capability = Capability.WRITE_FILES
    write_path_arguments = ("path",)

    def summarize(self, arguments: dict[str, Any]) -> str:
        chars = len(arguments.get("content", ""))
        return f"create the file {arguments.get('path')} ({chars} chars)"

    async def execute(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        try:
            resolved = _sandbox(context).resolve(arguments["path"])
        except SandboxError as exc:
            return ToolResult.failure(str(exc))

        if resolved.path.exists():
            return ToolResult.failure(
                f"{resolved.describe()} already exists. create_file will not overwrite it; "
                "choose a different name."
            )

        try:
            resolved.path.parent.mkdir(parents=True, exist_ok=True)
            resolved.path.write_text(arguments["content"], encoding="utf-8")
        except OSError as exc:
            return ToolResult.failure(f"Could not write {resolved.describe()}: {exc}")

        return ToolResult.success(
            content=f"Created {resolved.describe()} ({len(arguments['content'])} characters).",
            data=post_state(resolved),
        )


class EditFileTool(Tool):
    changes_state = True
    evidence_fields = ("path", "exists", "is_file", "size_bytes", "sha256")
    identity_arguments = ("path",)

    name = "edit_file"
    description = (
        "Replace an exact run of text in an existing file. 'old_text' must appear "
        "exactly once (unless replace_all is true); the tool refuses an ambiguous or "
        "absent match rather than guessing. Use this to change a project's source in "
        "place. Use create_file for a new file. Always asks for confirmation."
    )
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {
            "path": _PATH_ARG,
            "old_text": {
                "type": "string",
                "description": (
                    "The exact text to find, copied verbatim from the file including "
                    "indentation. Make it long enough to match in exactly one place."
                ),
                "minLength": 1,
                "maxLength": 20_000,
            },
            "new_text": {
                "type": "string",
                "description": "What to replace it with. Empty string deletes the matched text.",
                "maxLength": 200_000,
            },
            "replace_all": {
                "type": "boolean",
                "description": "Replace every occurrence instead of requiring a unique match.",
            },
        },
        "required": ["path", "old_text", "new_text"],
        "additionalProperties": False,
    }
    risk = RiskLevel.CONFIRM
    capability = Capability.WRITE_FILES
    write_path_arguments = ("path",)

    def summarize(self, arguments: dict[str, Any]) -> str:
        scope = "every match" if arguments.get("replace_all") else "one match"
        return f"edit {arguments.get('path')} ({scope})"

    async def execute(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        try:
            resolved = _sandbox(context).resolve(arguments["path"], must_exist=True)
        except SandboxError as exc:
            return ToolResult.failure(str(exc))
        if resolved.path.is_dir():
            return ToolResult.failure(
                f"{resolved.describe()} is a folder, not a file."
            )

        cap = context.settings.filesystem.max_read_bytes
        try:
            raw = resolved.path.read_bytes()
        except OSError as exc:
            return ToolResult.failure(f"Could not read {resolved.describe()}: {exc}")
        if len(raw) > cap:
            return ToolResult.failure(
                f"{resolved.describe()} is larger than {_fmt_size(cap)}; edit_file only "
                "handles files it could also read in full. Split the change or raise "
                "filesystem.max_read_bytes."
            )
        if b"\x00" in raw[:8192]:
            return ToolResult.failure(
                f"{resolved.describe()} looks like a binary file; edit_file only handles text."
            )
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            return ToolResult.failure(
                f"{resolved.describe()} is not valid UTF-8 text; edit_file will not touch it."
            )

        old_text = arguments["old_text"]
        new_text = arguments["new_text"]
        occurrences = text.count(old_text)
        if occurrences == 0:
            return ToolResult.failure(
                "old_text was not found in the file exactly as given. Copy it verbatim, "
                "including indentation and line breaks."
            )
        if occurrences > 1 and not arguments.get("replace_all"):
            return ToolResult.failure(
                f"old_text appears {occurrences} times. Make it longer so it matches one "
                "place, or set replace_all to change every occurrence."
            )

        updated = text.replace(old_text, new_text)
        if updated == text:
            return ToolResult.success(
                content=f"No change: {resolved.describe()} already reads that way.",
                data={**post_state(resolved), "replacements": 0},
            )
        try:
            resolved.path.write_text(updated, encoding="utf-8")
        except OSError as exc:
            return ToolResult.failure(f"Could not write {resolved.describe()}: {exc}")

        made = occurrences if arguments.get("replace_all") else 1
        before, after = text.count("\n") + 1, updated.count("\n") + 1
        return ToolResult.success(
            content=(
                f"Edited {resolved.describe()} ({made} replacement(s), "
                f"{before} -> {after} lines)."
            ),
            data={**post_state(resolved), "replacements": made},
        )


class _RelocateTool(Tool):
    """Shared plumbing for move / copy: resolve source and destination, then act.

    ``rename_file`` is separate because its contract is stricter (same folder only).
    """

    risk = RiskLevel.CONFIRM
    verb: ClassVar[str] = "relocate"
    _copy: ClassVar[bool] = False

    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {
            "source": {**_PATH_ARG, "description": "The existing file or folder."},
            "destination": {
                **_PATH_ARG,
                "description": (
                    "Where it should end up. An existing folder keeps the original "
                    "name; anything else is treated as the new full path."
                ),
            },
        },
        "required": ["source", "destination"],
        "additionalProperties": False,
    }

    def summarize(self, arguments: dict[str, Any]) -> str:
        return f"{self.verb} {arguments.get('source')} to {arguments.get('destination')}"

    async def execute(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        sandbox = _sandbox(context)
        try:
            src = sandbox.resolve(arguments["source"], must_exist=True)
            dst = sandbox.resolve(arguments["destination"])
        except SandboxError as exc:
            return ToolResult.failure(str(exc))

        target = dst.path / src.path.name if dst.path.is_dir() else dst.path
        target_desc = f"{dst.root_label}/{target.relative_to(dst.root).as_posix()}"

        if target.exists():
            return ToolResult.failure(f"{target_desc} already exists. Choose a free name.")
        if _is_within_dir(target, src.path):
            return ToolResult.failure("Cannot place a folder inside itself.")

        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            if self._copy:
                if src.path.is_dir():
                    shutil.copytree(src.path, target)
                else:
                    shutil.copy2(src.path, target)
            else:
                shutil.move(str(src.path), str(target))
        except OSError as exc:
            return ToolResult.failure(f"Could not {self.verb} {src.describe()}: {exc}")

        done = "Copied" if self._copy else "Moved"
        landed = post_state(replace(dst, path=target))
        return ToolResult.success(
            content=f"{done} {src.describe()} to {target_desc}.",
            data={
                "source": src.describe(),
                "destination": target_desc,
                "exists": landed.get("exists", False),
                "size_bytes": landed.get("size_bytes"),
                "sha256": landed.get("sha256"),
            },
        )


class MoveFileTool(_RelocateTool):
    changes_state = True
    evidence_fields = ("source", "destination", "exists", "size_bytes", "sha256")
    identity_arguments = ("source", "destination")

    name = "move_file"
    capability = Capability.WRITE_FILES
    write_path_arguments = ("source", "destination")
    description = "Move a file or folder to a different permitted location."
    verb = "move"


class CopyFileTool(_RelocateTool):
    changes_state = True
    evidence_fields = ("source", "destination", "exists", "size_bytes", "sha256")
    identity_arguments = ("source", "destination")

    name = "copy_file"
    capability = Capability.WRITE_FILES
    write_path_arguments = ("source", "destination")
    description = "Copy a file or folder to another permitted location, leaving the original."
    verb = "copy"
    _copy = True


class RenameFileTool(Tool):
    #: Declares the pair it actually returns. A rename's postcondition is *where the
    #: thing now is*, and the destination is computed by this tool from the sandbox,
    #: not supplied by the caller.
    changes_state = True
    evidence_fields = ("source", "destination")
    identity_arguments = ("path",)

    name = "rename_file"
    description = (
        "Rename a file or folder in place, keeping it in the same folder. Use move_file "
        "to relocate."
    )
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {
            "path": {**_PATH_ARG, "description": "The existing file or folder."},
            "new_name": {
                "type": "string",
                "description": "The new name only -- not a path. E.g. 'physics-final.pdf'.",
                "minLength": 1,
                "maxLength": 255,
            },
        },
        "required": ["path", "new_name"],
        "additionalProperties": False,
    }
    risk = RiskLevel.CONFIRM
    capability = Capability.WRITE_FILES
    write_path_arguments = ("path",)

    def summarize(self, arguments: dict[str, Any]) -> str:
        return f"rename {arguments.get('path')} to {arguments.get('new_name')!r}"

    async def execute(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        new_name = arguments["new_name"]
        if "/" in new_name or "\\" in new_name or new_name in {".", ".."}:
            return ToolResult.failure(
                "new_name must be a bare name, not a path. Use move_file to change folders."
            )

        try:
            resolved = _sandbox(context).resolve(arguments["path"], must_exist=True)
        except SandboxError as exc:
            return ToolResult.failure(str(exc))

        target = resolved.path.with_name(new_name)
        target_desc = f"{resolved.root_label}/{target.relative_to(resolved.root).as_posix()}"
        if target.exists():
            return ToolResult.failure(f"{target_desc} already exists.")

        try:
            resolved.path.rename(target)
        except OSError as exc:
            return ToolResult.failure(f"Could not rename {resolved.describe()}: {exc}")

        return ToolResult.success(
            content=f"Renamed {resolved.describe()} to {target_desc}.",
            data={"source": resolved.describe(), "destination": target_desc},
        )


class DeleteFileTool(Tool):
    changes_state = True
    evidence_fields = ("path", "exists", "is_file", "size_bytes", "sha256")
    identity_arguments = ("path",)

    name = "delete_file"
    description = (
        "Delete a file or folder. It is moved to a .jarvis-trash folder rather than "
        "erased, so it can be recovered. Always asks for confirmation."
    )
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {"path": _PATH_ARG},
        "required": ["path"],
        "additionalProperties": False,
    }
    risk = RiskLevel.CONFIRM
    capability = Capability.WRITE_FILES
    write_path_arguments = ("path",)

    def summarize(self, arguments: dict[str, Any]) -> str:
        return f"delete {arguments.get('path')} (moved to trash, recoverable)"

    async def execute(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        try:
            resolved = _sandbox(context).resolve(arguments["path"], must_exist=True)
        except SandboxError as exc:
            return ToolResult.failure(str(exc))

        if resolved.path == resolved.root:
            return ToolResult.failure("Refusing to delete a permitted root folder itself.")
        if _TRASH_DIRNAME in resolved.path.parts:
            return ToolResult.failure("That item is already in the trash.")

        trash = resolved.root / _TRASH_DIRNAME
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        target = trash / f"{stamp}-{resolved.path.name}"
        try:
            trash.mkdir(exist_ok=True)
            shutil.move(str(resolved.path), str(target))
        except OSError as exc:
            return ToolResult.failure(f"Could not delete {resolved.describe()}: {exc}")

        return ToolResult.success(
            content=(
                f"Moved {resolved.describe()} to trash "
                f"({resolved.root_label}/{_TRASH_DIRNAME}/{target.name}). "
                "It can be restored from there."
            ),
            # `post_state` reports exists=false here, which is the postcondition a
            # delete has to establish. The old payload said only that the tool believed
            # it had deleted something.
            data={**post_state(resolved), "deleted": resolved.describe(),
                  "trash_name": target.name},
        )


def _is_within_dir(path: Path, directory: Path) -> bool:
    """Whether ``path`` sits at or under ``directory`` (used to reject a folder into itself)."""
    if not directory.is_dir():
        return False
    try:
        path.relative_to(directory)
        return True
    except ValueError:
        return False


def filesystem_tools() -> list[Tool]:
    """Every filesystem tool, in a stable order."""
    return [
        ListDirectoryTool(),
        FileMetadataTool(),
        FindFilesTool(),
        ReadFileTool(),
        ReadPdfTool(),
        CreateDirectoryTool(),
        CreateFileTool(),
        EditFileTool(),
        RenameFileTool(),
        MoveFileTool(),
        CopyFileTool(),
        DeleteFileTool(),
    ]
