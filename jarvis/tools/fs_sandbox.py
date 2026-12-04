"""Path containment for the filesystem tools.

This is the boundary that keeps JARVIS out of everything you did not explicitly hand
it. It is deliberately small, pure, and separately tested: no filesystem tool touches a
path without going through :meth:`Sandbox.resolve` first, and :meth:`Sandbox.resolve`
has one job -- turn a path the model proposed into an absolute path it is *proved* to
be allowed to reach, or refuse.

How it refuses matters. A path outside the sandbox comes back as a ``SandboxError``,
which the calling tool turns into a failed :class:`~jarvis.tools.base.ToolResult` --
an observation the model reads and routes around, never an exception that kills a turn.

Three attacks it is built to stop:

  * **Traversal.** ``downloads/../../.ssh/id_rsa`` resolves out of the sandbox;
    ``Path.resolve()`` collapses the ``..`` segments and the containment check then
    fails on the real target, not the literal string.
  * **Symlink escape.** A symlink inside a root pointing at ``C:\\Windows`` resolves to
    its target; the check is against the resolved path, so following the link does not
    grant access the link's location did not have.
  * **Network and device paths.** ``\\\\host\\share\\x`` is a *network* path, and
    ``Path.resolve()`` opens a connection to find out where it points -- on Windows an SMB
    session that offers the user's credentials to whichever host the path names. The two
    checks above both begin with a resolve, so this one cannot: such a path is refused on
    its text, before anything is resolved. A UNC root the user configured themselves is
    still reached through its label, as it always was.

What it is *not*: it is not the permission gate. Reads pass containment and still need
to be at least LOW; writes pass containment and are still CONFIRM. The sandbox decides
*where*; the executor decides *whether*.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from jarvis.config.settings import Settings
from jarvis.runtime.errors import JarvisError


class SandboxError(JarvisError):
    """A path is outside every permitted root, is not a plain local path, or no roots are
    configured.

    A ``JarvisError`` so it carries a remediation, but tools catch it and convert it
    to a failed ToolResult rather than letting it propagate -- see the module docstring.
    """


@dataclass(frozen=True)
class ResolvedPath:
    """A path that has passed containment.

    ``path`` is absolute and resolved. ``root_label`` and ``relative`` are for building
    messages the model and the user can read ("in downloads, at reports/q3.pdf")
    without echoing the full absolute path every time.
    """

    path: Path
    root_label: str
    root: Path

    @property
    def relative(self) -> str:
        """Path relative to its root, POSIX-style, for display."""
        try:
            return self.path.relative_to(self.root).as_posix() or "."
        except ValueError:  # pragma: no cover - resolve() guarantees containment
            return self.path.as_posix()

    def describe(self) -> str:
        rel = self.relative
        return f"{self.root_label}" if rel == "." else f"{self.root_label}/{rel}"


class Sandbox:
    """Resolves and contains paths for the filesystem tools."""

    def __init__(self, roots: dict[str, Path], denied: list[Path] | None = None) -> None:
        # Resolve every root once, at construction. A root that does not resolve
        # (a typo, an unplugged drive) is dropped with its label kept out of the
        # advertised list rather than silently matching nothing.
        self._roots: dict[str, Path] = {}
        for label, raw in roots.items():
            try:
                resolved = Path(raw).expanduser().resolve()
            except (OSError, RuntimeError):
                continue
            self._roots[label] = resolved

        # Paths that are refused even when a configured root contains them. This is a
        # denial, never a grant: it can only ever shrink what the tools can reach.
        self._denied: list[Path] = []
        for raw in denied or []:
            try:
                self._denied.append(Path(raw).expanduser().resolve())
            except (OSError, RuntimeError):
                continue

    @classmethod
    def from_settings(cls, settings: Settings) -> Sandbox:
        """Build the sandbox from config, adding the project root if enabled."""
        roots = dict(settings.filesystem.roots)
        if settings.filesystem.include_project_root:
            # The package lives at jarvis/tools/fs_sandbox.py; the project root is two
            # parents up from jarvis/. Resolved so it is machine-independent.
            project_root = Path(__file__).resolve().parents[2]
            roots.setdefault("project", project_root)
        # The Google OAuth token directory is never readable through a filesystem tool,
        # whatever roots are configured. Encrypted on Windows, but a credential should
        # not be reachable by a `read_file` call the model can make in the first place.
        #
        # `.env` is denied for the same reason and is the sharper case: it holds the
        # Gemini key, and `include_project_root` puts the repository inside the sandbox
        # by default -- so without this line "read .env" is a perfectly ordinary tool
        # call that hands the model a live credential. The file is denied rather than
        # the repository, because reading the source is the point of having it in scope.
        #
        # The browser directory is denied for the same reason and is arguably sharper:
        # its profile holds the cookies and session storage of every site the user signs
        # into by hand through JARVIS's browser. A `read_file` that could reach it would
        # hand the model live sessions rather than a stored credential.
        denied = [settings.paths.google_dir, settings.paths.browser_dir]
        if settings.filesystem.include_project_root:
            denied.append(Path(__file__).resolve().parents[2] / ".env")
        return cls(roots, denied=denied)

    @property
    def labels(self) -> list[str]:
        return sorted(self._roots)

    def root_for(self, label: str) -> Path | None:
        return self._roots.get(label)

    def resolved_roots(self) -> list[ResolvedPath]:
        """Every root as a :class:`ResolvedPath`, for tools that walk all of them."""
        return [
            ResolvedPath(path=root, root_label=label, root=root)
            for label, root in sorted(self._roots.items())
        ]

    def describe_roots(self) -> str:
        """A one-line list of what the model is allowed to touch."""
        if not self._roots:
            return "no folders are configured, so filesystem access is disabled"
        return ", ".join(f"{label} ({path})" for label, path in sorted(self._roots.items()))

    def resolve(self, raw_path: str, *, must_exist: bool = False) -> ResolvedPath:
        """Turn a proposed path into a contained, absolute one -- or raise.

        ``raw_path`` may be:
          * a label alone (``"downloads"``) -> that root;
          * ``label/sub/path`` -> inside that root;
          * an absolute path -> accepted only if it already sits inside a root;
          * a bare relative path -> rejected, because "relative to what?" has no safe
            answer here and guessing a root is how the wrong file gets touched.

        Before any of that, a path that is not a plain local one -- a network location, URL,
        device path or stream name, or anything with a control character in it -- is refused
        on its text alone and nothing is resolved for it (see :func:`_non_local_reason`).

        ``must_exist`` adds an existence check *after* containment, so a missing file
        outside the sandbox still reports as "outside the sandbox", not "not found" --
        the model should not learn anything about paths it cannot reach.
        """
        if not self._roots:
            raise SandboxError(
                "Filesystem access is disabled: no permitted folders are configured.",
                remediation=(
                    "Add folders under [filesystem.roots] in ~/.jarvis/config.toml, "
                    "e.g. documents = 'C:/Users/you/Documents'."
                ),
            )

        text = raw_path.strip().replace("\\", "/")
        if not text:
            raise SandboxError("An empty path was given.")

        # Ahead of `_interpret` and `resolve()`: resolving a network path is itself the
        # network access, so this cannot be left to the containment check further down.
        refusal = _non_local_reason(text)
        if refusal is not None:
            raise SandboxError(
                refusal,
                remediation=(
                    f"Use a path inside one of: {', '.join(self.labels)} "
                    "(e.g. 'downloads/report.pdf')."
                ),
            )

        candidate = self._interpret(text)

        # The heart of it: resolve (collapsing .. and symlinks), then require the
        # result to sit inside a root. strict=False so a not-yet-created file resolves
        # against its parent rather than raising.
        try:
            resolved = candidate.resolve(strict=False)
        except (OSError, RuntimeError) as exc:
            raise SandboxError(f"That path could not be resolved: {exc}") from exc

        for denied in self._denied:
            if _is_within(resolved, denied):
                raise SandboxError(
                    "That location holds JARVIS's own stored credentials and is never "
                    "readable or writable through a tool. It was not accessed."
                )

        for label, root in sorted(self._roots.items()):
            if _is_within(resolved, root):
                if must_exist and not resolved.exists():
                    raise SandboxError(
                        f"Nothing exists at {label}/"
                        f"{resolved.relative_to(root).as_posix()}."
                    )
                return ResolvedPath(path=resolved, root_label=label, root=root)

        raise SandboxError(
            f"The path {raw_path!r} is outside every folder JARVIS may use "
            f"({', '.join(self.labels)}). It was not accessed.",
        )

    def _interpret(self, text: str) -> Path:
        """Map the model's path string onto a filesystem path, before resolution."""
        head, _, tail = text.partition("/")
        if head in self._roots:
            root = self._roots[head]
            # `tail` is relative: `resolve` has already refused a rooted one, because
            # joining `/x` (or `//host/share`) onto a root replaces the root outright.
            return root / tail if tail else root

        candidate = Path(text)
        if candidate.is_absolute() or (os.name == "nt" and _has_drive(text)):
            return candidate

        # A bare relative path with no known root prefix. Refuse rather than guess.
        raise SandboxError(
            f"The path {text!r} does not start with a known folder. "
            f"Use one of: {', '.join(self.labels)} (e.g. 'downloads/report.pdf'), "
            "or an absolute path inside one of them."
        )


def _is_within(path: Path, root: Path) -> bool:
    """Whether ``path`` is ``root`` or lives under it. Case-folded on Windows."""
    try:
        if os.name == "nt":
            path_s = os.path.normcase(str(path))
            root_s = os.path.normcase(str(root))
            return path_s == root_s or path_s.startswith(root_s + os.sep)
        return path == root or root in path.parents
    except (OSError, ValueError):  # pragma: no cover
        return False


def _has_drive(text: str) -> bool:
    """``C:/x`` or ``c:x`` -- a Windows drive-qualified path."""
    return len(text) >= 2 and text[1] == ":" and text[0].isalpha()


#: Refusal text for a path that is not a plain local one. Fixed, never an echo of the path.
#: "not permitted" is what the task runner reads as a policy refusal rather than a failure
#: worth retrying, so it stays; the words the runner reads as the user saying no ("denied",
#: "declined") must stay out.
_NOT_LOCAL = (
    "Network locations, URLs, device paths and stream names are not permitted. "
    "It was not accessed."
)
_CONTROL_CHARACTERS = (
    "That path contains control characters and is not permitted. It was not accessed."
)


def _non_local_reason(text: str) -> str | None:
    """Why ``text`` cannot name a file in a permitted folder, or ``None`` if it can.

    ``text`` has been stripped and had its backslashes turned into slashes, so a UNC path
    and its forward-slash spelling arrive alike. The check is deliberately textual: it has
    to be made before the filesystem is consulted, and ``Path.resolve()`` *is* the
    consultation. Three things are refused, each because it would hand ``resolve()`` (or
    the join in ``_interpret``) something that is not a local path:

      * **A rooted second segment** -- ``//host/share/x`` and ``//./pipe/x`` (UNC and
        device paths, in either slash style), and ``label//host/share/x``, which
        ``_interpret`` turns into the same UNC path because joining a rooted component onto
        a root *replaces* the root. One rule covers both: after the first segment there
        must not be an empty one.
      * **A colon anywhere but a leading drive letter** -- ``file:`` and ``https:`` URLs,
        NTFS stream names (``x.txt:hidden``), and a drive letter tucked in after a label
        (``label/D:/x``), which replaces the root just as a rooted component does.
      * **Control characters** -- a null byte makes ``Path.resolve()`` raise ``ValueError``,
        which nothing above it catches, and none of them belongs in a file name.

    Only ever a refusal: it narrows what the sandbox accepts and grants nothing.
    """
    if any(ord(ch) < 32 for ch in text):
        return _CONTROL_CHARACTERS
    _, _, tail = text.partition("/")
    # A drive letter's colon is the one colon a local path may have.
    body = text[2:] if _has_drive(text) else text
    if tail.startswith("/") or ":" in body:
        return _NOT_LOCAL
    return None
