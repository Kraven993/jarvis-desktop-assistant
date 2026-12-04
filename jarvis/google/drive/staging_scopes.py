"""The one Drive write scope assignment staging asks for, and nothing else.

The existing Drive integration is metadata-read-only, and :mod:`jarvis.google.drive.scopes`
asserts that at import. That assertion is not relaxed here and must not be: the read path
still cannot write, and widening it would have quietly given every existing Drive tool a
new capability.

Staging is a **separate** grant with a **separate** scope:

    ``drive.file`` -- "per-file access to files created or opened by the app"

This is the narrowest write scope Google offers, and its shape is exactly the guarantee
this phase wants. It grants access only to files *this application created*. Every file
the user already has -- their documents, their photos, their tax returns -- is invisible
to it. Not "we promise not to look": the token cannot address them.

What that buys, concretely:

* JARVIS can create its own ``JARVIS/Assignments/<id>/`` folder and put artifacts in it;
* JARVIS can read back, verify and delete **its own** staged files;
* JARVIS cannot list, read, modify, move, share, or delete anything else in the Drive;
* a bug in this package cannot reach a file the user did not get from JARVIS.

Deliberately **not** requested:

* ``drive`` -- full read-write over everything;
* ``drive.readonly`` -- downloads every file's content;
* ``drive.metadata`` -- writable metadata over everything;
* anything touching permissions, sharing or ownership. Staging copies a file into the
  user's own Drive; it never changes who can see anything.

:func:`assert_staging_only` enforces the set at import, the same way the read path does.
"""

from __future__ import annotations

_PREFIX = "https://www.googleapis.com/auth/"

#: Per-file access, limited to files this application created. The only write scope.
DRIVE_FILE = f"{_PREFIX}drive.file"

#: The complete set for staging. Passed to ``credentials_for`` / ``authenticate``.
DRIVE_STAGING_SCOPES: tuple[str, ...] = (DRIVE_FILE,)

#: The closed set of what may be requested.
_ALLOWED = frozenset(DRIVE_STAGING_SCOPES)

#: Scope fragments that reach past app-created files, or into another product.
_FORBIDDEN_MARKERS = (
    "drive.metadata",
    "drive.appdata",
    "drive.appfolder",
    "drive.scripts",
    "drive.install",
    "drive.activity",
    "drive.photos",
    "gmail",
    "calendar",
    "classroom",
    "contacts",
)


def assert_staging_only(scopes: tuple[str, ...] = DRIVE_STAGING_SCOPES) -> None:
    """Raise unless every scope is the single app-created-files Drive scope.

    Called at import and asserted by the test suite. ``auth/drive`` is checked for
    explicitly: it is full read-write and its string is a strict prefix of every other
    Drive scope, so a naive containment test would let it through.
    """
    for scope in scopes:
        if scope == f"{_PREFIX}drive":
            raise ValueError(
                f"{scope!r} is full read-write access to every file in Drive. Staging "
                "may only reach files JARVIS itself created."
            )
        lowered = scope.lower()
        for marker in _FORBIDDEN_MARKERS:
            if marker in lowered:
                raise ValueError(
                    f"{scope!r} reaches beyond files this app created ({marker!r})."
                )
        if not scope.startswith(f"{_PREFIX}drive."):
            raise ValueError(f"{scope!r} is not a Google Drive scope")
        if scope.endswith(".readonly"):
            raise ValueError(
                f"{scope!r} is a read scope; staging needs the app-created-files write "
                "scope, and the read path has its own grant."
            )
        if scope not in _ALLOWED:
            raise ValueError(
                f"{scope!r} is not the Drive scope staging declared. Adding a scope is a "
                "deliberate decision, not a one-line edit."
            )


assert_staging_only()
