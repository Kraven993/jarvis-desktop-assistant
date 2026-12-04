"""Exactly which Google Drive access JARVIS asks for.

One scope: ``drive.metadata.readonly``.

**Not ``drive.readonly``**, which is the obvious choice and the wrong one. Google
describes ``drive.readonly`` as "view and **download** all your Drive files" -- it
grants the file bytes. This phase locates files: it lists them, searches them, reports
their type, size, folder and modification time. It never downloads or exports content.
So the scope that grants downloading would be permission taken and not used, and the
narrower one makes "we do not read your documents" a property of the grant rather than a
promise about the code.

What ``drive.metadata.readonly`` allows and forbids, per Google:

* **allows** ``files.list`` with the full ``q`` search language, ``files.get`` for
  metadata, and ``drives.list``;
* **forbids** ``files.get?alt=media`` (download) and ``files.export`` -- so even a bug
  in this package could not pull a document's contents;
* **forbids** every mutation.

Both Drive read scopes are classified by Google as **restricted**, the same tier as
Gmail's. A *published* app needs restricted-scope verification; an app in Testing works
for accounts listed as test users, which is how this one runs. Choosing the narrower
restricted scope does not escape that tier -- it just means the grant matches what the
software actually does.

:func:`assert_read_only` enforces the set at import.
"""

from __future__ import annotations

_PREFIX = "https://www.googleapis.com/auth/"

#: Read file *metadata*: names, types, folders, sizes, timestamps, owners. Not content.
DRIVE_METADATA_READONLY = f"{_PREFIX}drive.metadata.readonly"

#: The complete set. Passed to ``credentials_for`` / ``authenticate``.
DRIVE_READONLY_SCOPES: tuple[str, ...] = (DRIVE_METADATA_READONLY,)

#: The closed set of what may be requested.
_ALLOWED = frozenset(DRIVE_READONLY_SCOPES)

#: Scope fragments that are mutations, other products, or reach past reading metadata.
#: ``drive.readonly`` is listed deliberately: it is read-only and still refused, because
#: it grants downloading and nothing here downloads.
_FORBIDDEN_MARKERS = (
    "drive.file",
    "drive.appdata",
    "drive.appfolder",
    "drive.scripts",
    "drive.install",
    "drive.activity",
    "gmail",
    "calendar",
    "classroom",
    "contacts",
)


def assert_read_only(scopes: tuple[str, ...] = DRIVE_READONLY_SCOPES) -> None:
    """Raise unless every scope is the one metadata-only Drive scope.

    Called at import and asserted by the test suite. The bare ``auth/drive`` scope is
    checked for explicitly: it is the full read-write scope and its string is a strict
    prefix of every other Drive scope, so a naive containment check would miss it.
    """
    for scope in scopes:
        if scope == f"{_PREFIX}drive":
            raise ValueError(
                f"{scope!r} is full read-write access to every file in Drive."
            )
        lowered = scope.lower()
        for marker in _FORBIDDEN_MARKERS:
            if marker in lowered:
                raise ValueError(
                    f"{scope!r} reaches beyond reading file metadata ({marker!r})."
                )
        if not scope.startswith(f"{_PREFIX}drive."):
            raise ValueError(f"{scope!r} is not a Google Drive scope")
        if not scope.endswith(".readonly"):
            raise ValueError(
                f"{scope!r} is not read-only. This phase may not request write access."
            )
        if scope not in _ALLOWED:
            raise ValueError(
                f"{scope!r} is not the Drive scope this phase declared. In particular "
                "drive.readonly grants downloading file content, which nothing here "
                "does. Adding a scope is a deliberate decision."
            )


assert_read_only()
