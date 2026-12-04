"""Finding what might help, and being honest about what JARVIS can actually open.

Deterministic. Three sources, each matched by name against the assignment:

* **Classroom attachments** -- reported straight from the coursework's ``materials``. A
  linked Drive file is ``accessible=False``: Phase 3D grants Drive metadata only.
* **Drive metadata** -- files whose names overlap the course, title or a referenced
  resource. Always ``accessible=False`` for the same reason -- JARVIS can confirm they
  exist and name them, and cannot read a byte.
* **Local files** -- anything in the filesystem sandbox whose name matches. These are
  ``accessible=True``: the read-only filesystem tools can open them. A file named exactly
  like one of the coursework's own attachments is matched on that alone (see
  :func:`attachment_names`); the token overlap below is for everything else.

If a requirement clearly needs content JARVIS cannot reach -- "use the dataset in
`grades.csv` from the course Drive" -- the gap is surfaced, not papered over.
"""

from __future__ import annotations

import re

from jarvis.core.assignments.models import MaterialRef, Requirements
from jarvis.google.classroom.models import CourseWork
from jarvis.google.drive.models import DriveFile

#: A Drive or local file needs at least this name-overlap score to be called relevant.
MIN_MATCH = 1.5

_DRIVE_METADATA_NOTE = "Drive metadata only -- JARVIS can see it exists, not read it"

#: Said of a local file matched by name to an attachment. A name, not a checksum: JARVIS
#: cannot read the Drive original to compare, so it does not call the file a copy.
_SAME_NAME_NOTE = "same name as a Classroom attachment"

#: Said of a local file the user named in the request.
_NAMED_NOTE = "named in your request"


def _tokens(*texts: str) -> set[str]:
    joined = " ".join(texts).lower()
    return {t for t in re.findall(r"[a-z0-9]+", joined) if len(t) > 2}


def _name_score(name: str, wanted: set[str]) -> float:
    name_tokens = set(re.findall(r"[a-z0-9]+", name.lower()))
    hits = name_tokens & wanted
    score = float(len(hits))
    # a strong single hit on a distinctive term counts for more
    if any(len(h) >= 5 for h in hits):
        score += 0.5
    return score


def normal_name(name: str) -> str:
    """A file or attachment name compared without case, spacing, or a ``.pdf`` extension.

    Classroom shows an attachment's Drive title, which usually keeps the extension ("AI Unit
    5.pdf") but need not ("AI Unit 5"). Only ``.pdf`` is dropped: two names that differ in
    any other extension are different files.
    """
    folded = " ".join(name.split()).casefold()
    if folded.endswith(".pdf"):
        folded = folded[: -len(".pdf")].rstrip()
    return folded


def attachment_names(coursework: CourseWork) -> frozenset[str]:
    """The coursework's own attachment titles, as :func:`normal_name` compares them.

    The one deterministic link between an attachment JARVIS cannot open and a local file it
    can. Token overlap with the assignment's title is too weak for this: "AI Unit 5.pdf" and
    "UNIT V CS.pdf" share as much with "ASSIGNMENT 2" as each other. An untitled attachment
    contributes nothing, so it can never match a file.
    """
    names = (normal_name(m.title) for m in coursework.materials if m.title)
    return frozenset(n for n in names if n)


def discover_materials(
    coursework: CourseWork,
    *,
    course_name: str,
    requirements: Requirements,
    drive_files: list[DriveFile] | None = None,
    local_paths: list[str] | None = None,
    named_paths: list[str] | None = None,
) -> list[MaterialRef]:
    """Match materials from every source to the assignment. Read-only, no fetches.

    ``named_paths`` are sandbox files the *user* named in their request. They are taken as
    given -- the person said which file -- and never come from the brief.
    """
    wanted = _tokens(
        coursework.title,
        course_name,
        requirements.objective,
        *requirements.resources,
        *requirements.deliverables,
    )

    found: list[MaterialRef] = []

    # 1. Classroom's own attachments -- reported exactly as the coursework carries them.
    for material in coursework.materials:
        accessible = material.kind in ("link", "youtube_video") and bool(material.url)
        note = ""
        if material.kind == "drive_file":
            note = _DRIVE_METADATA_NOTE
        found.append(
            MaterialRef(
                kind="classroom_material",
                title=material.title or f"({material.kind})",
                location=material.url or (material.drive_file_id or ""),
                accessible=accessible,
                note=note or (material.kind if not accessible else ""),
            )
        )

    # 2. Drive metadata -- name matches only, never readable.
    for drive_file in drive_files or []:
        if _name_score(drive_file.name, wanted) >= MIN_MATCH:
            found.append(
                MaterialRef(
                    kind="drive_file",
                    title=drive_file.name,
                    location=drive_file.web_link or drive_file.file_id,
                    accessible=False,
                    note=_DRIVE_METADATA_NOTE,
                )
            )

    # 3. Local sandbox files -- these JARVIS can actually read. An exact attachment name
    #    is enough on its own; anything else needs the usual overlap with the assignment.
    attached = attachment_names(coursework)
    for path in local_paths or []:
        leaf = path.replace("\\", "/").rsplit("/", 1)[-1]
        if normal_name(leaf) in attached:
            note = _SAME_NAME_NOTE
        elif _name_score(leaf, wanted) >= MIN_MATCH:
            note = ""
        else:
            continue
        found.append(
            MaterialRef(
                kind="local_file",
                title=leaf,
                location=path,
                accessible=True,
                note=note,
            )
        )

    # 4. Files the user named in the request -- readable because the person chose them.
    listed = {m.location for m in found if m.kind == "local_file"}
    for path in named_paths or []:
        if path in listed:
            continue
        listed.add(path)
        found.append(
            MaterialRef(
                kind="local_file",
                title=path.replace("\\", "/").rsplit("/", 1)[-1],
                location=path,
                accessible=True,
                note=_NAMED_NOTE,
            )
        )

    return found


def missing_materials(requirements: Requirements, materials: list[MaterialRef]) -> list[str]:
    """Resources the brief names that JARVIS has not found a readable copy of.

    A resource is "covered" if any readable material's title shares a distinctive token
    with it. Everything else is reported to the user as something they need to provide.
    """
    readable = [m for m in materials if m.accessible]
    gaps: list[str] = []
    for resource in requirements.resources:
        wanted = {t for t in re.findall(r"[a-z0-9]+", resource.lower()) if len(t) > 3}
        if not wanted:
            continue
        covered = any(
            wanted & set(re.findall(r"[a-z0-9]+", m.title.lower())) for m in readable
        )
        if not covered:
            named_but_unreadable = any(
                wanted & set(re.findall(r"[a-z0-9]+", m.title.lower()))
                for m in materials
                if not m.accessible
            )
            suffix = (
                " (in Drive but not readable -- metadata-only access)"
                if named_but_unreadable
                else ""
            )
            gaps.append(f"{resource}{suffix}")
    return gaps


__all__ = [
    "MIN_MATCH",
    "attachment_names",
    "discover_materials",
    "missing_materials",
    "normal_name",
]
