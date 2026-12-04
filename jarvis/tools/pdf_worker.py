"""Isolated, read-only PDF text extraction.

This file is run as a **separate process** by the ``read_pdf`` tool
(:mod:`jarvis.tools.builtin.pdf`); the agent never parses a document in its own process:

    python -I -B pdf_worker.py PATH FIRST_PAGE MAX_PAGES MAX_CHARS MAX_DOC_PAGES MAX_BYTES

Why a process and not a function call. A PDF handed to JARVIS may come from anywhere -- a
course portal, an email attachment, a download -- so its *parser* is the untrusted-input
boundary. Parsing in the agent's own process would let a crafted file exhaust its memory or
spin its CPU while the voice pipeline, the UI and every other tool share that process, and a
Python thread cannot be killed. A child process can be: the parent gives it a deadline and a
memory ceiling and kills it when either passes. It is the same pattern the command tools
already use, for the same reason.

What the worker does:

* opens **one file, read-only**, given as an already sandbox-resolved absolute path;
* prints **one JSON object** to stdout and nothing else -- it has no other output channel, is
  handed no credentials (the parent scrubs its environment) and writes no file;
* extracts *text only*: it never renders, never decodes images, never runs a script. PDF
  JavaScript, embedded files and launch actions are inert data to pypdf and are never touched.

What it deliberately does **not** do is patch the standard library (``subprocess``,
``socket``, ``os.system``). Blocking those from inside the process being contained is
theatre -- the isolation is the process boundary -- and pypdf's source was audited instead:
it imports no network module, contains no ``eval``/``exec``/``os.system``, and has exactly one
external-program path, the ``jbig2dec`` binary used to decode JBIG2 *images*. That default is a
``PATH`` lookup, so the worker turns it off with pypdf's own supported configuration API
(``apply_configuration(jbig2dec_binary=None)``), scoped to the parse.

It imports nothing from ``jarvis``, so the parent can run it with ``-I`` (no environment
variables, no user site, no script directory or current directory on ``sys.path``). The parent
imports :func:`clean_text` from here to apply the same sanitiser a second time to whatever
comes back; pypdf itself is only imported inside a parse, never at module level.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import re
import stat
import sys
import unicodedata
from collections.abc import Iterator
from typing import Any

#: A PDF header may be preceded by up to this many bytes of junk (ISO 32000-1, 7.5.2).
_HEADER_SCAN = 1024

#: Format characters that are ordinary parts of some scripts (Indic conjuncts need them) and
#: hide nothing, so they are kept while the rest of ``Cf`` -- zero-width space, bidirectional
#: overrides, the tag block used to smuggle invisible ASCII -- is removed.
_KEEP_FORMAT = frozenset({chr(0x200C), chr(0x200D)})  # ZERO WIDTH NON-JOINER, ZERO WIDTH JOINER
_DROP_CATEGORIES = frozenset({"Cc", "Cf", "Cs", "Co", "Cn"})

_BLANK_RUN = re.compile(r"\n{3,}")
_TRAILING_SPACE = re.compile(r"[ \t]+\n")

#: Raw text is cut to this many times the budget before cleaning, so one page that
#: "extracts" to tens of megabytes cannot make the character loop the slow part.
_RAW_SLACK = 4


def clean_text(text: str) -> str:
    """Make extracted text legible, and free of characters that hide or reorder it.

    Removes NULs and other control characters (keeping newline and tab), Unicode *format*
    characters (zero-width and bidirectional-override characters, which can make what a person
    sees differ from what a model reads), surrogates, private-use and unassigned code points;
    normalises line endings; and squeezes runs of blank lines. Idempotent.

    It does not try to recognise or remove "instructions" -- that cannot be done reliably and
    is not the defence. The defence is that the text is framed as untrusted data.
    """
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    kept: list[str] = []
    for char in text:
        if char in "\n\t" or char in _KEEP_FORMAT:
            kept.append(char)
        elif unicodedata.category(char) in _DROP_CATEGORIES:
            continue
        else:
            kept.append(char)
    cleaned = _TRAILING_SPACE.sub("\n", "".join(kept))
    return _BLANK_RUN.sub("\n\n", cleaned).strip()


def _error(code: str, page_count: int | None = None) -> dict[str, Any]:
    """A structured failure. A fixed code -- never an exception's message, which may echo
    attacker-controlled text from inside the file."""
    return {"status": "error", "code": code, "page_count": page_count}


@contextlib.contextmanager
def _hardened_pypdf() -> Iterator[Any]:
    """pypdf with its one external-program path switched off, for the duration of a parse."""
    import pypdf

    with pypdf.apply_configuration(jbig2dec_binary=None):
        yield pypdf


def extract_pdf(
    path: str,
    *,
    first_page: int,
    max_pages: int,
    max_chars: int,
    max_doc_pages: int,
    max_bytes: int,
) -> dict[str, Any]:
    """Extract the text of up to ``max_pages`` pages of one PDF, starting at ``first_page``.

    Returns a JSON-serialisable dict: ``{"status": "ok", ...}`` or ``{"status": "error",
    "code": ...}``. Never raises for a bad *file*. Every property the caller can check is
    checked here too, so this is safe to run on its own.
    """
    # -- the file: absolute, a regular file, not zero-byte, not oversized, not a link ------
    if not os.path.isabs(path):
        return _error("not_file")
    try:
        info = os.stat(path)
    except OSError:
        return _error("not_file")
    if not stat.S_ISREG(info.st_mode):
        return _error("not_file")
    # The caller passes an already-resolved path. If resolving it *now* gives something else,
    # some part of it became a link after the sandbox checked it -- a time-of-check /
    # time-of-use swap -- so refuse rather than follow it out of the sandbox.
    if os.path.normcase(os.path.realpath(path)) != os.path.normcase(path):
        return _error("not_file")
    if info.st_size == 0:
        return _error("empty_file")
    if info.st_size > max_bytes:
        return _error("too_large")

    try:
        with open(path, "rb") as handle:
            if b"%PDF-" not in handle.read(_HEADER_SCAN):
                return _error("not_pdf")
            handle.seek(0)
            return _extract(handle, first_page, max_pages, max_chars, max_doc_pages)
    except OSError:
        return _error("not_file")


def _extract(
    handle: Any, first_page: int, max_pages: int, max_chars: int, max_doc_pages: int
) -> dict[str, Any]:
    try:
        with _hardened_pypdf() as pypdf:
            try:
                reader = pypdf.PdfReader(handle, strict=False)
                if reader.is_encrypted:
                    # Opening with the empty password is what every viewer does for a file
                    # whose owner only restricted editing or printing. Nothing is guessed:
                    # a file that wants a real password, or a cipher pypdf cannot run
                    # without an extra package, stays refused.
                    try:
                        if int(reader.decrypt("")) == 0:
                            return _error("encrypted")
                    except Exception:
                        return _error("encrypted")
                page_count = len(reader.pages)
            except Exception:
                return _error("malformed")

            if page_count < 1:
                return _error("malformed", page_count)
            if page_count > max_doc_pages:
                return _error("too_many_pages", page_count)
            if first_page > page_count:
                return _error("bad_page_range", page_count)

            last_wanted = min(page_count, first_page + max_pages - 1)
            pages: list[list[Any]] = []
            empty_pages: list[int] = []
            unreadable_pages: list[int] = []
            remaining = max_chars
            truncated = False
            page_cut = False
            last_page = first_page - 1
            next_page: int | None = None

            for number in range(first_page, last_wanted + 1):
                try:
                    raw = reader.pages[number - 1].extract_text() or ""
                    text = clean_text(raw[: remaining * _RAW_SLACK + 1024])
                except Exception:
                    unreadable_pages.append(number)
                    last_page = number
                    continue
                if not text:
                    empty_pages.append(number)
                    last_page = number
                    continue
                if len(text) > remaining:
                    truncated = True
                    if pages:
                        # Something already fits: stop before this page, so the next call
                        # starts on a page boundary and no page is delivered in halves.
                        next_page = number
                        break
                    # One page alone is over the budget: deliver its start, say so.
                    pages.append([number, text[:remaining]])
                    last_page = number
                    page_cut = True
                    next_page = number + 1
                    break
                pages.append([number, text])
                last_page = number
                remaining -= len(text)
                if remaining == 0 and number < last_wanted:
                    truncated = True
                    next_page = number + 1
                    break

            if next_page is None and last_page < page_count:
                next_page = last_page + 1

            return {
                "status": "ok",
                "page_count": page_count,
                "first_page": first_page,
                "last_page": last_page,
                "pages": pages,
                "empty_pages": empty_pages,
                "unreadable_pages": unreadable_pages,
                "truncated": truncated,
                "page_cut": page_cut,
                "next_page": next_page if next_page is None or next_page <= page_count else None,
            }
    except ImportError:
        return _error("dependency_missing")
    except Exception:
        return _error("internal")


def main(argv: list[str]) -> int:
    """Entry point when run as a script: arguments in, one JSON line out, exit 0."""
    # pypdf logs a warning for every damaged object; stderr is discarded, so don't format them.
    logging.disable(logging.CRITICAL)
    try:
        path = argv[0]
        first_page, max_pages, max_chars, max_doc_pages, max_bytes = (int(v) for v in argv[1:6])
        if min(first_page, max_pages, max_chars, max_doc_pages, max_bytes) < 1:
            raise ValueError("limits must be positive")
    except (IndexError, ValueError):
        result = _error("bad_arguments")
    else:
        result = extract_pdf(
            path,
            first_page=first_page,
            max_pages=max_pages,
            max_chars=max_chars,
            max_doc_pages=max_doc_pages,
            max_bytes=max_bytes,
        )
    # ASCII-only JSON: no dependence on the console's encoding, one line, nothing else.
    sys.stdout.write(json.dumps(result, ensure_ascii=True))
    sys.stdout.flush()
    return 0


if __name__ == "__main__":  # pragma: no cover - exercised through the subprocess in tests
    raise SystemExit(main(sys.argv[1:]))
