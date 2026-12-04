"""Keeping untrusted text inside the frame it arrived in.

Two places show the model text that came from somewhere JARVIS does not control, and both
wrap it in markers after a notice that it is data rather than instructions:

* ``--- BEGIN TOOL OUTPUT ... ---`` / ``--- END TOOL OUTPUT ---`` around every tool result
  (:func:`jarvis.core.agent.context.frame_tool_result`);
* ``--- BEGIN TASK FACTS (untrusted) ---`` / ``--- END TASK FACTS ---`` around the facts a
  task has gathered (:func:`jarvis.core.tasks.context.render_task`) -- and a tool result
  becomes a fact.

A frame only means something if its closing marker is unforgeable. Both were built by plain
concatenation, so content that *contained* the closing marker -- a PDF's extracted text, a
web page, a message body -- ended the frame early and left the rest of its text outside it,
reading as JARVIS's own words: exactly what a hostile document wants.

:func:`neutralize_frame_markers` closes that. It rewrites any text that reads as one of these
markers so that it no longer is one, and changes nothing else. The guarantee is narrow and
checkable: **a frame's marker occurs exactly once** -- the real one -- whatever the content
says. It does not try to stop a model giving weight to a look-alike; the notice above the
frame is what tells it not to.

Kept as a leaf module (standard library only) so both renderers can import it without either
depending on the other.
"""

from __future__ import annotations

import re

#: Three or more dashes followed by BEGIN/END and one of our frame names, case-insensitive
#: and tolerant of spacing -- the ways a document might imitate the real marker. Only the
#: dashes are matched (the rest is a lookahead), so the words survive and stay readable.
_FRAME_MARKER = re.compile(
    r"-{3,}[ \t]*(?=(?:BEGIN|END)[ \t]+(?:TOOL[ \t]+OUTPUT|TASK[ \t]+FACTS)\b)",
    re.IGNORECASE,
)


def neutralize_frame_markers(text: str) -> str:
    """Make any frame marker inside ``text`` inert. Idempotent; leaves other text alone.

    ``--- END TOOL OUTPUT ---`` becomes ``- - - END TOOL OUTPUT ---``: still legible as data,
    no longer the marker.
    """
    return _FRAME_MARKER.sub("- - - ", text)


__all__ = ["neutralize_frame_markers"]
