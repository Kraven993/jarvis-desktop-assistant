"""Safe, deterministic phrases for narrating progress out loud or on screen.

Phase 8F's whole risk surface is here: turning "something is happening" into words a
human hears. The rule that makes it safe is that **every phrase in this module is a
fixed literal**. Nothing here is built from a tool's output, a model's text, a file
name, a URL, or anything that arrived from outside JARVIS. A tool name selects a phrase
from a closed table; it never becomes part of one. A model can pick *which* tool runs,
never *what gets said about it* -- and an unrecognised name (a hallucinated tool that
was never registered, say) falls through to a generic phrase rather than being echoed.

Nothing here calls a model, touches the filesystem, or reads a tool's arguments or
result. These are pure functions over a closed vocabulary, which is what makes them
safe to call from inside a hot loop and easy to test exhaustively.
"""

from __future__ import annotations

#: Exact tool name -> what to say while it runs. Deliberately exact rather than
#: prefix-matched for anything outside JARVIS's own service domains (below): a generic
#: English verb like "delete_" or "run_" is exactly the shape a hallucinated tool name
#: would take, and prefix-matching against arbitrary text is how a plausible-but-wrong
#: phrase would end up describing a call that was not actually going to do that.
_TOOL_PHRASES: dict[str, str] = {
    "assignment_submit_mock": "Submitting your assignment...",
    "assignment_stage_to_drive": "Preparing your files for submission...",
    "browser_downloads": "Downloading that file...",
    "open_application": "Opening the application...",
    "manage_process": "Managing that process...",
    "run_command": "Running that command...",
    "run_task": "Running the project's checks...",
    "read_file": "Reading your files...",
    "list_directory": "Looking through your files...",
    "find_files": "Searching your files...",
    "file_metadata": "Checking your files...",
    "create_file": "Updating your files...",
    "create_directory": "Updating your files...",
    "edit_file": "Updating your files...",
    "delete_file": "Updating your files...",
    "move_file": "Updating your files...",
    "copy_file": "Updating your files...",
    "rename_file": "Updating your files...",
    "remember": "Making a note of that...",
    "recall": "Checking what I remember...",
    "forget": "Updating what I remember...",
    "update_memory": "Updating what I remember...",
    "list_memories": "Checking what I remember...",
}

#: Tool-name prefix -> phrase, checked in order, for JARVIS's own service domains only.
#: These prefixes are organisation-specific vocabulary (Classroom, Gmail, Drive,
#: Calendar, the assignment and browser subsystems) rather than ordinary English verbs,
#: so they are not a plausible shape for a hallucinated tool name to collide with by
#: accident -- unlike ``delete_`` or ``run_``, which stay out of this table for exactly
#: that reason. Covers a whole family (every ``classroom_*`` tool) without naming each
#: one, so a tool added later without an entry here still gets a sensible phrase.
_PREFIX_PHRASES: tuple[tuple[str, str], ...] = (
    ("classroom_", "Checking Google Classroom..."),
    ("gmail_", "Looking through your mail..."),
    ("drive_", "Searching your Drive..."),
    ("calendar_", "Checking your calendar..."),
    ("assignment_", "Working on the assignment..."),
    ("browser_", "Working in the browser..."),
)

#: What is said about a tool this module does not recognise. Deliberately generic --
#: never the tool's own name, which could be a name the model invented rather than one
#: JARVIS registered, and is not something a user should hear read out like a log line.
GENERIC_TOOL_PHRASE = "Working on it..."

#: Fixed transition phrases. Never built from a proposal, an error, or a verdict --
#: only the fact that JARVIS is trying again, or checking again, is safe to say.
RECOVERY_PHRASE = "That didn't work as expected. Let me try another way."
VERIFYING_PHRASE = "Let me double-check that."

#: What JARVIS says immediately, before any model call, for the routes it already
#: knows will take more than a moment. Never claims anything happened yet.
_ACKNOWLEDGEMENTS: dict[str, str] = {
    "planned_task": "On it -- I'll work through this step by step.",
    "assignment": "Got it -- let me look at the assignment.",
}
DEFAULT_ACKNOWLEDGEMENT = "Working on it."


def tool_progress_phrase(tool_name: str) -> str:
    """What to say while ``tool_name`` runs. Always from the fixed vocabulary above.

    ``tool_name`` is a model's choice of *which* registered tool to call, but this
    function only ever uses it as a lookup key -- the phrase it returns was written
    here, not derived from it. A name outside every table (including one no tool by
    that name was ever registered under) gets the generic phrase, never itself.
    """
    exact = _TOOL_PHRASES.get(tool_name)
    if exact is not None:
        return exact
    for prefix, phrase in _PREFIX_PHRASES:
        if tool_name.startswith(prefix):
            return phrase
    return GENERIC_TOOL_PHRASE


def acknowledgement_for(route_kind: str) -> str:
    """The immediate, deterministic acknowledgement for a route. No model call."""
    return _ACKNOWLEDGEMENTS.get(route_kind, DEFAULT_ACKNOWLEDGEMENT)


__all__ = [
    "DEFAULT_ACKNOWLEDGEMENT",
    "GENERIC_TOOL_PHRASE",
    "RECOVERY_PHRASE",
    "VERIFYING_PHRASE",
    "acknowledgement_for",
    "tool_progress_phrase",
]
