"""Which tools the direct loop offers the model for one request.

Every model call on the direct path used to carry all 66 tool schemas: 44,258
characters, roughly 11,000 tokens, on every iteration of every turn including "what time
is it?". The planned path never had this problem -- a task contract already narrows what
a step is shown (`TaskRunner._in_contract`) -- so the narrowing existed and had simply
never been applied to the other route (F-8).

**This is not a security boundary, and must never be mistaken for one.** Hiding a schema
does not revoke anything: a model that names an unshown tool reaches
:class:`~jarvis.tools.executor.ToolExecutor` exactly as it would have, and is refused or
confirmed on the same terms. That is deliberate. Filtering is about not spending eleven
thousand tokens describing Gmail to answer a question about a file; the things that stop
a tool running are the risk gate, the broker, the sandbox, the command policy and the
account-role check, all of which are downstream of here and none of which consult this
module. A boundary that could be crossed by *asking differently* would not be a boundary,
so this one does not pretend to be.

**Deterministic and JARVIS-owned.** The mapping is a fixed table of keywords, compiled in
this module and matched against the user's words. No model is asked which tools it would
like, and no tool description is consulted -- a tool cannot advertise its way into a
request, which is the failure mode that makes "let the model pick its tools" a bad idea.

**Ambiguity resolves toward capability, never away from it.** A request that matches no
domain gets the whole registry, exactly as before. The cost of guessing wrong in that
direction is some tokens; the cost of guessing wrong in the other is JARVIS saying it
cannot do something it can do, which is worse and much harder to notice.

The grouping is :class:`~jarvis.core.permissions.capability.Capability`, which Phase 8C
already defined and which every tool already declares. Inventing a second taxonomy here
would mean two lists to keep in step, and the one that drifted would be this one.
"""

from __future__ import annotations

import logging
import re
from typing import Any

from jarvis.core.permissions.capability import Capability

log = logging.getLogger("jarvis.agent.toolset")

#: Always offered, whatever was asked. Small, read-only, and cheap to describe: the
#: clock, the machine's own stats, and what JARVIS already remembers. `recall` earns its
#: place because almost any request can turn out to depend on something the user said
#: before, and a turn that cannot reach memory answers from nothing.
_CORE: frozenset[Capability] = frozenset(
    {Capability.BASICS, Capability.MEMORY_READ}
)

#: domain -> (capabilities it unlocks, name prefixes it unlocks).
#:
#: Prefixes exist only for the Google family, whose four services share one capability
#: (`GOOGLE_READ`) because they share one authorisation story -- which is right for a
#: contract and too coarse here, since asking about email should not have to describe
#: Classroom. Everywhere else the capability *is* the domain.
_DOMAINS: dict[str, tuple[frozenset[Capability], tuple[str, ...]]] = {
    "files": (frozenset({Capability.READ_FILES, Capability.WRITE_FILES}), ()),
    "browser": (frozenset({Capability.BROWSER_READ, Capability.BROWSER_ACT}), ()),
    "mail": (frozenset(), ("gmail_",)),
    "calendar": (frozenset(), ("calendar_",)),
    "classroom": (frozenset(), ("classroom_",)),
    "drive": (frozenset(), ("drive_",)),
    "assignments": (
        frozenset({Capability.ASSIGNMENT_READ, Capability.ASSIGNMENT_STAGE}),
        ("classroom_", "drive_"),
    ),
    # "What do I need to get done today?" is not a calendar question, a Classroom
    # question or a task question -- it is all three, and answering it from one of them
    # is how JARVIS ends up confidently omitting the thing that was actually due. This
    # domain exists because the alternative failure is invisible: the user cannot tell
    # that Classroom was never consulted (Phase 9A, G-1).
    "agenda": (
        frozenset({Capability.ASSIGNMENT_READ, Capability.RUN_TASKS}),
        ("classroom_", "calendar_"),
    ),
    "memory": (frozenset({Capability.MEMORY_WRITE}), ()),
    "apps": (frozenset({Capability.LAUNCH_APPS}), ()),
    "commands": (frozenset({Capability.RUN_COMMANDS, Capability.RUN_TASKS}), ()),
}

#: domain -> the words that select it. Matched on whole words against the lowercased
#: request, so "reduce" does not select "read" and "scandal" does not select "scan".
#:
#: Written to be generous rather than clever. A word that selects a domain the request
#: did not need costs a few hundred tokens; a word missing from here costs a capability.
_KEYWORDS: dict[str, tuple[str, ...]] = {
    "files": (
        "file", "files", "folder", "folders", "directory", "directories", "path",
        "read", "write", "save", "delete", "rename", "move", "copy", "create",
        "edit", "open", "find", "search", "notes", "document", "documents", "txt",
        "markdown", "csv", "json", "code", "script", "disk", "download", "downloads",
    ),
    "browser": (
        "browser", "web", "website", "site", "page", "url", "link", "online",
        "internet", "google", "search", "browse", "click", "form", "tab", "chrome",
        "navigate", "screenshot", "http", "https",
    ),
    "mail": (
        "email", "emails", "mail", "gmail", "inbox", "message", "messages", "sender",
        "unread", "thread", "threads", "label", "labels",
    ),
    "calendar": (
        "calendar", "calendars", "event", "events", "meeting", "meetings", "schedule",
        "agenda", "appointment", "appointments", "busy", "free", "tomorrow", "today",
        "week", "diary",
    ),
    "classroom": (
        "classroom", "class", "classes", "course", "courses", "assignment",
        "assignments", "coursework", "homework", "due", "submission", "submit",
        "teacher", "school", "grade", "grades",
    ),
    "drive": ("drive", "doc", "docs", "spreadsheet", "sheet", "sheets", "slides"),
    "assignments": (
        "assignment", "assignments", "coursework", "homework", "essay", "submit",
        "hand", "turn", "draft", "prepare", "write-up", "due",
        # What a brief comes with. "Open the materials for that one" named none of the
        # words above and so reached neither Classroom nor Drive.
        "material", "materials", "attachment", "attachments", "handout", "handouts",
        "resource", "resources", "brief", "instructions", "rubric", "spec",
        "requirement", "requirements",
    ),
    "memory": (
        "remember", "forget", "memory", "memories", "note", "preference",
        "preferences", "recall", "knew", "told",
    ),
    "apps": (
        "app", "apps", "application", "launch", "start", "open", "program", "close",
        "quit",
    ),
    "commands": (
        "run", "command", "terminal", "shell", "process", "processes", "test",
        "tests", "build", "install", "git", "python", "npm", "kill", "task",
    ),
    "agenda": (
        "due", "pending", "todo", "deadline", "deadlines", "upcoming", "next",
        "agenda", "priority", "priorities", "prioritise", "prioritize", "urgent",
        "overdue", "outstanding", "remaining", "schedule", "today", "tomorrow",
        "week", "plan",
    ),
}

#: Multi-word triggers, matched against the whole lowercased request rather than its
#: word set. "Get done" and "work on" carry the intent between them and neither word
#: means anything useful alone -- "get" and "on" would select half the registry.
_PHRASES: dict[str, tuple[str, ...]] = {
    "agenda": (
        "get done", "to do", "work on", "need to do", "should i do", "should i work",
        "what's next", "whats next", "on my plate", "coming up", "catch up",
    ),
}

_WORD = re.compile(r"[a-z0-9']+")

#: Words that name a *time* and nothing else. They earn a domain when something else in
#: the request is already about the user's world ("what's due today"), and they must not
#: earn one on their own: "how are you today?" and "see you next week" are conversation.
#:
#: The distinction exists because two callers want different thresholds from this module.
#: Offering a few extra tool schemas on a weak signal is free, so `select_tools` counts
#: these. Deciding that an utterance is *not conversation* on the same weak signal is not
#: free -- it sends a greeting down the tool-capable path -- so `decide_route` does not.
_AMBIENT: frozenset[str] = frozenset({"today", "tomorrow", "week", "next", "schedule"})

#: Suffixes stripped when a request word does not match a keyword literally. Small and
#: closed on purpose: this is inflection handling, not stemming. A real stemmer would
#: conflate "policy" with "police", and the cost of a wrong match here is a domain the
#: request never mentioned.
_SUFFIXES: tuple[str, ...] = ("s", "es", "ed", "d", "ing")


def _forms(word: str) -> set[str]:
    """The word and the base forms it could be an inflection of.

    Written because the keyword table failed on exactly the request that motivated this
    phase: "check if my teacher **emailed** me" selected no mail tools, because the table
    holds "email" and matching was literal. A user does not conjugate for the router.

    The doubled-consonant case ("submitted" -> "submit", "planning" -> "plan") is handled
    explicitly rather than by a rule, because the rule that catches it also turns "adding"
    into "add" and "falling" into "fall", which is right, and "telling" into "tell", which
    is also right -- but only because English doubles before a suffix, not arbitrarily.
    """
    forms = {word}
    for suffix in _SUFFIXES:
        if len(word) > len(suffix) + 2 and word.endswith(suffix):
            stem = word[: -len(suffix)]
            forms.add(stem)
            # "submitted" -> "submitt" -> "submit"; "planning" -> "plann" -> "plan".
            if len(stem) > 2 and stem[-1] == stem[-2]:
                forms.add(stem[:-1])
            # "studies" -> "studi" -> "study"
            if suffix in ("es", "ed", "d") and stem.endswith("i"):
                forms.add(stem[:-1] + "y")
    return forms


def domains_for(user_text: str, *, ambient: bool = True) -> set[str]:
    """Which domains this request mentions. Deterministic; no model, no tool metadata.

    With ``ambient=False`` a bare time word cannot select a domain by itself -- see
    :data:`_AMBIENT`. Callers deciding *what to offer* want the generous reading; callers
    deciding *whether this is conversation at all* want the strict one.
    """
    lowered = user_text.lower()
    words: set[str] = set()
    for word in _WORD.findall(lowered):
        words |= _forms(word)
    if not ambient:
        words -= _AMBIENT

    matched = {
        domain
        for domain, keywords in _KEYWORDS.items()
        if words.intersection(keywords)
    }
    matched |= {
        domain
        for domain, phrases in _PHRASES.items()
        if any(phrase in lowered for phrase in phrases)
    }
    return matched


def select_tools(
    user_text: str,
    schemas: list[dict[str, Any]] | None,
    capabilities: dict[str, Capability],
) -> list[dict[str, Any]] | None:
    """The schemas to offer for this request, or all of them when in doubt.

    ``capabilities`` maps tool name to its declared capability, read from the registry
    by the caller -- this module never touches the registry itself, so it cannot reach a
    tool, only describe one.

    Returns ``schemas`` unchanged when no domain matched, when the capability map is
    missing or incomplete, or when the filter would not save anything worth the risk of
    having guessed wrong. Each of those is the same decision: if JARVIS is not sure what
    this request is about, it offers everything, because an assistant that quietly lacks
    a capability is worse than one that spends tokens.
    """
    if not schemas or not capabilities:
        # No map means nothing here can tell a Gmail tool from a file tool. Filtering on
        # that would be guessing, and the fallback for a guess is always the full list.
        return schemas
    domains = domains_for(user_text)
    if not domains:
        log.debug("no tool domain matched; offering the full registry")
        return schemas

    allowed_caps = set(_CORE)
    allowed_prefixes: set[str] = set()
    for domain in domains:
        caps, prefixes = _DOMAINS[domain]
        allowed_caps.update(caps)
        allowed_prefixes.update(prefixes)

    selected = [
        schema
        for schema in schemas
        if _keep(_name_of(schema), capabilities, allowed_caps, allowed_prefixes)
    ]
    if not selected:
        # Nothing survived, which means the map and the registry disagree. Falling back
        # is the only safe reading: an empty tool list would silently turn every request
        # into a conversation.
        log.warning("tool filtering produced an empty set; offering the full registry")
        return schemas

    log.debug(
        "offering %d/%d tools for domains %s", len(selected), len(schemas), sorted(domains)
    )
    return selected


def _keep(
    name: str,
    capabilities: dict[str, Capability],
    allowed_caps: set[Capability],
    allowed_prefixes: set[str],
) -> bool:
    if any(name.startswith(prefix) for prefix in allowed_prefixes):
        return True
    capability = capabilities.get(name)
    if capability is None:
        # A tool the registry could not classify. Offered rather than hidden: an
        # unclassified tool is a metadata gap, and a metadata gap should not quietly
        # remove a capability the user has.
        return True
    return capability in allowed_caps


def _name_of(schema: dict[str, Any]) -> str:
    """The tool name inside a provider-shaped schema, whichever shape it is."""
    if "name" in schema:
        return str(schema["name"])
    function = schema.get("function")
    if isinstance(function, dict):
        return str(function.get("name", ""))
    return ""
