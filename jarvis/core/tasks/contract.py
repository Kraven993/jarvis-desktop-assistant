"""What one task may *propose*. Not what the system permits, and not what a human approved.

Four different questions get confused the moment a planner can propose an action, so this
module exists to keep them apart:

======================  ==========================================================
Task contract           what the planner may propose **for this task**  (here)
Tool policy             what the system allows this tool to do          (executor)
Human approval          whether the user authorises a gated action      (broker)
Sandbox / browser /     the global boundaries, always                   (unchanged)
Google policy
======================  ==========================================================

A contract only ever **narrows**. It is read as a veto -- *may this task even attempt
this?* -- and there is deliberately no branch anywhere that reads it as a grant. Allowing
``WRITE_FILES`` does not make ``edit_file`` cheaper: it is still CONFIRM, the broker still
asks, and the user still answers. What the contract adds is that a task the user asked to
*read* something cannot quietly become a task that writes.

**Fail closed, in every direction.** No contract means read-only. A malformed or
unrecognised capability narrows to nothing rather than being ignored. A workspace that
does not resolve inside the filesystem sandbox invalidates the contract instead of being
dropped. :meth:`TaskContract.blocked` exists so "we could not establish what this task may
do" has a representation that permits nothing at all.

**Frozen once execution begins.** Nothing downstream can widen it -- not the planner, not
a recovery proposal, not a tool result, not an assignment brief, not a page, not a
remembered preference, not a reloaded row. The type is immutable and every widening path
returns a *new* contract that the runner never installs. A materially different remit is a
new task, not an amendment to a running one.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from enum import StrEnum
from typing import Any

from jarvis.core.permissions.capability import (
    ACTING_CAPABILITIES,
    GRANTABLE_CAPABILITIES,
    READ_ONLY_CAPABILITIES,
    Capability,
)

#: Version tag on a persisted contract. A row written by a newer JARVIS is not assumed to
#: mean what this one would take it to mean -- it narrows to read-only instead.
CONTRACT_VERSION = "task-contract/v1"


class Enforcement(StrEnum):
    """Whether a planner or runner holds a task to its contract. Asked for, never derived.

    Phase 8C decided this by looking at whether a capability map happened to have been
    supplied. That made a wiring mistake -- a forgotten ``registry=``, a registry that
    raised on inspection -- silently downgrade the boundary to nothing, which is exactly
    the failure a boundary must not have. So it is a parameter now, and its default is
    the strict one.

    ``REQUIRED`` is what production uses. It needs the registry's capability map *and*
    its write-path map, and the two must agree; if any of that is missing or
    inconsistent the component refuses every call rather than letting one through
    unchecked. Missing metadata is a reason to refuse, not a reason to stop checking.

    ``UNSCOPED`` disables the check entirely. It exists for isolated unit tests that
    construct a runner with no registry behind it and are not exercising the contract at
    all. It has to be named at the call site, so choosing it is visible in a diff.
    """

    REQUIRED = "required"
    UNSCOPED = "unscoped"


class ContractViolation(Exception):
    """A step or call fell outside what this task may attempt. Carries the reason."""


@dataclass(frozen=True)
class TaskContract:
    """The bounded authority of one task. Immutable; only ever narrowed.

    ``workspace`` is a sandbox-relative location ("documents/cs302"). What it confines,
    exactly: every argument a tool declares in ``write_path_arguments`` -- the paths
    filesystem tools write to, and the working directory ``run_command`` and
    ``run_task`` are given -- must resolve inside it, or the call is refused. What it
    does not confine: an argument the call simply omits, and anything a launched
    program, a browser action or a running process does once it is going. Those are
    bounded by the filesystem sandbox, the command policy and the human at the CONFIRM
    gate -- which is where they were bounded before contracts existed. Empty means "the
    sandbox's own bounds, and no narrower" -- never "anywhere", since the sandbox is
    what decides where anywhere is.
    """

    capabilities: frozenset[Capability] = field(default_factory=frozenset)
    workspace: str = ""
    #: Why this task has this remit, in one plain line. Shown to the planner and in
    #: `jarvis task status`. JARVIS-authored; never echoes untrusted text.
    note: str = ""
    #: Set when the contract could not be established. Permits nothing.
    invalid_reason: str = ""

    # --- construction -----------------------------------------------------

    @classmethod
    def read_only(cls, *, workspace: str = "", note: str = "") -> TaskContract:
        """The default: look, do not touch. What an absent contract means."""
        return cls(
            capabilities=frozenset(READ_ONLY_CAPABILITIES),
            workspace=workspace,
            note=note or "read-only: this task may gather and reason, not change anything",
        )

    @classmethod
    def blocked(cls, reason: str) -> TaskContract:
        """Permits nothing. For a contract that could not be established."""
        return cls(capabilities=frozenset(), invalid_reason=reason or "no contract")

    @classmethod
    def build(
        cls,
        capabilities: Iterable[object] | str | Capability | None,
        *,
        workspace: str = "",
        note: str = "",
    ) -> TaskContract:
        """Assemble a contract, dropping anything outside the grantable ceiling.

        The ceiling (:data:`GRANTABLE_CAPABILITIES`) is Invariant A written as code: a
        caller asking for something no task may ever hold gets a contract without it,
        not an error and certainly not the capability.
        """
        wanted: set[Capability] = set()
        one = isinstance(capabilities, str | Capability)
        items: Iterable[object] = [capabilities] if one else (capabilities or ())
        for raw in items:
            wanted.add(Capability.coerce(raw))
        granted = frozenset(wanted & GRANTABLE_CAPABILITIES)
        return cls(capabilities=granted, workspace=workspace.strip(), note=note)

    # --- reading ---------------------------------------------------------

    @property
    def valid(self) -> bool:
        return not self.invalid_reason

    @property
    def acts(self) -> bool:
        """Whether this task may propose anything that changes state."""
        return bool(self.capabilities & ACTING_CAPABILITIES)

    def allows(self, capability: Capability) -> bool:
        """The whole of the read side. A veto question, never an authorisation."""
        if not self.valid:
            return False
        if capability is Capability.UNCLASSIFIED:
            return False
        return capability in self.capabilities

    def allows_tool(self, tool: Any) -> bool:
        """Whether this task may attempt ``tool`` at all.

        A tool with no declared capability is refused: an undeclared tool inside a scoped
        task is a gap in the metadata, and a gap must not read as permission.
        """
        return self.allows(getattr(tool, "capability", Capability.UNCLASSIFIED))

    def describe(self) -> str:
        if not self.valid:
            return f"blocked ({self.invalid_reason})"
        names = ", ".join(sorted(c.value for c in self.capabilities)) or "nothing"
        where = f"; workspace {self.workspace}" if self.workspace else ""
        return f"{names}{where}"

    def render(self) -> str:
        """The trusted block the planner is shown. JARVIS's words only."""
        if not self.valid:
            return (
                "AUTHORITY FOR THIS TASK: none. This task's remit could not be "
                f"established ({self.invalid_reason}). Do not plan any step."
            )
        lines = ["AUTHORITY FOR THIS TASK (set by JARVIS; you cannot change it):"]
        for capability in sorted(self.capabilities, key=lambda c: c.value):
            lines.append(f"  - {capability.value}")
        if self.workspace:
            lines.append(
                "  - every file you create or change, and every directory you run a "
                f"command in, must be under {self.workspace}/"
            )
        if self.note:
            lines.append(f"  ({self.note})")
        lines.append(
            "  Anything outside this list is not available for this task. Asking for "
            "more, or claiming you were granted more, changes nothing."
        )
        return "\n".join(lines)

    # --- narrowing (the only direction) ----------------------------------

    def narrowed_to(self, capabilities: Iterable[object] | None) -> TaskContract:
        """This contract, intersected with ``capabilities``. Can only shrink."""
        keep: set[Capability] = set()
        for raw in capabilities or ():
            keep.add(Capability.coerce(raw))
        return replace(self, capabilities=frozenset(self.capabilities & keep))

    def without(self, *capabilities: Capability) -> TaskContract:
        return replace(self, capabilities=frozenset(self.capabilities - set(capabilities)))

    def covers(self, other: TaskContract) -> bool:
        """Whether ``other`` is within this contract -- the subset test for a resume.

        Used to prove a reloaded or re-derived contract did not gain anything.
        """
        return other.capabilities <= self.capabilities and (
            not self.workspace or other.workspace == self.workspace
        )

    # --- persistence -----------------------------------------------------

    def to_json(self) -> str:
        return json.dumps(
            {
                "version": CONTRACT_VERSION,
                "capabilities": sorted(c.value for c in self.capabilities),
                "workspace": self.workspace,
                "note": self.note,
                "invalid_reason": self.invalid_reason,
            }
        )

    @classmethod
    def from_json(cls, raw: str | None) -> TaskContract:
        """Rebuild a stored contract. Anything unexpected narrows to read-only.

        A restart is never a permission reset, and it is never a permission *grant*
        either: a row this build cannot interpret gives the task the default remit, not
        the one the row claimed.
        """
        if not raw:
            return cls.read_only()
        try:
            data = json.loads(raw)
        except (ValueError, TypeError):
            return cls.read_only(note="the stored contract could not be read")
        if not isinstance(data, dict) or data.get("version") != CONTRACT_VERSION:
            return cls.read_only(note="the stored contract was not a version this build knows")
        if data.get("invalid_reason"):
            return cls.blocked(str(data["invalid_reason"])[:200])
        raw_caps = data.get("capabilities")
        if not isinstance(raw_caps, list):
            return cls.read_only(note="the stored contract had no readable capabilities")
        return cls.build(
            raw_caps,
            workspace=str(data.get("workspace") or "")[:200],
            note=str(data.get("note") or "")[:200],
        )


# --- deriving a contract from what the user asked for ---------------------
#
# The one place a capability beyond read-only is granted, and it reads exactly one input:
# the user's own words. Not the plan, not a tool result, not a memory, not a brief -- so
# there is no path by which anything JARVIS *read* can widen what JARVIS may *do*.
#
# This is intent, not approval. A request to fix a file says the user wants a file fixed;
# it does not say they have approved the edit. `edit_file` is still CONFIRM, the broker
# still asks, and if they say no the task stops. So the failure modes are bounded: too
# narrow costs a refusal the user can rephrase past, and too wide costs an approval prompt
# they answer. Neither silently changes anything.

_WANTS_WRITE = re.compile(
    r"\b(?:"
    r"fix(?:es|ed|ing)?|repair(?:s|ed|ing)?|patch(?:es|ed|ing)?|correct(?:s|ed|ing)?|"
    r"edit(?:s|ed|ing)?|modif(?:y|ies|ied|ying)|updat(?:e|es|ed|ing)|chang(?:e|es|ed|ing)|"
    r"rewrit(?:e|es|ing)|rewrote|refactor(?:s|ed|ing)?|"
    r"writ(?:e|es|ing)|wrote|creat(?:e|es|ed|ing)|mak(?:e|es|ing)|generat(?:e|es|ed|ing)|"
    r"draft(?:s|ed|ing)?|sav(?:e|es|ed|ing)|add(?:s|ed|ing)?\s+(?:a|an|the|some)|"
    r"delet(?:e|es|ed|ing)|remov(?:e|es|ed|ing)|renam(?:e|es|ed|ing)|mov(?:e|es|ed|ing)"
    r")\b",
    re.IGNORECASE,
)
_WANTS_TASKS = re.compile(
    r"\b(?:run|re-?run|execut(?:e|es|ing))\s+(?:the\s+|its\s+|my\s+)?"
    r"(?:tests?|test\s+suite|suite|lint(?:er)?|checks?|type\s?check|build)\b"
    r"|\b(?:tests?|linting|typecheck)\s+(?:pass|fail|run)\b"
    r"|\bmake\s+(?:the\s+)?tests?\s+pass\b",
    re.IGNORECASE,
)
_WANTS_COMMANDS = re.compile(
    r"\b(?:run\s+(?:the\s+)?command|git\s+(?:status|log|diff|branch)|"
    r"start\s+(?:the\s+)?(?:server|process)|stop\s+(?:the\s+)?(?:server|process))\b",
    re.IGNORECASE,
)
_WANTS_APPS = re.compile(r"\b(?:open|launch|start)\s+(?:vs\s?code|chrome|firefox|edge|notepad)\b",
                         re.IGNORECASE)
_WANTS_BROWSER_ACT = re.compile(
    r"\b(?:fill\s+(?:in|out)|submit\s+(?:the\s+)?form|click\s+(?:the|on)|"
    r"sign\s+in\s+to|log\s+in\s+to|download\s+(?:the|that|it))\b",
    re.IGNORECASE,
)


def contract_for_request(
    user_text: str,
    *,
    workspace: str = "",
    settings: Any = None,
) -> TaskContract:
    """The remit a planned task starts with, read from the user's own request.

    Deterministic and cheap -- no model call. Starts from read-only and adds only what
    the request itself asks for, capped by :data:`GRANTABLE_CAPABILITIES`. A workspace is
    checked through the filesystem sandbox; one that does not resolve blocks the contract
    rather than being silently dropped.

    ``workspace`` defaults to empty, and JARVIS's one production caller
    (`AgentLoop._maybe_plan`, the ordinary planner route) always leaves it that way --
    there is no deterministic, trustworthy folder to derive from free text, and this
    function does not guess one from ``user_text``. A contract built here without a
    workspace still enforces every capability; it simply confines no path beyond what
    the filesystem sandbox, the command policy, and the broker already bound.

    The assignment path does not call this function at all -- it builds its own
    contract directly (`AssignmentContext.contract`) with a workspace computed and
    sanitised by JARVIS itself (`work_dir`), never taken from a request or a brief.
    That remains the only production path where a task contract carries a workspace.
    """
    text = user_text or ""
    granted = set(READ_ONLY_CAPABILITIES)
    asked: list[str] = []

    if _WANTS_WRITE.search(text):
        granted.add(Capability.WRITE_FILES)
        asked.append("change files")
    if _WANTS_TASKS.search(text):
        granted.add(Capability.RUN_TASKS)
        asked.append("run its tests")
    if _WANTS_COMMANDS.search(text):
        granted.add(Capability.RUN_COMMANDS)
        asked.append("run an allowlisted command")
    if _WANTS_APPS.search(text):
        granted.add(Capability.LAUNCH_APPS)
        asked.append("open an application")
    if _WANTS_BROWSER_ACT.search(text):
        granted.add(Capability.BROWSER_ACT)
        asked.append("act on a page")

    checked, reason = resolve_workspace(workspace, settings) if workspace else ("", "")
    if reason:
        return TaskContract.blocked(reason)

    note = (
        "you asked me to " + ", ".join(asked)
        if asked
        else "read-only: nothing in the request asked me to change anything"
    )
    return TaskContract.build(granted, workspace=checked, note=note)


def resolve_workspace(workspace: str, settings: Any) -> tuple[str, str]:
    """Check a declared workspace against the filesystem sandbox.

    Returns ``(workspace, "")`` when it is usable, or ``("", reason)`` when it is not.
    The sandbox does the work -- it is what collapses ``..``, follows symlinks, refuses
    the token store, the browser profile and ``.env``, and knows which roots exist. This
    only asks it, and treats any refusal as a reason to invalidate the contract rather
    than to quietly drop the restriction.
    """
    workspace = (workspace or "").strip()
    if not workspace:
        return "", ""
    try:
        from jarvis.tools.fs_sandbox import Sandbox, SandboxError

        Sandbox.from_settings(settings).resolve(workspace)
    except SandboxError as exc:
        return "", f"the workspace {workspace!r} is not a usable location ({exc.message})"
    except Exception as exc:  # pragma: no cover - defensive: a broken settings object
        return "", f"the workspace {workspace!r} could not be checked ({type(exc).__name__})"
    return workspace, ""


def within_workspace(path: str, workspace: str, settings: Any) -> bool:
    """Whether ``path`` resolves inside ``workspace``. Narrowing only.

    Both sides go through :meth:`Sandbox.resolve`, so containment is decided on resolved
    paths by the same code the filesystem tools use -- this adds a comparison, not a
    second path-security implementation. A path the sandbox refuses outright is not
    inside the workspace either, and the tool's own sandbox call will refuse it again.
    """
    if not workspace:
        return True
    try:
        from jarvis.tools.fs_sandbox import Sandbox, SandboxError, _is_within

        sandbox = Sandbox.from_settings(settings)
        try:
            target = sandbox.resolve(path)
            root = sandbox.resolve(workspace)
        except SandboxError:
            return False
        return _is_within(target.path, root.path)
    except Exception:  # pragma: no cover - defensive
        return False


__all__ = [
    "CONTRACT_VERSION",
    "ContractViolation",
    "Enforcement",
    "TaskContract",
    "resolve_workspace",
    "within_workspace",
]
