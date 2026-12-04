"""What *kind* of thing a tool does. The vocabulary a task contract is written in.

:class:`~jarvis.core.permissions.risk.RiskLevel` says how much damage a tool could do.
This says what *area* it operates in. They are different axes and both are properties of
the code rather than of a call:

    read_file    LOW      READ_FILES
    edit_file    CONFIRM  WRITE_FILES
    gmail_search LOW      GOOGLE_READ

A capability is deliberately coarser than a tool. There are sixty-six tools and a dozen
capabilities, because the point is an abstraction a *task* can be scoped by -- "this task
may read files and run its tests, and nothing else" -- not a second name for every tool.

**Declared, never inferred.** Each tool names its capability as a class attribute. The
default is :attr:`Capability.UNCLASSIFIED`, which no contract grants, so a tool added
later without a declaration is simply unavailable inside a scoped task rather than
silently inheriting someone else's authority. Guessing from a tool's name -- "it has
'write' in it, so it writes" -- would be a security decision made by a substring match.

A capability grants nothing on its own. It is only ever read as *may this task even
propose this?*; whether the call then happens is still the executor's and the permission
broker's decision, unchanged.
"""

from __future__ import annotations

from enum import StrEnum


class Capability(StrEnum):
    """The area a tool operates in."""

    UNCLASSIFIED = "unclassified"
    """No declaration. Granted by no contract -- the fail-closed default."""

    BASICS = "basics"
    """The clock, machine facts. No user data, no side effects."""

    READ_FILES = "read_files"
    """Listing, searching and reading inside the filesystem sandbox."""

    WRITE_FILES = "write_files"
    """Creating, editing, moving, renaming or deleting inside the sandbox."""

    RUN_TASKS = "run_tasks"
    """The named, allowlisted tasks -- tests, lint, typecheck."""

    RUN_COMMANDS = "run_commands"
    """Allowlisted programs and process control. Broader than RUN_TASKS."""

    LAUNCH_APPS = "launch_apps"
    """Opening an application from the allowlist."""

    BROWSER_READ = "browser_read"
    """Opening, navigating, inspecting and screenshotting a page."""

    BROWSER_ACT = "browser_act"
    """Clicking, typing, submitting, downloading -- changing something on a page."""

    GOOGLE_READ = "google_read"
    """Classroom, Calendar, Gmail and Drive. All read-only; there is no write scope."""

    ASSIGNMENT_READ = "assignment_read"
    """Resolving and understanding coursework."""

    ASSIGNMENT_STAGE = "assignment_stage"
    """Staging approved work and the simulated submission. Never granted by default."""

    MEMORY_READ = "memory_read"
    MEMORY_WRITE = "memory_write"

    @classmethod
    def coerce(cls, value: object) -> Capability:
        """Read a capability from a stored row or a config value.

        Anything unrecognised becomes ``UNCLASSIFIED`` -- which no contract grants -- so
        a corrupted or forward-dated record narrows rather than widens.
        """
        try:
            return cls(str(value).strip().lower())
        except ValueError:
            return cls.UNCLASSIFIED


#: What an ordinary read-only investigation needs. The floor a scoped task starts from.
READ_ONLY_CAPABILITIES: frozenset[Capability] = frozenset(
    {
        Capability.BASICS,
        Capability.READ_FILES,
        Capability.GOOGLE_READ,
        Capability.ASSIGNMENT_READ,
        Capability.MEMORY_READ,
        Capability.BROWSER_READ,
    }
)

#: The widest set any task contract may ever hold, whatever asked for it.
#:
#: This is the ceiling in Invariant A -- ``task_authority ⊆ system_authority`` -- written
#: down as code rather than left implicit. ``ASSIGNMENT_STAGE`` is absent: staging and the
#: simulated submission are reached through Phase 7C approval and Phase 7D confirmation,
#: never by a planner deciding a step needs them. ``MEMORY_WRITE`` is absent for the same
#: reason -- what JARVIS durably remembers is not a step in someone's build.
GRANTABLE_CAPABILITIES: frozenset[Capability] = frozenset(
    {
        Capability.BASICS,
        Capability.READ_FILES,
        Capability.WRITE_FILES,
        Capability.RUN_TASKS,
        Capability.RUN_COMMANDS,
        Capability.LAUNCH_APPS,
        Capability.BROWSER_READ,
        Capability.BROWSER_ACT,
        Capability.GOOGLE_READ,
        Capability.ASSIGNMENT_READ,
        Capability.MEMORY_READ,
    }
)

#: Capabilities whose tools change something outside JARVIS. Used only to describe a
#: contract to a human and to the planner; the executor's risk levels remain the gate.
ACTING_CAPABILITIES: frozenset[Capability] = frozenset(
    {
        Capability.WRITE_FILES,
        Capability.RUN_TASKS,
        Capability.RUN_COMMANDS,
        Capability.LAUNCH_APPS,
        Capability.BROWSER_ACT,
        Capability.MEMORY_WRITE,
        Capability.ASSIGNMENT_STAGE,
    }
)


__all__ = [
    "ACTING_CAPABILITIES",
    "GRANTABLE_CAPABILITIES",
    "READ_ONLY_CAPABILITIES",
    "Capability",
]
