"""Risk levels and the shape of a permission request.

``RiskLevel`` is an ``IntEnum`` so that "is this at least CONFIRM?" is a comparison
rather than a lookup table, and so that raising a tool's risk is ``max()``. It accepts
its own names as strings (``"confirm"``) so a config file can be written by a human.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any


class RiskLevel(IntEnum):
    """How much damage a tool can do, and therefore what it takes to run it."""

    SAFE = 0
    """Read-only, local, no side effects a person would notice. Never prompts."""

    LOW = 1
    """Observable but trivially reversible -- writing to scratch, opening a window."""

    CONFIRM = 2
    """Consequential or hard to undo: sending, submitting, buying, deleting, installing.
    Always prompts unless explicitly listed in ``permissions.auto_approve``."""

    FORBIDDEN = 3
    """Never runs, by any path. Reserved for actions with no acceptable failure mode."""

    @classmethod
    def _missing_(cls, value: object) -> RiskLevel | None:
        """Accept ``"confirm"``, ``"CONFIRM"`` etc. from TOML and environment variables."""
        if isinstance(value, str):
            try:
                return cls[value.strip().upper()]
            except KeyError:
                return None
        return None

    def __str__(self) -> str:
        return self.name.lower()


#: The threshold at or above which a human must say yes.
CONFIRMATION_THRESHOLD = RiskLevel.CONFIRM


@dataclass(frozen=True)
class ActionRequest:
    """One thing the agent wants to do, presented to a human for a decision.

    ``summary`` is what the person actually reads, so tools are expected to write it
    in plain language ("delete 3 files from Downloads"), not to dump their arguments.
    """

    tool: str
    arguments: dict[str, Any]
    risk: RiskLevel
    summary: str
    session_id: str = "unknown"


#: What the confirmation gate did, in the three words a record needs. Returned on
#: `ToolResult.approval` and transcribed straight onto `Step.approval`; the members of
#: :class:`jarvis.core.tasks.state.ApprovalState` are these same strings, and a test
#: pins that they stay that way.
NOT_REQUIRED = "not_required"
GRANTED = "granted"
DENIED = "denied"


@dataclass(frozen=True)
class PermissionOutcome:
    """The decision, and enough context to audit it later."""

    allowed: bool
    reason: str
    approver: str  # "policy:below_threshold" | "policy:auto_approve" | "human:console" | ...
    request: ActionRequest | None = field(default=None, compare=False)
    verdict: str = NOT_REQUIRED
    """What this decision should be *recorded* as: NOT_REQUIRED, GRANTED or DENIED.

    Set by the broker at whichever branch it took, because that branch is the only place
    the answer is known for certain. Deriving it from `approver` instead would mean
    pattern-matching a name -- and the names are not a reliable signal: the desktop
    approver is `human:desktop`, the console one `human:console`, and a deny-all is
    `policy:non_interactive`, which *is* a refusal by something standing in for a human.

    Nothing reads this to make a decision. It exists so a task can record what happened
    at the gate rather than guess -- see `ToolResult.approval` (F-5).
    """
