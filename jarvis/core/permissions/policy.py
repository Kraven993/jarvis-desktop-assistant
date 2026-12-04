"""Resolving a tool's effective risk from its declaration plus configuration.

The one rule worth stating loudly: **configuration can raise a tool's risk and can
never lower it.** Resolution is ``max(declared, configured)``.

That asymmetry is the point. If a TOML file could lower ``send_email`` from CONFIRM to
SAFE, then the gate is only as strong as the weakest line in a file you edited at 2am,
and a future tool that writes files would be one config edit away from disarming
itself. Raising is always safe; lowering never is.

The legitimate need behind "stop asking me about this" is served by
``permissions.auto_approve`` instead: it is per-tool, it still records a decision in
the audit log, and it cannot touch FORBIDDEN.
"""

from __future__ import annotations

import logging

from jarvis.config.settings import PermissionSettings
from jarvis.core.permissions.risk import RiskLevel

log = logging.getLogger("jarvis.permissions.policy")


class PermissionPolicy:
    """Applies configured overrides to declared tool risk."""

    def __init__(self, settings: PermissionSettings) -> None:
        self._overrides = dict(settings.overrides)
        self._auto_approve = set(settings.auto_approve)

    def resolve(self, tool_name: str, declared: RiskLevel) -> RiskLevel:
        """Return the effective risk for ``tool_name``.

        An override below the declared level is ignored and logged, rather than
        silently discarded -- a user who wrote it deserves to know it did nothing.
        """
        override = self._overrides.get(tool_name)
        if override is None:
            return declared
        if override < declared:
            log.warning(
                "ignoring permissions.overrides[%s]=%s: it is below the tool's declared "
                "risk of %s, and policy may only raise risk",
                tool_name,
                override,
                declared,
            )
            return declared
        return RiskLevel(max(declared, override))

    def is_auto_approved(self, tool_name: str, effective_risk: RiskLevel) -> bool:
        """Whether a CONFIRM-level call may skip the human prompt.

        FORBIDDEN is excluded unconditionally: auto-approval is a convenience for
        things you have decided are fine, and nothing FORBIDDEN is fine.
        """
        if effective_risk >= RiskLevel.FORBIDDEN:
            return False
        return tool_name in self._auto_approve
