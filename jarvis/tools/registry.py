"""The catalogue of available tools.

The registry only *describes* tools. It deliberately has no method that runs one --
if it did, a future caller could look a tool up and invoke it directly, and the
permission gate in :mod:`jarvis.tools.executor` would be optional. Separating the two
makes bypassing the gate something you would have to do on purpose.
"""

from __future__ import annotations

import logging
from typing import Any

from jarvis.core.permissions.capability import Capability
from jarvis.tools.base import Tool

log = logging.getLogger("jarvis.tools.registry")


class ToolRegistry:
    """Name-to-tool mapping with duplicate detection."""

    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        """Add a tool.

        A duplicate name raises rather than overwriting. Silent replacement would mean
        a plugin could shadow ``delete_file`` with its own version, which is a
        privilege escalation dressed up as a convenience.
        """
        name = tool.name
        if not name or not name.replace("_", "").isalnum():
            raise ValueError(
                f"invalid tool name {name!r}: use lowercase letters, digits and underscores "
                "(most LLM function-calling APIs reject anything else)"
            )
        if name in self._tools:
            raise ValueError(
                f"a tool named {name!r} is already registered "
                f"({type(self._tools[name]).__name__}); names must be unique"
            )
        self._tools[name] = tool
        log.debug("registered tool %s (risk=%s)", name, tool.risk)

    def register_all(self, tools: list[Tool]) -> None:
        for tool in tools:
            self.register(tool)

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def names(self) -> list[str]:
        return sorted(self._tools)

    def all(self) -> list[Tool]:
        return [self._tools[name] for name in sorted(self._tools)]

    def schemas(self) -> list[dict[str, Any]]:
        """Provider-neutral declarations for every registered tool."""
        return [tool.schema() for tool in self.all()]

    def capabilities(self) -> dict[str, Capability]:
        """Each tool's declared capability, by name.

        Read once at wiring time by the task layer, which needs to know what area a
        tool operates in without holding the tool objects. A tool that declares nothing
        reports ``UNCLASSIFIED``, which no task contract grants -- so an omission
        narrows rather than widens.
        """
        return {tool.name: getattr(tool, "capability", Capability.UNCLASSIFIED)
                for tool in self.all()}

    def __len__(self) -> int:
        return len(self._tools)

    def __contains__(self, name: object) -> bool:
        return name in self._tools
