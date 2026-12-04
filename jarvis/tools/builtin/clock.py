"""Date and time.

Small, but not pointless: a model has no clock, and "what have I got on today" is
unanswerable without one. It is also the cheapest possible end-to-end proof that the
agent loop can call a tool and use the result, which is what it does in the test suite.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, ClassVar

from jarvis.core.permissions.capability import Capability
from jarvis.core.permissions.risk import RiskLevel
from jarvis.tools.base import Tool, ToolContext, ToolResult


class GetTimeTool(Tool):
    name = "get_time"
    description = (
        "Get the current local date and time. Call this whenever the answer depends on "
        "what today is, what time it is now, or how long until something."
    )
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {},
        "additionalProperties": False,
    }
    risk = RiskLevel.SAFE
    capability = Capability.BASICS

    def summarize(self, arguments: dict[str, Any]) -> str:
        return "check the current time"

    async def execute(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        now = datetime.now().astimezone()
        return ToolResult.success(
            content=now.strftime("%A, %d %B %Y, %H:%M:%S %Z"),
            data={
                "iso": now.isoformat(),
                "weekday": now.strftime("%A"),
                "timezone": str(now.tzinfo),
            },
        )
