"""What machine we are running on, and how much room is left on it.

Read-only, and useful beyond curiosity: on this laptop free memory is the binding
constraint on everything, so being able to ask "can I run that right now" is a real
question with a real answer.
"""

from __future__ import annotations

import platform
import shutil
import sys
from typing import Any, ClassVar

from jarvis.core.permissions.capability import Capability
from jarvis.core.permissions.risk import RiskLevel
from jarvis.tools.base import Tool, ToolContext, ToolResult


class SystemInfoTool(Tool):
    name = "system_info"
    description = (
        "Report the operating system, CPU, and current free memory and disk space of "
        "the machine JARVIS is running on."
    )
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {},
        "additionalProperties": False,
    }
    risk = RiskLevel.SAFE
    capability = Capability.BASICS

    def summarize(self, arguments: dict[str, Any]) -> str:
        return "read basic system information"

    async def execute(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        data: dict[str, Any] = {
            "os": f"{platform.system()} {platform.release()}",
            "machine": platform.machine(),
            "python": sys.version.split()[0],
            "cpu": platform.processor() or "unknown",
        }

        try:
            usage = shutil.disk_usage(sys.prefix)
            data["disk_free_gb"] = round(usage.free / 1024**3, 1)
            data["disk_total_gb"] = round(usage.total / 1024**3, 1)
        except OSError:
            # A missing disk reading is not worth failing the whole call over.
            data["disk_free_gb"] = None

        try:
            import psutil

            memory = psutil.virtual_memory()
            data["ram_total_gb"] = round(memory.total / 1024**3, 1)
            data["ram_available_gb"] = round(memory.available / 1024**3, 1)
            data["cpu_cores"] = psutil.cpu_count(logical=False)
            data["cpu_threads"] = psutil.cpu_count(logical=True)
        except Exception:
            # psutil is a core dependency, but an import failure here should degrade
            # the answer rather than remove it.
            data["ram_total_gb"] = None

        lines = [
            f"OS: {data['os']} ({data['machine']})",
            f"CPU: {data['cpu']}",
        ]
        if data.get("ram_total_gb") is not None:
            lines.append(
                f"Memory: {data['ram_available_gb']} GB free of {data['ram_total_gb']} GB"
            )
        if data.get("disk_free_gb") is not None:
            lines.append(f"Disk: {data['disk_free_gb']} GB free of {data['disk_total_gb']} GB")

        return ToolResult.success(content="\n".join(lines), data=data)
