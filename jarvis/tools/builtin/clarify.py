"""Asking the user, structurally.

Phase 11E. A model has always been free to ask a clarifying question -- `persona.py`
tells it to, and the step system prompt does not forbid it -- but doing so in plain
prose was indistinguishable, to the runner, from an ordinary finished answer or from
simply giving up. `blocks_completion()` could only ever say "nothing happened"; it had
no way to say "JARVIS is waiting on you", which is a different and more honest thing to
tell the user, and matters for the same reason Phase 9A split FAILED from BLOCKED from
INCONCLUSIVE: the three want different responses, and collapsing them is how an
assistant looks either falsely confident or falsely stuck.

This tool is a control-flow marker, not an action. It changes nothing, reads nothing,
and carries no evidence -- calling it is how a step or a direct-route turn says,
*structurally*, "I cannot go further without an answer", so `TaskRunner._run_step` and
`AgentLoop._iterate` can land on the existing BLOCKED status/outcome instead of quietly
narrating a question and letting it complete, or fail, as something it was not.

Trusted for exactly one thing: that this specific named tool was called. The question
text itself is the model's own words, shown back to the user with the same trust level
every other final answer already carries -- this does not, and could not, make model
prose count as evidence of anything.
"""

from __future__ import annotations

from typing import Any, ClassVar

from jarvis.core.permissions.capability import Capability
from jarvis.core.permissions.risk import RiskLevel
from jarvis.tools.base import Tool, ToolContext, ToolResult

#: Matched by name, not imported, wherever the runner or the direct loop need to
#: recognise this call -- the same convention `criteria.py` already uses for
#: `run_command`/`run_task` (see `_command_succeeded`), so `core.tasks`/`core.agent`
#: never have to import a concrete tool class from `tools.builtin`.
NAME = "ask_user"


class AskUserTool(Tool):
    name = NAME
    description = (
        "Ask the user a clarifying question when you genuinely cannot proceed without "
        "an answer -- the request is ambiguous in a way that changes what you would do, "
        "or something essential (a name, a path, a choice between options) is missing "
        "and nothing else here can tell you. Call this instead of guessing, instead of "
        "silently picking an interpretation, and instead of narrating that you are "
        "unsure. Do not call it for something you could find out yourself with another "
        "tool first."
    )
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {
            "question": {
                "type": "string",
                "description": "The one thing you need to know, asked plainly.",
                "minLength": 1,
                "maxLength": 500,
            },
        },
        "required": ["question"],
        "additionalProperties": False,
    }
    risk = RiskLevel.SAFE
    #: No domain of its own -- reuses the same always-granted bucket `get_time` and
    #: `system_info` use, deliberately, so this needs no change to `TaskContract`,
    #: `GRANTABLE_CAPABILITIES` or `READ_ONLY_CAPABILITIES`: every task, whatever it may
    #: otherwise touch, may always ask.
    capability = Capability.BASICS

    def summarize(self, arguments: dict[str, Any]) -> str:
        return f"ask: {arguments.get('question', '')}"

    async def execute(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        question = " ".join(str(arguments.get("question", "")).split())
        return ToolResult.success(question or "I have a question before I can continue.")
