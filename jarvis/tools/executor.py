"""The only place a tool actually runs.

This is the security-critical seam of the whole project. The model proposes; this
disposes. In order, every call goes through:

  1. **lookup** -- an unknown tool name is an observation for the model, not a crash;
  2. **argument validation** against the tool's JSON Schema, *before* any prompt, so a
     malformed call never asks a human to approve something incoherent;
  3. **risk resolution** from the tool's declaration plus policy, which may only raise it;
  4. **the permission gate**, which is the only authority on whether it proceeds;
  5. **bounded execution** with a timeout, catching everything;
  6. **audit** of the outcome either way.

No step is skippable, and none of them consults the model's opinion. The agent loop
receives a :class:`~jarvis.tools.base.ToolResult` in every case -- including refusal --
so a denied action is something JARVIS can explain rather than something that kills the
turn.
"""

from __future__ import annotations

import asyncio
import logging
import time
from copy import deepcopy
from dataclasses import replace
from typing import Any

import jsonschema

from jarvis.core.audit.log import AuditLog
from jarvis.core.permissions.broker import PermissionBroker
from jarvis.core.permissions.policy import PermissionPolicy
from jarvis.core.permissions.risk import ActionRequest, RiskLevel
from jarvis.runtime.bus import EventBus
from jarvis.runtime.events import ToolCallCompleted, ToolCallRequested
from jarvis.tools.base import ToolCall, ToolContext, ToolResult
from jarvis.tools.registry import ToolRegistry

log = logging.getLogger("jarvis.tools.executor")

#: How much of a result to put in the event stream. The full text still goes to the
#: model; this is only what the UI and the audit detail show.
_PREVIEW_CHARS = 200


class ToolExecutor:
    """Runs tool calls, subject to permission."""

    def __init__(
        self,
        registry: ToolRegistry,
        broker: PermissionBroker,
        policy: PermissionPolicy,
        audit: AuditLog,
        bus: EventBus | None = None,
        timeout_s: float = 30.0,
    ) -> None:
        self._registry = registry
        self._broker = broker
        self._policy = policy
        self._audit = audit
        self._bus = bus
        self._timeout_s = timeout_s

    async def execute(self, call: ToolCall, context: ToolContext) -> ToolResult:
        """Run one tool call. Never raises."""
        started = time.monotonic()

        if self._bus is not None:
            await self._bus.publish(
                ToolCallRequested(
                    call_id=call.id,
                    tool=call.name,
                    arguments=self._recordable(call),
                )
            )

        result, risk = await self._execute_inner(call, context)
        elapsed = time.monotonic() - started

        self._audit.record(
            action="tool_call",
            target=call.name,
            # Carried on this row as well as on the permission_decision row, so a single
            # audit line answers "what ran, and how dangerous was it?" without a join.
            risk=str(risk) if risk is not None else None,
            ok=result.ok,
            session_id=context.session_id,
            detail={
                "call_id": call.id,
                "arguments": self._recordable(call),
                "latency_s": round(elapsed, 3),
                "preview": result.content[:_PREVIEW_CHARS],
            },
        )
        if self._bus is not None:
            await self._bus.publish(
                ToolCallCompleted(
                    call_id=call.id,
                    tool=call.name,
                    ok=result.ok,
                    latency_s=elapsed,
                    preview=result.content[:_PREVIEW_CHARS],
                )
            )
        return result

    def _recordable(self, call: ToolCall) -> dict[str, Any]:
        """The call's arguments as they may be written down, with secrets removed.

        A copy, always -- the audit row and the published event must not alias the dict
        the tool is about to run on, for the same reason the approval request does not
        (see `_execute_inner`).

        Which names are removed is the *tool's* declaration, not a guess from the value:
        a heuristic over values would redact an ordinary sentence that happened to look
        like a token, and miss a password that did not. See `Tool.private_arguments`.
        """
        arguments = deepcopy(call.arguments)
        tool = self._registry.get(call.name)
        for name in getattr(tool, "private_arguments", ()) or ():
            if name in arguments:
                arguments[name] = "[not recorded]"
        return arguments

    async def _execute_inner(
        self, call: ToolCall, context: ToolContext
    ) -> tuple[ToolResult, RiskLevel | None]:
        """Run the gate and the tool.

        Returns the effective risk alongside the result so the caller can audit it. It
        is ``None`` when the call never got far enough for risk to be resolved -- an
        unknown tool has no risk level, and saying so is more honest than defaulting.
        """
        # 1. Lookup.
        tool = self._registry.get(call.name)
        if tool is None:
            available = ", ".join(self._registry.names()) or "none"
            return (
                ToolResult.failure(
                    f"There is no tool named {call.name!r}. Available tools: {available}."
                ),
                None,
            )

        # 2. Validate arguments before anyone is asked to approve anything.
        error = _validate(call.arguments, tool.parameters)
        if error is not None:
            return (
                ToolResult.failure(f"Invalid arguments for {call.name}: {error}"),
                tool.risk,
            )

        # 2b. A tool-specific coherence check, still before the gate: a command runner
        #     rejecting an argument its policy forbids should read as "that argument is
        #     not permitted", not as a denied approval prompt.
        precheck_error = _precheck(tool, call.arguments, context)
        if precheck_error is not None:
            return ToolResult.failure(precheck_error), tool.risk

        # 3. Effective risk. Two stages, both of which can only raise it:
        #    (a) the tool may report a higher risk for this particular call than its
        #        class declares -- a command runner is SAFE for `--version`, CONFIRM
        #        for `pip install`. It can never report lower than its class floor.
        #    (b) policy may then raise it again. Nothing lowers it.
        declared = _call_risk(tool, call.arguments, context)
        effective_risk = self._policy.resolve(tool.name, declared)

        # 4. The gate.
        #
        # The request carries a *copy* of the arguments, and the tool below runs on the
        # originals. That is not defensive programming for its own sake: `arguments` is
        # a plain dict, and the request is handed to an approver and then recorded in
        # the audit log, both of which hold it by reference. Sharing one dict across the
        # decision and the action means an approver -- or a bus subscriber, or a future
        # UI that rewrites a field to "helpfully" normalise a path -- could change what
        # runs after a human has already said yes to something else. A human approved
        # deleting `notes.txt`; nothing downstream may turn that into `secret.txt`.
        #
        # No model can reach this seam, so it is not an exploitable hole. It is the
        # difference between "approval happens to match the action" and "approval is
        # bound to the action", and only the second one is a boundary.
        # `_recordable` rather than a bare `deepcopy`: the request is handed to an
        # approver and then written to the `permission_decision` audit row, so anything
        # the tool declared private would otherwise be recorded here even when the call
        # is subsequently refused. No approver reads `arguments` -- they are shown
        # `summary` -- so nothing is lost, and the binding that matters (the path, the
        # recipient, the resource id) is untouched because those are never private.
        request = ActionRequest(
            tool=tool.name,
            arguments=self._recordable(call),
            risk=effective_risk,
            summary=_safe_summary(tool, call.arguments),
            session_id=context.session_id,
        )
        outcome = await self._broker.evaluate(request)
        if not outcome.allowed:
            # Phrased for the model: it should tell the user what was refused and why,
            # not retry the same call hoping for a different answer.
            return (
                replace(
                    ToolResult.failure(
                        f"Permission to run {call.name} was refused ({outcome.reason}). "
                        "Do not retry this call. Tell the user what was declined."
                    ),
                    approval=outcome.verdict,
                ),
                effective_risk,
            )

        # 5. Bounded execution.
        try:
            result = await asyncio.wait_for(
                tool.execute(call.arguments, context), timeout=self._timeout_s
            )
        except TimeoutError:
            log.warning("tool %s exceeded %.1fs and was cancelled", call.name, self._timeout_s)
            # Structured, and the executor's own: the task layer must be able to tell "ran out
            # of time" from "failed". Cancelling the coroutine does not undo work a tool had
            # already handed to a thread or another process, so whether this call took effect
            # is unknown -- and the message no longer claims otherwise.
            message = (
                f"{call.name} did not finish within {self._timeout_s:.0f} seconds and JARVIS "
                "stopped waiting for it. Whether it took effect is unknown."
            )
            result = ToolResult(
                ok=False, content=message, error=message, data={"executor_timeout": True}
            )
        except asyncio.CancelledError:
            raise  # Shutdown is not a tool failure; let it propagate.
        except Exception as exc:
            # A tool that raises is a bug in that tool. It must not take the turn with
            # it: the model gets an observation and can route around it.
            log.exception("tool %s raised", call.name)
            result = ToolResult.failure(f"{call.name} failed: {type(exc).__name__}: {exc}")

        # Stamped here rather than inside each branch, so every path out of a *gated*
        # call carries it -- including a tool that raised or timed out after the gate let
        # it through. "The user approved this and then it failed" is a different fact
        # from "this was never put to anyone", and the record should tell them apart.
        return replace(result, approval=outcome.verdict), effective_risk


def _precheck(tool: Any, arguments: dict[str, Any], context: ToolContext) -> str | None:
    """Ask the tool whether this call is coherent, before the gate.

    Schema validation (:func:`_validate`) covers shape; this covers a tool's own rules
    -- an allowlisted command policy, say. A tool that has nothing to add returns None
    (the default). A ``precheck`` that raises is treated as "cannot vouch for this",
    which fails the call closed rather than waving it past.
    """
    try:
        result: str | None = tool.precheck(arguments, context)
        return result
    except Exception:
        log.exception("precheck() failed for tool %s; refusing the call", tool.name)
        return f"{tool.name} could not validate this call and refused it."


def _call_risk(tool: Any, arguments: dict[str, Any], context: ToolContext) -> RiskLevel:
    """The risk floor for this call: the higher of the tool's class risk and whatever
    ``risk_for`` reports for these arguments.

    A tool that raises risk here is tightening the gate, never loosening it. A
    ``risk_for`` that raises an exception is a bug in that tool; it falls back to the
    class-declared risk rather than letting the tool skip resolution.
    """
    try:
        dynamic = tool.risk_for(arguments, context)
    except Exception:
        log.exception("risk_for() failed for tool %s; using its declared risk", tool.name)
        return tool.risk
    return RiskLevel(max(tool.risk, dynamic))


def _validate(arguments: dict[str, Any], schema: dict[str, Any]) -> str | None:
    """Return a human-readable validation error, or ``None`` if the arguments are fine."""
    try:
        jsonschema.validate(instance=arguments, schema=schema)
    except jsonschema.ValidationError as exc:
        location = "/".join(str(part) for part in exc.absolute_path) or "(root)"
        return f"{location}: {exc.message}"
    except jsonschema.SchemaError as exc:
        # The tool's own schema is malformed -- our bug, not the model's.
        log.error("tool parameter schema is invalid: %s", exc)
        return f"the tool's parameter schema is invalid: {exc.message}"
    return None


def _safe_summary(tool: Any, arguments: dict[str, Any]) -> str:
    """Summarise a call for the approval prompt, tolerating a broken ``summarize``.

    A tool whose summary method throws must still be gateable -- falling back to a
    generic line keeps the prompt honest rather than letting the exception skip it.
    """
    try:
        return tool.summarize(arguments)
    except Exception:
        log.exception("summarize() failed for tool %s", tool.name)
        return f"run {tool.name} (its own description of this call failed)"
