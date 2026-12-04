"""Ways of asking a human "may I?".

The broker depends on the ``Approver`` protocol, not on any of these, so the console
prompt can be swapped for a spoken confirmation or a desktop notification in a later
phase without the gate itself changing.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Protocol

from jarvis.core.permissions.risk import ActionRequest
from jarvis.runtime.console_input import ConsoleInput, console_input

log = logging.getLogger("jarvis.permissions.approvers")


class Approver(Protocol):
    """Asks a human to approve one action."""

    name: str

    async def approve(self, request: ActionRequest) -> tuple[bool, str]:
        """Return ``(allowed, reason)``. Must not raise; a failure is a denial."""
        ...


class ConsoleApprover:
    """Prompts on the terminal and waits for y/n.

    ``input()`` blocks the event loop, so it runs on a worker thread, and a thread
    reading stdin cannot be cancelled. A timeout therefore leaves the reader parked
    until the user presses something -- which used to mean the chat loop's own prompt
    started a second reader, and the two raced for the next line typed (F-6).

    Reads now go through :class:`~jarvis.runtime.console_input.ConsoleInput`, which
    serialises them: a timed-out prompt keeps ownership of stdin until its line finally
    arrives, discards it, and only then lets the next prompt run. The denial itself is
    returned immediately and is unchanged -- nobody waits for the user who did not
    answer.
    """

    name = "human:console"

    def __init__(
        self, timeout_s: float = 120.0, *, stdin: ConsoleInput | None = None
    ) -> None:
        self._timeout_s = timeout_s
        self._stdin = stdin or console_input

    async def approve(self, request: ActionRequest) -> tuple[bool, str]:
        prompt = (
            f"\n  JARVIS would like to: {request.summary}\n"
            f"  tool={request.tool} risk={request.risk}\n"
            f"  Allow? [y/N] "
        )
        try:
            answer = await self._stdin.ask(prompt, timeout_s=self._timeout_s)
        except asyncio.CancelledError:
            # The turn was cancelled. Absence of a yes is a no, and `ConsoleInput` has
            # already taken custody of the reader still sitting on stdin.
            return False, "the turn was cancelled before you answered"
        except (EOFError, KeyboardInterrupt):
            # No one is at the keyboard, or they gave up. Either way: no.
            return False, "approval prompt was interrupted"
        except Exception as exc:
            log.exception("console approver failed")
            return False, f"approval prompt failed: {exc}"

        if answer is None:
            return False, f"no answer within {self._timeout_s:.0f}s"

        allowed = answer.strip().lower() in {"y", "yes"}
        return allowed, "approved at the console" if allowed else "declined at the console"


class DenyAllApprover:
    """Refuses everything that reaches it.

    The default whenever nobody can be asked -- a scheduled run, a piped stdin, a
    test. An agent that cannot ask must not assume yes.
    """

    name = "policy:non_interactive"

    async def approve(self, request: ActionRequest) -> tuple[bool, str]:
        return False, "no interactive approver is available, so the answer is no"


class AlwaysAllowApprover:
    """Approves everything. **Tests only.**

    Named to be conspicuous in a diff. If this ever appears in application wiring,
    that is a bug, not a configuration choice.
    """

    name = "test:always_allow"

    async def approve(self, request: ActionRequest) -> tuple[bool, str]:
        return True, "approved by the always-allow test approver"


class QueuedApprover:
    """Answers from a scripted list. **Tests only.**

    Exhausting the queue denies, so a test that under-specifies its answers fails
    closed rather than silently approving.
    """

    name = "test:queued"

    def __init__(self, answers: list[bool]) -> None:
        self._answers = list(answers)

    async def approve(self, request: ActionRequest) -> tuple[bool, str]:
        if not self._answers:
            return False, "queued approver ran out of answers"
        allowed = self._answers.pop(0)
        return allowed, "queued answer"
