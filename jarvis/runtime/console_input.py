"""One reader for the terminal's standard input, shared by everything that prompts.

Two things in this process want to read a line from the user: the chat loop's ``you:``
prompt, and :class:`~jarvis.core.permissions.approvers.ConsoleApprover` asking whether a
consequential action may run. Both do it the only way a blocking read can be done from
an event loop -- on a worker thread -- and that is where the problem the Phase 8 audit
found (F-6) comes from.

``input()`` cannot be cancelled. When an approval prompt times out, the turn correctly
moves on with a denial, but the thread underneath it stays parked on stdin waiting for a
keypress that has not happened yet. The chat loop then shows its own prompt and starts a
*second* reader, and now two threads are racing for the next line the user types. Which
one gets it is arbitrary. The user answers the question in front of them and the answer
may land in a reader that was abandoned minutes ago -- so their message disappears, or
the new prompt hangs waiting for a line that has already been consumed.

The fix is not to cancel the read, which Python cannot do, but to stop there ever being
two. Every prompt goes through :meth:`ConsoleInput.ask`, which is serialised by a lock:

* a prompt that completes normally releases the lock, and the next one starts;
* a prompt that **times out** does not. Ownership passes to a small drain task that goes
  on waiting for the parked reader, throws away whatever eventually arrives, and only
  then releases the lock.

So the line a user types is always consumed by the prompt they are actually looking at,
and a late answer to a timed-out approval is discarded where it was typed rather than
reappearing somewhere it would be misread. The cost is that the next prompt waits for
the user to press Enter once -- which they were going to do anyway, because a prompt is
on screen.

There is no polling anywhere here: the drain task is one ``await`` on a future that
completes when the thread does, and it holds nothing but the lock.

**This is not part of the permission decision.** A timed-out approval has already
returned its denial by the time the drain task exists, and nothing the drain reads is
looked at. An answer that arrives late cannot become an approval, which is the property
that matters and is tested as such.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from collections.abc import Callable

log = logging.getLogger("jarvis.runtime.console_input")


class ConsoleInput:
    """Serialises blocking reads of stdin so only one is ever outstanding."""

    def __init__(self) -> None:
        self._lock = asyncio.Lock()
        #: Drain tasks for readers whose prompt timed out. Held so they are not
        #: garbage-collected mid-flight; each removes itself when it finishes.
        self._parked: set[asyncio.Task[None]] = set()

    @property
    def busy(self) -> bool:
        """Whether a read is outstanding -- including one parked after a timeout."""
        return self._lock.locked()

    async def ask(
        self,
        prompt: str,
        *,
        timeout_s: float | None = None,
        reader: Callable[[str], str] = input,
    ) -> str | None:
        """Read one line, waiting for any earlier prompt to finish first.

        Returns the line, or ``None`` if ``timeout_s`` elapsed first. ``reader`` is the
        blocking callable to run on a thread -- ``input`` by default, or
        ``rich.console.Console.input`` for a prompt with markup in it.

        ``timeout_s`` bounds the *whole* call, including the wait for any earlier prompt
        to let go of stdin -- not just the read itself. That distinction is the one that
        matters when an approval has already timed out: a second approval arriving while
        the first reader is still parked must reach its own deadline and deny, rather
        than blocking on the lock until a user who is not there presses a key.

        A timeout returns ``None`` promptly; it does not wait for the parked reader. The
        caller gets its answer on time, which for an approver means the denial is not
        delayed by the very user who failed to respond.
        """
        deadline = None if timeout_s is None else time.monotonic() + timeout_s
        if not await self._claim(deadline):
            return None

        handed_over = False
        read = asyncio.create_task(asyncio.to_thread(reader, prompt))
        try:
            if deadline is None:
                return await read
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                # The wait for stdin used the whole budget. The prompt is on screen and
                # the reader is live, so it is parked rather than abandoned.
                self._park(read)
                handed_over = True
                return None
            try:
                # `shield` so the timeout does not cancel the task: the thread cannot be
                # stopped anyway, and the drain below needs something to await.
                return await asyncio.wait_for(asyncio.shield(read), timeout=remaining)
            except TimeoutError:
                self._park(read)
                handed_over = True
                return None
        except asyncio.CancelledError:
            # Shutdown, or a cancelled turn. The thread is still on stdin, so the lock
            # must travel with it exactly as it does after a timeout -- releasing here
            # would leave the same two-reader race the timeout path avoids.
            self._park(read)
            handed_over = True
            raise
        finally:
            if not handed_over:
                self._lock.release()

    async def _claim(self, deadline: float | None) -> bool:
        """Take ownership of stdin, or report that the deadline passed first."""
        if deadline is None:
            await self._lock.acquire()
            return True
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False
        try:
            await asyncio.wait_for(self._lock.acquire(), timeout=remaining)
        except TimeoutError:
            return False
        return True

    def _park(self, read: asyncio.Task[str]) -> None:
        """Keep waiting on an un-cancellable reader, then let the next prompt run."""

        async def drain() -> None:
            try:
                with contextlib.suppress(Exception):
                    line = await read
                    if line.strip():
                        log.debug("discarded a late answer to a prompt that timed out")
            finally:
                self._lock.release()

        task = asyncio.create_task(drain())
        self._parked.add(task)
        task.add_done_callback(self._parked.discard)


#: The process-wide reader. A module-level instance rather than something threaded
#: through every constructor, because the thing being shared *is* a process-wide
#: resource: there is one stdin, and the whole point is that two components cannot each
#: hold their own view of it. Tests construct their own :class:`ConsoleInput` to stay
#: isolated, which is why every consumer still takes one as an optional argument.
console_input = ConsoleInput()
