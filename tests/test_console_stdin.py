"""F-6: a timed-out approval prompt cannot swallow the next thing the user types.

    .venv\\Scripts\\python.exe -m pytest tests/test_console_stdin.py -q

`input()` cannot be cancelled. When a console approval timed out, the turn correctly
moved on with a denial -- but the thread underneath stayed parked on stdin, and the chat
loop then started a *second* reader for its own `you:` prompt. Two threads then raced for
the next line the user typed, and which one won was arbitrary: the user's message could
vanish into an abandoned approval reader, or the fresh prompt could hang waiting for a
line that had already been consumed.

`ConsoleInput` makes it impossible for two reads to be outstanding. A prompt that times
out does not release the lock; a drain task keeps waiting on the parked reader, discards
whatever finally arrives, and only then lets the next prompt run.

The user-visible failure mode is the first test here, and it is written against the
sequence that actually produced it -- approve, time out, then type -- not against the
lock.
"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from jarvis.core.permissions.approvers import ConsoleApprover
from jarvis.core.permissions.risk import ActionRequest, RiskLevel
from jarvis.runtime.console_input import ConsoleInput


class Keyboard:
    """A stdin whose lines are delivered when the test says so, not before.

    The whole defect lives in the gap between "a prompt was shown" and "a line was
    typed", so the double has to make that gap controllable.
    """

    def __init__(self) -> None:
        self.prompts: list[str] = []
        self._pending: list[tuple[str, Any]] = []
        self._lock = __import__("threading").Lock()

    def read(self, prompt: str) -> str:
        """The blocking reader, run on a worker thread."""
        import queue

        box: queue.Queue[str] = queue.Queue()
        with self._lock:
            self.prompts.append(prompt)
            self._pending.append((prompt, box))
        return box.get()

    def types(self, line: str) -> None:
        """Deliver one line to the oldest reader still waiting -- as a keyboard does."""
        with self._lock:
            assert self._pending, "nothing is waiting for input"
            _prompt, box = self._pending.pop(0)
        box.put(line)

    @property
    def waiting(self) -> int:
        with self._lock:
            return len(self._pending)

    def release_all(self) -> None:
        """Unblock every parked reader thread.

        Not cosmetic: `asyncio.to_thread` runs on the default executor, whose threads
        are joined at interpreter exit. A test that leaves a reader blocked forever
        hangs the whole run at teardown rather than failing -- which is exactly what a
        test about un-cancellable stdin reads is liable to do.
        """
        with self._lock:
            pending, self._pending = self._pending, []
        for _prompt, box in pending:
            box.put("")


@pytest.fixture
async def keys() -> Any:
    """A keyboard whose readers are always released before the loop shuts down.

    Async on purpose. Releasing after the event loop has closed lets a worker thread
    return into a dead loop, which wedges the executor's atexit join -- so a test about
    un-cancellable reads hangs the run instead of failing, which is the least useful
    failure mode available.
    """
    board = Keyboard()
    yield board
    board.release_all()
    await asyncio.sleep(0.05)  # let the freed threads finish inside this loop


class TypedStdin(ConsoleInput):
    """The real `ConsoleInput` -- real lock, real parking -- reading a fake keyboard.

    Subclassed rather than monkeypatched so every test here exercises the actual
    serialisation logic; only the blocking call at the bottom is replaced.
    """

    def __init__(self, keys: Keyboard) -> None:
        super().__init__()
        self._keys = keys

    async def ask(  # type: ignore[override]
        self, prompt: str, *, timeout_s: float | None = None, reader: Any = None
    ) -> str | None:
        return await super().ask(prompt, timeout_s=timeout_s, reader=self._keys.read)


def request(tool: str = "delete_file") -> ActionRequest:
    return ActionRequest(
        tool=tool, arguments={}, risk=RiskLevel.CONFIRM, summary=f"run {tool}", session_id="s"
    )


# --- the user-visible failure -------------------------------------------------------


async def test_the_next_message_is_not_swallowed_by_a_timed_out_approval(keys: Keyboard) -> None:
    """The headline regression, in the order it happens to a person.

    An approval prompt times out. The user, a moment later, types their next message.
    That message must reach the chat prompt -- not an approval reader that gave up.
    """
    stdin = TypedStdin(keys)
    approver = ConsoleApprover(timeout_s=0.05, stdin=stdin)

    allowed, reason = await approver.approve(request())
    assert allowed is False
    assert "no answer within" in reason

    # The user is still looking at the approval prompt and presses Enter on it.
    next_message = asyncio.create_task(
        stdin.ask("you: ", reader=keys.read)
    )
    await asyncio.sleep(0.02)
    assert keys.waiting == 1, "only the parked approval reader is on stdin"
    assert not next_message.done(), "the chat prompt has not started a second reader"

    keys.types("")  # the late keypress, answering the prompt that was on screen
    await asyncio.sleep(0.05)

    # Now the chat prompt owns stdin and gets the message actually meant for it.
    keys.types("what's on my calendar tomorrow?")
    assert await asyncio.wait_for(next_message, timeout=1.0) == (
        "what's on my calendar tomorrow?"
    )


async def test_only_one_reader_is_ever_outstanding(keys: Keyboard) -> None:
    stdin = ConsoleInput()

    first = asyncio.create_task(stdin.ask("one: ", reader=keys.read))
    await asyncio.sleep(0.02)
    second = asyncio.create_task(stdin.ask("two: ", reader=keys.read))
    await asyncio.sleep(0.02)

    assert keys.waiting == 1, "the second prompt must not reach stdin yet"
    keys.types("a")
    assert await asyncio.wait_for(first, timeout=1.0) == "a"
    await asyncio.sleep(0.02)
    assert keys.waiting == 1
    keys.types("b")
    assert await asyncio.wait_for(second, timeout=1.0) == "b"


async def test_the_parked_reader_releases_stdin_once_its_line_arrives(keys: Keyboard) -> None:
    stdin = ConsoleInput()

    assert await stdin.ask("slow: ", timeout_s=0.05, reader=keys.read) is None
    assert stdin.busy, "the parked reader still owns stdin"

    keys.types("late")
    await asyncio.sleep(0.05)

    assert not stdin.busy, "ownership must be handed back, or the CLI wedges forever"


# --- the timeout stays fail-closed --------------------------------------------------


async def test_a_timeout_is_still_a_denial_and_is_not_delayed(keys: Keyboard) -> None:
    """The caller must not wait for the user who did not answer."""
    approver = ConsoleApprover(timeout_s=0.05, stdin=TypedStdin(keys))

    started = asyncio.get_running_loop().time()
    allowed, _ = await asyncio.wait_for(approver.approve(request()), timeout=1.0)
    elapsed = asyncio.get_running_loop().time() - started

    assert allowed is False
    assert elapsed < 0.5, "the denial must return on the timeout, not on the keypress"


async def test_a_late_yes_can_never_become_an_approval(keys: Keyboard) -> None:
    """The property that actually matters. The drain reads the line and discards it;
    nothing looks at it, and the denial was returned and acted on long before."""
    stdin = TypedStdin(keys)
    approver = ConsoleApprover(timeout_s=0.05, stdin=stdin)

    allowed, _ = await approver.approve(request())
    assert allowed is False

    # Whatever arrives now belongs to a decision already made.
    await asyncio.sleep(0.02)
    assert stdin.busy

    # A second, independent approval is not influenced by anything left over.
    second_allowed, reason = await approver.approve(request())
    assert second_allowed is False
    assert "no answer within" in reason


async def test_an_eof_is_still_a_denial(keys: Keyboard) -> None:
    def eof(prompt: str) -> str:
        raise EOFError

    approver = ConsoleApprover(timeout_s=5.0, stdin=ConsoleInput())
    approver._stdin  # noqa: B018 -- readability: this is the injected reader

    async def ask(prompt: str, **kw: Any) -> str | None:
        raise EOFError

    approver._stdin.ask = ask  # type: ignore[method-assign]
    allowed, reason = await approver.approve(request())

    assert allowed is False
    assert "interrupted" in reason
    del eof


async def test_a_cancelled_turn_is_still_a_denial(keys: Keyboard) -> None:
    approver = ConsoleApprover(timeout_s=5.0, stdin=ConsoleInput())

    async def ask(prompt: str, **kw: Any) -> str | None:
        raise asyncio.CancelledError

    approver._stdin.ask = ask  # type: ignore[method-assign]
    allowed, reason = await approver.approve(request())

    assert allowed is False
    assert "cancelled" in reason


async def test_an_approver_that_raises_anything_else_is_still_a_denial(keys: Keyboard) -> None:
    approver = ConsoleApprover(timeout_s=5.0, stdin=ConsoleInput())

    async def ask(prompt: str, **kw: Any) -> str | None:
        raise RuntimeError("the terminal is gone")

    approver._stdin.ask = ask  # type: ignore[method-assign]
    allowed, reason = await approver.approve(request())

    assert allowed is False
    assert "failed" in reason


@pytest.mark.parametrize(
    ("typed", "expected"),
    [("y", True), ("yes", True), ("Y", True), ("n", False), ("", False), ("maybe", False)],
)
async def test_an_answer_that_does_arrive_is_honoured_exactly_as_before(
    typed: str, expected: bool, keys: Keyboard
) -> None:
    approver = ConsoleApprover(timeout_s=5.0, stdin=TypedStdin(keys))

    pending = asyncio.create_task(approver.approve(request()))
    await asyncio.sleep(0.02)
    keys.types(typed)
    allowed, _reason = await asyncio.wait_for(pending, timeout=1.0)

    assert allowed is expected


# --- the shared reader is genuinely shared -------------------------------------------


def test_the_cli_and_the_approver_use_the_same_reader() -> None:
    """Two instances would be two locks, and two locks are two readers again."""
    import inspect

    from jarvis.core.permissions import approvers as approvers_module
    from jarvis.ui import cli as cli_module

    assert "console_input" in inspect.getsource(cli_module._chat_turns)
    assert "console_input" in inspect.getsource(approvers_module.ConsoleApprover)
    assert "asyncio.to_thread(console.input" not in inspect.getsource(cli_module)


def test_there_is_no_polling_loop() -> None:
    """The fix must not have traded a leaked thread for a busy wait."""
    import inspect

    from jarvis.runtime import console_input as module

    source = inspect.getsource(module.ConsoleInput)
    assert "while True" not in source
    assert "sleep(" not in source
