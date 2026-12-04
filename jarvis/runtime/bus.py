"""An in-process async publish/subscribe bus.

Subscribers register against an event *type* and receive that type and its
subclasses; subscribing to ``Event`` receives everything. Handlers may be sync or
async -- sync ones are called directly, which is fine because they are expected to be
short (append to a list, print a line).

The rule that matters: **a failing subscriber never breaks a turn.** A UI that throws
while rendering must not abort the agent that published to it. Handler exceptions are
caught and logged, and the remaining handlers still run.
"""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import logging
from collections.abc import Awaitable, Callable
from typing import Any, TypeVar, cast

from jarvis.runtime.events import Event

log = logging.getLogger("jarvis.bus")

E = TypeVar("E", bound=Event)
Handler = Callable[[Any], Awaitable[None] | None]


class EventBus:
    """Fan-out for :mod:`jarvis.runtime.events`."""

    def __init__(self) -> None:
        self._subscribers: list[tuple[type[Event], Handler]] = []

    def subscribe(
        self, event_type: type[E], handler: Callable[[E], Awaitable[None] | None]
    ) -> Callable[[], None]:
        """Register ``handler`` for ``event_type`` and its subclasses.

        Returns a zero-argument callable that unsubscribes. Returning the
        unsubscriber rather than exposing a ``remove`` method means the caller
        cannot accidentally unsubscribe someone else's handler.
        """
        entry: tuple[type[Event], Handler] = (event_type, cast(Handler, handler))
        self._subscribers.append(entry)

        def unsubscribe() -> None:
            # Unsubscribing twice is not an error: teardown paths are allowed to be
            # defensive without having to track whether they already ran.
            with contextlib.suppress(ValueError):
                self._subscribers.remove(entry)

        return unsubscribe

    async def publish(self, event: Event) -> None:
        """Deliver ``event`` to every matching handler.

        Async handlers run concurrently; sync handlers run inline first. Delivery is
        complete when this returns, which keeps event ordering intuitive for the CLI
        (you never see "thinking" print after "reply").
        """
        pending: list[Awaitable[None]] = []

        for event_type, handler in list(self._subscribers):
            if not isinstance(event, event_type):
                continue
            try:
                result = handler(event)
            except Exception:
                # Deliberately swallowed: see module docstring. A broken subscriber
                # is a bug worth logging, never a reason to drop the user's turn.
                log.exception("event handler failed for %s", type(event).__name__)
                continue
            if inspect.isawaitable(result):
                pending.append(result)

        if pending:
            outcomes = await asyncio.gather(*pending, return_exceptions=True)
            for outcome in outcomes:
                if isinstance(outcome, BaseException):
                    log.error(
                        "async event handler failed for %s",
                        type(event).__name__,
                        exc_info=outcome,
                    )

    def subscriber_count(self) -> int:
        """How many handlers are registered. Used by tests and ``doctor``."""
        return len(self._subscribers)
