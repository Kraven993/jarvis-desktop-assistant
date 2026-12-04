"""Asking for permission in the interface instead of at a terminal prompt.

Implements the existing ``Approver`` protocol, which is exactly the extension point it
was written for -- the permission gate itself is untouched, and a graphical yes/no is
just another way of obtaining the same answer.

Two properties are preserved from :class:`~jarvis.core.permissions.approvers.ConsoleApprover`,
because they are the ones that matter:

  * a timeout denies rather than hanging;
  * any failure denies. Absence of a yes is a no, and a dialog that fails to appear
    must never be read as consent.
"""

from __future__ import annotations

import asyncio
import logging

from PySide6.QtCore import QObject, Signal, Slot

from jarvis.core.permissions.risk import ActionRequest

log = logging.getLogger("jarvis.ui.desktop.approver")


class GuiApprover(QObject):
    """Raises a confirmation in the UI and waits for the answer.

    A ``QObject`` so QML can connect to :attr:`approvalRequested` and call
    :meth:`respond`; a plain ``Approver`` as far as the broker is concerned.
    """

    name = "human:desktop"

    #: (tool, risk, summary) -- QML shows the dialog when this fires.
    approvalRequested = Signal(str, str, str)
    #: Emitted once the question is settled, so the dialog can dismiss itself.
    approvalClosed = Signal()

    def __init__(self, timeout_s: float = 120.0, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._timeout_s = timeout_s
        self._pending: asyncio.Future[bool] | None = None

    async def approve(self, request: ActionRequest) -> tuple[bool, str]:
        if self._pending is not None and not self._pending.done():
            # Two prompts at once would mean the second answer resolves the first
            # question. Refuse rather than risk approving the wrong thing.
            log.warning("an approval is already open; refusing %s", request.tool)
            return False, "another approval was already awaiting an answer"

        loop = asyncio.get_running_loop()
        self._pending = loop.create_future()
        self.approvalRequested.emit(request.tool, str(request.risk), request.summary)

        try:
            allowed = await asyncio.wait_for(self._pending, timeout=self._timeout_s)
        except TimeoutError:
            return False, f"no answer within {self._timeout_s:.0f}s"
        except asyncio.CancelledError:
            # The turn was cancelled while the dialog was open.
            return False, "the turn was cancelled before you answered"
        except Exception as exc:
            log.exception("the approval dialog failed")
            return False, f"the approval dialog failed: {exc}"
        finally:
            self._pending = None
            self.approvalClosed.emit()

        return allowed, "approved in the interface" if allowed else "declined in the interface"

    @Slot(bool)
    def respond(self, allowed: bool) -> None:
        """Called from QML when the user answers. Ignored if nothing is waiting."""
        if self._pending is not None and not self._pending.done():
            self._pending.set_result(allowed)
