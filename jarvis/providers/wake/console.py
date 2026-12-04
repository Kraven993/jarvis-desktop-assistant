"""Press Enter to talk.

The trigger that always works: no model to download, no threshold to tune, no chance
of the television starting a conversation. Worth having permanently rather than as a
stopgap -- when the wake word is misbehaving, or you are on a call, this is how you
keep using the thing.

A global push-to-talk hotkey (talk to him while another window has focus) needs a
system-wide keyboard hook, which on Windows sometimes wants elevation. That is a
Phase 2 problem; this covers the case where the terminal is in front of you.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from typing import TYPE_CHECKING, Any

from jarvis.providers.wake.protocol import TriggerInfo

if TYPE_CHECKING:
    import numpy as np


class ConsoleTrigger:
    """Waits for a newline on stdin. Ignores the audio stream entirely."""

    name = "console"

    def __init__(self, prompt: str = "\n[press Enter to speak, Ctrl+C to quit] ") -> None:
        self._prompt = prompt

    def is_available(self) -> bool:
        return True

    async def wait(self, frames: AsyncIterator[np.ndarray[Any, Any]]) -> TriggerInfo:
        # `frames` is deliberately untouched. The pipeline owns the microphone and keeps
        # it open; not draining it here is fine because capture drops frames rather than
        # blocking when nobody is reading.
        await asyncio.to_thread(input, self._prompt)
        return TriggerInfo(source="console", score=None)

    def reset(self) -> None:
        return None
