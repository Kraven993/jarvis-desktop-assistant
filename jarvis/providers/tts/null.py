"""A voice that writes instead of speaking.

For tests, for headless runs, and for working late without waking anyone. It is a real
provider rather than a stub: it satisfies the protocol completely, and choosing it is a
legitimate configuration, not a degraded state.
"""

from __future__ import annotations

import sys
from typing import TextIO


class NullTTS:
    """Prints what would have been said."""

    name = "null"

    def __init__(self, stream: TextIO | None = None, echo: bool = True) -> None:
        self.voice = "silent"
        self._stream = stream if stream is not None else sys.stdout
        self._echo = echo
        #: Everything passed to speak(), in order. Tests assert against this.
        self.spoken: list[str] = []

    def is_available(self) -> bool:
        return True

    async def speak(self, text: str) -> float:
        self.spoken.append(text)
        if self._echo:
            print(f"[jarvis] {text}", file=self._stream)
        return 0.0

    def stop(self) -> None:
        """Nothing is ever playing, so there is nothing to interrupt."""
        return None

    async def prewarm(self) -> None:
        """Nothing to warm: this provider never makes a sound."""
        return None

    async def close(self) -> None:
        return None
