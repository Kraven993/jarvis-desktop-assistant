"""The conversation window actually sent to the model.

Everything is persisted; only a recent slice is resent. This module decides the slice.

Token counting is a deliberate approximation -- ``len(text) / 4`` -- because an exact
count needs the target model's tokeniser, which differs between Gemini and whichever
Ollama model you tried last week, and because being wrong by 15% on a 3000-token
budget costs nothing. If a phase ever needs exact counts, it needs them per provider,
and that belongs behind the LLM protocol, not here.
"""

from __future__ import annotations

from dataclasses import dataclass

from jarvis.memory.protocol import Turn

_CHARS_PER_TOKEN = 4


def estimate_tokens(text: str) -> int:
    """Rough token count. See the module docstring for why rough is the right call."""
    return max(1, len(text) // _CHARS_PER_TOKEN)


@dataclass(frozen=True)
class WindowedHistory:
    """The turns that fit, plus what it cost and what was left out."""

    turns: list[Turn]
    estimated_tokens: int
    dropped: int


class WorkingMemory:
    """Trims conversation history to a token budget, newest-first."""

    def __init__(self, token_budget: int = 3000) -> None:
        self._budget = token_budget

    def window(self, turns: list[Turn]) -> WindowedHistory:
        """Return the most recent turns that fit in the budget, in chronological order.

        Walks backwards from the newest so the model always has the immediate context
        even when a single earlier turn is enormous. A turn that alone exceeds the
        budget is still included when it is the newest -- dropping the thing the user
        just said would be worse than overspending.
        """
        kept: list[Turn] = []
        total = 0
        for turn in reversed(turns):
            cost = estimate_tokens(turn.content)
            if kept and total + cost > self._budget:
                break
            kept.append(turn)
            total += cost

        kept.reverse()
        return WindowedHistory(
            turns=kept, estimated_tokens=total, dropped=len(turns) - len(kept)
        )
