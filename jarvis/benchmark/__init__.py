"""Measuring models, so routing is a finding rather than an opinion.

Eleven task families, deterministic graders, synthetic data throughout. The output is a
:class:`~jarvis.models.scores.ScoreBook` the router ranks by -- which is the point: no
model is declared best anywhere in this codebase, the numbers decide, and re-running the
benchmark is how the decision gets revisited when a provider's catalogue changes.

Nothing real is ever sent. No memory, no Classroom data, no email, no Drive file, no
token. That is a hard rule rather than a convention, because OpenRouter forwards requests
to whichever upstream provider it chooses and a benchmark is exactly the wrong place to
find out what that means for private data.
"""

from __future__ import annotations

from jarvis.benchmark.runner import BenchmarkRunner, Result, RunReport, families
from jarvis.benchmark.scenarios import Grade, Scenario, all_scenarios, scenarios_for

__all__ = [
    "BenchmarkRunner",
    "Grade",
    "Result",
    "RunReport",
    "Scenario",
    "all_scenarios",
    "families",
    "scenarios_for",
]
