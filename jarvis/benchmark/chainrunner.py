"""Running the chain suite across models, and turning transcripts into scores.

Kept apart from :mod:`jarvis.benchmark.runner` because the two measure different things:
that one sends a fixed transcript and grades a reply, this one drives a conversation and
grades what happened along the way. Sharing a class would have meant one of them
pretending to be the other.

The scoring rule is the same and is enforced here too: a chain that could not be *run* --
provider down, quota spent, model unavailable -- is recorded as unmeasured, never as a
quality score. Only a chain that actually executed produces a number.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

from jarvis.benchmark.chains import ChainScenario, all_chains
from jarvis.benchmark.multitool import Transcript, run_chain
from jarvis.models.capabilities import Requirements
from jarvis.models.registry import ModelCard
from jarvis.models.scores import Score, ScoreBook
from jarvis.models.tasks import TaskKind

log = logging.getLogger("jarvis.benchmark.chainrunner")

#: The family these results are stored under, so the router ranks by them directly.
FAMILY = str(TaskKind.MULTI_TOOL)


@dataclass
class ChainResult:
    """One scenario run against one model."""

    model_key: str
    scenario_id: str
    ok: bool
    score: float = 0.0
    latency_s: float = 0.0
    turns: int = 0
    tool_calls: int = 0
    chain: str = ""
    failures: list[str] = field(default_factory=list)
    error_kind: str = ""
    error: str = ""
    skipped: str = ""

    @property
    def counted(self) -> bool:
        return not self.skipped and self.ok


@dataclass
class ChainReport:
    results: list[ChainResult] = field(default_factory=list)
    calls: int = 0
    started_at: float = field(default_factory=time.time)
    finished_at: float = 0.0

    @property
    def duration_s(self) -> float:
        return (self.finished_at or time.time()) - self.started_at

    def scorebook(self) -> ScoreBook:
        """Collapse into one `multi_tool` score per model.

        A scenario that could not run is excluded from the mean but still counted in
        `runs`/`failures`, so the row carries both the quality signal and the honest
        record that some of it did not happen. `Score.measured` then decides whether the
        number means anything at all.
        """
        book = ScoreBook()
        buckets: dict[str, list[ChainResult]] = defaultdict(list)
        for result in self.results:
            if not result.skipped:
                buckets[result.model_key].append(result)

        for model_key, rows in buckets.items():
            ran = [r for r in rows if r.ok]
            book.put(
                Score(
                    model_key=model_key,
                    task=FAMILY,
                    score=(sum(r.score for r in ran) / len(ran)) if ran else 0.0,
                    latency_s=(sum(r.latency_s for r in ran) / len(ran)) if ran else 0.0,
                    runs=len(rows),
                    failures=len(rows) - len(ran),
                )
            )
        return book

    def by_model(self) -> dict[str, list[ChainResult]]:
        grouped: dict[str, list[ChainResult]] = defaultdict(list)
        for result in self.results:
            grouped[result.model_key].append(result)
        return dict(grouped)

    def failure_dimensions(self) -> dict[str, int]:
        """Which dimensions failed most often, across every model. The diagnosis."""
        counts: dict[str, int] = defaultdict(int)
        for result in self.results:
            for name in result.failures:
                counts[name] += 1
        return dict(sorted(counts.items(), key=lambda kv: -kv[1]))


class ChainRunner:
    """Runs the chain suite, economically."""

    def __init__(
        self,
        build: Any,
        *,
        max_calls: int = 200,
        pace_s: float = 2.0,
        timeout_s: float = 90.0,
        give_up_after_429: int = 2,
    ) -> None:
        self._build = build
        self._max_calls = max_calls
        self._pace_s = pace_s
        self._timeout_s = timeout_s
        self._give_up_after_429 = max(1, give_up_after_429)
        self._last_call_at: dict[str, float] = {}

    async def run(
        self,
        cards: list[ModelCard],
        scenarios: list[ChainScenario] | None = None,
        *,
        on_result: Any = None,
    ) -> ChainReport:
        scenarios = scenarios or all_chains()
        report = ChainReport()
        consecutive_429: dict[str, int] = defaultdict(int)
        abandoned: set[str] = set()

        for card in cards:
            # Every chain scenario offers tools, so a model that cannot call them is
            # skipped rather than measured at zero -- the same rule the router follows.
            unmet = Requirements(tool_calling=True).unmet_by(card.capabilities)
            if unmet:
                for scenario in scenarios:
                    report.results.append(
                        ChainResult(card.key, scenario.id, ok=False, skipped="; ".join(unmet))
                    )
                continue

            for scenario in scenarios:
                if report.calls >= self._max_calls:
                    report.finished_at = time.time()
                    return report
                if card.provider in abandoned:
                    report.results.append(
                        ChainResult(
                            card.key, scenario.id, ok=False,
                            skipped=f"{card.provider} was rate limiting",
                        )
                    )
                    continue

                await self._pace(card.provider)
                result = await self._run_one(card, scenario)
                report.results.append(result)
                # A chain is several model calls; count the turns it actually spent.
                report.calls += max(1, result.turns)
                if on_result is not None:
                    on_result(result)

                if result.error_kind == "rate_limited":
                    consecutive_429[card.provider] += 1
                    if consecutive_429[card.provider] >= self._give_up_after_429:
                        log.warning("%s rate limiting; skipping the rest", card.provider)
                        abandoned.add(card.provider)
                else:
                    consecutive_429[card.provider] = 0

        report.finished_at = time.time()
        return report

    async def _pace(self, provider: str) -> None:
        if self._pace_s <= 0:
            return
        last = self._last_call_at.get(provider)
        now = time.monotonic()
        if last is not None:
            remaining = self._pace_s - (now - last)
            if remaining > 0:
                await asyncio.sleep(remaining)
        self._last_call_at[provider] = time.monotonic()

    async def _run_one(self, card: ModelCard, scenario: ChainScenario) -> ChainResult:
        try:
            provider = self._build(card)
        except Exception as exc:
            return ChainResult(
                card.key, scenario.id, ok=False,
                error_kind="unavailable", error=f"{type(exc).__name__}",
            )

        transcript: Transcript = await run_chain(
            provider,
            scenario.messages(),
            scenario.tools,
            max_turns=scenario.max_turns,
            timeout_s=self._timeout_s,
        )

        if not transcript.ran:
            return ChainResult(
                card.key, scenario.id, ok=False,
                latency_s=transcript.latency_s, turns=transcript.turns,
                tool_calls=len(transcript.steps),
                chain=transcript.describe(),
                error_kind=transcript.error_kind, error=transcript.error,
            )

        try:
            grade = scenario.grade(transcript)
        except Exception as exc:  # pragma: no cover - a grader bug is not a model failure
            log.exception("chain grader %s raised", scenario.id)
            return ChainResult(
                card.key, scenario.id, ok=False,
                error_kind=f"GraderError:{type(exc).__name__}",
            )

        return ChainResult(
            model_key=card.key,
            scenario_id=scenario.id,
            ok=True,
            score=grade.score,
            latency_s=transcript.latency_s,
            turns=transcript.turns,
            tool_calls=len(transcript.steps),
            chain=transcript.describe(),
            failures=list(grade.failures),
        )


__all__ = ["FAMILY", "ChainReport", "ChainResult", "ChainRunner"]
