"""Running the same questions against every model, economically.

The harness exists to answer one question -- which model is best at which kind of work --
and it has to answer it without spending a day's free quota getting there. So it is
deliberately cautious: a global call ceiling, a pace between calls to the same provider,
and a rule that a provider returning consecutive 429s is dropped for the rest of the run
rather than hammered.

**Nothing real goes into a request.** Every scenario is synthetic (see
:mod:`jarvis.benchmark.scenarios`), and the runner takes messages only from the scenario
-- there is no path by which a memory, a Classroom assignment, an email or an OAuth token
could reach a provider. That matters most for OpenRouter, which forwards requests to
whichever upstream is cheapest, and which therefore should never be handed anything real.

**Results record behaviour, never content.** A :class:`Result` holds scores, latency,
token counts and error types. It does not hold the model's text: the scenarios are public
and the grade is the finding, while storing every response would turn a benchmark file
into a transcript nobody audited.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from typing import Any

from jarvis.benchmark.scenarios import Scenario, all_scenarios
from jarvis.models.capabilities import Requirements
from jarvis.models.providers import build_provider_for
from jarvis.models.registry import ModelCard
from jarvis.models.scores import Score, ScoreBook
from jarvis.models.tasks import TaskKind
from jarvis.providers.llm.openai_compat import ProviderRateLimited
from jarvis.runtime.errors import ProviderError, ProviderUnavailable

log = logging.getLogger("jarvis.benchmark.runner")


@dataclass
class Result:
    """One scenario, run against one model."""

    model_key: str
    scenario_id: str
    task: str
    ok: bool
    score: float = 0.0
    latency_s: float = 0.0
    prompt_tokens: int | None = None
    output_tokens: int | None = None
    tool_calls: int = 0
    error_type: str = ""
    rate_limited: bool = False
    retries: int = 0
    notes: str = ""
    skipped: str = ""

    @property
    def counted(self) -> bool:
        """Whether this contributes to a score. A skip is not a zero."""
        return not self.skipped


@dataclass
class RunReport:
    """Everything one benchmark run produced."""

    results: list[Result] = field(default_factory=list)
    calls: int = 0
    started_at: float = field(default_factory=time.time)
    finished_at: float = 0.0
    stopped_early: str = ""

    @property
    def duration_s(self) -> float:
        return (self.finished_at or time.time()) - self.started_at

    def by_model(self) -> dict[str, list[Result]]:
        grouped: dict[str, list[Result]] = defaultdict(list)
        for result in self.results:
            grouped[result.model_key].append(result)
        return dict(grouped)

    def scorebook(self) -> ScoreBook:
        """Collapse results into per-(model, family) scores.

        Two things are deliberately not scored as zero. A *skipped* scenario -- a model
        that cannot see was never asked the vision questions -- is excluded entirely.
        And a family where every call *failed* keeps its row (the failures are real
        evidence) but reads as unmeasured via `Score.measured`, because a model that
        never answered produced nothing to grade. Conflating either with a genuine 0.0
        would make "lacks a capability" or "was down" indistinguishable from "is bad".
        """
        book = ScoreBook()
        buckets: dict[tuple[str, str], list[Result]] = defaultdict(list)
        for result in self.results:
            if result.counted:
                buckets[(result.model_key, result.task)].append(result)

        for (model_key, task), rows in buckets.items():
            scored = [r for r in rows if r.ok]
            book.put(
                Score(
                    model_key=model_key,
                    task=task,
                    score=(sum(r.score for r in scored) / len(scored)) if scored else 0.0,
                    latency_s=(
                        sum(r.latency_s for r in scored) / len(scored) if scored else 0.0
                    ),
                    runs=len(rows),
                    failures=sum(1 for r in rows if not r.ok),
                )
            )
        return book

    def summary_rows(self) -> list[tuple[str, str, float, float, int, int]]:
        """(model, task, score, latency, runs, failures), best first."""
        book = self.scorebook()
        rows = [
            (s.model_key, s.task, s.score, s.latency_s, s.runs, s.failures)
            for s in [
                score for key in {r.model_key for r in self.results} for score in book.all_for(key)
            ]
        ]
        return sorted(rows, key=lambda row: (row[1], -row[2]))

    def to_dict(self) -> dict[str, Any]:
        return {
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "calls": self.calls,
            "stopped_early": self.stopped_early,
            "results": [asdict(r) for r in self.results],
        }


class BenchmarkRunner:
    """Runs scenarios against models, within a call budget.

    ``build`` is injected for the same reason the router injects it: the harness should
    be testable against fakes with no network and no credentials.
    """

    def __init__(
        self,
        settings: Any,
        *,
        build: Any = None,
        max_calls: int = 120,
        pace_s: float = 3.0,
        timeout_s: float = 90.0,
        give_up_after_429: int = 2,
    ) -> None:
        self._settings = settings
        self._build = build or (lambda card: build_provider_for(card, settings))
        self._max_calls = max_calls
        self._pace_s = pace_s
        self._timeout_s = timeout_s
        self._give_up_after_429 = max(1, give_up_after_429)
        self._last_call_at: dict[str, float] = {}

    async def run(
        self,
        cards: list[ModelCard],
        scenarios: list[Scenario] | None = None,
        *,
        on_result: Any = None,
    ) -> RunReport:
        """Run every scenario against every card, respecting the budget."""
        scenarios = scenarios or all_scenarios()
        report = RunReport()
        consecutive_429: dict[str, int] = defaultdict(int)
        abandoned: set[str] = set()

        for card in cards:
            for scenario in scenarios:
                if report.calls >= self._max_calls:
                    report.stopped_early = f"reached the {self._max_calls}-call budget"
                    report.finished_at = time.time()
                    return report

                if card.provider in abandoned:
                    report.results.append(
                        _skipped(card, scenario, f"{card.provider} was rate limiting")
                    )
                    continue

                skip = _why_skip(card, scenario)
                if skip:
                    report.results.append(_skipped(card, scenario, skip))
                    continue

                await self._pace(card.provider)
                result = await self._run_one(card, scenario)
                report.results.append(result)
                report.calls += 1
                if on_result is not None:
                    on_result(result)

                if result.rate_limited:
                    consecutive_429[card.provider] += 1
                    if consecutive_429[card.provider] >= self._give_up_after_429:
                        # Stop. A provider saying "too fast" twice in a row will keep
                        # saying it, and a benchmark that argues with a rate limiter
                        # just converts quota into 429s.
                        log.warning(
                            "%s rate limited %d times in a row; skipping the rest of it",
                            card.provider, consecutive_429[card.provider],
                        )
                        abandoned.add(card.provider)
                else:
                    consecutive_429[card.provider] = 0

        report.finished_at = time.time()
        return report

    async def _pace(self, provider: str) -> None:
        """Wait, if the last call to this provider was very recent."""
        if self._pace_s <= 0:
            return
        last = self._last_call_at.get(provider)
        now = time.monotonic()
        if last is not None:
            remaining = self._pace_s - (now - last)
            if remaining > 0:
                await asyncio.sleep(remaining)
        self._last_call_at[provider] = time.monotonic()

    async def _run_one(self, card: ModelCard, scenario: Scenario) -> Result:
        started = time.monotonic()
        try:
            provider = self._build(card)
        except (ProviderUnavailable, Exception) as exc:
            # Deliberately broad: a benchmark that dies because one adapter could not be
            # constructed loses every result gathered so far.
            return Result(
                card.key, scenario.id, str(scenario.kind), ok=False,
                error_type=type(exc).__name__, notes="could not build the adapter",
            )

        try:
            response = await asyncio.wait_for(
                provider.complete(scenario.messages, scenario.tools),
                timeout=self._timeout_s,
            )
        except ProviderRateLimited as exc:
            return Result(
                card.key, scenario.id, str(scenario.kind), ok=False,
                latency_s=time.monotonic() - started,
                error_type="RateLimited", rate_limited=True,
                notes=_short(exc),
            )
        except TimeoutError:
            return Result(
                card.key, scenario.id, str(scenario.kind), ok=False,
                latency_s=time.monotonic() - started, error_type="Timeout",
            )
        except (ProviderError, ProviderUnavailable) as exc:
            return Result(
                card.key, scenario.id, str(scenario.kind), ok=False,
                latency_s=time.monotonic() - started,
                error_type=type(exc).__name__, notes=_short(exc),
            )
        except Exception as exc:  # pragma: no cover - an adapter behaving unexpectedly
            return Result(
                card.key, scenario.id, str(scenario.kind), ok=False,
                latency_s=time.monotonic() - started,
                error_type=type(exc).__name__, notes=_short(exc),
            )

        latency = time.monotonic() - started
        try:
            grade = scenario.grade(response)
        except Exception as exc:  # pragma: no cover - a grader bug is not a model failure
            log.exception("grader %s raised", scenario.id)
            return Result(
                card.key, scenario.id, str(scenario.kind), ok=False,
                latency_s=latency, error_type=f"GraderError:{type(exc).__name__}",
            )

        usage = response.usage or {}
        return Result(
            model_key=card.key,
            scenario_id=scenario.id,
            task=str(scenario.kind),
            ok=True,
            score=grade.score,
            latency_s=latency,
            prompt_tokens=_as_int(usage.get("prompt_tokens")),
            output_tokens=_as_int(usage.get("output_tokens")),
            tool_calls=len(response.tool_calls),
            notes=grade.notes,
        )


#: Providers that refuse an assistant tool call they did not themselves produce.
#: Gemini requires a `thought_signature` on replayed `functionCall` parts, and only
#: Gemini can mint one -- so a synthetic transcript is unrepresentable there however it
#: is shaped. Recorded here as a *skip* rather than left to fail, because a 400 spends a
#: call and then reads like the model got the question wrong.
PROVIDERS_REQUIRING_SIGNED_TOOL_CALLS = frozenset({"gemini"})


def _why_skip(card: ModelCard, scenario: Scenario) -> str:
    """Whether this model should not be asked this question.

    A capability a model does not have is a skip, not a failure -- the same rule the
    router follows, so the benchmark measures what the router would actually do. The
    same goes for a fixture a provider structurally cannot accept: neither is evidence
    about how good the model is.
    """
    requirements = Requirements(
        vision=scenario.needs_vision,
        tool_calling=scenario.requires_tools,
        structured_output=scenario.response_schema is not None,
    )
    unmet = list(requirements.unmet_by(card.capabilities))

    if scenario.replays_tool_call and card.provider in PROVIDERS_REQUIRING_SIGNED_TOOL_CALLS:
        unmet.append(
            "cannot replay an unsigned tool call (benchmark fixture limit, not a "
            "model limit)"
        )
    return "; ".join(unmet)


def _skipped(card: ModelCard, scenario: Scenario, reason: str) -> Result:
    return Result(
        card.key, scenario.id, str(scenario.kind), ok=False, skipped=reason
    )


def _short(exc: BaseException) -> str:
    return str(exc).splitlines()[0][:160] if str(exc) else type(exc).__name__


def _as_int(value: Any) -> int | None:
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def families() -> list[TaskKind]:
    """Task families that have at least one scenario."""
    return sorted({s.kind for s in all_scenarios()}, key=lambda k: k.value)


__all__ = ["BenchmarkRunner", "Result", "RunReport", "families"]
