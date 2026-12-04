"""What each model has actually been doing lately.

The registry says what a model *can* do. This says whether it is currently doing it. A
model that is rate-limited, timing out, or returning malformed bodies is one the router
should route around, and the only way to know is to have watched.

Two deliberate choices:

**Runtime state, held in memory.** Health is about the last few minutes, and a rate limit
that expired while JARVIS was closed is not news. Persisting it would mean starting up
with opinions formed yesterday, and would mean a bug in this file could permanently
disable a provider. Benchmark scores are the durable half of the picture and live
elsewhere.

**A rate limit is not a fault.** A 429 says the model works and you were early. It gets a
cooldown -- come back later -- while a malformed response or a timeout counts toward
being marked unhealthy. Conflating them would retire a perfectly good model for being
popular.

Nothing here records prompts, responses, or credentials. It counts events and stores the
provider's own rate-limit headers, which is what the router needs and no more.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from enum import StrEnum

log = logging.getLogger("jarvis.models.health")


class Status(StrEnum):
    """How a model is currently regarded."""

    UNKNOWN = "unknown"
    """Never tried. Eligible -- everything starts here."""

    HEALTHY = "healthy"
    DEGRADED = "degraded"
    """Failing sometimes. Still eligible, ranked lower."""

    RATE_LIMITED = "rate_limited"
    """Working, but not right now."""

    UNHEALTHY = "unhealthy"
    """Failing consistently. Skipped until its cooldown expires."""

    UNAVAILABLE = "unavailable"
    """Not configured, or the provider rejected the credentials. Not retried."""

    @property
    def recoverable(self) -> bool:
        """Whether waiting fixes this.

        Everything except UNAVAILABLE is a state a cooldown resolves: a rate limit
        refills, and a model that failed three times in a row may well work in two
        minutes. UNAVAILABLE means no credential or rejected credentials, which no
        amount of waiting improves.
        """
        return self is not Status.UNAVAILABLE


@dataclass
class ModelHealth:
    """One model's recent behaviour."""

    key: str
    status: Status = Status.UNKNOWN
    successes: int = 0
    failures: int = 0
    consecutive_failures: int = 0
    rate_limit_events: int = 0
    timeouts: int = 0
    malformed: int = 0
    #: Unix time before which this model should not be tried again.
    cooldown_until: float = 0.0
    #: Rolling mean latency of successful calls, seconds. Exponential rather than a
    #: full history: the router wants "how fast is this lately", and keeping every
    #: sample to answer that would be a memory leak with extra steps.
    mean_latency_s: float = 0.0
    last_error: str = ""
    #: The provider's own rate-limit headers from the last response that carried them.
    quota_headers: dict[str, str] = field(default_factory=dict)

    @property
    def total(self) -> int:
        return self.successes + self.failures

    @property
    def success_rate(self) -> float:
        """Share of calls that worked. Optimistic before there is evidence.

        An untried model returns 1.0 rather than 0.0 deliberately: the alternative
        ranks every new model below every tried one forever, and nothing new is ever
        tried.
        """
        return self.successes / self.total if self.total else 1.0

    def available_at(self, now: float) -> bool:
        return now >= self.cooldown_until

    def describe(self, now: float | None = None) -> str:
        now = time.time() if now is None else now
        parts = [self.status.value]
        if self.total:
            parts.append(f"{self.successes}/{self.total} ok")
        if self.mean_latency_s:
            parts.append(f"{self.mean_latency_s:.1f}s avg")
        if self.rate_limit_events:
            parts.append(f"{self.rate_limit_events}x 429")
        if not self.available_at(now):
            parts.append(f"cooling down {self.cooldown_until - now:.0f}s")
        return ", ".join(parts)


class HealthTracker:
    """Runtime health for every model the router has tried."""

    def __init__(self, *, unhealthy_after: int = 3, cooldown_s: float = 120.0) -> None:
        self._health: dict[str, ModelHealth] = {}
        self._unhealthy_after = max(1, unhealthy_after)
        self._cooldown_s = max(1.0, cooldown_s)

    def get(self, key: str) -> ModelHealth:
        health = self._health.get(key)
        if health is None:
            health = ModelHealth(key=key)
            self._health[key] = health
        return health

    def all(self) -> list[ModelHealth]:
        return sorted(self._health.values(), key=lambda h: h.key)

    def usable(self, key: str, now: float | None = None) -> bool:
        """Whether the router may try this model right now."""
        now = time.time() if now is None else now
        health = self._health.get(key)
        if health is None:
            return True  # never tried; nothing against it
        # Cooldown is what gates a rate-limited or unhealthy model, and it expires --
        # otherwise a single 429 would retire a working model for the whole session.
        return health.status.recoverable and health.available_at(now)

    def reason_unusable(self, key: str, now: float | None = None) -> str:
        now = time.time() if now is None else now
        health = self._health.get(key)
        if health is None or self.usable(key, now):
            return ""
        if not health.available_at(now):
            return f"{health.status.value}, {health.cooldown_until - now:.0f}s remaining"
        return health.status.value

    # --- recording --------------------------------------------------------

    def record_success(
        self, key: str, latency_s: float, quota_headers: dict[str, str] | None = None
    ) -> None:
        health = self.get(key)
        health.successes += 1
        health.consecutive_failures = 0
        health.status = Status.HEALTHY
        health.cooldown_until = 0.0
        health.last_error = ""
        # Exponential moving average, weighted toward recent calls. The first sample
        # sets the value outright; there is nothing to average against.
        health.mean_latency_s = (
            latency_s
            if health.mean_latency_s == 0.0
            else 0.7 * health.mean_latency_s + 0.3 * latency_s
        )
        if quota_headers:
            health.quota_headers = dict(quota_headers)

    def record_rate_limit(
        self,
        key: str,
        retry_after_s: float | None = None,
        quota_headers: dict[str, str] | None = None,
        now: float | None = None,
    ) -> None:
        """A 429. Cools the model down without counting against its health.

        The provider's own ``retry-after`` is preferred over the configured cooldown --
        it knows when the bucket refills and this process does not. A very long wait is
        respected as given: a daily quota really is spent.
        """
        now = time.time() if now is None else now
        health = self.get(key)
        health.rate_limit_events += 1
        health.status = Status.RATE_LIMITED
        wait = retry_after_s if retry_after_s and retry_after_s > 0 else self._cooldown_s
        health.cooldown_until = now + wait
        if quota_headers:
            health.quota_headers = dict(quota_headers)
        log.info("%s is rate limited; not trying it again for %.0fs", key, wait)

    def record_failure(
        self,
        key: str,
        error: str,
        *,
        kind: str = "error",
        now: float | None = None,
    ) -> None:
        """A genuine failure. Counts toward being marked unhealthy.

        ``kind`` is ``"timeout"``, ``"malformed"`` or ``"error"`` -- recorded separately
        because they mean different things to a human reading the status table, and
        identically to the router.
        """
        now = time.time() if now is None else now
        health = self.get(key)
        health.failures += 1
        health.consecutive_failures += 1
        health.last_error = error[:200]
        if kind == "timeout":
            health.timeouts += 1
        elif kind == "malformed":
            health.malformed += 1

        if health.consecutive_failures >= self._unhealthy_after:
            health.status = Status.UNHEALTHY
            health.cooldown_until = now + self._cooldown_s
            log.warning(
                "%s marked unhealthy after %d consecutive failures; resting %.0fs",
                key, health.consecutive_failures, self._cooldown_s,
            )
        else:
            health.status = Status.DEGRADED

    def record_unavailable(self, key: str, reason: str) -> None:
        """Not configured, or credentials rejected. A state no retry improves."""
        health = self.get(key)
        health.status = Status.UNAVAILABLE
        health.last_error = reason[:200]

    def reset(self, key: str | None = None) -> None:
        if key is None:
            self._health.clear()
        else:
            self._health.pop(key, None)


__all__ = ["HealthTracker", "ModelHealth", "Status"]
