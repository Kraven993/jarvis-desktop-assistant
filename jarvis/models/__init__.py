"""Model routing: which brain answers, decided by JARVIS.

The user talks to JARVIS. They never name a model, and they never see one named unless
they ask. Behind that, this package keeps a registry of what every configured provider
offers, measures those models with a benchmark, tracks how they are behaving right now,
and picks one per request.

The pipeline, in order:

    classify (deterministic, by JARVIS)
      -> require capabilities (hard filter, fails closed)
      -> enabled providers that have credentials
      -> free-only, unless configured otherwise
      -> drop unhealthy and rate-limited models
      -> rank by benchmark score, reliability, latency
      -> attempt, falling back only within the same capability gate

Three properties are structural rather than instructed:

* **No model chooses its successor.** There is no tool through which a model can name a
  provider, and the router takes no argument a model's output reaches. Classification is
  derived from facts about the request -- are there images, are there tools -- so a task
  label cannot lower what the task requires.
* **Fallback cannot downgrade a capability.** The requirement filter runs before ranking
  and again on every fallback step. A vision task rate-limited off Gemini goes to another
  model that can see, or it reports that it cannot be done.
* **Memory belongs to JARVIS, not to a provider.** Nothing here touches the memory store,
  the session id, or the embedding space. Switching models mid-conversation changes who
  answers and nothing about what JARVIS knows.
"""

from __future__ import annotations

from jarvis.models.capabilities import Capabilities, Modality, Requirements, Support
from jarvis.models.health import HealthTracker, ModelHealth, Status
from jarvis.models.registry import Availability, Limits, ModelCard, ModelRegistry
from jarvis.models.router import ModelRouter, NoEligibleModel, Selection
from jarvis.models.scores import Score, ScoreBook
from jarvis.models.service import (
    RoutedLLM,
    build_model_router,
    refresh_catalogue,
    registry_from_discovery,
)
from jarvis.models.tasks import TaskKind, TaskProfile, classify

__all__ = [
    "Availability",
    "Capabilities",
    "HealthTracker",
    "Limits",
    "Modality",
    "ModelCard",
    "ModelHealth",
    "ModelRegistry",
    "ModelRouter",
    "NoEligibleModel",
    "Requirements",
    "RoutedLLM",
    "Score",
    "ScoreBook",
    "Selection",
    "Status",
    "Support",
    "TaskKind",
    "TaskProfile",
    "build_model_router",
    "classify",
    "refresh_catalogue",
    "registry_from_discovery",
]
