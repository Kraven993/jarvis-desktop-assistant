"""Asking a model for JSON, and coping when it answers in English anyway.

Three places in JARVIS need a machine-readable answer rather than prose: the planner
proposing a plan, recovery proposing one alternative step, and revision proposing what
the rest of a plan should be. Until Phase 9E all three asked the same way -- a plain
completion whose *prompt* said "answer with a single JSON object and nothing else" -- and
hoped. Offline that always worked, because a scripted provider returns what the test
wrote. Against a live router it worked most of the time, which is a different thing: the
Phase 9D live test caught one model returning a perfectly sensible paragraph, and the
proposal was correctly thrown away.

That failure was *safe* and it was still a failure. This module makes it rarer without
making it softer, in two steps and no more.

**Ask properly.** :class:`~jarvis.models.service.RoutedLLM` has always been able to
require a model that supports structured output -- ``complete_as(structured=True)``, with
the capability recorded per model in the catalogue -- and nothing in JARVIS ever asked.
The router could not choose a JSON-capable model because it was never told the answer had
to be JSON. That is the larger half of the fix and it is entirely a matter of using what
already exists.

**Then ask once more, briefly.** If the answer still is not usable, one repair request
follows: the schema, the complaint, and nothing else. Not the task, not the history, not
the observation that prompted it -- a repair prompt is the wrong place for content, and a
model that has just failed to produce JSON does not need more prose to read.

**What this module refuses to do** is the thing that would make the numbers look best:
parse prose into a plan. A paragraph describing three sensible steps is not a plan, it is
a description of one, and turning it into executable steps means guessing which tools were
meant. Every guess would be a step JARVIS runs that nobody proposed. Two attempts, then an
honest stop.

Nothing here validates anything. The parsed object goes back to the caller's own
validator -- ``validate_revision``, ``validate_recovery_step``, ``_parse_plan`` -- which is
where the contract, the toolset and the schema are enforced. A retry is not a second
route in; it is the same route, attempted twice.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from dataclasses import dataclass
from typing import Any

from jarvis.models.tasks import TaskKind
from jarvis.providers.llm.protocol import LLMProvider, Message

log = logging.getLogger("jarvis.tasks.structured")

#: The first `{...}` block in a response, so a model that wraps its object in prose or a
#: markdown fence is still understood. Greedy to the last brace, which is what makes a
#: fenced object work.
_JSON = re.compile(r"\{.*\}", re.DOTALL)

#: What a repair request says. Deliberately tiny: a schema, a complaint, no content.
#: A model that has just answered in prose needs less to read, not more -- and this
#: prompt is built from JARVIS's own words about JARVIS's own schema, so there is nothing
#: in it that an email or a web page could have influenced.
_REPAIR_SYSTEM = """\
Your previous reply could not be used. Reply with ONE JSON object and nothing else -- no \
explanation, no markdown fence, no commentary before or after it.
"""


@dataclass(frozen=True)
class StructuredOutcome:
    """One attempt at getting a machine-readable answer.

    ``payload`` is the parsed object or ``None``. ``attempts`` is how many model calls
    were actually made, which the caller adds to the task's budget -- the count is
    returned rather than charged here because the budget belongs to the task and this
    module has never seen one.
    """

    payload: dict[str, Any] | None
    failure: str
    attempts: int

    @property
    def ok(self) -> bool:
        return self.payload is not None


def parse_object(text: str) -> tuple[dict[str, Any] | None, str]:
    """The first JSON object in ``text``, or ``(None, why not)``.

    Each failure is named separately because they mean different things to whoever reads
    the record: "not JSON" is a model that answered in prose, "not valid JSON" is usually
    one that ran out of tokens mid-object, and "not an object" is one that returned a
    list or a bare string. Only the first is worth a repair request, but all three are
    reported so the distinction survives into the task's revision record.
    """
    match = _JSON.search(text or "")
    if match is None:
        return None, "the response was not JSON"
    try:
        payload = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None, "the response was not valid JSON"
    if not isinstance(payload, dict):
        # Unreachable through the regex above, which only ever hands `json.loads` a
        # brace-delimited span -- so anything that parses is a mapping. Kept as a guard
        # rather than removed: it costs nothing, it fails closed, and it is the check
        # that would matter if the pattern were ever widened to accept a bare value.
        return None, "the response was not a JSON object"  # pragma: no cover
    return payload, ""


async def ask_structured(
    llm: LLMProvider,
    messages: list[Message],
    *,
    timeout_s: float,
) -> tuple[str, str]:
    """One model call that asks for structured output where that is possible.

    ``complete_as`` is :class:`RoutedLLM`'s, not the provider protocol's, so it is
    duck-typed: a scripted provider, a plain adapter or anything else a test supplies
    keeps working through ``complete``. Asking is also best-effort -- if the structured
    request raises for any reason (no model in the catalogue declares the capability, a
    provider rejects the parameter), the plain call still happens. Degrading to the
    previous behaviour is always better than failing to plan at all, and the answer is
    validated either way.
    """
    ask = getattr(llm, "complete_as", None)
    if callable(ask):
        try:
            response = await asyncio.wait_for(
                ask(messages, None, hint=TaskKind.STRUCTURED, structured=True),
                timeout=timeout_s,
            )
            return response.text or "", ""
        except TimeoutError:
            return "", "the model did not answer in time"
        except Exception as exc:
            log.debug("structured request unavailable (%s); asking plainly", type(exc).__name__)

    try:
        response = await asyncio.wait_for(llm.complete(messages, None), timeout=timeout_s)
    except TimeoutError:
        return "", "the model did not answer in time"
    except Exception as exc:
        return "", f"the model call failed ({type(exc).__name__})"
    return response.text or "", ""


async def request_object(
    llm: LLMProvider,
    system: str,
    prompt: str,
    *,
    timeout_s: float = 45.0,
    allow_repair: bool = True,
) -> StructuredOutcome:
    """Ask for a JSON object, with at most one bounded repair attempt.

    Two attempts, never more, and the second is only tried when the first produced
    something unusable *rather than* nothing -- a provider that timed out or returned an
    HTTP error is not going to be helped by being asked to reformat, and retrying it
    would spend a second model call to learn the same thing.

    The repair carries the original prompt again, because the model still has to know
    what it is proposing; what it does not carry is any *additional* context. There is no
    accumulating conversation here, and nothing from the failed attempt is quoted back --
    a malformed response is not a thing to reason about, it is a thing to replace.
    """
    text, transport_failure = await ask_structured(llm, [
        Message(role="system", content=system),
        Message(role="user", content=prompt),
    ], timeout_s=timeout_s)
    if transport_failure:
        return StructuredOutcome(None, transport_failure, attempts=1)

    payload, failure = parse_object(text)
    if payload is not None:
        return StructuredOutcome(payload, "", attempts=1)
    if not allow_repair:
        return StructuredOutcome(None, failure, attempts=1)

    log.info("structured output unusable (%s); asking once more", failure)
    text, transport_failure = await ask_structured(llm, [
        Message(role="system", content=f"{system}\n\n{_REPAIR_SYSTEM}"),
        Message(role="user", content=prompt),
    ], timeout_s=timeout_s)
    if transport_failure:
        return StructuredOutcome(None, transport_failure, attempts=2)

    payload, second_failure = parse_object(text)
    if payload is not None:
        return StructuredOutcome(payload, "", attempts=2)
    return StructuredOutcome(None, f"{second_failure} (after one retry)", attempts=2)


__all__ = ["StructuredOutcome", "ask_structured", "parse_object", "request_object"]
