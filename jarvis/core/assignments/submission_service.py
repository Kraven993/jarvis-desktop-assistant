"""Preflight, intent, confirmation, execution and verification -- with every gate.

This is where the phase's rules become code. The service orchestrates; it decides
nothing on a model's say-so and it performs no privileged action itself. Six conditions
have to hold before a single consequential call is made, and each is checked against an
authoritative source rather than against something remembered:

1. **The Phase 7C review is APPROVED** and its fingerprint still matches the files on
   disk. Approval of the *work* is a precondition, never the authorisation.
2. **The destination is read from Classroom**, not inferred from a title or a filename.
3. **The intent's fingerprint** covers the assignment, course, account, destination,
   observed submission state, lateness, every artifact hash, the staging ids and the
   review fingerprint.
4. **A fresh human confirmation** exists for that exact fingerprint -- single-use, time
   limited, created only by a ``human:`` channel.
5. **The provider is simulated.** :func:`assert_simulated` runs again immediately before
   execution, not just at registration.
6. **A final preflight** re-reads everything a moment before the call. Anything that
   moved aborts; nothing is repaired automatically.

Two rules about failure are as important as the gates. An **already turned-in**
assignment is never submitted again -- the read comes first and short-circuits. And an
**inconclusive** attempt is never retried: the request may have arrived, a second one
could double-submit, and the only safe move is a read-only status check and an honest
report.

Nothing here calls a tool. Execution is invoked by the CONFIRM-gated tool in
:mod:`jarvis.tools.builtin.submission`, so the ToolExecutor and PermissionBroker remain
the only path to a consequential action.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from typing import Any

from jarvis.core.assignments.review import ReviewStatus, current_fingerprint
from jarvis.core.assignments.submission import (
    DEFAULT_CONFIRMATION_TTL_S,
    MAX_ARTIFACTS,
    StagingState,
    SubmissionArtifact,
    SubmissionConfirmation,
    SubmissionDestination,
    SubmissionIntent,
    SubmissionInvalid,
    SubmissionOperation,
    SubmissionPreflight,
    SubmissionResult,
    SubmissionStale,
    SubmissionState,
    SubmissionVerification,
    new_confirmation_id,
    new_intent_id,
)
from jarvis.core.assignments.submission_store import SubmissionStore
from jarvis.google.classroom.submission_provider import (
    SubmissionProviderRegistry,
    assert_simulated,
)

log = logging.getLogger("jarvis.assignments.submission_service")

#: Prefix every legitimate confirming actor carries. Behind the fact that no
#: model-invocable path reaches :meth:`confirm` at all -- defence in depth, not the
#: defence.
_HUMAN_ACTOR_PREFIX = "human:"

#: Classroom states that mean the work is already in. Read before anything is sent.
_ALREADY_IN = frozenset({"TURNED_IN", "RETURNED"})


class SubmissionService:
    """The submission workflow, gate by gate. Holds no executor and no credentials."""

    def __init__(
        self,
        store: SubmissionStore,
        registry: SubmissionProviderRegistry,
        *,
        reviews: Any = None,
        audit: Any = None,
        clock: Callable[[], float] | None = None,
        confirmation_ttl_s: float = DEFAULT_CONFIRMATION_TTL_S,
    ) -> None:
        self._store = store
        self._registry = registry
        self._reviews = reviews
        self._audit = audit
        self._now = clock or time.time
        self._ttl = confirmation_ttl_s

    # --- gate 1: the approved review ----------------------------------

    def check_review(self, review_id: str, settings: Any) -> tuple[Any, list[str]]:
        """The approved review and any reason it can no longer authorise preparation.

        Phase 7C approval is a *precondition* for submission, never the permission for
        it. What this establishes is narrower: the user approved this exact prepared
        work, and the files still hash to what they approved.
        """
        blockers: list[str] = []
        if self._reviews is None:
            return None, ["the review service is unavailable, so nothing can be submitted"]
        review = self._reviews.get(review_id)
        if review is None:
            return None, [f"there is no review {review_id!r}"]
        if review.status is not ReviewStatus.APPROVED:
            blockers.append(
                f"the review is {review.describe_state().lower()}, not approved. "
                "Approve the prepared work before submitting it."
            )
            return review, blockers
        live, drift = current_fingerprint(review.snapshot, settings)
        if drift or live != review.fingerprint:
            blockers.append(
                "the prepared work changed after it was approved "
                f"({'; '.join(drift) or 'fingerprint mismatch'}). Review it again."
            )
        return review, blockers

    # --- gate 2: the intent -------------------------------------------

    def build_intent(
        self,
        *,
        review: Any,
        destination: SubmissionDestination,
        artifacts: tuple[SubmissionArtifact, ...],
        observed_state: str,
        due_local: str = "",
        would_be_late: bool = False,
        session_id: str = "",
    ) -> SubmissionIntent:
        """Freeze one exact submission. Every field comes from an authoritative read."""
        if not artifacts:
            raise SubmissionInvalid("there are no artifacts to submit.")
        if len(artifacts) > MAX_ARTIFACTS:
            raise SubmissionInvalid(
                f"{len(artifacts)} artifacts is more than the {MAX_ARTIFACTS} one "
                "submission may carry."
            )
        intent = SubmissionIntent(
            intent_id=new_intent_id(),
            assignment_key=review.snapshot.assignment_key,
            review_id=review.review_id,
            review_fingerprint=review.fingerprint,
            destination=destination,
            artifacts=tuple(sorted(artifacts, key=lambda a: a.path)),
            operation=SubmissionOperation.TURN_IN,
            observed_submission_state=observed_state,
            due_local=due_local,
            would_be_late=would_be_late,
            created_at=self._now(),
        )
        self._store.save_intent(intent, session_id=session_id)
        self._record("submission_intent_built", intent)
        log.info(
            "submission intent %s built for %s (%d artifact(s), provider %s)",
            intent.intent_id, intent.assignment_key, len(artifacts),
            destination.provider,
        )
        return intent

    def get_intent(self, intent_id: str) -> SubmissionIntent | None:
        return self._store.get_intent(intent_id)

    def latest_intent_for(self, assignment_key: str) -> SubmissionIntent | None:
        return self._store.latest_intent_for(assignment_key)

    # --- gate 3: the second confirmation ------------------------------

    def confirm(self, intent_id: str, *, actor: str) -> SubmissionConfirmation:
        """Record a human saying yes to one exact intent.

        The intent is re-read and re-fingerprinted here, so a confirmation is never
        bound to a stale in-memory copy. Callers are the CLI, the desktop control, and
        the coordinator's deterministic classifier -- none of them a tool.
        """
        self._require_human(actor)
        intent = self._store.get_intent(intent_id)
        if intent is None:
            raise SubmissionInvalid(
                f"there is no submission {intent_id!r} to confirm. Run the preflight "
                "again to build one."
            )
        state = self._store.intent_state(intent_id)
        if state is not None and state.is_terminal:
            raise SubmissionInvalid(
                f"that submission is already {state.value}; it cannot be confirmed again."
            )
        now = self._now()
        confirmation = SubmissionConfirmation(
            confirmation_id=new_confirmation_id(),
            intent_id=intent.intent_id,
            intent_fingerprint=intent.fingerprint(),
            actor=actor,
            created_at=now,
            expires_at=now + self._ttl,
        )
        self._store.save_confirmation(confirmation)
        self._store.save_intent(intent, state=SubmissionState.CONFIRMED)
        self._record("submission_confirmed", intent, actor=actor,
                     extra={"confirmation_id": confirmation.confirmation_id})
        log.info("submission %s confirmed by %s", intent.intent_id, actor)
        return confirmation

    @property
    def reviews(self) -> Any:
        """The review service this submission stack gates on. Read-only access."""
        return self._reviews

    @property
    def provider_registry(self) -> SubmissionProviderRegistry:
        """The registry holding the one permitted (simulated) submission provider."""
        return self._registry

    def now(self) -> float:
        """The service's clock. Public so a caller can evaluate a TTL the same way."""
        return self._now()

    def get_confirmation(self, confirmation_id: str) -> SubmissionConfirmation | None:
        """One confirmation by id, spent or not. A read; authorises nothing by itself."""
        return self._store.get_confirmation(confirmation_id)

    def usable_confirmation(
        self, intent: SubmissionIntent
    ) -> tuple[SubmissionConfirmation | None, str]:
        """The live confirmation for this intent, or the reason there is not one."""
        confirmation = self._store.latest_confirmation_for(intent.intent_id)
        if confirmation is None:
            return None, (
                "nobody has confirmed this submission. Confirmation is a separate, "
                "explicit decision from approving the work."
            )
        reason = confirmation.why_unusable(intent, self._now())
        if reason is not None:
            return None, reason
        return confirmation, ""

    # --- the preflight -------------------------------------------------

    def preflight(
        self,
        *,
        review: Any,
        destination: SubmissionDestination | None,
        artifacts: tuple[SubmissionArtifact, ...],
        observed_state: str,
        settings: Any,
        due_local: str = "",
        would_be_late: bool = False,
        staging: StagingState = StagingState.NOT_STAGED,
        staging_folder: str = "",
        account_label: str = "",
        extra_blockers: tuple[str, ...] = (),
    ) -> SubmissionPreflight:
        """A read-only report on whether this could be submitted, and what stops it.

        Submits nothing, confirms nothing, changes nothing. Every blocker is a sentence
        the user can act on.
        """
        blockers: list[str] = list(extra_blockers)
        warnings: list[str] = []

        if review is None:
            blockers.append("there is no approved review for this assignment.")
        else:
            _, review_blockers = self.check_review(review.review_id, settings)
            blockers.extend(review_blockers)

        if destination is None:
            blockers.append(
                "the destination could not be resolved from Classroom. A submission "
                "target is never inferred from an assignment title."
            )
        elif self._registry.provider is None:
            blockers.append(
                "no submission provider is registered, so nothing can be submitted."
            )

        if not artifacts:
            blockers.append("there are no artifacts to submit.")
        for artifact in artifacts:
            if not artifact.sha256:
                blockers.append(f"{artifact.path} could not be read, so it cannot be sent.")

        if observed_state in _ALREADY_IN:
            blockers.append(
                f"this assignment is already {observed_state}. JARVIS will not submit "
                "it a second time."
            )
        if would_be_late:
            warnings.append("this submission would be late.")
        if staging is StagingState.NOT_STAGED:
            warnings.append(
                "the artifacts have not been staged to your personal Drive. Staging is "
                "optional and is storage, not submission."
            )

        provider = self._registry.provider
        if provider is not None and getattr(provider, "simulated", False):
            warnings.append(
                f"the submission provider is {provider.name} -- a simulated backend. "
                "Nothing reaches a real Google Classroom in this phase."
            )

        return SubmissionPreflight(
            assignment_key=(review.snapshot.assignment_key if review else ""),
            destination=destination,
            artifacts=artifacts,
            review_id=(review.review_id if review else ""),
            review_status=(review.status.value if review else "none"),
            review_fingerprint=(review.fingerprint if review else ""),
            current_submission_state=observed_state,
            due_local=due_local,
            would_be_late=would_be_late,
            staging=staging,
            staging_folder=staging_folder,
            account_label=account_label,
            provider=(provider.name if provider else ""),
            blockers=tuple(blockers),
            warnings=tuple(warnings),
        )

    # --- gates 4-6 and execution --------------------------------------

    async def execute(
        self,
        intent_id: str,
        *,
        confirmation_id: str,
        settings: Any,
        session_id: str = "",
    ) -> tuple[SubmissionResult, SubmissionVerification]:
        """Attempt the submission, having re-checked every gate a moment beforehand.

        Called only from the CONFIRM-gated tool, so the permission broker has already
        put this in front of a human by the time control arrives. That prompt is not the
        only gate, though -- everything below re-derives from authoritative state,
        because between the prompt and this line the world may have moved.
        """
        intent = self._store.get_intent(intent_id)
        if intent is None:
            raise SubmissionInvalid(f"there is no submission {intent_id!r}.")

        state = self._store.intent_state(intent_id)
        if state is not None and state.is_terminal:
            raise SubmissionInvalid(
                f"that submission is already {state.value} and will not be attempted "
                "again. A second attempt needs a fresh decision from you."
            )

        # Gate 4: the confirmation, bound to this exact fingerprint.
        confirmation = self._store.get_confirmation(confirmation_id)
        if confirmation is None:
            raise SubmissionInvalid(
                "that confirmation does not exist. Nothing was submitted."
            )
        unusable = confirmation.why_unusable(intent, self._now())
        if unusable is not None:
            self._store.save_intent(intent, state=SubmissionState.BLOCKED,
                                    outcome="confirmation_invalid", outcome_detail=unusable)
            raise SubmissionStale(f"{unusable} Nothing was submitted.")

        # Gate 5: the provider is simulated. Re-asserted here, not trusted from setup.
        provider = self._registry.require()
        assert_simulated(provider)
        if provider.name != intent.destination.provider:
            raise SubmissionStale(
                f"the registered provider is {provider.name!r} but this submission was "
                f"prepared for {intent.destination.provider!r}. Nothing was submitted."
            )

        # Gate 6: the review still holds, and the files still hash as approved.
        _, review_blockers = self.check_review(intent.review_id, settings)
        if review_blockers:
            self._store.save_intent(intent, state=SubmissionState.BLOCKED,
                                    outcome="review_stale",
                                    outcome_detail="; ".join(review_blockers))
            raise SubmissionStale(
                f"{'; '.join(review_blockers)} Nothing was submitted."
            )

        # Gate 6b: the authoritative submission state, read immediately beforehand.
        try:
            observed = await provider.read_submission(
                course_id=intent.destination.course_id,
                coursework_id=intent.destination.coursework_id,
            )
        except Exception as exc:
            raise SubmissionInvalid(
                f"the submission state could not be read, so nothing was attempted: {exc}"
            ) from None

        live_state = str(observed.get("state", "unknown"))
        if live_state in _ALREADY_IN:
            return self._already_submitted(intent, live_state, observed, confirmation)
        if live_state != intent.observed_submission_state:
            self._store.save_intent(intent, state=SubmissionState.BLOCKED,
                                    outcome="state_moved", outcome_detail=live_state)
            raise SubmissionStale(
                f"the assignment's state changed from "
                f"{intent.observed_submission_state} to {live_state} since this was "
                "prepared. Nothing was submitted -- check it and confirm again."
            )
        if str(observed.get("submission_id", "")) != intent.destination.destination_id:
            self._store.save_intent(intent, state=SubmissionState.BLOCKED,
                                    outcome="destination_moved")
            raise SubmissionStale(
                "the submission target changed since this was prepared. Nothing was "
                "submitted."
            )

        # The confirmation is spent *before* the call, so a crash mid-flight cannot
        # leave one lying around for a second attempt to pick up.
        confirmation.consume(self._now())
        self._store.save_confirmation(confirmation)
        self._store.save_intent(intent, state=SubmissionState.SUBMITTING,
                                session_id=session_id)
        self._record("submission_attempted", intent, actor=confirmation.actor,
                     extra={"confirmation_id": confirmation.confirmation_id})

        result = await self._attempt(provider, intent)
        verification = await self._verify(provider, intent, result)

        final = verification.state
        self._store.save_intent(
            intent, state=final, outcome=result.state.value,
            outcome_detail=(result.detail or result.inconclusive_reason)[:400],
            resolved_at=self._now(),
        )
        self._record(
            "submission_finished", intent, actor=confirmation.actor,
            extra={
                "result": result.state.value,
                "verified": verification.conclusive_success,
                "verification_state": verification.state.value,
                "observed_state": verification.observed_state,
            },
        )
        return result, verification

    async def _attempt(
        self, provider: Any, intent: SubmissionIntent
    ) -> SubmissionResult:
        """One turn-in call, with every failure shape mapped to a distinct state.

        A raised exception whose meaning is "I do not know whether it arrived" becomes
        INCONCLUSIVE, which the caller must never retry. That distinction is the whole
        reason this returns a state rather than a bool.
        """
        attachments = tuple(sorted(a.sha256 for a in intent.artifacts))
        try:
            raw = await provider.turn_in(
                course_id=intent.destination.course_id,
                coursework_id=intent.destination.coursework_id,
                submission_id=intent.destination.destination_id,
                attachments=attachments,
            )
        except TimeoutError as exc:
            return SubmissionResult(
                state=SubmissionState.INCONCLUSIVE, provider=provider.name,
                inconclusive_reason=str(exc) or "the request timed out",
            )
        except Exception as exc:
            name = type(exc).__name__.lower()
            if "timeout" in name or "inconclusive" in name:
                return SubmissionResult(
                    state=SubmissionState.INCONCLUSIVE, provider=provider.name,
                    inconclusive_reason=str(exc) or "the request's outcome is unknown",
                )
            if "refus" in name or "denied" in name or "policy" in name:
                return SubmissionResult(
                    state=SubmissionState.POLICY_REFUSED, provider=provider.name,
                    detail=str(exc),
                )
            return SubmissionResult(
                state=SubmissionState.FAILED, provider=provider.name, detail=str(exc)
            )

        if not isinstance(raw, dict) or "outcome" not in raw:
            # A malformed response is not a success. It is also not proof of failure,
            # because the request did leave -- so it is inconclusive.
            return SubmissionResult(
                state=SubmissionState.INCONCLUSIVE, provider=provider.name,
                inconclusive_reason="the backend returned a response we could not read",
            )

        outcome = str(raw.get("outcome"))
        reported = tuple(str(a) for a in (raw.get("attachments") or ()))
        mapped = {
            "submitted": SubmissionState.SUBMITTED,
            "already_submitted": SubmissionState.ALREADY_SUBMITTED,
            "failed": SubmissionState.FAILED,
            "refused": SubmissionState.POLICY_REFUSED,
            "inconclusive": SubmissionState.INCONCLUSIVE,
        }.get(outcome, SubmissionState.INCONCLUSIVE)
        return SubmissionResult(
            state=mapped,
            provider=provider.name,
            detail=str(raw.get("detail", ""))[:400],
            destination_id=str(raw.get("submission_id", "")),
            reported_attachments=reported,
            inconclusive_reason=(
                "" if mapped is not SubmissionState.INCONCLUSIVE
                else f"the backend reported {outcome!r}"
            ),
        )

    async def _verify(
        self, provider: Any, intent: SubmissionIntent, result: SubmissionResult
    ) -> SubmissionVerification:
        """Read the submission back. A provider's claim is not a submission.

        Deliberately runs even after an inconclusive attempt: proving whether the work
        arrived is the *only* safe response to "I do not know", and it is a read.
        """
        try:
            observed = await provider.verify_submission(
                course_id=intent.destination.course_id,
                coursework_id=intent.destination.coursework_id,
                submission_id=intent.destination.destination_id,
            )
        except Exception as exc:
            return SubmissionVerification(
                state=SubmissionState.INCONCLUSIVE,
                destination_matches=False, state_matches=False, attachments_match=False,
                notes=(f"the submission could not be read back: {exc}",),
            )

        observed_state = str(observed.get("state", "unknown"))
        expected = tuple(sorted(a.sha256 for a in intent.artifacts))
        reported = tuple(sorted(str(a) for a in (observed.get("attachments") or ())))

        # Both the read-back *and* what the provider said it did. A backend that
        # reports acting on another submission has acted on another submission,
        # whatever the record we can see says.
        destination_ok = (
            str(observed.get("submission_id", "")) == intent.destination.destination_id
        )
        if result.destination_id and result.destination_id != intent.destination.destination_id:
            destination_ok = False
        state_ok = observed_state in _ALREADY_IN
        attachments_ok = reported == expected

        notes: list[str] = []
        if not destination_ok:
            notes.append("the backend reports a different submission id than intended")
        if not attachments_ok:
            notes.append("the attached set does not match the confirmed artifacts")

        if result.state is SubmissionState.INCONCLUSIVE and not (
            destination_ok and state_ok and attachments_ok
        ):
            notes.append(
                "the attempt's outcome was unknown and the read-back does not prove it "
                "landed. JARVIS will not retry automatically."
            )
            return SubmissionVerification(
                state=SubmissionState.INCONCLUSIVE,
                destination_matches=destination_ok, state_matches=state_ok,
                attachments_match=attachments_ok, observed_state=observed_state,
                notes=tuple(notes),
            )

        if destination_ok and state_ok and attachments_ok:
            state = (
                SubmissionState.ALREADY_SUBMITTED
                if result.state is SubmissionState.ALREADY_SUBMITTED
                else SubmissionState.SUBMITTED
            )
            return SubmissionVerification(
                state=state, destination_matches=True, state_matches=True,
                attachments_match=True, observed_state=observed_state,
                notes=tuple(notes),
            )

        if result.state in (SubmissionState.FAILED, SubmissionState.POLICY_REFUSED):
            return SubmissionVerification(
                state=result.state, destination_matches=destination_ok,
                state_matches=state_ok, attachments_match=attachments_ok,
                observed_state=observed_state, notes=tuple(notes),
            )

        notes.append("the provider claimed success but the read-back does not agree")
        return SubmissionVerification(
            state=SubmissionState.INCONCLUSIVE, destination_matches=destination_ok,
            state_matches=state_ok, attachments_match=attachments_ok,
            observed_state=observed_state, notes=tuple(notes),
        )

    def _already_submitted(
        self,
        intent: SubmissionIntent,
        live_state: str,
        observed: dict[str, Any],
        confirmation: SubmissionConfirmation,
    ) -> tuple[SubmissionResult, SubmissionVerification]:
        """Short-circuit for work that is already in. Nothing is sent.

        The confirmation is spent anyway: the user's "yes" has been answered, and
        leaving it live would let a later attempt reuse it against a changed world.
        """
        confirmation.consume(self._now())
        self._store.save_confirmation(confirmation)
        result = SubmissionResult(
            state=SubmissionState.ALREADY_SUBMITTED,
            provider=intent.destination.provider,
            detail=f"the assignment is already {live_state}",
            destination_id=str(observed.get("submission_id", "")),
            reported_attachments=tuple(str(a) for a in (observed.get("attachments") or ())),
        )
        verification = SubmissionVerification(
            state=SubmissionState.ALREADY_SUBMITTED,
            destination_matches=(
                str(observed.get("submission_id", "")) == intent.destination.destination_id
            ),
            state_matches=True,
            attachments_match=True,
            observed_state=live_state,
            notes=("no submission was attempted; the work was already in.",),
        )
        self._store.save_intent(
            intent, state=SubmissionState.ALREADY_SUBMITTED,
            outcome="already_submitted", resolved_at=self._now(),
        )
        self._record("submission_skipped_already_in", intent, actor=confirmation.actor)
        return result, verification

    # --- conservative recovery ----------------------------------------

    async def status_check(self, intent_id: str) -> SubmissionVerification:
        """A read-only "did it actually happen?" after an inconclusive attempt.

        The *only* automatic follow-up an inconclusive submission gets. It reads; it
        never writes; and it never leads to a second turn-in. If it cannot prove the
        work arrived, the answer stays inconclusive and a human decides what next.
        """
        intent = self._store.get_intent(intent_id)
        if intent is None:
            raise SubmissionInvalid(f"there is no submission {intent_id!r}.")
        provider = self._registry.require()
        return await self._verify(
            provider,
            intent,
            SubmissionResult(state=SubmissionState.INCONCLUSIVE, provider=provider.name),
        )

    # --- internals -----------------------------------------------------

    def _require_human(self, actor: str) -> None:
        if not actor or not actor.startswith(_HUMAN_ACTOR_PREFIX):
            raise SubmissionInvalid(
                "a submission confirmation must come from a person. This one did not."
            )

    def _record(
        self,
        action: str,
        intent: SubmissionIntent,
        *,
        actor: str = "",
        extra: dict[str, Any] | None = None,
    ) -> None:
        if self._audit is None:
            return
        detail = intent.audit_detail()
        if actor:
            detail["actor"] = actor
        detail.update(extra or {})
        try:
            self._audit.record(
                action=action,
                actor=actor or "system",
                target=intent.assignment_key,
                risk="confirm",
                detail=detail,
            )
        except Exception:  # pragma: no cover - audit must never break a decision
            log.exception("could not write audit record for %s", action)


__all__ = ["SubmissionService"]
