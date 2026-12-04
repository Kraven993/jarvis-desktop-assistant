"""What the browser is allowed to do, decided here and nowhere else.

Two questions, one module:

1. **May we go there?** :class:`NavigationPolicy` evaluates a :class:`~.urls.Target`
   and returns a :class:`Decision` carrying a risk level and a reason.
2. **How consequential is this action?** :func:`classify_action` maps a browser
   operation to a :class:`~jarvis.core.permissions.risk.RiskLevel`.

Both feed the *existing* executor. Nothing here approves anything: a decision is an
opinion the executor acts on, and the broker still asks the human. There is deliberately
no second permission system.

**The redirect problem.** A policy that only checks the URL a caller asked for is
decorative, because the interesting attack is ``https://harmless.example`` answering
``302 -> file:///`` or ``-> http://169.254.169.254/``. So the policy is applied twice:
once before navigating, and again against ``page.url`` afterwards. The second check is
the one that matters, and :meth:`NavigationPolicy.evaluate_landing` exists to make
forgetting it hard.

**Origin approval.** Navigating somewhere new is LOW -- the user asked for a website, and
prompting for every link would make the assistant useless. Once an origin has been
visited under that decision it becomes *approved*, and further navigation within it is
SAFE. Approval is per-session, held in memory, and never persisted: a list of sites
JARVIS is allowed to visit that survives restarts is a list nobody remembers agreeing to.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import StrEnum

from jarvis.browser.urls import Target, UrlRefused, parse_url
from jarvis.core.permissions.risk import RiskLevel

log = logging.getLogger("jarvis.browser.policy")


class Verdict(StrEnum):
    """Why a decision came out the way it did. For audit lines and error text."""

    APPROVED_ORIGIN = "approved_origin"
    """Already visited this origin in this session."""

    NEW_ORIGIN = "new_origin"
    """Somewhere new, reached because the user or the model asked for it."""

    LOOPBACK = "loopback"
    """This machine. Allowed but never silent."""

    PRIVATE_NETWORK = "private_network"
    """An internal address. Allowed only when configured, and confirmed."""

    REFUSED = "refused"
    """Structurally forbidden -- scheme, host shape, or an explicit block."""

    BLOCKED_HOST = "blocked_host"
    """On the configured deny list."""

    NOT_ALLOWLISTED = "not_allowlisted"
    """An allow-list is in force and this origin is not on it."""


@dataclass(frozen=True)
class Decision:
    """The policy's answer about one target."""

    allowed: bool
    risk: RiskLevel
    verdict: Verdict
    reason: str
    target: Target | None = None

    @property
    def needs_confirmation(self) -> bool:
        from jarvis.core.permissions.risk import CONFIRMATION_THRESHOLD

        return self.allowed and self.risk >= CONFIRMATION_THRESHOLD


@dataclass
class NavigationPolicy:
    """Decides where the browser may go. Holds the per-session approved-origin set.

    Configuration is deliberately small. ``allowed_origins`` empty means "the open web",
    which is the normal mode -- the user must be able to say "go to this website" about a
    site nobody predicted. Setting it switches to allow-list mode for a locked-down
    deployment.
    """

    #: Empty = open web. Non-empty = only these origins and their subdomains.
    allowed_origins: tuple[str, ...] = ()
    #: Always refused, even if an allow-list would permit them. Checked first.
    blocked_hosts: tuple[str, ...] = ()
    #: Whether http:// (as opposed to https://) is permitted at all.
    allow_insecure_http: bool = True
    #: Whether private/internal addresses may be reached. Off by default: a page that
    #: talks the browser into fetching 169.254.169.254 or a router's admin page is the
    #: classic server-side request forgery, and JARVIS has no business there by default.
    allow_private_network: bool = False
    #: Loopback is separated from the rest of the private space because it is where a
    #: developer's own server lives, and testing against it is ordinary.
    allow_loopback: bool = True

    _approved: set[str] = field(default_factory=set, repr=False)

    # --- approval ---------------------------------------------------------

    def approved_origins(self) -> tuple[str, ...]:
        return tuple(sorted(self._approved))

    def approve(self, target: Target) -> None:
        """Record that this origin has been reached, so later hops within it are SAFE."""
        self._approved.add(target.origin)

    def forget(self) -> None:
        """Drop all approvals. Called when the browser closes -- a new session starts
        with no history of what a previous one was talked into visiting."""
        self._approved.clear()

    def is_approved(self, target: Target) -> bool:
        return target.origin in self._approved or any(
            target.is_within(origin) for origin in self._approved
        )

    # --- the decision -----------------------------------------------------

    def evaluate(self, raw_url: str) -> Decision:
        """Decide about a URL the caller has not visited yet."""
        try:
            target = parse_url(raw_url)
        except UrlRefused as exc:
            return Decision(False, RiskLevel.FORBIDDEN, Verdict.REFUSED, str(exc))
        return self.evaluate_target(target)

    def evaluate_target(self, target: Target) -> Decision:
        """Decide about an already-parsed target. The single place the rules live."""
        # Order matters. Blocks beat allow-lists, and structural refusals beat both,
        # so that no configuration can talk the policy into a scheme or a host it
        # refuses on principle.
        if self._is_blocked(target):
            return Decision(
                False,
                RiskLevel.FORBIDDEN,
                Verdict.BLOCKED_HOST,
                f"{target.host} is on the blocked list.",
                target,
            )

        if target.scheme == "http" and not self.allow_insecure_http:
            return Decision(
                False,
                RiskLevel.FORBIDDEN,
                Verdict.REFUSED,
                "plain http is disabled; use https.",
                target,
            )

        if target.is_loopback:
            if not self.allow_loopback:
                return Decision(
                    False, RiskLevel.FORBIDDEN, Verdict.REFUSED,
                    "connections to this machine are disabled.", target,
                )
            # Allowed, but LOW rather than SAFE even when approved: services on
            # loopback often trust anything that reaches them.
            return Decision(
                True, RiskLevel.LOW, Verdict.LOOPBACK,
                f"{target.origin} is on this machine.", target,
            )

        if target.is_private_network:
            if not self.allow_private_network:
                return Decision(
                    False, RiskLevel.FORBIDDEN, Verdict.REFUSED,
                    (
                        f"{target.host} is an internal network address. JARVIS does not "
                        "browse internal addresses -- that is how a web page reaches a "
                        "router or a cloud metadata service."
                    ),
                    target,
                )
            return Decision(
                True, RiskLevel.CONFIRM, Verdict.PRIVATE_NETWORK,
                f"{target.origin} is an internal network address.", target,
            )

        if self.allowed_origins and not self._on_allowlist(target):
            return Decision(
                False, RiskLevel.FORBIDDEN, Verdict.NOT_ALLOWLISTED,
                (
                    f"{target.origin} is not on the configured list of sites JARVIS may "
                    "visit."
                ),
                target,
            )

        if self.is_approved(target):
            return Decision(
                True, RiskLevel.SAFE, Verdict.APPROVED_ORIGIN,
                f"{target.origin} has already been visited in this session.", target,
            )

        return Decision(
            True, RiskLevel.LOW, Verdict.NEW_ORIGIN,
            f"{target.origin} is a new site for this session.", target,
        )

    def evaluate_landing(self, raw_url: str) -> Decision:
        """Re-evaluate where a navigation actually ended up.

        Called *after* every navigation, against ``page.url``. This is the check that
        catches a redirect chain ending somewhere the pre-check would have refused --
        and the reason the pre-check alone would be decorative. A landing that fails is
        not an error the caller can shrug off: the browser is now sitting on a page the
        policy forbids, and the caller's job is to leave.
        """
        decision = self.evaluate(raw_url)
        if not decision.allowed:
            log.warning(
                "navigation landed on a forbidden destination (%s)", decision.verdict.value
            )
        return decision

    # --- helpers ----------------------------------------------------------

    def _is_blocked(self, target: Target) -> bool:
        for entry in self.blocked_hosts:
            host = entry.strip().lower().lstrip(".")
            if not host:
                continue
            if target.host == host or target.host.endswith(f".{host}"):
                return True
        return False

    def _on_allowlist(self, target: Target) -> bool:
        for entry in self.allowed_origins:
            try:
                if target.is_within(parse_url(entry)):
                    return True
            except UrlRefused:
                log.warning("ignoring unparseable allowed origin %r", entry)
        return False


# --- action classification -------------------------------------------------

#: What a browser operation does, in terms the risk model can price. The model proposes
#: an action name; this maps it to a risk. The model's own opinion of its risk is never
#: consulted -- it does not get one.
_ACTION_RISK: dict[str, RiskLevel] = {
    # Observation. No side effect a person would notice.
    "status": RiskLevel.SAFE,
    "inspect": RiskLevel.SAFE,
    "read": RiskLevel.SAFE,
    "title": RiskLevel.SAFE,
    "url": RiskLevel.SAFE,
    "pages": RiskLevel.SAFE,
    "screenshot": RiskLevel.SAFE,
    "wait": RiskLevel.SAFE,
    # Ordinary interaction. Observable, reversible, and what browsing *is*.
    "open": RiskLevel.LOW,
    "navigate": RiskLevel.LOW,
    "back": RiskLevel.LOW,
    "forward": RiskLevel.LOW,
    "reload": RiskLevel.LOW,
    "click": RiskLevel.LOW,
    "fill": RiskLevel.LOW,
    "select": RiskLevel.LOW,
    "press": RiskLevel.LOW,
    "close_page": RiskLevel.LOW,
    "close": RiskLevel.LOW,
    # Consequential. A human decides.
    "submit": RiskLevel.CONFIRM,
    "download": RiskLevel.CONFIRM,
    "upload": RiskLevel.CONFIRM,
    "purchase": RiskLevel.CONFIRM,
    "delete": RiskLevel.CONFIRM,
    "publish": RiskLevel.CONFIRM,
    "send": RiskLevel.CONFIRM,
    "account_change": RiskLevel.CONFIRM,
}

#: Words in an element's own text or role that make clicking it consequential.
#:
#: This is a *heuristic that only ever raises* risk, and its limits are worth stating:
#: a page can hide "Submit" behind an icon, so a low reading is not a guarantee that
#: nothing happened. It is not the security boundary -- the boundary is that this phase
#: has no submission automation at all, and that CONFIRM sits in front of anything the
#: policy does recognise. It buys a prompt in the common case, not a proof.
_CONSEQUENTIAL_WORDS = (
    "submit", "send", "buy", "purchase", "order", "pay", "checkout", "confirm",
    "delete", "remove", "publish", "post", "upload", "sign up", "register",
    "subscribe", "transfer", "withdraw", "donate", "book now", "place order",
    "turn in", "hand in", "apply now",
)


def classify_action(action: str) -> RiskLevel:
    """The risk of a named browser operation.

    Unknown actions are CONFIRM, not SAFE. A browser capability nobody classified is
    exactly the one to stop and ask about.
    """
    return _ACTION_RISK.get(action.strip().lower(), RiskLevel.CONFIRM)


def looks_consequential(label: str) -> bool:
    """Whether an element's visible text suggests clicking it does something real."""
    lowered = f" {label.strip().lower()} "
    return any(word in lowered for word in _CONSEQUENTIAL_WORDS)


def risk_for_click(label: str) -> RiskLevel:
    """Clicking is LOW, unless the thing being clicked reads like a commitment."""
    return RiskLevel.CONFIRM if looks_consequential(label) else RiskLevel.LOW
