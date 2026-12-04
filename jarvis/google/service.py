"""The one thing callers use: sign in, get credentials, ask what the state is.

Service-agnostic on purpose. It does not know Classroom exists. A future adapter says

    creds = await auth.credentials_for(CLASSROOM_SCOPES)

and this decides whether that needs a refresh, a fresh consent, or nothing at all.
**Scopes are always the caller's choice** -- there is no accumulating "Google access"
token here, and no Gmail/Calendar/Drive scope string anywhere in this package.

Three rules the implementation exists to keep:

* **Credentials never leave through a channel that talks to the model.** No tool is
  registered for any of this; authorising and revoking are application decisions.
* **A dead grant is not retried.** Once Google says ``invalid_grant`` the refresh token
  is gone for good; the service records ``REAUTH_REQUIRED`` and stops, rather than
  hammering the token endpoint with a credential it knows is dead.
* **Nothing here raises into a turn.** Callers that want a status get a status; callers
  that want credentials get an exception they can catch, and the agent never sees it.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from pathlib import Path
from typing import Any

from jarvis.config.settings import Settings
from jarvis.google.accounts import AccountRepository
from jarvis.google.errors import (
    GoogleAuthError,
    GoogleNotConfigured,
    ReauthenticationRequired,
    ScopesMissing,
    ScopesNotGranted,
    TokenStoreError,
    WrongAccount,
)
from jarvis.google.flow import (
    AuthorizationFlow,
    GoogleTokenRefresher,
    InstalledAppAuthorizationFlow,
    TokenRefresher,
)
from jarvis.google.identity import IdentityLookup, UserInfoIdentityLookup
from jarvis.google.redact import SECRET_FILTER, redact
from jarvis.google.roles import AccountRole, infer_role
from jarvis.google.tokenstore import EncryptedFileTokenStore, RunScopedTokenStore, TokenStore
from jarvis.google.types import (
    IDENTITY_SCOPES,
    AccountIdentity,
    AuthState,
    AuthStatus,
    TokenBundle,
)
from jarvis.memory.store import MemoryStore

log = logging.getLogger("jarvis.google.service")


class GoogleAuthService:
    """Authentication for a Google account. Nothing service-specific.

    Everything interesting is injected, so the whole class can be driven in tests
    without a browser, a network, or a Google project: the authorization flow, the
    token store, the identity lookup, the refresher, and the clock.
    """

    def __init__(
        self,
        settings: Settings,
        *,
        store: MemoryStore | None = None,
        token_store: TokenStore | None = None,
        flow: AuthorizationFlow | None = None,
        refresher: TokenRefresher | None = None,
        identity_lookup: IdentityLookup | None = None,
        clock: Any = time.time,
    ) -> None:
        self._settings = settings
        self._accounts = AccountRepository(store) if store is not None else None
        tokens: TokenStore = token_store or EncryptedFileTokenStore(settings.paths.google_dir)
        #: Phase 15: a run authorised to use Google but not to rewrite credentials. Only an
        #: explicit ``google.persist_refreshed_tokens = false`` turns this on; the default
        #: keeps the store exactly as given.
        self._run_scoped = not settings.google.persist_refreshed_tokens
        if self._run_scoped and not isinstance(tokens, RunScopedTokenStore):
            tokens = RunScopedTokenStore(tokens)
        self._tokens = tokens
        self._flow = flow
        self._refresher: TokenRefresher = refresher or GoogleTokenRefresher()
        self._identity: IdentityLookup = identity_lookup or UserInfoIdentityLookup()
        self._now = clock

    # --- configuration --------------------------------------------------

    @property
    def enabled(self) -> bool:
        return bool(self._settings.google.enabled)

    def is_configured(self) -> bool:
        """Whether OAuth client credentials are available from any source."""
        try:
            self.client_config()
        except GoogleAuthError:
            return False
        return True

    def client_config(self) -> dict[str, Any]:
        """The OAuth client, in the shape ``InstalledAppFlow.from_client_config`` wants.

        Two sources, environment first: the ``GOOGLE_OAUTH_CLIENT_ID`` /
        ``GOOGLE_OAUTH_CLIENT_SECRET`` pair, or the ``client_secret_*.json`` the Cloud
        console hands you. Neither is ever written back to ``config.toml``.
        """
        client_id = (self._settings.google_client_id or "").strip()
        secret = self._settings.google_client_secret
        client_secret = secret.get_secret_value().strip() if secret else ""
        if client_id and client_secret:
            return {
                "installed": {
                    "client_id": client_id,
                    "client_secret": client_secret,
                    "auth_uri": "https://accounts.google.com/o/oauth2/auth",
                    "token_uri": "https://oauth2.googleapis.com/token",
                }
            }

        path = self._client_secrets_path()
        if path is not None:
            return _read_client_secrets(path)

        raise GoogleNotConfigured(
            "Google sign-in is not configured: no OAuth client credentials found.",
            remediation=(
                "Create an OAuth client of type 'Desktop app' in the Google Cloud "
                "console, then either set GOOGLE_OAUTH_CLIENT_ID and "
                "GOOGLE_OAUTH_CLIENT_SECRET in .env, or point "
                "google.client_secrets_file at the downloaded JSON. "
                "See docs/google-auth.md."
            ),
        )

    def _client_secrets_path(self) -> Path | None:
        configured = self._settings.google.client_secrets_file
        if configured is None:
            return None
        path = Path(configured).expanduser()
        if not path.is_absolute():
            path = self._settings.paths.home / path
        return path

    # --- state ----------------------------------------------------------

    def status(self, account_id: str | None = None) -> AuthStatus:
        """What the rest of JARVIS asks. Never raises, never carries a secret."""
        if not self.enabled:
            return AuthStatus(
                state=AuthState.DISABLED,
                detail="Google integration is switched off in settings.",
                remediation="Set JARVIS_GOOGLE__ENABLED=true to turn it on.",
            )

        try:
            self.client_config()
        except GoogleNotConfigured as exc:
            return AuthStatus(
                state=AuthState.NOT_CONFIGURED,
                detail=exc.message,
                remediation=exc.remediation or "",
            )
        except GoogleAuthError as exc:
            return AuthStatus(
                state=AuthState.ERROR, detail=exc.message, remediation=exc.remediation or ""
            )

        known = self._known_accounts()
        target = self._resolve_account_id(account_id)
        if target is None:
            return AuthStatus(
                state=AuthState.NOT_AUTHENTICATED,
                detail="No Google account is connected.",
                remediation="Run `jarvis google login`.",
                accounts=known,
            )

        record = self._accounts.get(target) if self._accounts else None
        try:
            bundle = self._tokens.load(target)
        except TokenStoreError as exc:
            return AuthStatus(
                state=AuthState.ERROR,
                detail=exc.message,
                remediation=exc.remediation or "",
                accounts=known,
            )

        if bundle is None:
            return AuthStatus(
                state=AuthState.NOT_AUTHENTICATED,
                detail="No stored credential for this account.",
                remediation="Run `jarvis google login`.",
                accounts=known,
            )

        identity = record.identity if record else AccountIdentity(account_id=target)
        scopes = record.scopes if record and record.scopes else bundle.scopes

        if record is not None and record.last_error:
            return AuthStatus(
                state=AuthState.REAUTH_REQUIRED,
                identity=identity,
                scopes=scopes,
                connected_at=record.connected_at,
                last_refresh_at=record.last_refresh_at,
                detail=record.last_error,
                remediation="Run `jarvis google login` to sign in again.",
                accounts=known,
            )

        expired = bundle.is_expired(now=self._now())
        state = AuthState.TOKEN_EXPIRED if expired else AuthState.AUTHENTICATED
        if expired and not bundle.refresh_token:
            state = AuthState.REAUTH_REQUIRED

        return AuthStatus(
            state=state,
            identity=identity,
            scopes=scopes,
            connected_at=record.connected_at if record else None,
            last_refresh_at=record.last_refresh_at if record else None,
            expires_at=bundle.expiry,
            detail=(
                "The access token has lapsed; it will be refreshed on next use."
                if state is AuthState.TOKEN_EXPIRED
                else "Connected."
                if state is AuthState.AUTHENTICATED
                else "The stored credential cannot be refreshed."
            ),
            remediation=(
                "Run `jarvis google login`." if state is AuthState.REAUTH_REQUIRED else ""
            ),
            accounts=known,
        )

    def granted_scopes(self, account_id: str | None = None) -> tuple[str, ...]:
        """What this account already holds. Empty when nobody is connected.

        Read from the stored credential rather than the account row, because the
        credential is what Google will actually honour; the row is a convenience copy.
        Never raises -- a caller building a consent request should not be stopped by an
        unreadable token file, it should simply ask for what it needs.
        """
        target = self._resolve_account_id(account_id)
        if target is None:
            return ()
        try:
            bundle = self._tokens.load(target)
        except TokenStoreError:
            return ()
        return bundle.scopes if bundle else ()

    def _known_accounts(self) -> tuple[str, ...]:
        if self._accounts is not None:
            return tuple(record.account_id for record in self._accounts.all())
        return tuple(self._tokens.list_accounts())

    def _resolve_account_id(self, account_id: str | None) -> str | None:
        if account_id:
            return self._canonical_id(account_id)
        configured = self._settings.google.default_account
        if configured:
            return self._canonical_id(configured)
        if self._accounts is not None:
            record = self._accounts.default()
            if record is not None:
                return record.account_id
        stored = self._tokens.list_accounts()
        return stored[0] if stored else None

    def _canonical_id(self, given: str) -> str:
        """Accept an email address where an account id is expected.

        The account id is the OpenID ``sub`` claim, which is the right key -- it is
        stable across an email change and cannot be spoofed by someone renaming an
        alias. But nobody types a twenty-one digit number, so an email is resolved to
        its subject here. The *storage* key is never the email; only the lookup is.
        """
        cleaned = given.strip()
        if not cleaned or self._accounts is None or "@" not in cleaned:
            return cleaned
        lowered = cleaned.lower()
        for record in self._accounts.all():
            if (record.email or "").lower() == lowered:
                return record.account_id
        return cleaned

    def account_for_role(self, role: AccountRole) -> str | None:
        """Which account a role-scoped service should use.

        Strict on purpose. Reading the wrong Google account does not raise -- it
        returns an empty list or somebody else's data, and the answer looks correct --
        so this never falls back to "the default account" when two accounts exist.
        """
        if self._accounts is None:
            stored = self._tokens.list_accounts()
            return stored[0] if len(stored) == 1 else None

        override = self._settings.google.roles.get(role.value, "").strip()
        if override:
            return self._canonical_id(override)

        record = self._accounts.for_role(role)
        if record is not None:
            return record.account_id

        # A single *unlabelled* account answers for any role: that is an install which
        # predates roles, where there is genuinely nothing to get wrong.
        #
        # A single account labelled with a *different* role does not. That is not an
        # ambiguity, it is a mismatch -- asking for the personal Drive when the only
        # connected account is the college one has a correct answer ("you have not
        # connected it"), and returning the college account instead would read an empty
        # Drive and report it as empty. Silence is the expensive failure here.
        known = self._accounts.all()
        if len(known) == 1 and known[0].role is None:
            log.info(
                "no account is bound to the %s role; using the only connected account",
                role.value,
            )
            return known[0].account_id
        return None

    # --- signing in -----------------------------------------------------

    async def authenticate(
        self,
        scopes: tuple[str, ...] | list[str] = IDENTITY_SCOPES,
        *,
        login_hint: str = "",
        additive: bool = True,
        role: AccountRole | None = None,
    ) -> AccountIdentity:
        """Run the consent flow and persist the result.

        The whole flow is blocking -- it opens a browser and waits for a human -- so it
        runs on a worker thread. That is what keeps the Qt event loop painting while
        the consent screen is up, and it is the same ``asyncio.to_thread`` seam the TTS
        and command tools already use rather than a second event loop.
        """
        return await asyncio.to_thread(
            self.authenticate_blocking,
            tuple(scopes),
            login_hint=login_hint,
            additive=additive,
            role=role,
        )

    def authenticate_blocking(
        self,
        scopes: tuple[str, ...] = IDENTITY_SCOPES,
        *,
        login_hint: str = "",
        additive: bool = True,
        role: AccountRole | None = None,
    ) -> AccountIdentity:
        """The synchronous body of :meth:`authenticate`. Prefer the async one.

        ``additive`` is what makes a second service safe to add. A Google token holds
        one scope set, so consenting to Calendar alone would return a credential
        *without* the Classroom scopes and silently break a working integration -- the
        user would authorise something new and lose something old, with no error at any
        point. So by default the request is the union of what this account already has
        and what the caller is asking for: genuine incremental authorization, and the
        consent screen shows the user everything they will be holding afterwards.

        Passing ``additive=False`` deliberately narrows an account to just ``scopes``,
        which is how access is *given up* rather than gained. Nothing does that today.
        """
        if self._run_scoped:
            # A sign-in creates credentials and an account record; a run that may not write
            # credential state cannot do either (Phase 15, google.persist_refreshed_tokens).
            raise GoogleAuthError(
                "signing in is not available while refreshed tokens are kept in memory "
                "only (google.persist_refreshed_tokens = false)."
            )
        if not self.enabled:
            raise GoogleAuthError(
                "Google integration is disabled.",
                remediation="Set JARVIS_GOOGLE__ENABLED=true.",
            )
        # Identity scopes are always included: without them there is no `sub` claim,
        # and no stable key to store the credential under.
        requested = tuple(dict.fromkeys((*IDENTITY_SCOPES, *scopes)))

        # Whose existing scopes get carried forward. This must be the account being
        # signed in to, not "the default account" -- otherwise authorising Drive on a
        # personal account would put the *college* account's Classroom and Calendar
        # scopes on the consent screen, asking one account to grant access it has no
        # business holding. That is cross-account scope contamination, and resolving
        # by role is what prevents it.
        incumbent = self.account_for_role(role) if role is not None else None
        if additive:
            if role is not None and incumbent is None:
                # A role with nothing bound to it has no scopes to carry forward. This
                # must not fall through to "the default account": asking for the
                # personal Drive would then union the *college* account's Classroom and
                # Calendar scopes onto a personal consent screen -- the exact
                # contamination roles exist to prevent, and invisible once granted.
                carried: tuple[str, ...] = ()
            else:
                carried = self.granted_scopes(incumbent)
            requested = tuple(dict.fromkeys((*requested, *carried)))
        flow = self._flow or self._build_flow(login_hint)

        bundle = flow.authorize(requested)
        self._remember_secrets(bundle)

        identity = self._identity.identify(bundle)

        # Signing in as the wrong account is the mistake this whole design is built
        # around, and it is silent: the token saves, the role re-points, and the next
        # question about coursework quietly reads a personal mailbox. So a role already
        # bound to somebody else is a refusal, before anything is written.
        if incumbent is not None and incumbent != identity.account_id:
            previous = self._accounts.get(incumbent) if self._accounts else None
            expected = previous.identity.label() if previous else incumbent
            raise WrongAccount(
                f"that is {identity.label()}, but the {role.value if role else ''} "
                f"account is {expected}.",
                remediation=(
                    "Nothing was changed. Run the command again and pick "
                    f"{expected} on Google's account chooser. To move the "
                    f"{role.value if role else ''} role to a different account, "
                    "disconnect the old one first with `jarvis google logout "
                    f"--account {expected}`."
                ),
                expected=expected,
                actual=identity.label(),
            )

        stored = TokenBundle(
            account_id=identity.account_id,
            refresh_token=bundle.refresh_token,
            access_token=bundle.access_token,
            token_uri=bundle.token_uri,
            client_id=bundle.client_id,
            client_secret=bundle.client_secret,
            scopes=bundle.scopes or requested,
            expiry=bundle.expiry,
            id_token=bundle.id_token,
        )
        self._tokens.save(stored)
        if self._accounts is not None:
            # make_default only for the first account: a second sign-in must not
            # re-point everything that resolves through the default.
            first = not self._accounts.all()
            self._accounts.upsert(
                identity,
                stored.scopes,
                make_default=first,
                role=role or infer_role(identity.hosted_domain),
            )
        log.info(
            "connected Google account %s with %d scope(s)",
            identity.label(),
            len(stored.scopes),
        )

        # Verified *after* persisting, on purpose. Google's consent screen shows each
        # non-identity scope as its own checkbox, so a partial grant is an ordinary
        # thing for a person to do -- and the credential that comes back is genuine.
        # Keeping it means the retry is an upgrade of a connected account rather than a
        # sign-in from nothing, and the identity is already known so the account, its
        # refresh token and its history all survive. What must not happen is a caller
        # believing it got what it asked for.
        missing = tuple(scope for scope in requested if scope not in stored.scopes)
        if missing:
            log.warning(
                "Google granted %d of %d requested scopes for %s",
                len(stored.scopes),
                len(requested),
                identity.label(),
            )
            raise ScopesNotGranted(
                f"signed in as {identity.label()}, but "
                f"{len(missing)} of the {len(requested)} requested permissions were "
                "not approved:\n  " + "\n  ".join(missing),
                remediation=(
                    "The account is connected, so nothing is lost. Run the same command "
                    "again and, on Google's consent screen, tick every permission "
                    "checkbox before continuing -- they are not ticked by default."
                ),
                granted=stored.scopes,
                missing=missing,
            )
        return identity

    def _build_flow(self, login_hint: str = "") -> AuthorizationFlow:
        cfg = self._settings.google
        return InstalledAppAuthorizationFlow(
            self.client_config(),
            host=cfg.redirect_host,
            port=cfg.redirect_port,
            timeout_s=cfg.login_timeout_s,
            login_hint=login_hint or cfg.login_hint,
        )

    # --- using credentials ---------------------------------------------

    async def credentials_for(
        self,
        scopes: tuple[str, ...] | list[str] = IDENTITY_SCOPES,
        *,
        account_id: str | None = None,
    ) -> Any:
        """A ready-to-use ``google.oauth2.credentials.Credentials``, refreshed if needed.

        This is what a future Classroom or Calendar adapter calls. It raises
        :class:`ReauthenticationRequired` when only a human can fix it, and
        :class:`GoogleNotConfigured` when the integration was never set up -- both
        catchable, neither fatal.
        """
        bundle = await asyncio.to_thread(self.usable_bundle, tuple(scopes), account_id)
        from jarvis.google.flow import credentials_from_bundle

        return credentials_from_bundle(bundle)

    def usable_bundle(
        self, scopes: tuple[str, ...] = IDENTITY_SCOPES, account_id: str | None = None
    ) -> TokenBundle:
        """Load, check, and refresh if necessary. Synchronous; blocking on refresh."""
        if not self.enabled:
            raise GoogleAuthError("Google integration is disabled.")
        self.client_config()  # raises GoogleNotConfigured with the setup instructions

        target = self._resolve_account_id(account_id)
        if target is None:
            raise ReauthenticationRequired(
                "no Google account is connected.", remediation="Run `jarvis google login`."
            )
        bundle = self._tokens.load(target)
        if bundle is None:
            raise ReauthenticationRequired(
                "no stored credential for that Google account.",
                remediation="Run `jarvis google login`.",
            )
        self._remember_secrets(bundle)

        if scopes and not bundle.covers(tuple(scopes)):
            missing = sorted(set(scopes) - set(bundle.scopes))
            raise ScopesMissing(
                "the connected account has not granted the access this needs "
                f"({len(missing)} scope(s) missing).",
                missing=tuple(missing),
                remediation="Run `jarvis google login` to grant them.",
            )

        margin = self._settings.google.refresh_margin_s
        if not bundle.is_expired(margin_s=margin, now=self._now()):
            return bundle
        return self._refresh(bundle)

    def _refresh(self, bundle: TokenBundle) -> TokenBundle:
        try:
            refreshed = self._refresher.refresh(bundle)
        except ReauthenticationRequired as exc:
            # Dead grant. Record it so status() reports REAUTH_REQUIRED immediately and
            # nothing tries again until a human signs in -- unless this run may not write
            # account state, in which case the failure is only raised (and logged below).
            if self._accounts is not None and not self._run_scoped:
                self._accounts.mark_error(bundle.account_id, redact(exc.message))
            raise
        except GoogleAuthError as exc:
            # Transient (offline, 5xx). Do not poison the account record; the next call
            # can try again.
            log.warning("Google token refresh failed: %s", redact(exc.message))
            raise

        merged = TokenBundle(
            account_id=bundle.account_id,
            refresh_token=refreshed.refresh_token or bundle.refresh_token,
            access_token=refreshed.access_token,
            token_uri=refreshed.token_uri or bundle.token_uri,
            client_id=refreshed.client_id or bundle.client_id,
            client_secret=refreshed.client_secret or bundle.client_secret,
            scopes=refreshed.scopes or bundle.scopes,
            expiry=refreshed.expiry,
            id_token=refreshed.id_token or bundle.id_token,
        )
        self._remember_secrets(merged)
        # In run-scoped mode `self._tokens` is a `RunScopedTokenStore`: this save goes to
        # process memory only, and the account row (an UPDATE) is left alone.
        self._tokens.save(merged)
        if self._accounts is not None and not self._run_scoped:
            self._accounts.mark_refreshed(merged.account_id)
        log.info(
            "refreshed the Google access token for %s%s",
            merged.account_id,
            " (in memory only; nothing persisted)" if self._run_scoped else "",
        )
        return merged

    @property
    def run_scoped_tokens(self) -> bool:
        """Whether refreshed tokens are kept in memory only for this process (Phase 15)."""
        return self._run_scoped

    # --- signing out ----------------------------------------------------

    async def logout(self, account_id: str | None = None, *, revoke: bool = True) -> bool:
        return await asyncio.to_thread(self.logout_blocking, account_id, revoke)

    def logout_blocking(self, account_id: str | None = None, revoke: bool = True) -> bool:
        """Revoke remotely, then delete locally.

        Touches only Google state: the token file for this account and its row in
        ``google_accounts``. Conversation history, memories and audit records are not
        involved. Deleting locally happens even if revocation fails, because a user who
        said "log out" while offline should still be logged out.
        """
        if self._run_scoped:
            # Refused before the remote revocation, not just at the local delete: revoking
            # is itself a change to the stored grant (Phase 15, google.persist_refreshed_tokens).
            raise GoogleAuthError(
                "signing out is not available while refreshed tokens are kept in memory "
                "only (google.persist_refreshed_tokens = false)."
            )
        target = self._resolve_account_id(account_id)
        if target is None:
            return False

        bundle: TokenBundle | None = None
        try:
            bundle = self._tokens.load(target)
        except TokenStoreError:
            log.warning("the stored credential could not be read; removing it anyway")

        if revoke and bundle is not None:
            try:
                self._refresher.revoke(bundle)
            except Exception as exc:
                log.warning("remote revocation failed: %s", redact(exc))

        if bundle is not None:
            for secret in bundle.secret_values():
                SECRET_FILTER.forget(secret)

        removed_token = self._tokens.delete(target)
        removed_record = self._accounts.remove(target) if self._accounts else False
        if removed_token or removed_record:
            log.info("disconnected Google account %s", target)
        return removed_token or removed_record

    # --- housekeeping ---------------------------------------------------

    @staticmethod
    def _remember_secrets(bundle: TokenBundle) -> None:
        """Teach the log filter the exact strings that must never be printed."""
        for secret in bundle.secret_values():
            SECRET_FILTER.add_secret(secret)


def _read_client_secrets(path: Path) -> dict[str, Any]:
    """Load and shape-check a ``client_secret_*.json`` from the Cloud console."""
    if not path.exists():
        raise GoogleNotConfigured(
            f"the Google OAuth client file {path} does not exist.",
            remediation=(
                "Download it from the Google Cloud console (APIs & Services > "
                "Credentials > your Desktop app client > Download JSON), or unset "
                "google.client_secrets_file and use the environment variables."
            ),
        )
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as exc:
        raise GoogleAuthError(
            f"the Google OAuth client file {path.name} could not be read "
            f"({type(exc).__name__}).",
            remediation="Re-download it from the Google Cloud console.",
        ) from None

    if not isinstance(data, dict) or not ({"installed", "web"} & set(data)):
        raise GoogleAuthError(
            f"{path.name} is not a Google OAuth client file.",
            remediation="Download the JSON for a client of type 'Desktop app'.",
        )
    if "web" in data and "installed" not in data:
        raise GoogleAuthError(
            f"{path.name} is a 'Web application' OAuth client.",
            remediation=(
                "JARVIS is a desktop application. Create a client of type "
                "'Desktop app' in the Google Cloud console and use that JSON instead."
            ),
        )
    section = data["installed"]
    if not isinstance(section, dict) or not section.get("client_id"):
        raise GoogleAuthError(
            f"{path.name} has no client_id.",
            remediation="Re-download the client JSON from the Google Cloud console.",
        )
    return data
