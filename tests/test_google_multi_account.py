"""Two Google accounts, kept apart.

    .venv\\Scripts\\python.exe -m pytest tests/test_google_multi_account.py -q

The user has a college Workspace account (Classroom, Calendar, Gmail) and a personal
account (Drive). The Cloud project belongs to the personal one, which is *not* a reason
for anything to authenticate as it.

Every failure this file guards is **silent**. Reading the wrong mailbox returns an empty
list, not an error. Authorising Drive with the wrong account stores a working credential
under the wrong role. Carrying one account's scopes onto another's consent screen asks a
user to grant access they never wanted. None of it raises, so all of it is asserted here.
"""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import SecretStr

from jarvis.config.settings import Settings
from jarvis.google.accounts import AccountRepository
from jarvis.google.calendar.scopes import CALENDAR_READONLY_SCOPES
from jarvis.google.classroom.scopes import CLASSROOM_READONLY_SCOPES
from jarvis.google.drive.scopes import DRIVE_READONLY_SCOPES
from jarvis.google.errors import WrongAccount
from jarvis.google.gmail.scopes import GMAIL_READONLY_SCOPES
from jarvis.google.roles import AccountRole, infer_role
from jarvis.google.service import GoogleAuthService
from jarvis.google.tokenstore import InMemoryTokenStore
from jarvis.google.types import IDENTITY_SCOPES, AccountIdentity, TokenBundle
from jarvis.memory.store import MemoryStore

NOW = 1_800_000_000.0

COLLEGE = AccountIdentity(
    account_id="116547635759600272282",
    email="student@college.edu",
    display_name="A Student",
    hosted_domain="college.edu",
)
PERSONAL = AccountIdentity(
    account_id="999888777666555444333",
    email="someone@gmail.com",
    display_name="A Person",
)

COLLEGE_SCOPES = (*IDENTITY_SCOPES, *CLASSROOM_READONLY_SCOPES, *CALENDAR_READONLY_SCOPES)


class ScriptedFlow:
    """Consents as whichever identity it was told to, recording what was requested."""

    def __init__(self) -> None:
        self.requested: list[tuple[str, ...]] = []

    def authorize(self, scopes: tuple[str, ...]) -> TokenBundle:
        self.requested.append(scopes)
        return TokenBundle(
            account_id="",
            refresh_token="refresh-for-this-consent",
            access_token="access-for-this-consent",
            scopes=scopes,
            expiry=NOW + 3600,
        )


class FixedIdentity:
    def __init__(self, identity: AccountIdentity) -> None:
        self.identity = identity

    def identify(self, bundle: TokenBundle) -> AccountIdentity:
        return self.identity


@pytest.fixture()
def configured(settings: Settings) -> Settings:
    settings.google_client_id = "cid.apps.googleusercontent.com"
    settings.google_client_secret = SecretStr("GOCSPX-not-a-real-secret")
    return settings


@pytest.fixture()
def store() -> MemoryStore:
    return MemoryStore(":memory:")


@pytest.fixture()
def tokens() -> InMemoryTokenStore:
    return InMemoryTokenStore()


def service(
    configured: Settings,
    store: MemoryStore,
    tokens: InMemoryTokenStore,
    identity: AccountIdentity,
    flow: ScriptedFlow | None = None,
) -> GoogleAuthService:
    return GoogleAuthService(
        configured,
        store=store,
        token_store=tokens,
        flow=flow or ScriptedFlow(),
        identity_lookup=FixedIdentity(identity),
        clock=lambda: NOW,
    )


def connect_college(
    configured: Settings, store: MemoryStore, tokens: InMemoryTokenStore
) -> None:
    """The starting state: the college account, live with Classroom and Calendar."""
    tokens.save(
        TokenBundle(
            account_id=COLLEGE.account_id,
            refresh_token="college-refresh",
            access_token="college-access",
            scopes=COLLEGE_SCOPES,
            expiry=NOW + 3600,
        )
    )
    AccountRepository(store).upsert(COLLEGE, COLLEGE_SCOPES, role=AccountRole.COLLEGE)


# --- roles -----------------------------------------------------------------


def test_a_workspace_account_is_inferred_as_college() -> None:
    assert infer_role("college.edu") is AccountRole.COLLEGE


def test_an_account_without_a_hosted_domain_is_inferred_as_personal() -> None:
    assert infer_role(None) is AccountRole.PERSONAL
    assert infer_role("") is AccountRole.PERSONAL


def test_an_unknown_role_string_is_ignored_not_guessed() -> None:
    assert AccountRole.coerce("nonsense") is None
    assert AccountRole.coerce("") is None
    assert AccountRole.coerce(None) is None


def test_the_schema_carries_a_role_column(store: MemoryStore) -> None:
    assert store.query("PRAGMA user_version")[0][0] >= 5
    columns = {
        str(row["name"])
        for row in store.query("SELECT name FROM pragma_table_info('google_accounts')")
    }
    assert "role" in columns
    # Adding a column is the moment to re-assert what must never be in this table.
    assert not columns & {"token", "access_token", "refresh_token", "client_secret"}


def test_a_sign_in_without_an_explicit_role_infers_one(
    configured: Settings, store: MemoryStore, tokens: InMemoryTokenStore
) -> None:
    """The same rule the migration used to backfill rows that predate roles: an account
    administered by an organisation is the college one."""
    service(configured, store, tokens, COLLEGE).authenticate_blocking()
    service(configured, store, tokens, PERSONAL).authenticate_blocking()

    repo = AccountRepository(store)
    college = repo.get(COLLEGE.account_id)
    personal = repo.get(PERSONAL.account_id)
    assert college is not None and college.role is AccountRole.COLLEGE
    assert personal is not None and personal.role is AccountRole.PERSONAL


def test_a_role_names_exactly_one_account(store: MemoryStore) -> None:
    repo = AccountRepository(store)
    repo.upsert(COLLEGE, COLLEGE_SCOPES, role=AccountRole.PERSONAL)
    repo.upsert(PERSONAL, IDENTITY_SCOPES, make_default=False)
    repo.set_role(PERSONAL.account_id, AccountRole.PERSONAL)

    rows = store.query("SELECT account_id FROM google_accounts WHERE role = 'personal'")
    assert len(rows) == 1
    assert rows[0]["account_id"] == PERSONAL.account_id


def test_reauthorising_does_not_clear_an_existing_role(store: MemoryStore) -> None:
    """A sign-in that does not mention the role must not silently drop it."""
    repo = AccountRepository(store)
    repo.upsert(COLLEGE, COLLEGE_SCOPES, role=AccountRole.COLLEGE)
    repo.upsert(COLLEGE, (*COLLEGE_SCOPES, *GMAIL_READONLY_SCOPES))
    record = repo.get(COLLEGE.account_id)
    assert record is not None and record.role is AccountRole.COLLEGE


# --- resolution ------------------------------------------------------------


def test_gmail_resolves_to_the_college_account(
    configured: Settings, store: MemoryStore, tokens: InMemoryTokenStore
) -> None:
    connect_college(configured, store, tokens)
    auth = service(configured, store, tokens, COLLEGE)
    assert auth.account_for_role(AccountRole.COLLEGE) == COLLEGE.account_id


def test_drive_refuses_rather_than_using_the_college_account(
    configured: Settings, store: MemoryStore, tokens: InMemoryTokenStore
) -> None:
    """The bug this pins: with only the college account connected, an earlier version
    handed it to Drive as "the only account". Drive would then read an empty college
    Drive and report the user has no files."""
    connect_college(configured, store, tokens)
    auth = service(configured, store, tokens, COLLEGE)
    assert auth.account_for_role(AccountRole.PERSONAL) is None


def test_a_single_unlabelled_account_still_answers_for_any_role(
    configured: Settings, store: MemoryStore, tokens: InMemoryTokenStore
) -> None:
    """Backwards compatibility: one account with no role has nothing to get wrong."""
    tokens.save(
        TokenBundle(account_id=COLLEGE.account_id, refresh_token="r", scopes=COLLEGE_SCOPES)
    )
    AccountRepository(store).upsert(COLLEGE, COLLEGE_SCOPES)
    store.execute("UPDATE google_accounts SET role = NULL")
    auth = service(configured, store, tokens, COLLEGE)
    assert auth.account_for_role(AccountRole.PERSONAL) == COLLEGE.account_id


def test_a_configured_override_wins_over_the_stored_role(
    configured: Settings, store: MemoryStore, tokens: InMemoryTokenStore
) -> None:
    connect_college(configured, store, tokens)
    AccountRepository(store).upsert(PERSONAL, IDENTITY_SCOPES, make_default=False)
    configured.google.roles = {"personal": PERSONAL.account_id}
    auth = service(configured, store, tokens, COLLEGE)
    assert auth.account_for_role(AccountRole.PERSONAL) == PERSONAL.account_id


def test_an_email_address_resolves_to_the_subject_not_stored_as_a_key(
    configured: Settings, store: MemoryStore, tokens: InMemoryTokenStore
) -> None:
    """The account key is the OpenID subject, which survives an email change and cannot
    be spoofed by renaming an alias. An email is only a lookup convenience."""
    connect_college(configured, store, tokens)
    configured.google.roles = {"college": "student@college.edu"}
    auth = service(configured, store, tokens, COLLEGE)
    assert auth.account_for_role(AccountRole.COLLEGE) == COLLEGE.account_id
    assert COLLEGE.account_id != COLLEGE.email


# --- signing in the second account -----------------------------------------


def test_two_accounts_coexist_with_separate_tokens(
    configured: Settings, store: MemoryStore, tokens: InMemoryTokenStore
) -> None:
    connect_college(configured, store, tokens)
    flow = ScriptedFlow()
    auth = service(configured, store, tokens, PERSONAL, flow)
    auth.authenticate_blocking(DRIVE_READONLY_SCOPES, role=AccountRole.PERSONAL)

    assert sorted(tokens.list_accounts()) == sorted(
        [COLLEGE.account_id, PERSONAL.account_id]
    )
    college = tokens.load(COLLEGE.account_id)
    personal = tokens.load(PERSONAL.account_id)
    assert college is not None and personal is not None
    assert college.refresh_token != personal.refresh_token
    assert college.refresh_token == "college-refresh", "the college token was overwritten"


def test_the_second_sign_in_creates_no_duplicate_row(
    configured: Settings, store: MemoryStore, tokens: InMemoryTokenStore
) -> None:
    connect_college(configured, store, tokens)
    auth = service(configured, store, tokens, PERSONAL)
    auth.authenticate_blocking(DRIVE_READONLY_SCOPES, role=AccountRole.PERSONAL)
    auth.authenticate_blocking(DRIVE_READONLY_SCOPES, role=AccountRole.PERSONAL)

    rows = store.query("SELECT account_id, role FROM google_accounts ORDER BY account_id")
    assert len(rows) == 2
    roles = {row["account_id"]: row["role"] for row in rows}
    assert roles[COLLEGE.account_id] == "college"
    assert roles[PERSONAL.account_id] == "personal"


def test_authorising_drive_does_not_touch_the_college_accounts_scopes(
    configured: Settings, store: MemoryStore, tokens: InMemoryTokenStore
) -> None:
    connect_college(configured, store, tokens)
    auth = service(configured, store, tokens, PERSONAL)
    auth.authenticate_blocking(DRIVE_READONLY_SCOPES, role=AccountRole.PERSONAL)

    college = tokens.load(COLLEGE.account_id)
    assert college is not None
    assert college.covers(CLASSROOM_READONLY_SCOPES)
    assert college.covers(CALENDAR_READONLY_SCOPES)
    assert not college.covers(DRIVE_READONLY_SCOPES), "Drive leaked onto the college account"


def test_no_cross_account_scope_contamination_on_the_consent_screen(
    configured: Settings, store: MemoryStore, tokens: InMemoryTokenStore
) -> None:
    """The subtle one. The additive union must carry forward the *personal* account's
    scopes, not whichever account happens to be the default -- otherwise a Drive consent
    screen would ask the personal account to grant Classroom and Calendar access."""
    connect_college(configured, store, tokens)
    flow = ScriptedFlow()
    auth = service(configured, store, tokens, PERSONAL, flow)
    auth.authenticate_blocking(DRIVE_READONLY_SCOPES, role=AccountRole.PERSONAL)

    asked = set(flow.requested[0])
    assert set(DRIVE_READONLY_SCOPES) <= asked
    for scope in (*CLASSROOM_READONLY_SCOPES, *CALENDAR_READONLY_SCOPES):
        assert scope not in asked, f"{scope} was requested from the personal account"


def test_the_second_account_does_not_steal_the_default(
    configured: Settings, store: MemoryStore, tokens: InMemoryTokenStore
) -> None:
    """Classroom and Calendar resolve through the default; a later sign-in moving it
    would silently re-point them at a personal account."""
    connect_college(configured, store, tokens)
    auth = service(configured, store, tokens, PERSONAL)
    auth.authenticate_blocking(DRIVE_READONLY_SCOPES, role=AccountRole.PERSONAL)

    default = AccountRepository(store).default()
    assert default is not None
    assert default.account_id == COLLEGE.account_id


def test_the_workspace_domain_survives_a_second_sign_in(
    configured: Settings, store: MemoryStore, tokens: InMemoryTokenStore
) -> None:
    connect_college(configured, store, tokens)
    auth = service(configured, store, tokens, PERSONAL)
    auth.authenticate_blocking(DRIVE_READONLY_SCOPES, role=AccountRole.PERSONAL)

    repo = AccountRepository(store)
    college = repo.get(COLLEGE.account_id)
    personal = repo.get(PERSONAL.account_id)
    assert college is not None and college.hosted_domain == "college.edu"
    assert personal is not None and personal.hosted_domain is None


# --- signing in as the wrong account ---------------------------------------


def test_signing_in_as_the_wrong_account_is_refused(
    configured: Settings, store: MemoryStore, tokens: InMemoryTokenStore
) -> None:
    """`jarvis drive login`, chooser offers the account used last, user clicks it."""
    connect_college(configured, store, tokens)
    AccountRepository(store).upsert(PERSONAL, IDENTITY_SCOPES, make_default=False)
    AccountRepository(store).set_role(PERSONAL.account_id, AccountRole.PERSONAL)

    # Consent completes as the COLLEGE account while the personal role is bound.
    auth = service(configured, store, tokens, COLLEGE)
    with pytest.raises(WrongAccount) as caught:
        auth.authenticate_blocking(DRIVE_READONLY_SCOPES, role=AccountRole.PERSONAL)

    assert "someone@gmail.com" in str(caught.value)
    assert "student@college.edu" in str(caught.value)


def test_a_refused_sign_in_writes_nothing_at_all(
    configured: Settings, store: MemoryStore, tokens: InMemoryTokenStore
) -> None:
    """A partial write here would be worse than the failure it came from."""
    connect_college(configured, store, tokens)
    AccountRepository(store).upsert(PERSONAL, IDENTITY_SCOPES, make_default=False)
    AccountRepository(store).set_role(PERSONAL.account_id, AccountRole.PERSONAL)
    before = tokens.load(COLLEGE.account_id)
    assert before is not None

    auth = service(configured, store, tokens, COLLEGE)
    with pytest.raises(WrongAccount):
        auth.authenticate_blocking(DRIVE_READONLY_SCOPES, role=AccountRole.PERSONAL)

    after = tokens.load(COLLEGE.account_id)
    assert after is not None
    assert after.scopes == before.scopes, "the college token was modified"
    assert not after.covers(DRIVE_READONLY_SCOPES)
    personal = AccountRepository(store).for_role(AccountRole.PERSONAL)
    assert personal is not None and personal.account_id == PERSONAL.account_id


def test_the_first_sign_in_for_a_role_is_not_refused(
    configured: Settings, store: MemoryStore, tokens: InMemoryTokenStore
) -> None:
    """Nothing to conflict with, so any account may claim an unbound role."""
    connect_college(configured, store, tokens)
    auth = service(configured, store, tokens, PERSONAL)
    identity = auth.authenticate_blocking(
        DRIVE_READONLY_SCOPES, role=AccountRole.PERSONAL
    )
    assert identity.account_id == PERSONAL.account_id


# --- gmail keeps the college account's existing access ---------------------


def test_authorising_gmail_preserves_classroom_and_calendar(
    configured: Settings, store: MemoryStore, tokens: InMemoryTokenStore
) -> None:
    connect_college(configured, store, tokens)
    flow = ScriptedFlow()
    auth = service(configured, store, tokens, COLLEGE, flow)
    auth.authenticate_blocking(GMAIL_READONLY_SCOPES, role=AccountRole.COLLEGE)

    asked = set(flow.requested[0])
    for scope in (*CLASSROOM_READONLY_SCOPES, *CALENDAR_READONLY_SCOPES):
        assert scope in asked, f"{scope} was dropped from the Gmail consent request"
    assert set(GMAIL_READONLY_SCOPES) <= asked

    stored = tokens.load(COLLEGE.account_id)
    assert stored is not None
    assert stored.covers(CLASSROOM_READONLY_SCOPES)
    assert stored.covers(CALENDAR_READONLY_SCOPES)
    assert stored.covers(GMAIL_READONLY_SCOPES)


def test_gmail_authorisation_does_not_reach_the_personal_account(
    configured: Settings, store: MemoryStore, tokens: InMemoryTokenStore
) -> None:
    connect_college(configured, store, tokens)
    repo = AccountRepository(store)
    repo.upsert(PERSONAL, (*IDENTITY_SCOPES, *DRIVE_READONLY_SCOPES), make_default=False)
    repo.set_role(PERSONAL.account_id, AccountRole.PERSONAL)
    tokens.save(
        TokenBundle(
            account_id=PERSONAL.account_id,
            refresh_token="personal-refresh",
            scopes=(*IDENTITY_SCOPES, *DRIVE_READONLY_SCOPES),
            expiry=NOW + 3600,
        )
    )

    flow = ScriptedFlow()
    auth = service(configured, store, tokens, COLLEGE, flow)
    auth.authenticate_blocking(GMAIL_READONLY_SCOPES, role=AccountRole.COLLEGE)

    asked = set(flow.requested[0])
    assert not set(DRIVE_READONLY_SCOPES) & asked, "Drive scopes leaked into a Gmail consent"
    personal = tokens.load(PERSONAL.account_id)
    assert personal is not None
    assert personal.refresh_token == "personal-refresh"
    assert not personal.covers(GMAIL_READONLY_SCOPES)


# --- services pick the account their role names ----------------------------


def test_the_two_services_name_different_roles() -> None:
    from jarvis.google.drive.service import DRIVE_ROLE
    from jarvis.google.gmail.service import GMAIL_ROLE

    assert GMAIL_ROLE is AccountRole.COLLEGE
    assert DRIVE_ROLE is AccountRole.PERSONAL
    assert GMAIL_ROLE is not DRIVE_ROLE


async def test_gmail_and_drive_read_different_accounts(
    configured: Settings, store: MemoryStore, tokens: InMemoryTokenStore
) -> None:
    from jarvis.google.drive.service import DriveService
    from jarvis.google.gmail.service import GmailService

    connect_college(configured, store, tokens)
    repo = AccountRepository(store)
    repo.upsert(PERSONAL, (*IDENTITY_SCOPES, *DRIVE_READONLY_SCOPES), make_default=False)
    repo.set_role(PERSONAL.account_id, AccountRole.PERSONAL)

    auth = service(configured, store, tokens, COLLEGE)
    assert GmailService(auth, configured).account_id() == COLLEGE.account_id
    assert DriveService(auth, configured).account_id() == PERSONAL.account_id


async def test_drive_says_which_account_it_needs_when_none_is_bound(
    configured: Settings, store: MemoryStore, tokens: InMemoryTokenStore
) -> None:
    from jarvis.google.drive.errors import DriveAuthorizationRequired
    from jarvis.google.drive.service import DriveService

    connect_college(configured, store, tokens)
    auth = service(configured, store, tokens, COLLEGE)
    with pytest.raises(DriveAuthorizationRequired) as caught:
        await DriveService(auth, configured).ensure_api()
    message = f"{caught.value.message} {caught.value.remediation}"
    assert "personal" in message
    assert "jarvis drive login" in message


def _unused(value: Any) -> None:  # pragma: no cover
    return None
