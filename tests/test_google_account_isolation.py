"""Classroom and Calendar must not guess which Google account to read.

    .venv\\Scripts\\python.exe -m pytest tests/test_google_account_isolation.py -q

Gmail, Drive and Drive staging have always resolved through ``account_for_role``, which
refuses when the answer is ambiguous. Classroom and Calendar did not: they called
``credentials_for(SCOPES)`` with no account, which falls back to the configured default,
then the default-flagged row, then **the first stored account**.

Why that matters more than it sounds: reading the wrong Google account does not raise.
It returns an empty course list or somebody else's day, and the answer looks exactly
like a correct one. With a college and a personal account both connected -- the
configuration JARVIS is designed for -- "what is due this week?" could silently read the
personal account and answer "nothing".

These tests cover both services across the three account shapes, and they assert
behaviour (what the service does) rather than which helper it calls.
"""

from __future__ import annotations

import pytest
from pydantic import SecretStr

from jarvis.config.settings import Settings
from jarvis.google.accounts import AccountRepository
from jarvis.google.calendar.errors import CalendarAuthorizationRequired
from jarvis.google.calendar.service import CALENDAR_ROLE, CalendarService
from jarvis.google.classroom.errors import ClassroomAuthorizationRequired
from jarvis.google.classroom.service import CLASSROOM_ROLE, ClassroomService
from jarvis.google.roles import AccountRole
from jarvis.google.service import GoogleAuthService
from jarvis.google.tokenstore import InMemoryTokenStore
from jarvis.google.types import AccountIdentity, TokenBundle
from jarvis.memory.store import MemoryStore

WIDE_SCOPES = (
    "openid",
    "https://www.googleapis.com/auth/userinfo.email",
    "https://www.googleapis.com/auth/classroom.courses.readonly",
    "https://www.googleapis.com/auth/classroom.coursework.me.readonly",
    "https://www.googleapis.com/auth/classroom.student-submissions.me.readonly",
    "https://www.googleapis.com/auth/calendar.readonly",
    "https://www.googleapis.com/auth/calendar.events.readonly",
)


@pytest.fixture
def configured(settings: Settings) -> Settings:
    settings.google_client_id = "cid.apps.googleusercontent.com"
    settings.google_client_secret = SecretStr("GOCSPX-test")
    return settings


class _Identity:
    def identify(self, bundle: TokenBundle) -> AccountIdentity:
        return AccountIdentity(account_id=bundle.account_id, email=f"{bundle.account_id}@x")


def _auth(settings: Settings, accounts: list[tuple[str, AccountRole | None]]):
    """An auth service holding exactly these accounts, signed in the way sign-in does.

    ``authenticate`` always writes an account row alongside the token, so a test that
    saved only a bundle would be modelling a state production never reaches.
    """
    tokens = InMemoryTokenStore()
    store = MemoryStore(":memory:")
    repository = AccountRepository(store)
    for account_id, role in accounts:
        tokens.save(
            TokenBundle(
                account_id=account_id,
                refresh_token="1//refresh",
                access_token="ya29.access",
                scopes=WIDE_SCOPES,
                expiry=4102444800.0,  # far future, so nothing tries to refresh
            )
        )
        repository.upsert(
            AccountIdentity(account_id=account_id, email=f"{account_id}@x"),
            WIDE_SCOPES,
            role=role,
        )
    return GoogleAuthService(
        settings, store=store, token_store=tokens, identity_lookup=_Identity()
    )


def _services(settings: Settings, accounts: list[tuple[str, AccountRole | None]]):
    auth = _auth(settings, accounts)
    return ClassroomService(auth, settings), CalendarService(auth, settings)


# --- one account ----------------------------------------------------------


def test_a_single_unlabelled_account_answers_for_both_services(
    configured: Settings,
) -> None:
    """An install that predates roles keeps working: there is nothing to get wrong."""
    classroom, calendar = _services(configured, [("only", None)])
    assert classroom.account_id() == "only"
    assert calendar.account_id() == "only"


def test_a_single_college_account_answers_for_both_services(configured: Settings) -> None:
    classroom, calendar = _services(configured, [("college", AccountRole.COLLEGE)])
    assert classroom.account_id() == "college"
    assert calendar.account_id() == "college"


def test_a_single_personal_account_answers_for_neither(configured: Settings) -> None:
    """A mismatch, not an ambiguity. Asking for coursework when only the personal
    account is connected has a correct answer: "you have not connected it"."""
    classroom, calendar = _services(configured, [("personal", AccountRole.PERSONAL)])
    assert classroom.account_id() is None
    assert calendar.account_id() is None


# --- no accounts ----------------------------------------------------------


@pytest.mark.parametrize("service_index, error", [(0, ClassroomAuthorizationRequired),
                                                  (1, CalendarAuthorizationRequired)])
async def test_no_account_fails_with_a_sign_in_instruction(
    configured: Settings, service_index: int, error: type[Exception]
) -> None:
    service = _services(configured, [])[service_index]
    assert service.account_id() is None
    with pytest.raises(error) as caught:
        await service.ensure_api()
    assert "no Google account is connected" in caught.value.message
    assert "login" in (caught.value.remediation or "")


# --- two accounts: the case that used to pick one silently ----------------


@pytest.mark.parametrize("service_index", [0, 1])
def test_two_unlabelled_accounts_resolve_to_nothing(
    configured: Settings, service_index: int
) -> None:
    """The headline regression. Before this fix the first stored account won."""
    service = _services(configured, [("first", None), ("second", None)])[service_index]
    assert service.account_id() is None


@pytest.mark.parametrize("service_index, error", [(0, ClassroomAuthorizationRequired),
                                                  (1, CalendarAuthorizationRequired)])
async def test_two_unlabelled_accounts_refuse_deterministically(
    configured: Settings, service_index: int, error: type[Exception]
) -> None:
    """Fail-closed, and the message says what to do rather than inventing an answer."""
    service = _services(configured, [("first", None), ("second", None)])[service_index]
    with pytest.raises(error) as caught:
        await service.ensure_api()
    assert "none is marked as the college account" in caught.value.message
    assert "role college" in (caught.value.remediation or "")

    # Deterministic: the same inputs give the same refusal, not a coin flip.
    with pytest.raises(error) as again:
        await service.ensure_api()
    assert again.value.message == caught.value.message


@pytest.mark.parametrize("service_index", [0, 1])
def test_the_default_flag_does_not_decide_which_account_is_read(
    configured: Settings, service_index: int
) -> None:
    """`is_default` is a Phase 3A convenience for the CLI. It is not a role, and it must
    not stand in for one -- resolving through it is precisely what was wrong.

    `upsert` marks each new account default, so "other" holds the flag here. Neither it
    nor the personal account may answer for the college role.
    """
    service = _services(
        configured, [("personal", AccountRole.PERSONAL), ("other", None)]
    )[service_index]
    assert service.account_id() is None


@pytest.mark.parametrize("service_index", [0, 1])
def test_the_college_account_is_chosen_out_of_several(
    configured: Settings, service_index: int
) -> None:
    """Labelling resolves it -- the fix refuses to guess, it does not refuse to work."""
    service = _services(
        configured,
        [("personal", AccountRole.PERSONAL), ("college", AccountRole.COLLEGE),
         ("spare", None)],
    )[service_index]
    assert service.account_id() == "college"


@pytest.mark.parametrize("service_index", [0, 1])
def test_a_configured_role_override_wins(configured: Settings, service_index: int) -> None:
    """The settings override is the documented escape hatch and still works."""
    configured.google.roles = {"college": "chosen"}
    service = _services(configured, [("chosen", None), ("other", None)])[service_index]
    assert service.account_id() == "chosen"


# --- both services agree about which role they need -----------------------


def test_classroom_and_calendar_both_read_the_college_account() -> None:
    """Coursework and the timetable are institutional. Stated once, asserted here so a
    later change to one does not quietly desynchronise them."""
    assert CLASSROOM_ROLE is AccountRole.COLLEGE
    assert CALENDAR_ROLE is AccountRole.COLLEGE


def test_every_google_service_resolves_through_the_strict_role_helper() -> None:
    """No service may reintroduce a private resolver or call the defaulting one.

    `_resolve_account_id` is still correct for the operations that genuinely act on
    "whatever account you mean" -- listing scopes, logging out -- but no data-reading
    service may use it.
    """
    import ast
    import inspect

    from jarvis.google.calendar import service as calendar_module
    from jarvis.google.classroom import service as classroom_module
    from jarvis.google.drive import service as drive_module
    from jarvis.google.gmail import service as gmail_module

    for module in (classroom_module, calendar_module, drive_module, gmail_module):
        tree = ast.parse(inspect.getsource(module))
        calls = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in {"credentials_for", "_resolve_account_id"}
        ]
        assert calls, f"{module.__name__} requests no credentials at all"
        for node in calls:
            assert node.func.attr != "_resolve_account_id", (
                f"{module.__name__} uses the defaulting resolver"
            )
            named = {keyword.arg for keyword in node.keywords}
            assert "account_id" in named, (
                f"{module.__name__} requests credentials without naming an account"
            )
