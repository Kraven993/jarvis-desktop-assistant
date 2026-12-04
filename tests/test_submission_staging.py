"""§2 / §3 / §21.C: personal Drive staging -- the right account, the right files.

    .venv\\Scripts\\python.exe -m pytest tests/test_submission_staging.py -q

Two guarantees, tested independently because either could be wrong on its own:

* **the account.** Staging resolves the ``personal`` role and never falls back. A
  college account that happens to be authenticated is refused; an unbound role is
  refused; an ambiguous state is refused. Uploading coursework to the wrong Drive is a
  silent failure, so the answer to "which account?" is never a guess.
* **the files.** Only artifacts inside the filesystem sandbox, and never a credential,
  a token store, a browser profile or a private key -- checked independently of the
  sandbox, because a scope and a path check should not share a single point of failure.

No network: the Drive API is a fake, so nothing here contacts Google.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from jarvis.config.settings import Settings
from jarvis.google.drive.staging import (
    MAX_ARTIFACT_BYTES,
    STAGING_ROLE,
    DriveStagingService,
    StagingRefused,
    refusal_reason,
)
from jarvis.google.drive.staging_scopes import (
    DRIVE_STAGING_SCOPES,
    assert_staging_only,
)
from jarvis.google.roles import AccountRole


class FakeStagingApi:
    """A Drive that lives in a dict. Records everything it was asked to do."""

    def __init__(self) -> None:
        self.folders: dict[tuple[str, str | None], str] = {}
        self.files: dict[str, dict[str, Any]] = {}
        self.deleted: list[str] = []
        self._next = 0

    def _id(self, prefix: str) -> str:
        self._next += 1
        return f"{prefix}-{self._next}"

    def find_folder(self, *, name: str, parent_id: str | None) -> dict[str, Any] | None:
        found = self.folders.get((name, parent_id))
        return {"id": found, "name": name} if found else None

    def create_folder(self, *, name: str, parent_id: str | None) -> dict[str, Any]:
        new_id = self._id("folder")
        self.folders[(name, parent_id)] = new_id
        return {"id": new_id, "name": name}

    def upload_file(
        self, *, name: str, parent_id: str, data: bytes, mime_type: str
    ) -> dict[str, Any]:
        new_id = self._id("file")
        self.files[new_id] = {
            "id": new_id, "name": name, "size": str(len(data)),
            "mimeType": mime_type, "parents": [parent_id], "_data": data,
        }
        return dict(self.files[new_id])

    def get_file(self, *, file_id: str) -> dict[str, Any]:
        from jarvis.google.drive.errors import DriveNotFound

        if file_id not in self.files:
            raise DriveNotFound(f"no such file {file_id}")
        return dict(self.files[file_id])

    def delete_file(self, *, file_id: str) -> None:
        self.deleted.append(file_id)
        self.files.pop(file_id, None)


class FakeAuth:
    """Just the account-role resolution the staging service uses."""

    def __init__(self, *, personal: str | None = "me@gmail.com") -> None:
        self._personal = personal
        self.asked: list[AccountRole] = []

    def account_for_role(self, role: AccountRole) -> str | None:
        self.asked.append(role)
        return self._personal if role is AccountRole.PERSONAL else "student@college.edu"

    def status(self, account_id: str | None = None) -> Any:
        class _S:
            scopes = DRIVE_STAGING_SCOPES
            identity = None

        return _S()


@pytest.fixture
def space(settings: Settings, tmp_path: Path) -> Path:
    root = tmp_path / "space"
    (root / "wd").mkdir(parents=True)
    (root / "wd" / "fib.py").write_text("def fib(n):\n    return n\n")
    settings.filesystem.roots = {"space": root}
    settings.filesystem.include_project_root = False
    return root


def _service(settings: Settings, auth: FakeAuth | None = None) -> DriveStagingService:
    return DriveStagingService(
        auth or FakeAuth(), settings, api=FakeStagingApi()  # type: ignore[arg-type]
    )


# --- §3: the account, and only that account ------------------------


def test_staging_resolves_the_personal_role() -> None:
    assert STAGING_ROLE is AccountRole.PERSONAL


def test_it_asks_for_the_personal_role_and_nothing_else(settings: Settings) -> None:
    auth = FakeAuth()
    service = _service(settings, auth)
    assert service.resolve_account() == "me@gmail.com"
    assert set(auth.asked) == {AccountRole.PERSONAL}


def test_an_unbound_personal_role_blocks_rather_than_falling_back(
    settings: Settings,
) -> None:
    service = _service(settings, FakeAuth(personal=None))
    with pytest.raises(StagingRefused) as caught:
        service.resolve_account()
    message = str(caught.value)
    assert "never falls back" in message
    # and it does not quietly use the college account that *is* connected
    assert "student@college.edu" not in message


def test_the_college_account_is_refused_for_staging(settings: Settings) -> None:
    service = _service(settings)
    with pytest.raises(StagingRefused) as caught:
        service.assert_personal_account("student@college.edu")
    assert "college" in str(caught.value)


def test_an_account_change_invalidates_the_operation(settings: Settings) -> None:
    """The role moved between resolving and using it. Refuse, do not adapt."""
    auth = FakeAuth()
    service = _service(settings, auth)
    account = service.resolve_account()
    auth._personal = "someone.else@gmail.com"
    with pytest.raises(StagingRefused):
        service.assert_personal_account(account)


def test_missing_role_blocks_the_assertion_too(settings: Settings) -> None:
    service = _service(settings, FakeAuth(personal=None))
    with pytest.raises(StagingRefused):
        service.assert_personal_account("anyone@gmail.com")


async def test_no_upload_happens_without_the_personal_role(
    settings: Settings, space: Path
) -> None:
    api = FakeStagingApi()
    service = DriveStagingService(
        FakeAuth(personal=None), settings, api=api  # type: ignore[arg-type]
    )
    with pytest.raises(StagingRefused):
        await service.ensure_folder("classroom:w1:c1")
    assert api.files == {} and api.folders == {}


# --- §2: only approved artifacts, only inside the sandbox ----------


async def test_an_approved_artifact_is_uploaded_and_verifies(
    settings: Settings, space: Path
) -> None:
    service = _service(settings)
    staged = await service.stage_artifact("space/wd/fib.py", assignment_key="classroom:w1:c1")
    assert staged.name == "fib.py"
    assert staged.size_bytes == len((space / "wd" / "fib.py").read_bytes())
    ok, note = await service.verify_staged(staged)
    assert ok, note


async def test_the_staging_folder_tree_is_jarvis_owned(
    settings: Settings, space: Path
) -> None:
    api = FakeStagingApi()
    service = DriveStagingService(FakeAuth(), settings, api=api)  # type: ignore[arg-type]
    await service.ensure_folder("classroom:w1:c1")
    names = {name for name, _parent in api.folders}
    assert "JARVIS" in names and "Assignments" in names


async def test_a_file_outside_the_sandbox_is_refused(
    settings: Settings, space: Path, tmp_path: Path
) -> None:
    outside = tmp_path / "secret.txt"
    outside.write_text("not yours")
    service = _service(settings)
    for path in ("../secret.txt", str(outside)):
        with pytest.raises(StagingRefused):
            await service.stage_artifact(path, assignment_key="k")


@pytest.mark.parametrize(
    "path",
    [
        "space/.env",
        "space/wd/.env.local",
        "space/credentials.json",
        "space/token.json",
        "space/client_secret.json",
        "space/id_rsa",
        "space/wd/server.pem",
        "space/wd/cert.p12",
        "space/.ssh/known_hosts",
        "home/.jarvis/google/token.json",
        "home/.jarvis/browser/Default/Cookies",
        "space/browser_profile/Cookies",
    ],
)
def test_credentials_and_profiles_are_never_uploaded(path: str) -> None:
    """Checked independently of the sandbox: two locks, not one."""
    assert refusal_reason(path) is not None


def test_ordinary_coursework_is_not_refused() -> None:
    for path in ("space/wd/fib.py", "documents/essay.md", "space/wd/test_fib.py"):
        assert refusal_reason(path) is None


async def test_a_refused_name_is_rejected_before_any_upload(
    settings: Settings, space: Path
) -> None:
    (space / ".env").write_text("GEMINI_API_KEY=live")
    api = FakeStagingApi()
    service = DriveStagingService(FakeAuth(), settings, api=api)  # type: ignore[arg-type]
    with pytest.raises(StagingRefused) as caught:
        await service.stage_artifact("space/.env", assignment_key="k")
    assert "never uploaded" in str(caught.value)
    assert api.files == {}


async def test_an_oversized_artifact_is_refused(settings: Settings, space: Path) -> None:
    big = space / "wd" / "big.bin"
    big.write_bytes(b"x" * (MAX_ARTIFACT_BYTES + 1))
    service = _service(settings)
    with pytest.raises(StagingRefused) as caught:
        await service.stage_artifact("space/wd/big.bin", assignment_key="k")
    assert "limit" in str(caught.value)


async def test_a_directory_is_not_an_artifact(settings: Settings, space: Path) -> None:
    service = _service(settings)
    with pytest.raises(StagingRefused):
        await service.stage_artifact("space/wd", assignment_key="k")


async def test_verification_notices_a_truncated_upload(
    settings: Settings, space: Path
) -> None:
    api = FakeStagingApi()
    service = DriveStagingService(FakeAuth(), settings, api=api)  # type: ignore[arg-type]
    staged = await service.stage_artifact("space/wd/fib.py", assignment_key="k")
    api.files[staged.file_id]["size"] = "3"  # the remote copy is not what was sent
    ok, note = await service.verify_staged(staged)
    assert not ok and "bytes" in note


async def test_verification_notices_a_missing_upload(
    settings: Settings, space: Path
) -> None:
    api = FakeStagingApi()
    service = DriveStagingService(FakeAuth(), settings, api=api)  # type: ignore[arg-type]
    staged = await service.stage_artifact("space/wd/fib.py", assignment_key="k")
    api.files.clear()
    ok, note = await service.verify_staged(staged)
    assert not ok and "read back" in note


# --- the scope is the narrowest write Google offers ----------------


def test_the_staging_scope_is_app_created_files_only() -> None:
    assert DRIVE_STAGING_SCOPES == ("https://www.googleapis.com/auth/drive.file",)
    assert_staging_only()  # the import-time assertion, run explicitly


@pytest.mark.parametrize(
    "scope",
    [
        "https://www.googleapis.com/auth/drive",
        "https://www.googleapis.com/auth/drive.readonly",
        "https://www.googleapis.com/auth/drive.metadata",
        "https://www.googleapis.com/auth/gmail.send",
        "https://www.googleapis.com/auth/classroom.coursework.me",
    ],
)
def test_a_wider_scope_is_refused(scope: str) -> None:
    with pytest.raises(ValueError):
        assert_staging_only((scope,))


def test_the_read_only_drive_scopes_are_untouched() -> None:
    """Phase 7D added a grant; it did not widen the existing one."""
    from jarvis.google.drive.scopes import DRIVE_READONLY_SCOPES, assert_read_only

    assert DRIVE_READONLY_SCOPES == (
        "https://www.googleapis.com/auth/drive.metadata.readonly",
    )
    assert_read_only()
    with pytest.raises(ValueError):
        assert_read_only(DRIVE_STAGING_SCOPES)  # the write scope is not a read scope


def test_the_staging_api_has_no_sharing_or_permission_surface() -> None:
    import io
    import tokenize
    from pathlib import Path as _P

    import jarvis.google.drive.staging_api as module

    src = _P(module.__file__).read_text(encoding="utf-8")
    code: list[str] = []
    for tok in tokenize.generate_tokens(io.StringIO(src).readline):
        if tok.type not in (tokenize.COMMENT, tokenize.STRING):
            code.append(tok.string)
    joined = " ".join(code).lower()
    for forbidden in (
        "permissions", "sharing", "shareable", "anyonewithlink", "transferownership",
        ".copy(", ".export(", "emptytrash", ".revisions(", ".drives(",
    ):
        assert forbidden not in joined, forbidden
