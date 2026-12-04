"""Where credentials live: encryption, round trips, corruption, deletion.

Run:  .venv\\Scripts\\python.exe -m pytest tests/test_google_tokenstore.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from jarvis.google.errors import TokenStoreError
from jarvis.google.tokenstore import (
    EncryptedFileTokenStore,
    InMemoryTokenStore,
    dpapi_available,
)
from jarvis.google.types import TokenBundle

_REFRESH = "1//0gAbCdEfGhIjKlMnOpQrStUvWxYz"
_ACCESS = "ya29.a0AfB_byExampleAccessTokenValue"
_SECRET = "GOCSPX-exampleclientsecretvalue"


def _bundle(account_id: str = "1234567890") -> TokenBundle:
    return TokenBundle(
        account_id=account_id,
        refresh_token=_REFRESH,
        access_token=_ACCESS,
        client_id="123-abc.apps.googleusercontent.com",
        client_secret=_SECRET,
        scopes=("openid", "https://www.googleapis.com/auth/userinfo.email"),
        expiry=1_700_000_000.0,
    )


@pytest.fixture
def store(tmp_path: Path) -> EncryptedFileTokenStore:
    return EncryptedFileTokenStore(tmp_path / "google")


# --- round trip -----------------------------------------------------------


def test_save_and_load_round_trips(store: EncryptedFileTokenStore) -> None:
    original = _bundle()
    store.save(original)
    assert store.load("1234567890") == original


def test_loading_an_unknown_account_returns_none(store: EncryptedFileTokenStore) -> None:
    assert store.load("nobody") is None


def test_delete_reports_whether_anything_was_there(store: EncryptedFileTokenStore) -> None:
    store.save(_bundle())
    assert store.delete("1234567890") is True
    assert store.delete("1234567890") is False
    assert store.load("1234567890") is None


def test_accounts_are_listed(store: EncryptedFileTokenStore) -> None:
    store.save(_bundle("aaa"))
    store.save(_bundle("bbb"))
    assert store.list_accounts() == ["aaa", "bbb"]


def test_listing_an_absent_directory_is_empty(tmp_path: Path) -> None:
    assert EncryptedFileTokenStore(tmp_path / "never-created").list_accounts() == []


def test_an_empty_account_id_is_refused(store: EncryptedFileTokenStore) -> None:
    with pytest.raises(TokenStoreError):
        store.save(_bundle("   "))


# --- encryption at rest ------------------------------------------------


@pytest.mark.skipif(not dpapi_available(), reason="DPAPI is a Windows API")
def test_credentials_are_encrypted_on_disk(store: EncryptedFileTokenStore) -> None:
    """The whole point of the store: the file must not contain the secret."""
    store.save(_bundle())
    raw = (store.directory / "1234567890.token").read_bytes()

    assert _REFRESH.encode() not in raw
    assert _ACCESS.encode() not in raw
    assert _SECRET.encode() not in raw
    assert json.loads(raw)["scheme"] == "dpapi"


@pytest.mark.skipif(not dpapi_available(), reason="DPAPI is a Windows API")
def test_a_blob_without_our_entropy_will_not_decrypt(store: EncryptedFileTokenStore) -> None:
    """Another application's DPAPI blob cannot be swapped in."""
    import base64
    import ctypes
    from ctypes import wintypes

    class _Blob(ctypes.Structure):
        _fields_ = [("cbData", wintypes.DWORD), ("pbData", ctypes.POINTER(ctypes.c_char))]

    crypt32 = ctypes.WinDLL("crypt32", use_last_error=True)
    payload = b'{"account_id": "1234567890", "refresh_token": "stolen"}'
    buf = ctypes.create_string_buffer(payload, len(payload))
    blob_in = _Blob(len(payload), ctypes.cast(buf, ctypes.POINTER(ctypes.c_char)))
    blob_out = _Blob()
    # Encrypted with *no* entropy, unlike our store.
    assert crypt32.CryptProtectData(
        ctypes.byref(blob_in), None, None, None, None, 0x1, ctypes.byref(blob_out)
    )
    foreign = ctypes.string_at(blob_out.pbData, blob_out.cbData)

    store.directory.mkdir(parents=True, exist_ok=True)
    (store.directory / "1234567890.token").write_text(
        json.dumps({"scheme": "dpapi", "data": base64.b64encode(foreign).decode()}),
        encoding="utf-8",
    )
    with pytest.raises(TokenStoreError):
        store.load("1234567890")


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX permission check")
def test_posix_files_are_owner_only(store: EncryptedFileTokenStore) -> None:
    store.save(_bundle())
    mode = (store.directory / "1234567890.token").stat().st_mode & 0o777
    assert mode == 0o600


# --- corruption ---------------------------------------------------------


@pytest.mark.parametrize(
    "content",
    [
        "not json at all",
        '{"scheme": "dpapi"}',                       # no data
        '{"scheme": "mystery", "data": "AAAA"}',      # unknown scheme
        '{"scheme": "plain", "data": "!!!not base64"}',
        '{"scheme": "plain", "data": "bm90IGpzb24="}',  # decrypts to "not json"
    ],
)
def test_a_corrupt_token_file_is_a_clean_error(
    store: EncryptedFileTokenStore, content: str
) -> None:
    """Corruption means "sign in again", never a stack trace on startup."""
    store.directory.mkdir(parents=True, exist_ok=True)
    (store.directory / "1234567890.token").write_text(content, encoding="utf-8")

    with pytest.raises(TokenStoreError) as caught:
        store.load("1234567890")
    assert caught.value.remediation
    assert "logout" in str(caught.value)


def test_an_unwritable_directory_fails_cleanly(tmp_path: Path, monkeypatch) -> None:
    store = EncryptedFileTokenStore(tmp_path / "google")

    def _boom(*args: object, **kwargs: object) -> None:
        raise OSError(13, "permission denied")

    monkeypatch.setattr("jarvis.google.tokenstore.tempfile.mkstemp", _boom)
    with pytest.raises(TokenStoreError) as caught:
        store.save(_bundle())
    assert caught.value.remediation


def test_an_interrupted_save_leaves_no_partial_file(
    store: EncryptedFileTokenStore, monkeypatch
) -> None:
    real_replace = Path.replace

    def _fail_replace(self: Path, target: object) -> None:
        raise OSError(5, "io error")

    monkeypatch.setattr(Path, "replace", _fail_replace)
    with pytest.raises(TokenStoreError):
        store.save(_bundle())
    monkeypatch.setattr(Path, "replace", real_replace)

    assert list(store.directory.glob("*.part")) == []
    assert store.load("1234567890") is None


# --- the test double ---------------------------------------------------


def test_in_memory_store_satisfies_the_same_contract() -> None:
    store = InMemoryTokenStore()
    bundle = _bundle()
    assert store.load("1234567890") is None
    store.save(bundle)
    assert store.load("1234567890") == bundle
    assert store.list_accounts() == ["1234567890"]
    assert store.delete("1234567890") is True
    assert store.delete("1234567890") is False
