"""Where Google credentials live.

A refresh token is a long-lived key to somebody's Google account. It gets exactly one
storage decision, and this is it.

**Not SQLite.** ``jarvis.db`` holds conversation history and is read by ``jarvis
memory``, mirrored into ``audit.jsonl``, and the obvious thing to copy when backing up.
A credential in there would be a credential in every one of those places. The database
keeps only non-secret account metadata (see :mod:`jarvis.google.accounts`).

**Encrypted at rest on Windows, via DPAPI.** ``CryptProtectData`` encrypts against the
signed-in Windows user, so the file on disk is useless to another account on the same
machine and useless on any other machine. It is reached through stdlib ``ctypes``, so
it costs no dependency at all.

Windows Credential Manager (through ``keyring``) was the other candidate and lost on
two counts: it drags in ``keyring`` plus ``pywin32-ctypes`` and their transitive
dependencies, and a credential blob there is capped at 2560 bytes. A Google token
payload -- refresh token, access token, client id and secret, scope list -- runs to
roughly a kilobyte, which is close enough to that ceiling to be a failure waiting for a
longer scope list.

On POSIX there is no equivalent that needs no dependency and no user-supplied
passphrase, so the payload is written in the clear with mode ``0600`` and the scheme
recorded in the file. That is a genuine and documented downgrade; Windows is the target
platform here.

One file per account (``<account_id>.token``), under ``~/.jarvis/google/`` -- outside
the repository, and outside anything ``.gitignore`` has to be trusted to catch.
"""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, ClassVar, Protocol

from jarvis.google.errors import TokenStoreError
from jarvis.google.redact import redact
from jarvis.google.types import TokenBundle

log = logging.getLogger("jarvis.google.tokenstore")

_SUFFIX = ".token"

#: Mixed into the DPAPI key so a blob from another application cannot be dropped in
#: here and decrypted, and vice versa.
_ENTROPY = b"jarvis.google.tokenstore.v1"


class TokenStore(Protocol):
    """Somewhere credentials can be kept. Injectable, so tests never touch a keystore."""

    def save(self, bundle: TokenBundle) -> None: ...

    def load(self, account_id: str) -> TokenBundle | None: ...

    def delete(self, account_id: str) -> bool: ...

    def list_accounts(self) -> list[str]: ...


# --- serialisation ---------------------------------------------------------


def _to_payload(bundle: TokenBundle) -> bytes:
    return json.dumps(
        {
            "account_id": bundle.account_id,
            "refresh_token": bundle.refresh_token,
            "access_token": bundle.access_token,
            "token_uri": bundle.token_uri,
            "client_id": bundle.client_id,
            "client_secret": bundle.client_secret,
            "scopes": list(bundle.scopes),
            "expiry": bundle.expiry,
            "id_token": bundle.id_token,
        }
    ).encode("utf-8")


def _from_payload(raw: bytes, account_id: str) -> TokenBundle:
    data: Any = json.loads(raw.decode("utf-8"))
    if not isinstance(data, dict):
        raise ValueError("token payload is not an object")
    return TokenBundle(
        account_id=str(data.get("account_id") or account_id),
        refresh_token=data.get("refresh_token"),
        access_token=data.get("access_token"),
        token_uri=str(data.get("token_uri") or "https://oauth2.googleapis.com/token"),
        client_id=data.get("client_id"),
        client_secret=data.get("client_secret"),
        scopes=tuple(str(s) for s in (data.get("scopes") or [])),
        expiry=float(data["expiry"]) if data.get("expiry") is not None else None,
        id_token=data.get("id_token"),
    )


# --- Windows DPAPI ---------------------------------------------------------


def dpapi_available() -> bool:
    return sys.platform == "win32"


def _dpapi_call(func_name: str, data: bytes) -> bytes:
    """Run CryptProtectData / CryptUnprotectData over ``data``."""
    import ctypes
    from ctypes import wintypes

    class _Blob(ctypes.Structure):
        _fields_ = [
            ("cbData", wintypes.DWORD),
            ("pbData", ctypes.POINTER(ctypes.c_char)),
        ]

    def _blob(payload: bytes) -> tuple[_Blob, Any]:
        buffer = ctypes.create_string_buffer(payload, len(payload))
        return _Blob(len(payload), ctypes.cast(buffer, ctypes.POINTER(ctypes.c_char))), buffer

    crypt32 = ctypes.WinDLL("crypt32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

    blob_in, _keep_in = _blob(data)
    entropy, _keep_entropy = _blob(_ENTROPY)
    blob_out = _Blob()

    func = getattr(crypt32, func_name)
    # CRYPTPROTECT_UI_FORBIDDEN: never pop a Windows dialog. A desktop agent that
    # blocks on an invisible prompt is worse than one that reports a clean failure.
    ok = func(
        ctypes.byref(blob_in),
        None,
        ctypes.byref(entropy),
        None,
        None,
        0x1,
        ctypes.byref(blob_out),
    )
    if not ok:
        raise OSError(ctypes.get_last_error(), f"{func_name} failed")
    try:
        return ctypes.string_at(blob_out.pbData, blob_out.cbData)
    finally:
        kernel32.LocalFree(blob_out.pbData)


def _encrypt(data: bytes) -> tuple[str, bytes]:
    """Return ``(scheme, ciphertext)``."""
    if dpapi_available():
        try:
            return "dpapi", _dpapi_call("CryptProtectData", data)
        except Exception as exc:
            log.warning("DPAPI unavailable (%s); storing the token unencrypted", redact(exc))
    return "plain", data


def _decrypt(scheme: str, data: bytes) -> bytes:
    if scheme == "dpapi":
        return _dpapi_call("CryptUnprotectData", data)
    if scheme == "plain":
        return data
    raise ValueError(f"unknown token encryption scheme {scheme!r}")


# --- the store -------------------------------------------------------------


class EncryptedFileTokenStore:
    """One encrypted file per account, under a directory outside the repository."""

    def __init__(self, directory: Path) -> None:
        self._dir = Path(directory)

    @property
    def directory(self) -> Path:
        return self._dir

    def _path(self, account_id: str) -> Path:
        if not account_id.strip():
            raise TokenStoreError("an account id is required to store a credential.")
        safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in account_id)
        if safe != account_id:
            # Two different ids must never sanitise to the same filename and clobber
            # each other's credential. A Google `sub` is always digits so this does not
            # fire in practice, but silent overwriting is not a failure mode to leave open.
            digest = hashlib.blake2b(account_id.encode("utf-8"), digest_size=4).hexdigest()
            safe = f"{safe[:40]}-{digest}"
        return self._dir / f"{safe}{_SUFFIX}"

    def save(self, bundle: TokenBundle) -> None:
        scheme, payload = _encrypt(_to_payload(bundle))
        envelope = json.dumps(
            {"scheme": scheme, "data": base64.b64encode(payload).decode("ascii")}
        ).encode("utf-8")

        path = self._path(bundle.account_id)
        try:
            self._dir.mkdir(parents=True, exist_ok=True)
            _restrict(self._dir, directory=True)
            # Write beside the target and rename: an interrupted save must not leave a
            # half-written credential that then fails to parse on the next start.
            handle, tmp_name = tempfile.mkstemp(dir=str(self._dir), suffix=".part")
            tmp = Path(tmp_name)
            try:
                with os.fdopen(handle, "wb") as fh:
                    fh.write(envelope)
                _restrict(tmp)
                tmp.replace(path)
            except BaseException:
                tmp.unlink(missing_ok=True)
                raise
            _restrict(path)
        except OSError as exc:
            raise TokenStoreError(
                f"could not save Google credentials: {redact(exc)}",
                remediation=f"Check that {self._dir} is writable.",
            ) from exc
        log.info("stored Google credentials for account %s", bundle.account_id)

    def load(self, account_id: str) -> TokenBundle | None:
        path = self._path(account_id)
        if not path.exists():
            return None
        try:
            envelope = json.loads(path.read_text(encoding="utf-8"))
            scheme = str(envelope["scheme"])
            payload = base64.b64decode(envelope["data"])
            return _from_payload(_decrypt(scheme, payload), account_id)
        except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
            # A corrupt or undecryptable token file is a re-login, not a crash. Say so
            # once and treat the account as signed out.
            raise TokenStoreError(
                f"the stored Google credential for {account_id} could not be read "
                f"({type(exc).__name__}).",
                remediation="Run `jarvis google logout` then `jarvis google login`.",
            ) from exc

    def delete(self, account_id: str) -> bool:
        path = self._path(account_id)
        try:
            path.unlink()
        except FileNotFoundError:
            return False
        except OSError as exc:
            raise TokenStoreError(
                f"could not remove the stored credential: {redact(exc)}"
            ) from exc
        return True

    def list_accounts(self) -> list[str]:
        if not self._dir.is_dir():
            return []
        try:
            return sorted(p.stem for p in self._dir.glob(f"*{_SUFFIX}"))
        except OSError:
            return []


class InMemoryTokenStore:
    """A store that keeps nothing on disk. **Tests only.**

    Named to be conspicuous in a diff, in the same spirit as ``AlwaysAllowApprover``.
    """

    def __init__(self) -> None:
        self._bundles: dict[str, TokenBundle] = {}

    def save(self, bundle: TokenBundle) -> None:
        self._bundles[bundle.account_id] = bundle

    def load(self, account_id: str) -> TokenBundle | None:
        return self._bundles.get(account_id)

    def delete(self, account_id: str) -> bool:
        return self._bundles.pop(account_id, None) is not None

    def list_accounts(self) -> list[str]:
        return sorted(self._bundles)


class RunScopedTokenStore:
    """Reads through to a real store; keeps every save in this process's memory only.

    Phase 15's first real run. The college account's access token had expired, and the user
    authorised a refresh that must not rewrite the stored credential file. Wrapping the real
    store here -- rather than changing ``EncryptedFileTokenStore`` -- keeps ordinary runs
    exactly as they were: this class exists only when ``google.persist_refreshed_tokens`` is
    explicitly False (see ``GoogleAuthService``).

    * ``load`` returns the bundle refreshed earlier in this process, else the real store's
      own read-only ``load``.
    * ``save`` keeps the bundle in a process-wide overlay, keyed by the real store's directory
      and the account, so every ``GoogleAuthService`` built during the run shares one refresh.
      It never calls the real store's ``save``.
    * ``delete`` is refused: removing a stored credential is not something a run that may not
      write credentials can do.

    Nothing here is written to disk, a database, a log or the environment; the overlay dies
    with the process.
    """

    _overlay: ClassVar[dict[tuple[str, str], TokenBundle]] = {}

    def __init__(self, inner: TokenStore) -> None:
        self._inner = inner
        self._root = str(getattr(inner, "directory", f"store-{id(inner)}"))

    @property
    def inner(self) -> TokenStore:
        return self._inner

    def save(self, bundle: TokenBundle) -> None:
        type(self)._overlay[(self._root, bundle.account_id)] = bundle

    def load(self, account_id: str) -> TokenBundle | None:
        held = type(self)._overlay.get((self._root, account_id))
        return held if held is not None else self._inner.load(account_id)

    def delete(self, account_id: str) -> bool:
        raise TokenStoreError(
            "stored Google credentials cannot be removed while refreshed tokens are "
            "kept in memory only (google.persist_refreshed_tokens = false)."
        )

    def list_accounts(self) -> list[str]:
        return self._inner.list_accounts()

    def held_accounts(self) -> list[str]:
        """Which accounts this process holds a refreshed token for. Ids only, never tokens."""
        return sorted(a for root, a in type(self)._overlay if root == self._root)

    @classmethod
    def forget_all(cls) -> None:
        """Drop every token held in memory (tests, and the end of a run)."""
        cls._overlay.clear()


def _restrict(path: Path, *, directory: bool = False) -> None:
    """Tighten permissions where the platform makes it meaningful.

    On POSIX this is the only protection the file has, so it matters. On Windows the
    contents are DPAPI-encrypted and the mode bits are largely decorative, but setting
    them costs nothing.
    """
    try:
        path.chmod(0o700 if directory else 0o600)
    except OSError:
        log.debug("could not restrict permissions on %s", path, exc_info=True)
