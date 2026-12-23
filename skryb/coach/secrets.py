"""Local encrypted storage for the Claude API key.

On Windows, keys are encrypted for the current user account with DPAPI
(``CryptProtectData`` / ``CryptUnprotectData``) over stdlib ``ctypes``, so the
key never sits in plain ``config.json``, settings exports, telemetry or logs.
Non-Windows environments (such as Linux CI) fall back to a user-only file so
tests stay portable.
"""

from __future__ import annotations

import base64
import ctypes
import json
import logging
import os
import sys
import threading
from pathlib import Path
from typing import Protocol

from skryb.downloads.failure import in_words
from skryb.meetings.query import write_atomic

_logger = logging.getLogger(__name__)
_API_KEY_FIELD = "anthropic_api_key"
_MAX_KEY_CHARS = 512
_CRYPTPROTECT_UI_FORBIDDEN = 0x01
_ENTROPY = b"skryb.coach.secrets.v1"


class SecretError(Exception):
    """A secret could not be validated, saved or unlocked; the message is safe to show."""


class SecretCipher(Protocol):
    def protect(self, plaintext: bytes) -> bytes: ...
    def unprotect(self, ciphertext: bytes) -> bytes: ...


class _DataBlob(ctypes.Structure):
    _fields_ = [
        ("cbData", ctypes.c_uint32),
        ("pbData", ctypes.POINTER(ctypes.c_char)),
    ]


def _make_blob(data: bytes) -> tuple[_DataBlob, ctypes.Array[ctypes.c_char]]:
    buf = ctypes.create_string_buffer(data, len(data))
    blob = _DataBlob(len(data), ctypes.cast(buf, ctypes.POINTER(ctypes.c_char)))
    return blob, buf


class WindowsDpapiCipher:
    """Encrypts bytes to the logged-in Windows user via Crypt32 DPAPI."""

    def protect(self, plaintext: bytes) -> bytes:
        in_blob, _in_buf = _make_blob(plaintext)
        entropy_blob, _entropy_buf = _make_blob(_ENTROPY)
        out_blob = _DataBlob()
        crypt32 = ctypes.windll.crypt32  # type: ignore[attr-defined]
        ok = crypt32.CryptProtectData(
            ctypes.byref(in_blob),
            "Skryb Coach",
            ctypes.byref(entropy_blob),
            None,
            None,
            _CRYPTPROTECT_UI_FORBIDDEN,
            ctypes.byref(out_blob),
        )
        if not ok:
            raise OSError("Windows couldn't encrypt the key.")
        try:
            return _copy_blob_bytes(out_blob)
        finally:
            _free_local_blob(out_blob)

    def unprotect(self, ciphertext: bytes) -> bytes:
        in_blob, _in_buf = _make_blob(ciphertext)
        entropy_blob, _entropy_buf = _make_blob(_ENTROPY)
        out_blob = _DataBlob()
        crypt32 = ctypes.windll.crypt32  # type: ignore[attr-defined]
        ok = crypt32.CryptUnprotectData(
            ctypes.byref(in_blob),
            None,
            ctypes.byref(entropy_blob),
            None,
            None,
            _CRYPTPROTECT_UI_FORBIDDEN,
            ctypes.byref(out_blob),
        )
        if not ok:
            raise OSError("Windows couldn't unlock the saved key. Enter it again.")
        try:
            return _copy_blob_bytes(out_blob)
        finally:
            _free_local_blob(out_blob)


def _copy_blob_bytes(blob: _DataBlob) -> bytes:
    if not blob.cbData or not blob.pbData:
        return b""
    return ctypes.string_at(blob.pbData, blob.cbData)


def _free_local_blob(blob: _DataBlob) -> None:
    if blob.pbData:
        ctypes.windll.kernel32.LocalFree(blob.pbData)  # type: ignore[attr-defined]


class PassthroughCipher:
    """Portability fallback for non-Windows test environments."""

    def protect(self, plaintext: bytes) -> bytes:
        return plaintext

    def unprotect(self, ciphertext: bytes) -> bytes:
        return ciphertext


def default_cipher() -> SecretCipher:
    return WindowsDpapiCipher() if sys.platform == "win32" else PassthroughCipher()


def mask_api_key(key: str) -> str:
    """Show only the prefix and last four characters so the user can recognize which key is saved."""
    cleaned = key.strip()
    if len(cleaned) <= 8:
        return "••••"
    prefix = cleaned[:7] if cleaned.startswith("sk-ant-") else cleaned[:3]
    return f"{prefix}…{cleaned[-4:]}"


def validate_api_key(key: str) -> str:
    cleaned = key.strip()
    if not cleaned:
        raise SecretError("Paste your Claude API key first.")
    if len(cleaned) > _MAX_KEY_CHARS or any(ord(ch) < 33 or ord(ch) > 126 for ch in cleaned):
        raise SecretError("That doesn't look like an API key. Paste it without spaces or line breaks.")
    return cleaned


class SecretStore:
    """Thread-safe encrypted store for local API credentials."""

    def __init__(self, path: Path, cipher: SecretCipher | None = None) -> None:
        self._path = path
        self._cipher = cipher or default_cipher()
        self._lock = threading.Lock()

    def api_key(self) -> str | None:
        with self._lock:
            secrets = self._read_all()
        value = secrets.get(_API_KEY_FIELD)
        return value if isinstance(value, str) and value.strip() else None

    def set_api_key(self, key: str) -> str:
        cleaned = validate_api_key(key)
        with self._lock:
            secrets = self._read_all()
            secrets[_API_KEY_FIELD] = cleaned
            self._write_all(secrets)
        return mask_api_key(cleaned)

    def clear_api_key(self) -> None:
        with self._lock:
            secrets = self._read_all()
            if _API_KEY_FIELD not in secrets:
                return
            secrets.pop(_API_KEY_FIELD, None)
            if secrets:
                self._write_all(secrets)
            else:
                self._remove_file()

    def status(self) -> dict[str, object]:
        key = self.api_key()
        return {
            "configured": key is not None,
            "hint": mask_api_key(key) if key is not None else "",
        }

    def _read_all(self) -> dict[str, str]:
        if not self._path.is_file():
            return {}
        try:
            return self._load_and_decrypt()
        except (OSError, ValueError) as exc:
            _logger.warning("Could not read saved coach secrets from %s: %s", self._path, exc)
            return {}

    def _load_and_decrypt(self) -> dict[str, str]:
        wrapper = json.loads(self._path.read_text(encoding="utf-8"))
        if not isinstance(wrapper, dict) or not isinstance(wrapper.get("blob"), str):
            raise ValueError("Invalid secrets container.")
        ciphertext = base64.b64decode(wrapper["blob"].encode("ascii"))
        plaintext = self._cipher.unprotect(ciphertext)
        payload = json.loads(plaintext.decode("utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("Decrypted secrets payload is not a JSON object.")
        return {
            str(key): str(val)
            for key, val in payload.items()
            if isinstance(key, str) and isinstance(val, str)
        }

    def _write_all(self, secrets: dict[str, str]) -> None:
        try:
            self._encrypt_and_write(secrets)
        except OSError as exc:
            raise SecretError(f"Couldn't save the API key. {in_words(exc)}") from exc

    def _encrypt_and_write(self, secrets: dict[str, str]) -> None:
        plaintext = json.dumps(secrets, ensure_ascii=False).encode("utf-8")
        ciphertext = self._cipher.protect(plaintext)
        envelope = {
            "version": 1,
            "blob": base64.b64encode(ciphertext).decode("ascii"),
        }
        self._path.parent.mkdir(parents=True, exist_ok=True)
        write_atomic(self._path, json.dumps(envelope, indent=2) + "\n")
        if sys.platform != "win32":
            os.chmod(self._path, 0o600)

    def _remove_file(self) -> None:
        try:
            self._unlink_file()
        except OSError as exc:
            _logger.warning("Could not remove empty secrets file %s: %s", self._path, exc)

    def _unlink_file(self) -> None:
        self._path.unlink(missing_ok=True)
