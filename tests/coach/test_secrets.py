"""Behavior tests for local encrypted Claude API key storage."""

from __future__ import annotations

import errno
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from skryb.coach.secrets import PassthroughCipher, SecretError, SecretStore, mask_api_key


class _XorCipher:
    def protect(self, plaintext: bytes) -> bytes:
        return bytes(byte ^ 0x5A for byte in plaintext)

    def unprotect(self, ciphertext: bytes) -> bytes:
        return bytes(byte ^ 0x5A for byte in ciphertext)


def test_saving_and_reading_an_api_key_roundtrips_without_storing_plaintext(tmp_path: Path) -> None:
    secret_file = tmp_path / "secrets.bin"
    store = SecretStore(secret_file, cipher=_XorCipher())
    raw_key = "sk-ant-api03-example-not-real-9876543210-abcd"

    hint = store.set_api_key(raw_key)

    assert hint == "sk-ant-…abcd"
    assert store.api_key() == raw_key
    assert store.status() == {"configured": True, "hint": "sk-ant-…abcd"}
    on_disk = secret_file.read_text(encoding="utf-8")
    assert raw_key not in on_disk
    assert "abcd" not in on_disk


@pytest.mark.skipif(sys.platform != "win32", reason="Windows DPAPI only runs on Windows")
def test_windows_dpapi_encrypts_and_unlocks_a_key_for_the_current_user(tmp_path: Path) -> None:
    secret_file = tmp_path / "secrets.bin"
    store = SecretStore(secret_file)
    raw_key = "sk-ant-api03-dpapi-roundtrip-check-7788"

    store.set_api_key(raw_key)

    assert store.api_key() == raw_key
    assert raw_key not in secret_file.read_text(encoding="utf-8")


def test_clearing_the_api_key_removes_the_secret_file(tmp_path: Path) -> None:
    secret_file = tmp_path / "secrets.bin"
    store = SecretStore(secret_file, cipher=PassthroughCipher())
    store.set_api_key("sk-ant-api03-remove-me-1122")

    store.clear_api_key()

    assert store.api_key() is None
    assert store.status() == {"configured": False, "hint": ""}
    assert not secret_file.exists()


@pytest.mark.parametrize(
    "bad_key",
    [
        "",
        "   ",
        "sk-ant-key with space",
        "sk-ant-key\nsecond-line",
        "sk-ant-unicode-مفتاح",
        "x" * 600,
    ],
)
def test_blank_whitespace_multiline_unicode_and_oversized_keys_are_refused(tmp_path: Path, bad_key: str) -> None:
    store = SecretStore(tmp_path / "secrets.bin", cipher=PassthroughCipher())

    with pytest.raises(SecretError):
        store.set_api_key(bad_key)

    assert store.api_key() is None


def test_a_key_that_cannot_be_written_is_refused_with_a_sentence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    full = OSError(errno.ENOSPC, "No space left on device", str(tmp_path / "secrets.bin"))
    monkeypatch.setattr("skryb.coach.secrets.write_atomic", MagicMock(side_effect=full))
    store = SecretStore(tmp_path / "secrets.bin", cipher=PassthroughCipher())

    with pytest.raises(SecretError) as refused:
        store.set_api_key("sk-ant-api03-no-room-for-it-2468")

    assert str(refused.value) == "Couldn't save the API key. The disk is full. Free up some space, then try again."


def test_a_corrupt_or_truncated_secrets_file_recovers_as_unconfigured(tmp_path: Path) -> None:
    secret_file = tmp_path / "secrets.bin"
    secret_file.write_text("{not valid json", encoding="utf-8")
    store = SecretStore(secret_file, cipher=_XorCipher())

    assert store.api_key() is None
    assert store.status() == {"configured": False, "hint": ""}

    # Overwriting a corrupt file with a valid key succeeds cleanly.
    store.set_api_key("sk-ant-api03-fresh-key-4321")
    assert store.api_key() == "sk-ant-api03-fresh-key-4321"


def test_masking_short_and_standard_keys_never_reveals_the_middle() -> None:
    assert mask_api_key("short") == "••••"
    assert mask_api_key("sk-ant-api03-secret-middle-9988") == "sk-ant-…9988"
    assert mask_api_key("custom-token-value-1234") == "cus…1234"
