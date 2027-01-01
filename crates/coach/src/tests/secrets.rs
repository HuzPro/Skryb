use std::fs;
use std::io;
use std::sync::Arc;

use serde_json::Value;

use crate::secrets::{PassthroughCipher, SecretCipher, SecretStatus, SecretStore, mask_api_key};
use crate::util::testing::Scratch;

struct XorCipher;

impl SecretCipher for XorCipher {
    fn protect(&self, plaintext: &[u8]) -> io::Result<Vec<u8>> {
        Ok(plaintext.iter().map(|b| b ^ 0x5A).collect())
    }

    fn unprotect(&self, ciphertext: &[u8]) -> io::Result<Vec<u8>> {
        Ok(ciphertext.iter().map(|b| b ^ 0x5A).collect())
    }
}

#[test]
fn saving_and_reading_an_api_key_roundtrips_without_storing_plaintext() {
    let dir = Scratch::new();
    let secret_file = dir.join("secrets.bin");
    let store = SecretStore::with_cipher(secret_file.clone(), Arc::new(XorCipher));
    let raw_key = "sk-ant-api03-example-not-real-9876543210-abcd";

    let hint = store.set_api_key(raw_key).unwrap();

    assert_eq!(hint, "sk-ant-\u{2026}abcd");
    assert_eq!(store.api_key().as_deref(), Some(raw_key));
    assert_eq!(store.status(), SecretStatus { configured: true, hint: "sk-ant-\u{2026}abcd".to_owned() });
    let on_disk = fs::read_to_string(&secret_file).unwrap();
    assert!(!on_disk.contains(raw_key));
    assert!(!on_disk.contains("abcd"));
    let envelope: Value = serde_json::from_str(&on_disk).unwrap();
    assert_eq!(envelope["version"], 1);
    assert!(envelope["blob"].is_string());
}

#[cfg(windows)]
#[test]
fn windows_dpapi_encrypts_and_unlocks_a_key_for_the_current_user() {
    let dir = Scratch::new();
    let secret_file = dir.join("secrets.bin");
    let store = SecretStore::new(secret_file.clone());
    let raw_key = "sk-ant-api03-dpapi-roundtrip-check-7788";

    store.set_api_key(raw_key).unwrap();

    assert_eq!(store.api_key().as_deref(), Some(raw_key));
    let on_disk = fs::read_to_string(&secret_file).unwrap();
    assert!(!on_disk.contains(raw_key));
    assert!(!on_disk.contains("7788"));
}

#[test]
fn clearing_the_api_key_removes_the_secret_file() {
    let dir = Scratch::new();
    let secret_file = dir.join("secrets.bin");
    let store = SecretStore::with_cipher(secret_file.clone(), Arc::new(PassthroughCipher));
    store.set_api_key("sk-ant-api03-remove-me-1122").unwrap();

    store.clear_api_key();

    assert_eq!(store.api_key(), None);
    assert_eq!(store.status(), SecretStatus { configured: false, hint: String::new() });
    assert!(!secret_file.exists());
}

#[test]
fn blank_whitespace_multiline_unicode_and_oversized_keys_are_refused() {
    let dir = Scratch::new();
    let store = SecretStore::with_cipher(dir.join("secrets.bin"), Arc::new(PassthroughCipher));
    let oversized = "x".repeat(600);
    let bad_keys = [
        "",
        "   ",
        "sk-ant-key with space",
        "sk-ant-key\nsecond-line",
        "sk-ant-unicode-\u{0645}\u{0641}\u{062a}\u{0627}\u{062d}",
        oversized.as_str(),
    ];

    for bad_key in bad_keys {
        assert!(store.set_api_key(bad_key).is_err(), "expected rejection for {bad_key:?}");
    }
    assert_eq!(store.api_key(), None);
}

#[test]
fn a_key_that_cannot_be_written_is_refused_with_a_sentence() {
    let dir = Scratch::new();
    let store = SecretStore::with_writer(
        dir.join("secrets.bin"),
        Arc::new(PassthroughCipher),
        Arc::new(|_, _| Err(io::Error::from_raw_os_error(112))),
    );

    let err = store.set_api_key("sk-ant-api03-no-room-for-it-2468").unwrap_err();

    assert_eq!(err.to_string(), "Couldn't save the API key. The disk is full. Free up some space, then try again.");
}

#[test]
fn a_corrupt_or_truncated_secrets_file_recovers_as_unconfigured() {
    let dir = Scratch::new();
    let secret_file = dir.join("secrets.bin");
    fs::write(&secret_file, "{not valid json").unwrap();
    let store = SecretStore::with_cipher(secret_file, Arc::new(XorCipher));

    assert_eq!(store.api_key(), None);
    assert_eq!(store.status(), SecretStatus { configured: false, hint: String::new() });

    store.set_api_key("sk-ant-api03-fresh-key-4321").unwrap();
    assert_eq!(store.api_key().as_deref(), Some("sk-ant-api03-fresh-key-4321"));
}

#[test]
fn masking_short_and_standard_keys_never_reveals_the_middle() {
    assert_eq!(mask_api_key("short"), "\u{2022}\u{2022}\u{2022}\u{2022}");
    assert_eq!(mask_api_key("sk-ant-api03-secret-middle-9988"), "sk-ant-\u{2026}9988");
    assert_eq!(mask_api_key("custom-token-value-1234"), "cus\u{2026}1234");
}
