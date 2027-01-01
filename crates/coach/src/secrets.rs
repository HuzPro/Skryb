//! Local DPAPI-encrypted storage for the Claude API key.

use std::collections::BTreeMap;
use std::fmt;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use serde::Serialize;
use serde_json::{Value, json};

use crate::util::{base64_decode, base64_encode, in_words, strip, write_atomic};

const API_KEY_FIELD: &str = "anthropic_api_key";
const MAX_KEY_CHARS: usize = 512;
const ENTROPY: &[u8] = b"skryb.coach.secrets.v1";

/// A secret could not be validated, saved or unlocked; the message is safe to show.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SecretError(pub String);

impl fmt::Display for SecretError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for SecretError {}

pub trait SecretCipher: Send + Sync {
    fn protect(&self, plaintext: &[u8]) -> io::Result<Vec<u8>>;
    fn unprotect(&self, ciphertext: &[u8]) -> io::Result<Vec<u8>>;
}

/// Encrypts bytes to the logged-in Windows user via Crypt32 DPAPI.
#[cfg(windows)]
pub struct WindowsDpapiCipher;

#[cfg(windows)]
impl SecretCipher for WindowsDpapiCipher {
    fn protect(&self, plaintext: &[u8]) -> io::Result<Vec<u8>> {
        use windows::Win32::Security::Cryptography::{CRYPT_INTEGER_BLOB, CRYPTPROTECT_UI_FORBIDDEN, CryptProtectData};
        use windows::core::w;

        let in_blob = CRYPT_INTEGER_BLOB {
            cbData: u32::try_from(plaintext.len())
                .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "secret too large"))?,
            pbData: if plaintext.is_empty() { std::ptr::null_mut() } else { plaintext.as_ptr().cast_mut() },
        };
        let entropy_blob = CRYPT_INTEGER_BLOB { cbData: ENTROPY.len() as u32, pbData: ENTROPY.as_ptr().cast_mut() };
        let mut out_blob = CRYPT_INTEGER_BLOB::default();
        // SAFETY: input and entropy buffers live for the duration of the call; output is freed via LocalBlobGuard.
        unsafe {
            CryptProtectData(
                &in_blob,
                w!("Skryb Coach"),
                Some(&entropy_blob),
                None,
                None,
                CRYPTPROTECT_UI_FORBIDDEN,
                &mut out_blob,
            )
        }
        .map_err(|_| io::Error::other("Windows couldn't encrypt the key."))?;
        let _guard = LocalBlobGuard(out_blob.pbData);
        Ok(copy_blob_bytes(&out_blob))
    }

    fn unprotect(&self, ciphertext: &[u8]) -> io::Result<Vec<u8>> {
        use windows::Win32::Security::Cryptography::{
            CRYPT_INTEGER_BLOB, CRYPTPROTECT_UI_FORBIDDEN, CryptUnprotectData,
        };

        let in_blob = CRYPT_INTEGER_BLOB {
            cbData: u32::try_from(ciphertext.len())
                .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "secret too large"))?,
            pbData: if ciphertext.is_empty() { std::ptr::null_mut() } else { ciphertext.as_ptr().cast_mut() },
        };
        let entropy_blob = CRYPT_INTEGER_BLOB { cbData: ENTROPY.len() as u32, pbData: ENTROPY.as_ptr().cast_mut() };
        let mut out_blob = CRYPT_INTEGER_BLOB::default();
        // SAFETY: input and entropy buffers live for the duration of the call; output is freed via LocalBlobGuard.
        unsafe {
            CryptUnprotectData(
                &in_blob,
                None,
                Some(&entropy_blob),
                None,
                None,
                CRYPTPROTECT_UI_FORBIDDEN,
                &mut out_blob,
            )
        }
        .map_err(|_| io::Error::other("Windows couldn't unlock the saved key. Enter it again."))?;
        let _guard = LocalBlobGuard(out_blob.pbData);
        Ok(copy_blob_bytes(&out_blob))
    }
}

#[cfg(windows)]
struct LocalBlobGuard(*mut u8);

#[cfg(windows)]
impl Drop for LocalBlobGuard {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // SAFETY: `self.0` was allocated by `CryptProtectData` / `CryptUnprotectData`.
            let _ = unsafe {
                windows::Win32::Foundation::LocalFree(Some(windows::Win32::Foundation::HLOCAL(self.0.cast())))
            };
        }
    }
}

#[cfg(windows)]
fn copy_blob_bytes(blob: &windows::Win32::Security::Cryptography::CRYPT_INTEGER_BLOB) -> Vec<u8> {
    if blob.cbData == 0 || blob.pbData.is_null() {
        return Vec::new();
    }
    // SAFETY: DPAPI returned a valid buffer of `cbData` bytes.
    unsafe { std::slice::from_raw_parts(blob.pbData, blob.cbData as usize) }.to_vec()
}

/// Portability cipher for tests.
pub struct PassthroughCipher;

impl SecretCipher for PassthroughCipher {
    fn protect(&self, plaintext: &[u8]) -> io::Result<Vec<u8>> {
        Ok(plaintext.to_vec())
    }

    fn unprotect(&self, ciphertext: &[u8]) -> io::Result<Vec<u8>> {
        Ok(ciphertext.to_vec())
    }
}

pub fn default_cipher() -> Arc<dyn SecretCipher> {
    #[cfg(windows)]
    {
        Arc::new(WindowsDpapiCipher)
    }
    #[cfg(not(windows))]
    {
        Arc::new(PassthroughCipher)
    }
}

/// Show only the prefix and last four characters so the user can recognize which key is saved.
pub fn mask_api_key(key: &str) -> String {
    let cleaned = strip(key);
    let chars: Vec<char> = cleaned.chars().collect();
    if chars.len() <= 8 {
        return "\u{2022}\u{2022}\u{2022}\u{2022}".to_owned();
    }
    let prefix: String =
        if cleaned.starts_with("sk-ant-") { "sk-ant-".to_owned() } else { chars[..3].iter().collect() };
    let suffix: String = chars[chars.len() - 4..].iter().collect();
    format!("{prefix}\u{2026}{suffix}")
}

pub fn validate_api_key(key: &str) -> Result<String, SecretError> {
    let cleaned = strip(key);
    if cleaned.is_empty() {
        return Err(SecretError("Paste your Claude API key first.".to_owned()));
    }
    if cleaned.chars().count() > MAX_KEY_CHARS || cleaned.chars().any(|ch| (ch as u32) < 33 || (ch as u32) > 126) {
        return Err(SecretError(
            "That doesn't look like an API key. Paste it without spaces or line breaks.".to_owned(),
        ));
    }
    Ok(cleaned.to_owned())
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct SecretStatus {
    pub configured: bool,
    pub hint: String,
}

type WriteFn = Arc<dyn Fn(&Path, &str) -> io::Result<()> + Send + Sync>;

/// Thread-safe encrypted store for local API credentials.
pub struct SecretStore {
    path: PathBuf,
    cipher: Arc<dyn SecretCipher>,
    writer: WriteFn,
    lock: Mutex<()>,
}

impl SecretStore {
    pub fn new(path: PathBuf) -> Self {
        Self::with_cipher(path, default_cipher())
    }

    pub fn with_cipher(path: PathBuf, cipher: Arc<dyn SecretCipher>) -> Self {
        Self { path, cipher, writer: Arc::new(|target, text| write_atomic(target, text, None)), lock: Mutex::new(()) }
    }

    #[cfg(test)]
    pub(crate) fn with_writer(path: PathBuf, cipher: Arc<dyn SecretCipher>, writer: WriteFn) -> Self {
        Self { path, cipher, writer, lock: Mutex::new(()) }
    }

    pub fn api_key(&self) -> Option<String> {
        let _guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        let secrets = self.read_all_locked();
        secrets.get(API_KEY_FIELD).filter(|v| !strip(v).is_empty()).cloned()
    }

    pub fn set_api_key(&self, key: &str) -> Result<String, SecretError> {
        let cleaned = validate_api_key(key)?;
        {
            let _guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
            let mut secrets = self.read_all_locked();
            secrets.insert(API_KEY_FIELD.to_owned(), cleaned.clone());
            self.write_all_locked(&secrets)?;
        }
        Ok(mask_api_key(&cleaned))
    }

    pub fn clear_api_key(&self) {
        let _guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        let mut secrets = self.read_all_locked();
        if secrets.remove(API_KEY_FIELD).is_none() {
            return;
        }
        if secrets.is_empty() {
            self.remove_file_locked();
        } else if let Err(error) = self.write_all_locked(&secrets) {
            log::warn!("Could not update coach secrets file {}: {error}", self.path.display());
        }
    }

    pub fn status(&self) -> SecretStatus {
        match self.api_key() {
            Some(key) => SecretStatus { configured: true, hint: mask_api_key(&key) },
            None => SecretStatus { configured: false, hint: String::new() },
        }
    }

    fn read_all_locked(&self) -> BTreeMap<String, String> {
        if !self.path.is_file() {
            return BTreeMap::new();
        }
        match self.load_and_decrypt_locked() {
            Ok(secrets) => secrets,
            Err(error) => {
                log::warn!("Could not read saved coach secrets from {}: {error}", self.path.display());
                BTreeMap::new()
            }
        }
    }

    fn load_and_decrypt_locked(&self) -> Result<BTreeMap<String, String>, String> {
        let raw = fs::read_to_string(&self.path).map_err(|e| e.to_string())?;
        let wrapper: Value = serde_json::from_str(&raw).map_err(|e| e.to_string())?;
        let blob = wrapper
            .as_object()
            .and_then(|obj| obj.get("blob"))
            .and_then(Value::as_str)
            .ok_or_else(|| "Invalid secrets container.".to_owned())?;
        let ciphertext = base64_decode(blob)?;
        let plaintext = self.cipher.unprotect(&ciphertext).map_err(|e| e.to_string())?;
        let payload: Value = serde_json::from_slice(&plaintext).map_err(|e| e.to_string())?;
        let obj = payload.as_object().ok_or_else(|| "Decrypted secrets payload is not a JSON object.".to_owned())?;
        let mut out = BTreeMap::new();
        for (key, value) in obj {
            if let Some(text) = value.as_str() {
                out.insert(key.clone(), text.to_owned());
            }
        }
        Ok(out)
    }

    fn write_all_locked(&self, secrets: &BTreeMap<String, String>) -> Result<(), SecretError> {
        self.encrypt_and_write_locked(secrets)
            .map_err(|error| SecretError(format!("Couldn't save the API key. {}", in_words(&error))))
    }

    fn encrypt_and_write_locked(&self, secrets: &BTreeMap<String, String>) -> io::Result<()> {
        let plaintext = serde_json::to_vec(secrets).map_err(io::Error::other)?;
        let ciphertext = self.cipher.protect(&plaintext)?;
        let envelope = json!({
            "version": 1,
            "blob": base64_encode(&ciphertext),
        });
        let text = format!("{}\n", serde_json::to_string_pretty(&envelope).map_err(io::Error::other)?);
        if let Some(parent) = self.path.parent() {
            fs::create_dir_all(parent)?;
        }
        (self.writer)(&self.path, &text)
    }

    fn remove_file_locked(&self) {
        if let Err(error) = fs::remove_file(&self.path)
            && error.kind() != io::ErrorKind::NotFound
        {
            log::warn!("Could not remove empty secrets file {}: {error}", self.path.display());
        }
    }
}
