//! Model licence terms and consent tracking keyed to the SHA-256 digest of the shipped text.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::io;
use std::sync::{Arc, RwLock};

use serde::Serialize;
use windows::Win32::Security::Cryptography::{
    BCRYPT_ALG_HANDLE, BCRYPT_HASH_HANDLE, BCRYPT_OPEN_ALGORITHM_PROVIDER_FLAGS, BCRYPT_SHA256_ALGORITHM,
    BCryptCloseAlgorithmProvider, BCryptCreateHash, BCryptDestroyHash, BCryptFinishHash, BCryptHashData,
    BCryptOpenAlgorithmProvider,
};

use crate::config::Config;
use crate::models::Model;

/// Exact wording a user agrees to before downloading or loading a gated model, and its digest.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct LicenseTerms {
    pub id: String,
    pub title: String,
    pub text: String,
    pub url: String,
    #[serde(skip)]
    pub digest: String,
}

impl LicenseTerms {
    pub fn from_bytes(id: impl Into<String>, url: impl Into<String>, raw: &[u8]) -> io::Result<Self> {
        let id = id.into();
        let title = format!("Licence - {id}");
        let text = String::from_utf8(raw.to_vec()).map_err(|err| io::Error::new(io::ErrorKind::InvalidData, err))?;
        let digest = sha256_bytes(raw)?;
        Ok(Self { id, title, text, url: url.into(), digest })
    }
}

/// Decides whether a gated model may be downloaded or selected.
///
/// Acceptance is stored under `licenses.<license_id>.accepted_digest` in `config.json`.
pub struct LicensePolicy {
    config: Arc<Config>,
    /// Additional or test-registered licence terms keyed by licence id.
    terms_by_id: RwLock<HashMap<String, LicenseTerms>>,
    /// Optional model-name -> licence-id overrides for gated models registered at runtime or in tests.
    model_licenses: RwLock<HashMap<String, String>>,
}

impl LicensePolicy {
    pub fn new(config: Arc<Config>) -> Self {
        Self { config, terms_by_id: RwLock::default(), model_licenses: RwLock::default() }
    }

    /// Register a licence text and bind a model name to it.
    pub fn register(&self, model_name: &str, terms: LicenseTerms) {
        let id = terms.id.clone();
        self.terms_by_id.write().unwrap_or_else(|e| e.into_inner()).insert(id.clone(), terms);
        self.model_licenses.write().unwrap_or_else(|e| e.into_inner()).insert(model_name.to_owned(), id);
    }

    /// The licence id gating `model_name`, if any.
    pub fn license_id_for(&self, model_name: &str) -> Option<String> {
        if let Some(id) = self.model_licenses.read().unwrap_or_else(|e| e.into_inner()).get(model_name) {
            return (!id.is_empty()).then(|| id.clone());
        }
        Model::find(model_name).filter(|m| !m.license_id.is_empty()).map(|m| m.license_id.to_owned())
    }

    /// Whether `model_name` is gated and its current digest has not been accepted yet.
    pub fn requires_acceptance(&self, model_name: &str) -> bool {
        let Some(terms) = self.terms_for_model(model_name) else {
            return false;
        };
        self.accepted_digest(&terms.id) != terms.digest
    }

    /// Licence terms for `model_name`, if the model is gated and terms are known.
    pub fn terms_for_model(&self, model_name: &str) -> Option<LicenseTerms> {
        let id = self.license_id_for(model_name)?;
        self.terms_by_id(&id)
    }

    /// Look up terms by licence id.
    pub fn terms_by_id(&self, license_id: &str) -> Option<LicenseTerms> {
        self.terms_by_id.read().unwrap_or_else(|e| e.into_inner()).get(license_id).cloned()
    }

    /// Whether `license_id` has registered licence terms that can be accepted.
    pub fn is_known_license(&self, license_id: &str) -> bool {
        self.terms_by_id.read().unwrap_or_else(|e| e.into_inner()).contains_key(license_id)
    }

    /// Record consent for `license_id` and save `config.json` immediately.
    pub fn accept_license_id(&self, license_id: &str) -> io::Result<bool> {
        let Some(terms) = self.terms_by_id(license_id) else {
            return Ok(false);
        };
        self.config.set(&acceptance_key(license_id), terms.digest);
        self.config.save()?;
        Ok(true)
    }

    fn accepted_digest(&self, license_id: &str) -> String {
        self.config.read(|data| data.text(&acceptance_key(license_id)).unwrap_or_default().to_owned())
    }
}

fn acceptance_key(license_id: &str) -> String {
    format!("licenses.{license_id}.accepted_digest")
}

/// Lowercase hex SHA-256 digest of `bytes` computed via Windows CNG.
pub fn sha256_bytes(bytes: &[u8]) -> io::Result<String> {
    struct AlgGuard(BCRYPT_ALG_HANDLE);
    impl Drop for AlgGuard {
        fn drop(&mut self) {
            // SAFETY: handle was opened by `BCryptOpenAlgorithmProvider`.
            unsafe {
                let _ = BCryptCloseAlgorithmProvider(self.0, 0);
            }
        }
    }
    struct HashGuard(BCRYPT_HASH_HANDLE);
    impl Drop for HashGuard {
        fn drop(&mut self) {
            // SAFETY: handle was created by `BCryptCreateHash`.
            unsafe {
                let _ = BCryptDestroyHash(self.0);
            }
        }
    }

    let mut alg = BCRYPT_ALG_HANDLE::default();
    // SAFETY: fills `alg` and wraps it immediately in a drop guard.
    unsafe {
        BCryptOpenAlgorithmProvider(&mut alg, BCRYPT_SHA256_ALGORITHM, None, BCRYPT_OPEN_ALGORITHM_PROVIDER_FLAGS(0))
            .ok()?;
    }
    let _alg = AlgGuard(alg);

    let mut hash = BCRYPT_HASH_HANDLE::default();
    // SAFETY: `alg` is valid for the duration of the hash object.
    unsafe {
        BCryptCreateHash(alg, &mut hash, None, None, 0).ok()?;
    }
    let _hash = HashGuard(hash);

    // SAFETY: `bytes` is a valid readable slice for this call.
    unsafe {
        BCryptHashData(hash, bytes, 0).ok()?;
    }
    let mut digest = [0u8; 32];
    // SAFETY: SHA-256 output is always 32 bytes.
    unsafe {
        BCryptFinishHash(hash, &mut digest, 0).ok()?;
    }
    let mut hex = String::with_capacity(64);
    for byte in digest {
        let _ = write!(hex, "{byte:02x}");
    }
    Ok(hex)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::files::testing::Scratch;

    #[test]
    fn acceptance_is_keyed_to_exact_digest_and_invalidated_when_text_changes() {
        let dir = Scratch::new();
        let config = Arc::new(Config::load(dir.join("config.json"), "1.0.0").unwrap());
        let policy = LicensePolicy::new(Arc::clone(&config));
        let terms_v1 =
            LicenseTerms::from_bytes("example-1", "https://example.test/v1", b"Example Licence v1\n").unwrap();
        assert_eq!(terms_v1.digest.len(), 64);

        policy.register("parakeet-ultra", terms_v1.clone());
        assert!(policy.requires_acceptance("parakeet-ultra"));
        assert!(policy.accept_license_id("example-1").unwrap());
        assert!(!policy.requires_acceptance("parakeet-ultra"));
        assert_eq!(config.get("licenses.example-1.accepted_digest"), Some(serde_json::Value::String(terms_v1.digest)));

        let terms_v2 =
            LicenseTerms::from_bytes("example-1", "https://example.test/v2", b"Example Licence v2\n").unwrap();
        policy.register("parakeet-ultra", terms_v2);
        assert!(policy.requires_acceptance("parakeet-ultra"));
    }

    #[test]
    fn ungated_models_require_no_acceptance() {
        let dir = Scratch::new();
        let config = Arc::new(Config::load(dir.join("config.json"), "1.0.0").unwrap());
        let policy = LicensePolicy::new(config);
        assert!(!policy.requires_acceptance("cohere-transcribe-2.0"));
        assert!(!policy.is_known_license("unknown"));
        assert!(!policy.accept_license_id("unknown").unwrap());
    }
}
