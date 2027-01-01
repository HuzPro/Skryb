//! SHA-256 of a file through Windows' cryptography library.

use std::fmt::Write;
use std::fs::File;
use std::io::{self, Read};
use std::path::Path;

use windows::Win32::Security::Cryptography::{
    BCRYPT_ALG_HANDLE, BCRYPT_HASH_HANDLE, BCRYPT_OPEN_ALGORITHM_PROVIDER_FLAGS, BCRYPT_SHA256_ALGORITHM,
    BCryptCloseAlgorithmProvider, BCryptCreateHash, BCryptDestroyHash, BCryptFinishHash, BCryptHashData,
    BCryptOpenAlgorithmProvider,
};

const CHUNK: usize = 64 * 1024;

struct Algorithm(BCRYPT_ALG_HANDLE);

impl Drop for Algorithm {
    fn drop(&mut self) {
        // SAFETY: opened by `BCryptOpenAlgorithmProvider`, closed once.
        let _ = unsafe { BCryptCloseAlgorithmProvider(self.0, 0) };
    }
}

struct Hasher(BCRYPT_HASH_HANDLE);

impl Drop for Hasher {
    fn drop(&mut self) {
        // SAFETY: opened by `BCryptCreateHash`, destroyed once.
        let _ = unsafe { BCryptDestroyHash(self.0) };
    }
}

/// The lowercase 64-character SHA-256 digest of `path`.
pub fn sha256_of(path: &Path) -> io::Result<String> {
    let mut file = File::open(path)?;
    let mut algorithm = BCRYPT_ALG_HANDLE::default();
    // SAFETY: `algorithm` is filled by Windows and wrapped in a drop guard at once.
    unsafe {
        BCryptOpenAlgorithmProvider(
            &mut algorithm,
            BCRYPT_SHA256_ALGORITHM,
            None,
            BCRYPT_OPEN_ALGORITHM_PROVIDER_FLAGS(0),
        )
    }
    .ok()?;
    let algorithm = Algorithm(algorithm);

    let mut handle = BCRYPT_HASH_HANDLE::default();
    // SAFETY: `algorithm.0` is live for the rest of this function and outlives `hasher`.
    unsafe { BCryptCreateHash(algorithm.0, &mut handle, None, None, 0) }.ok()?;
    let hasher = Hasher(handle);

    let mut buffer = vec![0u8; CHUNK];
    loop {
        let read = file.read(&mut buffer)?;
        if read == 0 {
            break;
        }
        // SAFETY: `&buffer[..read]` is readable for the call.
        unsafe { BCryptHashData(hasher.0, &buffer[..read], 0) }.ok()?;
    }

    let mut digest = [0u8; 32];
    // SAFETY: SHA-256 always produces 32 bytes.
    unsafe { BCryptFinishHash(hasher.0, &mut digest, 0) }.ok()?;

    let mut hex = String::with_capacity(64);
    for byte in digest {
        let _ = write!(hex, "{byte:02x}");
    }
    Ok(hex)
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::sync::atomic::{AtomicU32, Ordering};

    use super::*;

    fn temp_file(bytes: &[u8]) -> std::path::PathBuf {
        static NEXT: AtomicU32 = AtomicU32::new(0);
        let path = std::env::temp_dir().join(format!(
            "skryb-update-hash-{}-{}.bin",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::write(&path, bytes).unwrap();
        path
    }

    #[test]
    fn hashes_empty_short_and_multi_chunk_files_to_standard_sha256() {
        for (bytes, expected) in [
            (&b""[..], "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"),
            (&b"abc"[..], "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"),
        ] {
            let path = temp_file(bytes);
            let actual = sha256_of(&path).unwrap();
            let _ = fs::remove_file(&path);
            assert_eq!(actual, expected);
        }

        // NIST FIPS 180-4 vector: one million 'a' bytes, spanning many chunks.
        let path = temp_file(&vec![b'a'; 1_000_000]);
        let actual = sha256_of(&path).unwrap();
        let _ = fs::remove_file(&path);
        assert_eq!(actual, "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0");
    }
}
