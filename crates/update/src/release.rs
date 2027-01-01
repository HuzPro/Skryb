//! What a release looks like, and which ones this app trusts.

use serde_json::Value;

pub const INSTALLER_PREFIX: &str = "Skryb-Setup-";
/// Anything far larger than our installer is not one of ours.
pub const MAX_INSTALLER_BYTES: u64 = 500 * 1024 * 1024;
const TRUSTED_HOST: &str = "https://github.com/";

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Release {
    pub version: String,
    pub installer_name: String,
    pub url: String,
    pub size: u64,
    pub sha256: String,
}

/// Where a new release says what it is (scripts/build_installer.ps1). Not GitHub's API: its 60 anonymous requests an hour are
/// shared with everything on the connection.
pub const RELEASES_URL: &str = "https://github.com/HuzPro/Skryb/releases/latest/download/latest.json";

/// Three ASCII-digit numbers with an optional leading `v`, such as `v0.1.0` or `0.1.0`.
pub fn parse_version(text: &str) -> Option<(u64, u64, u64)> {
    let trimmed = text.trim();
    let body = trimmed.strip_prefix('v').unwrap_or(trimmed);
    let mut parts = body.split('.');
    let major = parse_part(parts.next()?)?;
    let minor = parse_part(parts.next()?)?;
    let patch = parse_part(parts.next()?)?;
    parts.next().is_none().then_some((major, minor, patch))
}

fn parse_part(part: &str) -> Option<u64> {
    if part.is_empty() || !part.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    part.parse().ok()
}

/// Whether `candidate` is a later release; a version either can't parse never is.
pub fn is_newer(candidate: &str, running: &str) -> bool {
    matches!((parse_version(candidate), parse_version(running)), (Some(new), Some(old)) if new > old)
}

/// The installer a `latest.json` answer offers, or nothing when it offers none we trust.
pub fn release_from_github(document: &Value) -> Option<Release> {
    let tag = document.get("tag_name")?.as_str()?;
    parse_version(tag)?;
    let trimmed = tag.trim();
    let version = trimmed.strip_prefix('v').unwrap_or(trimmed).to_owned();
    let name = format!("{INSTALLER_PREFIX}{version}.exe");
    for asset in document.get("assets")?.as_array()? {
        if asset.get("name").and_then(Value::as_str) == Some(name.as_str()) {
            return trusted_asset(version, name, asset);
        }
    }
    None
}

fn trusted_asset(version: String, installer_name: String, asset: &Value) -> Option<Release> {
    let digest = asset.get("digest")?.as_str()?.strip_prefix("sha256:")?;
    let sha256 = digest.to_ascii_lowercase();
    if sha256.len() != 64 || !sha256.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return None;
    }
    let size = asset.get("size")?.as_u64()?;
    if size == 0 || size > MAX_INSTALLER_BYTES {
        return None;
    }
    let url = asset.get("browser_download_url")?.as_str()?;
    if !url.starts_with(TRUSTED_HOST) {
        return None;
    }
    Some(Release { version, installer_name, url: url.to_owned(), size, sha256 })
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    const DIGEST: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

    fn manifest(tag: &str, name: &str, size: Value, digest: Value, url: &str) -> Value {
        json!({
            "tag_name": tag,
            "assets": [{
                "name": name,
                "size": size,
                "digest": digest,
                "browser_download_url": url,
            }]
        })
    }

    #[test]
    fn a_trusted_github_release_is_parsed_with_its_exact_installer_name() {
        let url = "https://github.com/HuzPro/Skryb/releases/download/v0.2.0/Skryb-Setup-0.2.0.exe";
        let doc = manifest(
            "v0.2.0",
            "Skryb-Setup-0.2.0.exe",
            json!(12_345),
            json!(format!("sha256:{}", DIGEST.to_uppercase())),
            url,
        );
        assert_eq!(
            release_from_github(&doc),
            Some(Release {
                version: "0.2.0".into(),
                installer_name: "Skryb-Setup-0.2.0.exe".into(),
                url: url.into(),
                size: 12_345,
                sha256: DIGEST.into(),
            })
        );
    }

    #[test]
    fn versions_only_accept_ascii_digits_and_compare_numerically() {
        assert_eq!(parse_version("v0.10.2"), Some((0, 10, 2)));
        assert_eq!(parse_version(" 1.2.3 "), Some((1, 2, 3)));
        assert!(is_newer("0.10.0", "0.9.9"));
        assert!(!is_newer("0.9.9", "0.9.9"));
        assert!(!is_newer("0.9.8", "0.9.9"));
        for bad in ["", "v0.1", "0.1.2.3", "v0.1.2-rc1", "v٠.٢.٠", "٠.٢.٠", "0.2.٢", "+0.2.0", "0.-2.0", "V0.2.0"]
        {
            assert_eq!(parse_version(bad), None, "{bad:?}");
            assert!(!is_newer(bad, "0.1.0"), "{bad:?}");
        }
    }

    #[test]
    fn untrusted_releases_are_refused() {
        let good_url = "https://github.com/HuzPro/Skryb/releases/download/v0.2.0/Skryb-Setup-0.2.0.exe";
        let good_digest = json!(format!("sha256:{DIGEST}"));
        let cases = [
            (
                "wrong host",
                manifest(
                    "v0.2.0",
                    "Skryb-Setup-0.2.0.exe",
                    json!(100),
                    good_digest.clone(),
                    "https://evil.example/Skryb-Setup-0.2.0.exe",
                ),
            ),
            (
                "lookalike host",
                manifest(
                    "v0.2.0",
                    "Skryb-Setup-0.2.0.exe",
                    json!(100),
                    good_digest.clone(),
                    "https://github.com.evil.example/Skryb-Setup-0.2.0.exe",
                ),
            ),
            (
                "http instead of https",
                manifest(
                    "v0.2.0",
                    "Skryb-Setup-0.2.0.exe",
                    json!(100),
                    good_digest.clone(),
                    "http://github.com/HuzPro/Skryb/Skryb-Setup-0.2.0.exe",
                ),
            ),
            (
                "another program's installer",
                manifest("v0.2.0", "Skryb-Rust-Setup-0.2.0.exe", json!(100), good_digest.clone(), good_url),
            ),
            (
                "wrong version in name",
                manifest("v0.2.0", "Skryb-Setup-0.3.0.exe", json!(100), good_digest.clone(), good_url),
            ),
            ("short digest", manifest("v0.2.0", "Skryb-Setup-0.2.0.exe", json!(100), json!("sha256:abcd"), good_url)),
            (
                "non-hex digest",
                manifest(
                    "v0.2.0",
                    "Skryb-Setup-0.2.0.exe",
                    json!(100),
                    json!(format!("sha256:g{}", &DIGEST[1..])),
                    good_url,
                ),
            ),
            ("missing sha256 prefix", manifest("v0.2.0", "Skryb-Setup-0.2.0.exe", json!(100), json!(DIGEST), good_url)),
            ("missing digest", manifest("v0.2.0", "Skryb-Setup-0.2.0.exe", json!(100), Value::Null, good_url)),
            ("zero size", manifest("v0.2.0", "Skryb-Setup-0.2.0.exe", json!(0), good_digest.clone(), good_url)),
            ("negative size", manifest("v0.2.0", "Skryb-Setup-0.2.0.exe", json!(-1), good_digest.clone(), good_url)),
            ("bool size", manifest("v0.2.0", "Skryb-Setup-0.2.0.exe", json!(true), good_digest.clone(), good_url)),
            (
                "too large",
                manifest(
                    "v0.2.0",
                    "Skryb-Setup-0.2.0.exe",
                    json!(MAX_INSTALLER_BYTES + 1),
                    good_digest.clone(),
                    good_url,
                ),
            ),
            ("arabic-indic digits", manifest("v٠.٢.٠", "Skryb-Setup-٠.٢.٠.exe", json!(100), good_digest, good_url)),
        ];
        for (label, doc) in cases {
            assert_eq!(release_from_github(&doc), None, "{label}");
        }
    }
}
