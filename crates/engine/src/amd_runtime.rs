//! Fetches AMD's HIP runtime (`amd_comgr0702.dll` + `amdhip64_7.dll`) via HTTP Range request from
//! the first 44 MB of AMD's pinned ROCm wheel, verifying SHA-256 and raw-deflate extracting in RAM.
//! What has come stays on the disk when the download breaks off, and the next try goes on from there.

use std::fmt;
use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::LazyLock;

use flate2::read::DeflateDecoder;
use regex::Regex;
use windows::Win32::Networking::WinHttp::{
    WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY, WINHTTP_FLAG_SECURE, WINHTTP_QUERY_FLAG_NUMBER, WINHTTP_QUERY_STATUS_CODE,
    WinHttpAddRequestHeaders, WinHttpCloseHandle, WinHttpConnect, WinHttpOpen, WinHttpOpenRequest,
    WinHttpQueryDataAvailable, WinHttpQueryHeaders, WinHttpReadData, WinHttpReceiveResponse, WinHttpSendRequest,
    WinHttpSetTimeouts,
};
use windows::core::{HSTRING, PCWSTR};

use crate::dll_lookup::HIP_DLL;
use crate::sha256::Sha256;
use crate::whole_file::written_whole;
use crate::win32_display_adapters::display_adapters;

pub const PACKAGE_URL: &str =
    "https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/rocm_sdk_core-7.2.1-py3-none-win_amd64.whl";
pub const PACKAGE_SIZE: u64 = 43_940_120;
pub const PACKAGE_SHA256: &str = "c0284343be3311838d6b058c2232de96ae0be3e0a6c36f68eb5216f125e4941d";
pub const COMGR_DLL: &str = "amd_comgr0702.dll";

const CHUNK_BYTES: u64 = 4 << 20;

static CARDS_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)^PCI\\VEN_1002&DEV_(73[14A-F]|74[2-9]|75[59])").unwrap());
static BUILT_IN_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)^PCI\\VEN_1002&DEV_(1681|164D|15BF|15C8|190[012]|150E|1586|1114)").unwrap());

/// A single raw-deflate member slice inside the fetched package prefix.
#[derive(Clone, Copy, Debug)]
pub struct PackageMember {
    pub filename: &'static str,
    pub offset: usize,
    pub compressed_len: usize,
}

/// Pinned ROCm runtime package specification (parameterizable for tests).
#[derive(Clone, Debug)]
pub struct AmdRuntimeSpec {
    pub url: String,
    pub size: u64,
    pub sha256: String,
    pub files: Vec<PackageMember>,
}

impl AmdRuntimeSpec {
    pub fn pinned() -> Self {
        Self {
            url: PACKAGE_URL.to_owned(),
            size: PACKAGE_SIZE,
            sha256: PACKAGE_SHA256.to_owned(),
            files: vec![
                PackageMember { filename: "amd_comgr0702.dll", offset: 394, compressed_len: 39_349_305 },
                PackageMember { filename: HIP_DLL, offset: 39_349_762, compressed_len: 4_590_358 },
            ],
        }
    }
}

/// Failure modes while fetching or installing hardware runtime files.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FetchError {
    /// Network or server could not be reached (retry when back online).
    Offline(String),
    /// Transient I/O or lock error (retry with exponential backoff).
    Transient(String),
    /// Downloaded bytes failed SHA-256 or deflate verification (stop retrying until next launch).
    Damaged(String),
}

impl fmt::Display for FetchError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Offline(m) | Self::Transient(m) | Self::Damaged(m) => f.write_str(m),
        }
    }
}

impl std::error::Error for FetchError {}

/// Returns the name of a Radeon adapter that native kernels support, prioritizing discrete cards over iGPUs.
pub fn radeon_here() -> Option<String> {
    radeon_from_adapters(&display_adapters())
}

/// Pure testable matcher for supported AMD Radeon PCI IDs (discrete cards first, then integrated GPUs).
pub fn radeon_from_adapters(adapters: &[(String, String)]) -> Option<String> {
    for pattern in [&*CARDS_RE, &*BUILT_IN_RE] {
        if let Some((name, _)) = adapters.iter().find(|(_, ids)| pattern.is_match(ids)) {
            return Some(name.clone());
        }
    }
    None
}

/// User-facing status line while waiting to download AMD's 44 MB runtime.
pub fn still_to_come(radeon: &str) -> String {
    let mb = PACKAGE_SIZE / 1_000_000 + 1;
    format!("Skryb needs another {mb} MB to use your {radeon}, and gets them when you're online.")
}

/// Minimal HTTP Range client interface for fetching AMD's runtime (mocked in unit tests).
pub trait RangeHttpClient: Send + Sync {
    /// Probes connectivity via HTTP HEAD (returns `Err(FetchError::Offline)` when unreachable).
    fn check_online(&self, url: &str) -> std::result::Result<(), FetchError>;
    /// Fetches inclusive byte range `[start, end]`, failing if the server does not return `206`.
    fn get_range(&self, url: &str, start: u64, end: u64) -> std::result::Result<Vec<u8>, FetchError>;
}

/// Returns whether both required runtime DLLs (`amdhip64_7.dll` and `amd_comgr0702.dll`) are installed in `dest_dir`.
pub fn is_amd_runtime_installed(dest_dir: &Path) -> bool {
    dest_dir.join(HIP_DLL).is_file() && dest_dir.join(COMGR_DLL).is_file()
}

pub fn fetch_amd_runtime_with(
    client: &dyn RangeHttpClient,
    spec: &AmdRuntimeSpec,
    dest_dir: &Path,
) -> std::result::Result<(), FetchError> {
    if is_amd_runtime_installed(dest_dir) {
        return Ok(());
    }
    let staged = staged_package(spec, dest_dir);
    let (prefix, went_on) = bring_package(client, spec, &staged)?;
    let prefix = match checked(prefix, spec) {
        Err(FetchError::Damaged(why)) => {
            fs::remove_file(&staged).map_err(transient)?;
            if !went_on {
                return Err(FetchError::Damaged(why));
            }
            log::warn!("{why} Some of it was from an earlier try, so all of it comes again.");
            let (prefix, _) = bring_package(client, spec, &staged)?;
            checked(prefix, spec).inspect_err(|_| drop(fs::remove_file(&staged)))?
        }
        checked => checked?,
    };

    // Decompress both members in memory before touching `dest_dir` so corrupt deflate never leaves a partial folder.
    let mut extracted = Vec::with_capacity(spec.files.len());
    for member in &spec.files {
        let slice_end = member
            .offset
            .checked_add(member.compressed_len)
            .filter(|&e| e <= prefix.len())
            .ok_or_else(|| FetchError::Damaged(format!("{} offset out of bounds", member.filename)))?;
        let compressed = &prefix[member.offset..slice_end];
        let mut decoder = DeflateDecoder::new(compressed);
        let mut raw = Vec::new();
        decoder
            .read_to_end(&mut raw)
            .map_err(|e| FetchError::Damaged(format!("{} is damaged: {e}", member.filename)))?;
        extracted.push((member.filename, raw));
    }

    fs::create_dir_all(dest_dir).map_err(|e| FetchError::Transient(e.to_string()))?;
    for (filename, bytes) in extracted {
        let target = dest_dir.join(filename);
        written_whole(&target, |staged| fs::write(staged, &bytes)).map_err(|e| FetchError::Transient(e.to_string()))?;
    }
    if let Err(error) = fs::remove_file(&staged) {
        log::warn!("Couldn't delete {}: {error}", staged.display());
    }
    Ok(())
}

/// Beside `dest_dir`, which only ever has whole files. Another package has another name.
fn staged_package(spec: &AmdRuntimeSpec, dest_dir: &Path) -> PathBuf {
    dest_dir.with_file_name(format!("{}.part", &spec.sha256[..16]))
}

/// The bytes of the package, and whether some of them were there from an earlier try.
fn bring_package(
    client: &dyn RangeHttpClient,
    spec: &AmdRuntimeSpec,
    staged: &Path,
) -> std::result::Result<(Vec<u8>, bool), FetchError> {
    if let Some(folder) = staged.parent() {
        fs::create_dir_all(folder).map_err(transient)?;
    }
    let mut file = File::options().read(true).append(true).create(true).open(staged).map_err(transient)?;
    let mut package = Vec::with_capacity(spec.size as usize);
    file.read_to_end(&mut package).map_err(transient)?;
    package.truncate(spec.size as usize);
    let went_on = !package.is_empty();
    while (package.len() as u64) < spec.size {
        let start = package.len() as u64;
        let end = (start + CHUNK_BYTES - 1).min(spec.size - 1);
        let chunk = client.get_range(&spec.url, start, end)?;
        let expected = (end - start + 1) as usize;
        if chunk.len() != expected {
            return Err(FetchError::Transient(format!(
                "short range response: expected {expected} bytes, got {}",
                chunk.len()
            )));
        }
        file.write_all(&chunk).map_err(transient)?;
        package.extend_from_slice(&chunk);
    }
    Ok((package, went_on))
}

fn checked(package: Vec<u8>, spec: &AmdRuntimeSpec) -> std::result::Result<Vec<u8>, FetchError> {
    let mut hasher = Sha256::new();
    hasher.update(&package);
    let actual_sha = hasher.finalize_hex();
    if !actual_sha.eq_ignore_ascii_case(&spec.sha256) {
        return Err(FetchError::Damaged(format!(
            "The downloaded runtime is damaged (expected {}, got {actual_sha}).",
            spec.sha256
        )));
    }
    Ok(package)
}

fn transient(error: io::Error) -> FetchError {
    FetchError::Transient(error.to_string())
}

/// Windows WinHTTP implementation of [`RangeHttpClient`] (zero external HTTP crate dependencies).
pub struct WinHttpClient;

impl RangeHttpClient for WinHttpClient {
    fn check_online(&self, url: &str) -> std::result::Result<(), FetchError> {
        let (host, port, path, secure) = parse_url(url)?;
        let _ = winhttp_request(&host, port, &path, secure, "HEAD", None, Some(0))?;
        Ok(())
    }

    fn get_range(&self, url: &str, start: u64, end: u64) -> std::result::Result<Vec<u8>, FetchError> {
        let (host, port, path, secure) = parse_url(url)?;
        let expected = end
            .checked_sub(start)
            .and_then(|d| d.checked_add(1))
            .and_then(|n| usize::try_from(n).ok())
            .ok_or_else(|| FetchError::Transient(format!("invalid byte range {start}..={end}")))?;
        let header = format!("Range: bytes={start}-{end}\r\n");
        let (status, body) = winhttp_request(&host, port, &path, secure, "GET", Some(&header), Some(expected))?;
        if status != 206 {
            return Err(FetchError::Transient(format!(
                "The server of {url} returned HTTP {status} instead of 206 Partial Content"
            )));
        }
        Ok(body)
    }
}

fn parse_url(url: &str) -> std::result::Result<(String, u16, String, bool), FetchError> {
    let (secure, rest, default_port) = if let Some(r) = url.strip_prefix("https://") {
        (true, r, 443u16)
    } else if let Some(r) = url.strip_prefix("http://") {
        (false, r, 80u16)
    } else {
        return Err(FetchError::Transient(format!("unsupported URL scheme: {url}")));
    };
    let (host_port, path) = match rest.find('/') {
        Some(idx) => (&rest[..idx], &rest[idx..]),
        None => (rest, "/"),
    };
    let (host, port) = match host_port.rsplit_once(':') {
        Some((h, p)) => (h, p.parse::<u16>().unwrap_or(default_port)),
        None => (host_port, default_port),
    };
    Ok((host.to_owned(), port, path.to_owned(), secure))
}

struct WinHttpHandle(*mut std::ffi::c_void);
impl Drop for WinHttpHandle {
    fn drop(&mut self) {
        if !self.0.is_null() {
            let _ = unsafe { WinHttpCloseHandle(self.0) };
        }
    }
}

fn winhttp_request(
    host: &str,
    port: u16,
    path: &str,
    secure: bool,
    method: &str,
    extra_header: Option<&str>,
    max_bytes: Option<usize>,
) -> std::result::Result<(u32, Vec<u8>), FetchError> {
    let agent = HSTRING::from("Skryb");
    let session =
        unsafe { WinHttpOpen(&agent, WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY, PCWSTR::null(), PCWSTR::null(), 0) };
    if session.is_null() {
        return Err(FetchError::Offline("WinHttpOpen failed".into()));
    }
    let _session = WinHttpHandle(session);
    let _ = unsafe { WinHttpSetTimeouts(session, 15_000, 15_000, 30_000, 30_000) };

    let host_w = HSTRING::from(host);
    let connect = unsafe { WinHttpConnect(session, &host_w, port, 0) };
    if connect.is_null() {
        return Err(FetchError::Offline(format!("Could not connect to {host}")));
    }
    let _connect = WinHttpHandle(connect);

    let method_w = HSTRING::from(method);
    let path_w = HSTRING::from(path);
    let flags = if secure { WINHTTP_FLAG_SECURE } else { Default::default() };
    let req = unsafe {
        WinHttpOpenRequest(connect, &method_w, &path_w, PCWSTR::null(), PCWSTR::null(), std::ptr::null(), flags)
    };
    if req.is_null() {
        return Err(FetchError::Offline(format!("Could not open request to {host}")));
    }
    let _req = WinHttpHandle(req);

    if let Some(hdr) = extra_header {
        let hdr_w = HSTRING::from(hdr);
        unsafe {
            WinHttpAddRequestHeaders(req, &hdr_w, 0x2000_0000 /* WINHTTP_ADDREQ_FLAG_ADD */)
        }
        .map_err(|e| FetchError::Transient(e.message()))?;
    }

    unsafe { WinHttpSendRequest(req, None, None, 0, 0, 0) }.map_err(|e| FetchError::Offline(e.message()))?;
    unsafe { WinHttpReceiveResponse(req, std::ptr::null_mut()) }.map_err(|e| FetchError::Offline(e.message()))?;

    let mut status = 0u32;
    let mut status_len = std::mem::size_of::<u32>() as u32;
    unsafe {
        WinHttpQueryHeaders(
            req,
            WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER,
            PCWSTR::null(),
            Some((&mut status as *mut u32).cast()),
            &mut status_len,
            std::ptr::null_mut(),
        )
    }
    .map_err(|e| FetchError::Transient(e.message()))?;

    let mut body = Vec::new();
    if method != "HEAD" {
        loop {
            let mut avail = 0u32;
            unsafe { WinHttpQueryDataAvailable(req, &mut avail) }.map_err(|e| FetchError::Offline(e.message()))?;
            if avail == 0 {
                break;
            }
            if let Some(cap) = max_bytes {
                let remaining = cap.saturating_sub(body.len());
                if remaining == 0 || (avail as usize) > remaining {
                    return Err(FetchError::Transient(format!("range response exceeded expected {cap} bytes")));
                }
            }
            let start = body.len();
            body.resize(start + avail as usize, 0);
            let mut read = 0u32;
            unsafe { WinHttpReadData(req, body[start..].as_mut_ptr().cast(), avail, &mut read) }
                .map_err(|e| FetchError::Offline(e.message()))?;
            body.truncate(start + read as usize);
            if read == 0 {
                break;
            }
        }
    }
    Ok((status, body))
}

#[cfg(test)]
mod tests {
    use std::io::Write;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use flate2::Compression;
    use flate2::write::DeflateEncoder;

    use super::*;
    use crate::sha256::sha256_hex;

    static SEQ: AtomicUsize = AtomicUsize::new(0);

    fn temp_dir(tag: &str) -> std::path::PathBuf {
        let n = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("skryb-amdrt-{tag}-{}-{n}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn pci(ids: &str) -> String {
        format!(r"PCI\{ids}&SUBSYS_04E11043&REV_C7")
    }

    #[test]
    fn supported_and_unsupported_radeon_pci_ids_match_python() {
        let supported = [
            ("AMD Radeon RX 5700 XT", "VEN_1002&DEV_731F"),
            ("AMD Radeon RX 5500 XT", "VEN_1002&DEV_7340"),
            ("AMD Radeon RX 6900 XT", "VEN_1002&DEV_73BF"),
            ("AMD Radeon RX 6800", "VEN_1002&DEV_73A5"),
            ("AMD Radeon RX 6700 XT", "VEN_1002&DEV_73DF"),
            ("AMD Radeon RX 6600", "VEN_1002&DEV_73FF"),
            ("AMD Radeon PRO W6600", "VEN_1002&DEV_73E3"),
            ("AMD Radeon RX 6400", "VEN_1002&DEV_743F"),
            ("AMD Radeon(TM) 680M", "VEN_1002&DEV_1681"),
            ("AMD Radeon RX 7900 XTX", "VEN_1002&DEV_744C"),
            ("AMD Radeon RX 7800 XT", "VEN_1002&DEV_747E"),
            ("AMD Radeon RX 7600", "VEN_1002&DEV_7480"),
            ("AMD Radeon 780M Graphics", "ven_1002&dev_15bf"),
            ("AMD Radeon(TM) 890M Graphics", "VEN_1002&DEV_150E"),
            ("AMD Radeon RX 9070 XT", "VEN_1002&DEV_7550"),
            ("AMD Radeon RX 9060 XT", "VEN_1002&DEV_7590"),
        ];
        for (name, ids) in supported {
            let adapters = vec![
                ("Microsoft Remote Display Adapter".into(), String::new()),
                (name.into(), pci(ids)),
                (name.into(), pci(ids)),
            ];
            assert_eq!(radeon_from_adapters(&adapters).as_deref(), Some(name));
        }

        let unsupported = [
            ("AMD Radeon(TM) Graphics", pci("VEN_1002&DEV_164E")),
            ("AMD Radeon(TM) Graphics", pci("VEN_1002&DEV_1638")),
            ("Radeon RX 580 Series", pci("VEN_1002&DEV_67DF")),
            ("AMD Radeon VII", pci("VEN_1002&DEV_66AF")),
            ("AMD Radeon Pro V520", pci("VEN_1002&DEV_7362")),
            ("NVIDIA GeForce RTX 3060", pci("VEN_10DE&DEV_7480")),
            ("Intel(R) UHD Graphics 770", pci("VEN_8086&DEV_4680")),
            ("Microsoft Basic Display Adapter", r"ROOT\BasicDisplay".into()),
        ];
        for (name, ids) in unsupported {
            assert_eq!(radeon_from_adapters(&[(name.into(), ids)]), None);
        }

        // Discrete laptop card beats built-in iGPU even when listed after it.
        let both = vec![
            ("AMD Radeon 780M Graphics".into(), pci("VEN_1002&DEV_15BF")),
            ("AMD Radeon RX 7600M XT".into(), pci("VEN_1002&DEV_7480")),
        ];
        assert_eq!(radeon_from_adapters(&both).as_deref(), Some("AMD Radeon RX 7600M XT"));
    }

    #[test]
    fn still_to_come_names_card_and_44_mb() {
        assert_eq!(
            still_to_come("AMD Radeon RX 6600"),
            "Skryb needs another 44 MB to use your AMD Radeon RX 6600, and gets them when you're online."
        );
    }

    fn deflate_raw(data: &[u8]) -> Vec<u8> {
        let mut enc = DeflateEncoder::new(Vec::new(), Compression::default());
        enc.write_all(data).unwrap();
        enc.finish().unwrap()
    }

    struct FakeServer {
        blob: Vec<u8>,
        asked: Mutex<Vec<(u64, u64)>>,
        breaks_off_at: u64,
    }

    impl FakeServer {
        fn with(blob: Vec<u8>) -> Self {
            Self { blob, asked: Mutex::default(), breaks_off_at: u64::MAX }
        }

        fn asked_from(&self) -> Vec<u64> {
            self.asked.lock().unwrap().iter().map(|&(start, _)| start).collect()
        }
    }

    impl RangeHttpClient for FakeServer {
        fn check_online(&self, _url: &str) -> std::result::Result<(), FetchError> {
            Ok(())
        }
        fn get_range(&self, _url: &str, start: u64, end: u64) -> std::result::Result<Vec<u8>, FetchError> {
            self.asked.lock().unwrap().push((start, end));
            if start >= self.breaks_off_at {
                return Err(FetchError::Offline("The connection was closed.".into()));
            }
            Ok(self.blob[start as usize..=end as usize].to_vec())
        }
    }

    #[test]
    fn a_download_that_broke_off_goes_on_from_there_and_starts_over_when_that_part_is_damaged() {
        let hip_bytes = b"MZ-fake-hip-payload-abcdefghij".to_vec();
        let packed = deflate_raw(&hip_bytes);
        let mut blob: Vec<u8> = (0..2 * CHUNK_BYTES).map(|at| (at % 251) as u8).collect();
        let offset = blob.len();
        blob.extend_from_slice(&packed);
        let spec = AmdRuntimeSpec {
            url: "https://example.invalid/rocm.whl".into(),
            size: blob.len() as u64,
            sha256: sha256_hex(&blob),
            files: vec![PackageMember { filename: HIP_DLL, offset, compressed_len: packed.len() }],
        };
        let dir = temp_dir("broken-off");
        let dest = dir.join("amd-runtime").join("bin");

        let breaks_off = FakeServer { breaks_off_at: CHUNK_BYTES, ..FakeServer::with(blob.clone()) };
        let error = fetch_amd_runtime_with(&breaks_off, &spec, &dest).unwrap_err();
        assert!(matches!(error, FetchError::Offline(_)), "{error:?}");
        assert!(!dest.exists());
        let server = FakeServer::with(blob.clone());
        fetch_amd_runtime_with(&server, &spec, &dest).unwrap();
        assert_eq!(server.asked_from(), [CHUNK_BYTES, 2 * CHUNK_BYTES]);
        assert_eq!(fs::read(dest.join(HIP_DLL)).unwrap(), hip_bytes);
        let left: Vec<_> = fs::read_dir(dir.join("amd-runtime")).unwrap().map(|one| one.unwrap().file_name()).collect();
        assert_eq!(left, ["bin"]);

        // As after a power cut, which can leave zeros in the file.
        fs::remove_dir_all(&dest).unwrap();
        fs::write(staged_package(&spec, &dest), vec![0; CHUNK_BYTES as usize]).unwrap();
        let server = FakeServer::with(blob);
        fetch_amd_runtime_with(&server, &spec, &dest).unwrap();
        assert_eq!(server.asked_from(), [CHUNK_BYTES, 2 * CHUNK_BYTES, 0, CHUNK_BYTES, 2 * CHUNK_BYTES]);
        assert_eq!(fs::read(dest.join(HIP_DLL)).unwrap(), hip_bytes);
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn range_fetch_extracts_both_dlls_and_rejects_tampered_sha256() {
        let comgr_bytes = b"MZ-fake-comgr-payload-1234567890".to_vec();
        let hip_bytes = b"MZ-fake-hip-payload-abcdefghij".to_vec();
        let c1 = deflate_raw(&comgr_bytes);
        let c2 = deflate_raw(&hip_bytes);

        let mut blob = vec![0u8; 64]; // simulated zip local header
        let off1 = blob.len();
        blob.extend_from_slice(&c1);
        blob.extend_from_slice(&[0u8; 32]); // gap between members
        let off2 = blob.len();
        blob.extend_from_slice(&c2);
        let needed = blob.len();
        blob.extend_from_slice(&[0xEE; 512]); // trailing 600 MB never fetched

        let spec = AmdRuntimeSpec {
            url: "https://example.invalid/rocm.whl".into(),
            size: needed as u64,
            sha256: sha256_hex(&blob[..needed]),
            files: vec![
                PackageMember { filename: "amd_comgr0702.dll", offset: off1, compressed_len: c1.len() },
                PackageMember { filename: HIP_DLL, offset: off2, compressed_len: c2.len() },
            ],
        };

        // 1. Clean fetch into a Unicode folder extracts both DLLs and never reads past `needed - 1`.
        let dir = temp_dir("ok");
        let dest = dir.join("Zo\u{00EB} \u{0141}ukasz").join("amd-runtime").join("bin");
        let server = FakeServer::with(blob.clone());
        fetch_amd_runtime_with(&server, &spec, &dest).unwrap();

        assert_eq!(fs::read(dest.join("amd_comgr0702.dll")).unwrap(), comgr_bytes);
        assert_eq!(fs::read(dest.join(HIP_DLL)).unwrap(), hip_bytes);
        let max_end = server.asked.lock().unwrap().iter().map(|&(_, e)| e).max().unwrap();
        assert_eq!(max_end, needed as u64 - 1);
        assert!(is_amd_runtime_installed(&dest));

        // Partial installation (only one of the two DLLs) reports false.
        let partial = dir.join("partial");
        fs::create_dir_all(&partial).unwrap();
        fs::write(partial.join(HIP_DLL), b"only-hip").unwrap();
        assert!(!is_amd_runtime_installed(&partial));
        fs::write(partial.join(COMGR_DLL), b"comgr").unwrap();
        assert!(is_amd_runtime_installed(&partial));

        // 2. Tampered package is rejected and `dest2` is never created.
        let mut tampered = blob;
        tampered[off1] ^= 0xFF;
        let server_bad = FakeServer::with(tampered);
        let dest2 = dir.join("tampered").join("bin");
        let err = fetch_amd_runtime_with(&server_bad, &spec, &dest2).unwrap_err();
        assert!(matches!(err, FetchError::Damaged(_)));
        assert!(!dest2.exists());

        let _ = fs::remove_dir_all(dir);
    }
}
