//! Pinned OpenVINO wheel download, DLL-only extraction, and hardware-change cleanup.

use std::collections::HashSet;
use std::fs::{self, File};
use std::io::{self, Read, Seek, SeekFrom};
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;

use crc32fast::Hasher as Crc32;
use flate2::read::DeflateDecoder;
use serde::Deserialize;
use skryb_download::{Archive, ArchiveDownloader, ArchivesJob, Failure};

use crate::{OpenVinoError, Result, remove_readonly_dir_all, write_atomic};

/// Embedded pinned package manifest ported from `openvino_files.json`.
pub const OPENVINO_FILES_JSON: &str = r#"[
 {
  "url": "https://files.pythonhosted.org/packages/ae/4f/8f8da7581d2e96dff8f372cc5fc452799a407789e7a0922abf4e702a2896/openvino-2026.5.1-23908-cp312-cp312-win_amd64.whl",
  "size": 87603817,
  "sha256": "4820625a8b4e1070738ada559b0007200e6942fd73694102cef897397a1aa969"
 }
]"#;

/// What the pinned wheel leaves beside its files when all of it is unpacked, as a Skryb in Python did.
const SAME_VERSION: &str = "openvino-2026.5.1.dist-info";

/// Landmark file confirming the C runtime DLLs are installed.
pub const RUNTIME_LANDMARK: &str = "openvino_c.dll";

/// Runtime DLLs and plugin data extracted from `openvino/libs/` inside the pinned wheel.
pub const RUNTIME_ALLOWLIST: &[&str] = &[
    "openvino_c.dll",
    "openvino.dll",
    "openvino_ir_frontend.dll",
    "openvino_intel_cpu_plugin.dll",
    "openvino_intel_gpu_plugin.dll",
    "openvino_intel_npu_plugin.dll",
    "openvino_intel_npu_compiler.dll",
    "openvino_intel_npu_compiler_loader.dll",
    "openvino_intel_npu_vm_runtime.dll",
    "tbb12.dll",
    "tbbbind_2_5.dll",
    "tbbmalloc.dll",
    "tbbmalloc_proxy.dll",
    "cache.json",
    "plugins.xml",
];

const ZIP_EOCD_SIG: [u8; 4] = [0x50, 0x4b, 0x05, 0x06];
const ZIP_CD_SIG: [u8; 4] = [0x50, 0x4b, 0x01, 0x02];
const ZIP_LOCAL_SIG: [u8; 4] = [0x50, 0x4b, 0x03, 0x04];
const ZIP_STORED: u16 = 0;
const ZIP_DEFLATED: u16 = 8;

#[derive(Deserialize)]
struct ManifestEntry {
    url: String,
    size: u64,
    sha256: String,
}

/// Returns the pinned OpenVINO runtime wheel archive (telemetry wheel intentionally omitted).
pub fn pinned_archives() -> Result<Vec<Archive>> {
    let entries: Vec<ManifestEntry> = serde_json::from_str(OPENVINO_FILES_JSON)?;
    Ok(entries
        .into_iter()
        .filter(|e| !e.url.contains("openvino_telemetry"))
        .map(|e| Archive { url: e.url, size: e.size, sha256: e.sha256 })
        .collect())
}

/// Folder holding the extracted OpenVINO runtime DLLs beneath `models_dir`.
pub fn runtime_dir(models_dir: &Path) -> PathBuf {
    models_dir.join("openvino").join("libs")
}

/// Path to `openvino_c.dll` inside `models_dir`, if installed. One that a Skryb in Python downloaded will do when it is of
/// the same version.
pub fn installed_dll(models_dir: &Path) -> Option<PathBuf> {
    let pythons = models_dir.join("openvino").join("packages");
    let same_version = pythons.join(SAME_VERSION).is_dir().then(|| pythons.join("openvino").join("libs"));
    [Some(runtime_dir(models_dir)), same_version]
        .into_iter()
        .flatten()
        .map(|libs| libs.join(RUNTIME_LANDMARK))
        .find(|dll| dll.is_file())
}

/// Builds an atomic `ArchivesJob` that downloads, SHA-256 checks, and DLL-only extracts the wheel.
pub fn openvino_job(models_dir: &Path, downloader: Arc<dyn ArchiveDownloader>) -> Result<ArchivesJob> {
    let archives = pinned_archives()?;
    let target = runtime_dir(models_dir);
    Ok(ArchivesJob::new("openvino", archives, target, RUNTIME_LANDMARK, downloader).with_unpacker(|wheel, folder| {
        extract_wheel_dlls(wheel, folder).map(|_| ()).map_err(|err| Failure::Unfit(err.to_string()))
    }))
}

const MAX_WHEEL_ENTRY_BYTES: u64 = 256 * 1024 * 1024;
const MAX_CD_BYTES: u64 = 16 * 1024 * 1024;

/// Extracts only allowlisted `openvino/libs/*` DLLs and plugin data from a `.whl` zip into `target_dir`.
pub fn extract_wheel_dlls(wheel_path: &Path, target_dir: &Path) -> Result<Vec<PathBuf>> {
    let allow: HashSet<&str> = RUNTIME_ALLOWLIST.iter().copied().collect();
    let mut file = File::open(wheel_path)?;
    let file_len = file.metadata()?.len();
    let entries = parse_zip_central_directory(&mut file, file_len)?;

    fs::create_dir_all(target_dir)?;
    let mut extracted = Vec::new();
    let mut landmark_entry: Option<ZipEntry> = None;

    for entry in entries {
        validate_zip_entry_name(&entry.name)?;
        if entry.is_symlink {
            return Err(OpenVinoError::damaged_model(format!("Refusing symlink entry {} inside wheel", entry.name)));
        }
        let Some(file_name) = allowlisted_lib_name(&entry.name, &allow) else {
            continue;
        };
        if file_name == RUNTIME_LANDMARK {
            landmark_entry = Some(entry);
            continue;
        }
        let out_path = extract_single_entry(&mut file, &entry, file_len, target_dir, file_name)?;
        extracted.push(out_path);
    }

    let landmark = landmark_entry.ok_or_else(|| {
        OpenVinoError::damaged_model(format!("OpenVINO wheel did not contain openvino/libs/{RUNTIME_LANDMARK}"))
    })?;
    // Extract the landmark DLL last so an interrupted install never appears complete.
    let landmark_path = extract_single_entry(&mut file, &landmark, file_len, target_dir, RUNTIME_LANDMARK)?;
    extracted.push(landmark_path);
    Ok(extracted)
}

fn extract_single_entry(
    file: &mut File,
    entry: &ZipEntry,
    file_len: u64,
    target_dir: &Path,
    file_name: &str,
) -> Result<PathBuf> {
    let payload = read_zip_entry_data(file, entry, file_len)?;
    let mut crc = Crc32::new();
    crc.update(&payload);
    if crc.finalize() != entry.crc32 {
        return Err(OpenVinoError::damaged_model(format!("CRC-32 mismatch while extracting {}", entry.name)));
    }
    let out_path = target_dir.join(file_name);
    write_atomic(&out_path, &payload)?;
    Ok(out_path)
}

fn allowlisted_lib_name<'a>(entry_name: &'a str, allow: &HashSet<&str>) -> Option<&'a str> {
    let rest = entry_name.strip_prefix("openvino/libs/")?;
    if rest.contains('/') || rest.contains('\\') {
        return None;
    }
    allow.contains(rest).then_some(rest)
}

fn validate_zip_entry_name(name: &str) -> Result<()> {
    if name.is_empty() || name.contains('\0') || name.contains('\\') {
        return Err(OpenVinoError::damaged_model(format!("Unsafe zip entry path: {name}")));
    }
    if name.starts_with('/') || name.as_bytes().get(1) == Some(&b':') {
        return Err(OpenVinoError::damaged_model(format!("Absolute zip entry path: {name}")));
    }
    for comp in Path::new(name).components() {
        match comp {
            Component::Normal(_) => {}
            _ => return Err(OpenVinoError::damaged_model(format!("Zip-slip traversal in entry: {name}"))),
        }
    }
    Ok(())
}

struct ZipEntry {
    name: String,
    compression: u16,
    crc32: u32,
    compressed_size: u64,
    uncompressed_size: u64,
    local_header_offset: u64,
    is_symlink: bool,
}

fn parse_zip_central_directory(file: &mut File, file_len: u64) -> Result<Vec<ZipEntry>> {
    if file_len < 22 {
        return Err(OpenVinoError::damaged_model("Wheel archive is too small to be a zip."));
    }
    let tail_len = file_len.min(65_557) as usize;
    let tail_start = file_len - tail_len as u64;
    file.seek(SeekFrom::Start(tail_start))?;
    let mut tail = vec![0_u8; tail_len];
    file.read_exact(&mut tail)?;

    let eocd_rel = tail
        .windows(4)
        .rposition(|w| w == ZIP_EOCD_SIG)
        .ok_or_else(|| OpenVinoError::damaged_model("Wheel archive missing zip central directory."))?;
    if eocd_rel + 22 > tail.len() {
        return Err(OpenVinoError::damaged_model("Truncated zip EOCD record."));
    }
    let eocd_comment_len = u16::from_le_bytes([tail[eocd_rel + 20], tail[eocd_rel + 21]]) as usize;
    if eocd_rel + 22 + eocd_comment_len != tail.len() {
        return Err(OpenVinoError::damaged_model("Zip EOCD comment length does not match archive end."));
    }
    let entry_count_raw = u16::from_le_bytes([tail[eocd_rel + 10], tail[eocd_rel + 11]]);
    let cd_size_raw = u32::from_le_bytes(tail[eocd_rel + 12..eocd_rel + 16].try_into().unwrap());
    let cd_offset_raw = u32::from_le_bytes(tail[eocd_rel + 16..eocd_rel + 20].try_into().unwrap());
    if entry_count_raw == u16::MAX || cd_size_raw == u32::MAX || cd_offset_raw == u32::MAX {
        return Err(OpenVinoError::damaged_model("ZIP64 wheel archives are not supported."));
    }
    let entry_count = entry_count_raw as usize;
    let cd_size = cd_size_raw as u64;
    let cd_offset = cd_offset_raw as u64;
    if cd_size > MAX_CD_BYTES {
        return Err(OpenVinoError::damaged_model("Zip central directory exceeds safety limit."));
    }

    if cd_offset.checked_add(cd_size).is_none_or(|end| end > file_len) {
        return Err(OpenVinoError::damaged_model("Zip central directory extends past EOF."));
    }
    file.seek(SeekFrom::Start(cd_offset))?;
    let mut cd = vec![0_u8; cd_size as usize];
    file.read_exact(&mut cd)?;

    let mut entries = Vec::with_capacity(entry_count);
    let mut pos = 0_usize;
    for _ in 0..entry_count {
        if pos + 46 > cd.len() || cd[pos..pos + 4] != ZIP_CD_SIG {
            return Err(OpenVinoError::damaged_model("Corrupt zip central directory header."));
        }
        let version_made_by = u16::from_le_bytes([cd[pos + 4], cd[pos + 5]]);
        let compression = u16::from_le_bytes([cd[pos + 10], cd[pos + 11]]);
        let crc32 = u32::from_le_bytes(cd[pos + 16..pos + 20].try_into().unwrap());
        let compressed_raw = u32::from_le_bytes(cd[pos + 20..pos + 24].try_into().unwrap());
        let uncompressed_raw = u32::from_le_bytes(cd[pos + 24..pos + 28].try_into().unwrap());
        let name_len = u16::from_le_bytes([cd[pos + 28], cd[pos + 29]]) as usize;
        let extra_len = u16::from_le_bytes([cd[pos + 30], cd[pos + 31]]) as usize;
        let comment_len = u16::from_le_bytes([cd[pos + 32], cd[pos + 33]]) as usize;
        let ext_attrs = u32::from_le_bytes(cd[pos + 38..pos + 42].try_into().unwrap());
        let local_offset_raw = u32::from_le_bytes(cd[pos + 42..pos + 46].try_into().unwrap());
        if compressed_raw == u32::MAX || uncompressed_raw == u32::MAX || local_offset_raw == u32::MAX {
            return Err(OpenVinoError::damaged_model("ZIP64 wheel entry is not supported."));
        }
        let compressed_size = compressed_raw as u64;
        let uncompressed_size = uncompressed_raw as u64;
        let local_header_offset = local_offset_raw as u64;
        if pos + 46 + name_len + extra_len + comment_len > cd.len() {
            return Err(OpenVinoError::damaged_model("Truncated zip central directory entry."));
        }
        let name = String::from_utf8(cd[pos + 46..pos + 46 + name_len].to_vec())
            .map_err(|_| OpenVinoError::damaged_model("Non-UTF8 entry name in wheel zip."))?;
        let unix_mode = (ext_attrs >> 16) & 0o170000;
        let is_symlink = (version_made_by >> 8) == 3 && unix_mode == 0o120000;
        entries.push(ZipEntry {
            name,
            compression,
            crc32,
            compressed_size,
            uncompressed_size,
            local_header_offset,
            is_symlink,
        });
        pos += 46 + name_len + extra_len + comment_len;
    }
    Ok(entries)
}

fn read_zip_entry_data(file: &mut File, entry: &ZipEntry, file_len: u64) -> Result<Vec<u8>> {
    if entry.local_header_offset + 30 > file_len {
        return Err(OpenVinoError::damaged_model("Zip local header offset out of bounds."));
    }
    file.seek(SeekFrom::Start(entry.local_header_offset))?;
    let mut header = [0_u8; 30];
    file.read_exact(&mut header)?;
    if header[0..4] != ZIP_LOCAL_SIG {
        return Err(OpenVinoError::damaged_model("Invalid zip local file header signature."));
    }
    let name_len = u16::from_le_bytes([header[26], header[27]]) as u64;
    let extra_len = u16::from_le_bytes([header[28], header[29]]) as u64;
    let data_start = entry.local_header_offset + 30 + name_len + extra_len;
    if entry.compressed_size > MAX_WHEEL_ENTRY_BYTES || entry.uncompressed_size > MAX_WHEEL_ENTRY_BYTES {
        return Err(OpenVinoError::damaged_model(format!(
            "Zip entry {} exceeds {} byte size cap.",
            entry.name, MAX_WHEEL_ENTRY_BYTES
        )));
    }
    if data_start.checked_add(entry.compressed_size).is_none_or(|end| end > file_len) {
        return Err(OpenVinoError::damaged_model("Zip entry payload extends past EOF."));
    }
    file.seek(SeekFrom::Start(data_start))?;
    let mut compressed = vec![0_u8; entry.compressed_size as usize];
    file.read_exact(&mut compressed)?;

    match entry.compression {
        ZIP_STORED => {
            if compressed.len() as u64 != entry.uncompressed_size {
                return Err(OpenVinoError::damaged_model("Stored zip entry size mismatch."));
            }
            Ok(compressed)
        }
        ZIP_DEFLATED => {
            let limit = entry.uncompressed_size.min(MAX_WHEEL_ENTRY_BYTES);
            let mut decoder = DeflateDecoder::new(&compressed[..]).take(limit + 1);
            let mut out = Vec::with_capacity(limit.min(4 * 1024 * 1024) as usize);
            decoder.read_to_end(&mut out)?;
            if out.len() as u64 > limit {
                return Err(OpenVinoError::damaged_model(format!(
                    "Inflated zip entry {} exceeded declared size limit.",
                    entry.name
                )));
            }
            if out.len() as u64 != entry.uncompressed_size {
                return Err(OpenVinoError::damaged_model("Inflated zip entry size mismatch."));
            }
            Ok(out)
        }
        other => Err(OpenVinoError::damaged_model(format!("Unsupported zip compression method {other}"))),
    }
}

/// Deletes the downloaded OpenVINO runtime and per-model `.openvino` caches once hardware no longer needs them.
pub fn delete_unneeded_openvino(models_dir: &Path, needed: bool, runtime_loaded: bool) -> io::Result<()> {
    if needed || runtime_loaded {
        return Ok(());
    }
    delete_unless_in_use(&models_dir.join("openvino"), models_dir);
    delete_openvino_caches_under(models_dir)?;
    Ok(())
}

fn is_link_reparse(path: &Path, meta: &fs::Metadata) -> bool {
    use std::os::windows::ffi::OsStrExt;
    use std::os::windows::fs::MetadataExt;
    use windows::Win32::Foundation::INVALID_HANDLE_VALUE;
    use windows::Win32::Storage::FileSystem::{FindClose, FindFirstFileW, WIN32_FIND_DATAW};
    use windows::core::PCWSTR;
    const REPARSE: u32 = 0x400;
    const IO_REPARSE_TAG_MOUNT_POINT: u32 = 0xA000_0003;
    const IO_REPARSE_TAG_SYMLINK: u32 = 0xA000_000C;

    if (meta.file_attributes() & REPARSE) == 0 {
        return false;
    }
    if meta.file_type().is_symlink() {
        return true;
    }
    let mut wide: Vec<u16> = path.as_os_str().encode_wide().collect();
    while wide.len() > 1 && (wide[wide.len() - 1] == b'\\' as u16 || wide[wide.len() - 1] == b'/' as u16) {
        if wide.len() == 3 && wide[1] == b':' as u16 {
            break;
        }
        wide.pop();
    }
    wide.push(0);
    let mut data = WIN32_FIND_DATAW::default();
    let Ok(handle) = (unsafe { FindFirstFileW(PCWSTR(wide.as_ptr()), &mut data) }) else { return true };
    if handle == INVALID_HANDLE_VALUE {
        return true;
    }
    let _ = unsafe { FindClose(handle) };
    matches!(data.dwReserved0, IO_REPARSE_TAG_MOUNT_POINT | IO_REPARSE_TAG_SYMLINK)
}

fn delete_unless_in_use(folder: &Path, parent_dir: &Path) {
    let Ok(meta) = fs::symlink_metadata(folder) else { return };
    let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.subsec_nanos());
    let aside_name = format!(".deleting-ov-{stamp:08x}");
    let is_link = is_link_reparse(folder, &meta);
    if is_link
        && let Ok(behind) = fs::canonicalize(folder)
        && behind.is_dir()
        && let Some(parent) = behind.parent()
    {
        let probe = parent.join(&aside_name);
        if fs::rename(&behind, &probe).is_err() {
            return;
        }
        let _ = fs::rename(&probe, &behind);
        let _ = remove_readonly_dir_all(&behind);
        let _ = fs::remove_dir(folder).or_else(|_| fs::remove_file(folder));
        return;
    }
    let aside = parent_dir.join(&aside_name);
    if fs::rename(folder, &aside).is_ok() {
        let _ = remove_readonly_dir_all(&aside);
    }
}

/// Deletes `models--*/snapshots/*/.openvino` caches, renaming aside inside each snapshot directory so a model
/// linked to another drive stays on the same volume.
fn delete_openvino_caches_under(models_dir: &Path) -> io::Result<()> {
    if !models_dir.is_dir() {
        return Ok(());
    }
    for repo in fs::read_dir(models_dir)? {
        let repo = repo?;
        if !repo.file_name().to_string_lossy().starts_with("models--") {
            continue;
        }
        let snapshots = repo.path().join("snapshots");
        let Ok(snaps) = fs::read_dir(&snapshots) else { continue };
        for snap in snaps.flatten() {
            let snap_path = snap.path();
            if snap_path.is_dir() {
                delete_unless_in_use(&snap_path.join(".openvino"), &snap_path);
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use flate2::Compression;
    use flate2::write::DeflateEncoder;
    use std::io::Write;

    #[test]
    fn the_openvino_that_python_downloaded_is_used_when_it_is_the_same_version() {
        let wheel = &pinned_archives().unwrap()[0].url;
        let version = SAME_VERSION.strip_suffix(".dist-info").unwrap();
        assert!(wheel.contains(&format!("/{version}-")), "{wheel} isn't {version}");

        let models = std::env::temp_dir().join(format!("skryb-ov-pythons-{}", std::process::id()));
        let _ = fs::remove_dir_all(&models);
        let packages = models.join("openvino").join("packages");
        let pythons = packages.join("openvino").join("libs").join(RUNTIME_LANDMARK);
        fs::create_dir_all(pythons.parent().unwrap()).unwrap();
        fs::write(&pythons, "").unwrap();
        fs::create_dir_all(packages.join("openvino-2026.1.0.dist-info")).unwrap();
        assert_eq!(installed_dll(&models), None, "another version may lack what Skryb asks of it");
        fs::create_dir_all(packages.join(SAME_VERSION)).unwrap();
        assert_eq!(installed_dll(&models), Some(pythons));

        let own = runtime_dir(&models).join(RUNTIME_LANDMARK);
        fs::create_dir_all(own.parent().unwrap()).unwrap();
        fs::write(&own, "").unwrap();
        assert_eq!(installed_dll(&models), Some(own));
        let _ = fs::remove_dir_all(&models);
    }

    /// Builds a valid synthetic `.whl` zip archive in memory for testing.
    fn build_synthetic_zip(entries: &[(&str, &[u8], bool, bool)]) -> Vec<u8> {
        let mut out = Vec::new();
        let mut cd = Vec::new();
        for &(name, data, deflate, symlink) in entries {
            let local_offset = out.len() as u32;
            let mut crc = Crc32::new();
            crc.update(data);
            let crc_val = crc.finalize();

            let (method, payload) = if deflate {
                let mut enc = DeflateEncoder::new(Vec::new(), Compression::fast());
                enc.write_all(data).unwrap();
                (ZIP_DEFLATED, enc.finish().unwrap())
            } else {
                (ZIP_STORED, data.to_vec())
            };

            let name_bytes = name.as_bytes();
            out.extend_from_slice(&ZIP_LOCAL_SIG);
            out.extend_from_slice(&20_u16.to_le_bytes());
            out.extend_from_slice(&0_u16.to_le_bytes());
            out.extend_from_slice(&method.to_le_bytes());
            out.extend_from_slice(&0_u16.to_le_bytes());
            out.extend_from_slice(&0_u16.to_le_bytes());
            out.extend_from_slice(&crc_val.to_le_bytes());
            out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
            out.extend_from_slice(&(data.len() as u32).to_le_bytes());
            out.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
            out.extend_from_slice(&0_u16.to_le_bytes());
            out.extend_from_slice(name_bytes);
            out.extend_from_slice(&payload);

            let version_made_by: u16 = if symlink { (3 << 8) | 20 } else { 20 };
            let ext_attrs: u32 = if symlink { 0o120777 << 16 } else { 0 };
            cd.extend_from_slice(&ZIP_CD_SIG);
            cd.extend_from_slice(&version_made_by.to_le_bytes());
            cd.extend_from_slice(&20_u16.to_le_bytes());
            cd.extend_from_slice(&0_u16.to_le_bytes());
            cd.extend_from_slice(&method.to_le_bytes());
            cd.extend_from_slice(&0_u16.to_le_bytes());
            cd.extend_from_slice(&0_u16.to_le_bytes());
            cd.extend_from_slice(&crc_val.to_le_bytes());
            cd.extend_from_slice(&(payload.len() as u32).to_le_bytes());
            cd.extend_from_slice(&(data.len() as u32).to_le_bytes());
            cd.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
            cd.extend_from_slice(&0_u16.to_le_bytes());
            cd.extend_from_slice(&0_u16.to_le_bytes());
            cd.extend_from_slice(&0_u16.to_le_bytes());
            cd.extend_from_slice(&0_u16.to_le_bytes());
            cd.extend_from_slice(&ext_attrs.to_le_bytes());
            cd.extend_from_slice(&local_offset.to_le_bytes());
            cd.extend_from_slice(name_bytes);
        }
        let cd_offset = out.len() as u32;
        let cd_size = cd.len() as u32;
        out.extend_from_slice(&cd);
        out.extend_from_slice(&ZIP_EOCD_SIG);
        out.extend_from_slice(&0_u16.to_le_bytes());
        out.extend_from_slice(&0_u16.to_le_bytes());
        out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
        out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
        out.extend_from_slice(&cd_size.to_le_bytes());
        out.extend_from_slice(&cd_offset.to_le_bytes());
        out.extend_from_slice(&0_u16.to_le_bytes());
        out
    }

    #[test]
    fn manifest_pins_exact_wheel_without_telemetry() {
        let archives = pinned_archives().unwrap();
        assert_eq!(archives.len(), 1);
        assert_eq!(archives[0].size, 87_603_817);
        assert_eq!(archives[0].sha256, "4820625a8b4e1070738ada559b0007200e6942fd73694102cef897397a1aa969");
        assert!(!archives[0].url.contains("telemetry"));
    }

    #[test]
    fn wheel_extractor_keeps_only_allowlisted_dlls() {
        let dir = std::env::temp_dir().join(format!("skryb-ov-whl-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let wheel = dir.join("openvino.whl");
        let bytes = build_synthetic_zip(&[
            ("openvino/libs/openvino_c.dll", b"MZ-c-api", true, false),
            ("openvino/libs/openvino.dll", b"MZ-core", false, false),
            ("openvino/libs/openvino_intel_npu_plugin.dll", b"MZ-npu", true, false),
            ("openvino/libs/openvino_onnx_frontend.dll", b"MZ-unused", true, false),
            ("openvino/libs/openvino.lib", b"import-lib", false, false),
            ("openvino/__init__.py", b"print('python')", true, false),
        ]);
        fs::write(&wheel, &bytes).unwrap();

        let target = dir.join("libs");
        let out = extract_wheel_dlls(&wheel, &target).unwrap();
        assert_eq!(out.last().unwrap().file_name().unwrap(), RUNTIME_LANDMARK);
        let mut names: Vec<String> =
            out.iter().map(|p| p.file_name().unwrap().to_string_lossy().into_owned()).collect();
        names.sort();
        assert_eq!(names, vec!["openvino.dll", "openvino_c.dll", "openvino_intel_npu_plugin.dll"]);
        assert_eq!(fs::read(target.join("openvino_c.dll")).unwrap(), b"MZ-c-api");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn wheel_extractor_rejects_zip_slip_and_symlinks() {
        let dir = std::env::temp_dir().join(format!("skryb-ov-slip-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let slip = dir.join("slip.whl");
        fs::write(
            &slip,
            build_synthetic_zip(&[
                ("openvino/libs/openvino_c.dll", b"ok", false, false),
                ("openvino/libs/../../evil.dll", b"bad", false, false),
            ]),
        )
        .unwrap();
        assert!(extract_wheel_dlls(&slip, &dir.join("out1")).is_err());

        let link = dir.join("link.whl");
        fs::write(&link, build_synthetic_zip(&[("openvino/libs/openvino_c.dll", b"target", false, true)])).unwrap();
        assert!(extract_wheel_dlls(&link, &dir.join("out2")).is_err());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn cleanup_removes_unneeded_runtime_and_readonly_model_caches() {
        let dir = std::env::temp_dir().join(format!("skryb-ov-clean-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let libs = runtime_dir(&dir);
        fs::create_dir_all(&libs).unwrap();
        fs::write(libs.join("openvino_c.dll"), b"dll").unwrap();
        let cache = dir.join("models--a--b").join("snapshots").join("abc").join(".openvino").join("compiled");
        fs::create_dir_all(&cache).unwrap();
        let blob = cache.join("1.blob");
        fs::write(&blob, b"blob").unwrap();
        let mut perms = fs::metadata(&blob).unwrap().permissions();
        perms.set_readonly(true);
        fs::set_permissions(&blob, perms).unwrap();

        // Still loaded in process: leave alone.
        delete_unneeded_openvino(&dir, false, true).unwrap();
        assert!(libs.exists());

        // Not needed and not loaded: remove both runtime and read-only caches.
        delete_unneeded_openvino(&dir, false, false).unwrap();
        assert!(!dir.join("openvino").exists());
        assert!(!dir.join("models--a--b").join("snapshots").join("abc").join(".openvino").exists());
        let _ = fs::remove_dir_all(&dir);
    }
}
