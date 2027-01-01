//! Self-contained ZIP extractor with CRC-32 checks, Zip64 support and path-escape protection.

use std::collections::HashSet;
use std::fs::{self, File};
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

use flate2::read::DeflateDecoder;

use crate::install::InstallError;

const EOCD_SIG: u32 = 0x0605_4b50;
const ZIP64_LOCATOR_SIG: u32 = 0x0706_4b50;
const ZIP64_EOCD_SIG: u32 = 0x0606_4b50;
const CD_SIG: u32 = 0x0201_4b50;
const LFH_SIG: u32 = 0x0403_4b50;
const ZIP64_EXTRA_ID: u16 = 0x0001;
const PARALLEL_UNPACK_BYTES: u64 = 4 * 1024 * 1024;
const UNPACK_BUFFER_BYTES: usize = 1024 * 1024;
const FILE_OPEN_WEIGHT: u64 = 64 * 1024;
const DAMAGED: &str = "The download was damaged. Try again.";

#[derive(Clone, Debug)]
struct Entry {
    name: String,
    method: u16,
    crc32: u32,
    compressed_size: u64,
    uncompressed_size: u64,
    local_header_offset: u64,
    is_dir: bool,
}

/// Extract every file in `archive` safely into `folder`, checking CRC-32 and cancellation.
pub(crate) fn unpack(archive: &Path, folder: &Path, stop: &(dyn Fn() -> bool + Sync)) -> Result<(), InstallError> {
    let entries = read_central_directory(archive)?;
    fs::create_dir_all(folder)?;
    let folder_resolved = folder.canonicalize().unwrap_or_else(|_| folder.to_path_buf());

    let mut dirs = HashSet::new();
    let mut files = Vec::new();
    for entry in entries {
        let Some(target) = safe_zip_target(&folder_resolved, &entry.name)? else { continue };
        if entry.is_dir {
            dirs.insert(target);
        } else {
            if let Some(parent) = target.parent() {
                dirs.insert(parent.to_path_buf());
            }
            files.push((entry, target));
        }
    }
    for dir in dirs {
        fs::create_dir_all(dir)?;
    }
    if files.is_empty() {
        return Ok(());
    }

    let total_uncompressed: u64 = files.iter().map(|(entry, _)| entry.uncompressed_size).sum();
    if files.len() <= 1 || total_uncompressed < PARALLEL_UNPACK_BYTES {
        let mut src = File::open(archive)?;
        for (entry, target) in &files {
            if stop() {
                return Err(InstallError::Stopped);
            }
            extract_entry(&mut src, entry, target, stop)?;
        }
        return Ok(());
    }

    files.sort_by_key(|b| std::cmp::Reverse(b.0.uncompressed_size));
    let workers = std::thread::available_parallelism().map_or(4, usize::from).min(8).min(files.len());
    let mut buckets: Vec<Vec<(Entry, PathBuf)>> = (0..workers).map(|_| Vec::new()).collect();
    let mut weights = vec![0u64; workers];
    for item in files {
        let lightest = (0..workers).min_by_key(|&i| weights[i]).unwrap_or(0);
        weights[lightest] += item.0.uncompressed_size + FILE_OPEN_WEIGHT;
        buckets[lightest].push(item);
    }

    let failed = AtomicBool::new(false);
    let check_stop = || failed.load(Ordering::Acquire) || stop();
    std::thread::scope(|scope| {
        let handles: Vec<_> = buckets
            .into_iter()
            .filter(|bucket| !bucket.is_empty())
            .map(|bucket| {
                let check_stop = &check_stop;
                let failed = &failed;
                scope.spawn(move || -> Result<(), InstallError> {
                    let mut src = File::open(archive)?;
                    for (entry, target) in &bucket {
                        if check_stop() {
                            return Err(InstallError::Stopped);
                        }
                        if let Err(error) = extract_entry(&mut src, entry, target, check_stop) {
                            failed.store(true, Ordering::Release);
                            return Err(error);
                        }
                    }
                    Ok(())
                })
            })
            .collect();
        let mut first_error: Option<InstallError> = None;
        for handle in handles {
            let outcome = match handle.join() {
                Ok(result) => result,
                Err(_) => Err(InstallError::Message(DAMAGED.into())),
            };
            if let Err(error) = outcome {
                let replace = match (&first_error, &error) {
                    (None, _) => true,
                    (Some(InstallError::Stopped), other) if !matches!(other, InstallError::Stopped) => true,
                    _ => false,
                };
                if replace {
                    first_error = Some(error);
                }
            }
        }
        first_error.map_or(Ok(()), Err)
    })
}

fn safe_zip_target(folder_resolved: &Path, member_name: &str) -> Result<Option<PathBuf>, InstallError> {
    let normalized = member_name.replace('\\', "/");
    let stripped = if normalized.len() >= 2
        && normalized.as_bytes()[1] == b':'
        && normalized.as_bytes()[0].is_ascii_alphabetic()
    {
        &normalized[2..]
    } else {
        &normalized
    };
    let mut target = folder_resolved.to_path_buf();
    let mut has_part = false;
    for raw in stripped.split('/') {
        if matches!(raw, "" | "." | "..") {
            continue;
        }
        let cleaned: String =
            raw.chars().map(|c| if matches!(c, ':' | '<' | '>' | '"' | '|' | '?' | '*') { '_' } else { c }).collect();
        let cleaned = cleaned.trim_end_matches(['.', ' ']);
        if cleaned.is_empty() {
            continue;
        }
        target.push(cleaned);
        has_part = true;
    }
    if !has_part {
        return Ok(None);
    }
    if !target.starts_with(folder_resolved) {
        return Err(InstallError::Message(DAMAGED.into()));
    }
    Ok(Some(target))
}

fn read_central_directory(archive: &Path) -> Result<Vec<Entry>, InstallError> {
    let mut file = File::open(archive)?;
    let file_len = file.seek(SeekFrom::End(0))?;
    let search_len = file_len.min(65_557) as usize;
    if search_len < 22 {
        return Err(InstallError::Message(DAMAGED.into()));
    }
    file.seek(SeekFrom::Start(file_len - search_len as u64))?;
    let mut tail = vec![0u8; search_len];
    file.read_exact(&mut tail)?;

    let eocd_rel = (0..=search_len - 22)
        .rev()
        .find(|&i| u32_le(&tail, i) == EOCD_SIG && i + 22 + u16_le(&tail, i + 20) as usize == search_len)
        .ok_or_else(|| InstallError::Message(DAMAGED.into()))?;
    let eocd_abs = file_len - search_len as u64 + eocd_rel as u64;

    let mut cd_entries = u64::from(u16_le(&tail, eocd_rel + 10));
    let mut cd_size = u64::from(u32_le(&tail, eocd_rel + 12));
    let mut cd_offset = u64::from(u32_le(&tail, eocd_rel + 16));

    if (cd_entries == 0xffff || cd_size == 0xffff_ffff || cd_offset == 0xffff_ffff) && eocd_abs >= 20 {
        let mut loc = [0u8; 20];
        file.seek(SeekFrom::Start(eocd_abs - 20))?;
        file.read_exact(&mut loc)?;
        if u32_le(&loc, 0) == ZIP64_LOCATOR_SIG {
            let z64_offset = u64_le(&loc, 8);
            let mut z64 = [0u8; 56];
            file.seek(SeekFrom::Start(z64_offset))?;
            file.read_exact(&mut z64)?;
            if u32_le(&z64, 0) != ZIP64_EOCD_SIG {
                return Err(InstallError::Message(DAMAGED.into()));
            }
            cd_entries = u64_le(&z64, 32);
            cd_size = u64_le(&z64, 40);
            cd_offset = u64_le(&z64, 48);
        }
    }

    if cd_offset.saturating_add(cd_size) > file_len || cd_size > 128 * 1024 * 1024 {
        return Err(InstallError::Message(DAMAGED.into()));
    }
    file.seek(SeekFrom::Start(cd_offset))?;
    let mut cd = vec![0u8; cd_size as usize];
    file.read_exact(&mut cd)?;

    let mut entries = Vec::with_capacity(cd_entries.min(65_536) as usize);
    let mut pos = 0usize;
    for _ in 0..cd_entries {
        if pos + 46 > cd.len() || u32_le(&cd, pos) != CD_SIG {
            return Err(InstallError::Message(DAMAGED.into()));
        }
        let version_made_by = u16_le(&cd, pos + 4);
        let method = u16_le(&cd, pos + 10);
        let crc32 = u32_le(&cd, pos + 16);
        let mut compressed_size = u64::from(u32_le(&cd, pos + 20));
        let mut uncompressed_size = u64::from(u32_le(&cd, pos + 24));
        let name_len = u16_le(&cd, pos + 28) as usize;
        let extra_len = u16_le(&cd, pos + 30) as usize;
        let comment_len = u16_le(&cd, pos + 32) as usize;
        let external_attr = u32_le(&cd, pos + 38);
        let mut local_header_offset = u64::from(u32_le(&cd, pos + 42));
        let end = pos + 46 + name_len + extra_len + comment_len;
        if end > cd.len() {
            return Err(InstallError::Message(DAMAGED.into()));
        }
        // Reject Unix / macOS symlinks (S_IFLNK = 0o120000).
        if matches!(version_made_by >> 8, 3 | 19) && ((external_attr >> 16) & 0o170_000) == 0o120_000 {
            return Err(InstallError::Message(DAMAGED.into()));
        }
        let name = String::from_utf8_lossy(&cd[pos + 46..pos + 46 + name_len]).into_owned();
        let extra = &cd[pos + 46 + name_len..pos + 46 + name_len + extra_len];
        apply_zip64_extra(extra, &mut uncompressed_size, &mut compressed_size, &mut local_header_offset);
        let is_dir = name.ends_with('/') || name.ends_with('\\');
        entries.push(Entry { name, method, crc32, compressed_size, uncompressed_size, local_header_offset, is_dir });
        pos = end;
    }
    Ok(entries)
}

fn apply_zip64_extra(extra: &[u8], uncompressed: &mut u64, compressed: &mut u64, offset: &mut u64) {
    let mut i = 0;
    while i + 4 <= extra.len() {
        let id = u16_le(extra, i);
        let len = u16_le(extra, i + 2) as usize;
        i += 4;
        if i + len > extra.len() {
            break;
        }
        if id == ZIP64_EXTRA_ID {
            let mut p = i;
            if *uncompressed == 0xffff_ffff && p + 8 <= i + len {
                *uncompressed = u64_le(extra, p);
                p += 8;
            }
            if *compressed == 0xffff_ffff && p + 8 <= i + len {
                *compressed = u64_le(extra, p);
                p += 8;
            }
            if *offset == 0xffff_ffff && p + 8 <= i + len {
                *offset = u64_le(extra, p);
            }
            break;
        }
        i += len;
    }
}

fn extract_entry(src: &mut File, entry: &Entry, target: &Path, stop: &dyn Fn() -> bool) -> Result<(), InstallError> {
    src.seek(SeekFrom::Start(entry.local_header_offset))?;
    let mut header = [0u8; 30];
    src.read_exact(&mut header).map_err(|_| InstallError::Message(DAMAGED.into()))?;
    if u32_le(&header, 0) != LFH_SIG {
        return Err(InstallError::Message(DAMAGED.into()));
    }
    let name_len = u64::from(u16_le(&header, 26));
    let extra_len = u64::from(u16_le(&header, 28));
    src.seek(SeekFrom::Start(entry.local_header_offset + 30 + name_len + extra_len))?;

    let mut dst = BufWriter::with_capacity(UNPACK_BUFFER_BYTES, File::create(target)?);
    let mut limited = src.take(entry.compressed_size);
    let (written, crc) = match entry.method {
        0 => copy_checked(&mut limited, &mut dst, entry.uncompressed_size, false, stop)?,
        8 => {
            let mut decoder = DeflateDecoder::new(&mut limited);
            copy_checked(&mut decoder, &mut dst, entry.uncompressed_size, true, stop)?
        }
        _ => return Err(InstallError::Message(DAMAGED.into())),
    };
    dst.flush()?;
    if written != entry.uncompressed_size || crc != entry.crc32 {
        return Err(InstallError::Message(DAMAGED.into()));
    }
    Ok(())
}

fn copy_checked(
    src: &mut impl Read,
    dst: &mut impl Write,
    expected_size: u64,
    is_compressed: bool,
    stop: &dyn Fn() -> bool,
) -> Result<(u64, u32), InstallError> {
    let mut buf = vec![0u8; 64 * 1024];
    let mut hasher = crc32fast::Hasher::new();
    let mut total = 0u64;
    loop {
        if stop() {
            return Err(InstallError::Stopped);
        }
        let n = match src.read(&mut buf) {
            Ok(n) => n,
            Err(error)
                if is_compressed
                    && matches!(
                        error.kind(),
                        std::io::ErrorKind::InvalidInput
                            | std::io::ErrorKind::InvalidData
                            | std::io::ErrorKind::UnexpectedEof
                    ) =>
            {
                return Err(InstallError::Message(DAMAGED.into()));
            }
            Err(error) => return Err(error.into()),
        };
        if n == 0 {
            return Ok((total, hasher.finalize()));
        }
        total = total.saturating_add(n as u64);
        if total > expected_size {
            return Err(InstallError::Message(DAMAGED.into()));
        }
        hasher.update(&buf[..n]);
        dst.write_all(&buf[..n])?;
    }
}

fn u16_le(buf: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([buf[at], buf[at + 1]])
}

fn u32_le(buf: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([buf[at], buf[at + 1], buf[at + 2], buf[at + 3]])
}

fn u64_le(buf: &[u8], at: usize) -> u64 {
    u64::from_le_bytes([
        buf[at],
        buf[at + 1],
        buf[at + 2],
        buf[at + 3],
        buf[at + 4],
        buf[at + 5],
        buf[at + 6],
        buf[at + 7],
    ])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::{Scratch, make_zip, make_zip_deflated};

    #[test]
    fn unpacks_stored_and_deflated_archives_and_strips_traversal_segments() {
        let dir = Scratch::new();
        for (name, bytes) in [
            (
                "stored.zip",
                make_zip(&[
                    ("llama-server.exe", b"MZ"),
                    ("../escape/nested.dll", b"SAFE"),
                    ("sub/a.bin", b"hello world"),
                ]),
            ),
            (
                "deflated.zip",
                make_zip_deflated(&[("llama-server.exe", &vec![b'A'; 10_000]), ("ggml.dll", &vec![b'B'; 5_000])]),
            ),
        ] {
            let zip_path = dir.join(name);
            let out_dir = dir.join(format!("out-{name}"));
            fs::write(&zip_path, bytes).unwrap();
            unpack(&zip_path, &out_dir, &|| false).unwrap();
            assert!(out_dir.join("llama-server.exe").is_file());
            assert!(!dir.join("escape").exists());
        }
    }

    #[test]
    fn rejects_corrupted_zip_crc() {
        let dir = Scratch::new();
        let mut bytes = make_zip(&[("llama-server.exe", b"MZ1234")]);
        let payload_pos = bytes.windows(6).position(|w| w == b"MZ1234").unwrap();
        bytes[payload_pos] ^= 0xff;
        let zip_path = dir.join("bad.zip");
        fs::write(&zip_path, bytes).unwrap();
        assert!(unpack(&zip_path, &dir.join("out"), &|| false).is_err());
    }

    #[test]
    fn unpacks_large_multi_file_archives_in_parallel() {
        let dir = Scratch::new();
        let part_a = vec![b'X'; 2_500_000];
        let part_b = vec![b'Y'; 2_500_000];
        let zip_bytes = make_zip_deflated(&[("a.dll", &part_a), ("b.dll", &part_b)]);
        let zip_path = dir.join("large.zip");
        let out_dir = dir.join("out");
        fs::write(&zip_path, zip_bytes).unwrap();
        unpack(&zip_path, &out_dir, &|| false).unwrap();
        assert_eq!(fs::read(out_dir.join("a.dll")).unwrap(), part_a);
        assert_eq!(fs::read(out_dir.join("b.dll")).unwrap(), part_b);
    }

    #[test]
    fn rejects_unix_symlink_entries_in_zip() {
        let dir = Scratch::new();
        let mut bytes = make_zip(&[("evil", b"/etc/passwd")]);
        // Locate Central Directory header signature PK\x01\x02 and set version_made_by=Unix (3<<8) and S_IFLNK (0o120000<<16).
        let cd = bytes.windows(4).position(|w| w == [0x50, 0x4b, 0x01, 0x02]).unwrap();
        bytes[cd + 4..cd + 6].copy_from_slice(&(3u16 << 8).to_le_bytes());
        bytes[cd + 38..cd + 42].copy_from_slice(&(0o120_000u32 << 16).to_le_bytes());
        let zip_path = dir.join("symlink.zip");
        fs::write(&zip_path, bytes).unwrap();
        assert!(unpack(&zip_path, &dir.join("out"), &|| false).is_err());
    }
}
