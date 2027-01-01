//! Patient file helpers, atomic replacement, and lone-surrogate JSON sanitising.

use std::borrow::Cow;
use std::ffi::OsString;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, UNIX_EPOCH};

use serde::Serialize;
use serde_json::ser::{PrettyFormatter, Serializer};

pub(crate) const RETRY_ATTEMPTS: usize = 20;
pub(crate) const RETRY_DELAY: Duration = Duration::from_millis(50);

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Run `step`, retrying on Windows sharing/access violations while another program briefly holds the file.
pub fn patiently<T>(step: impl FnMut() -> io::Result<T>) -> io::Result<T> {
    patiently_with(RETRY_ATTEMPTS, RETRY_DELAY, step)
}

pub(crate) fn patiently_with<T>(
    attempts: usize,
    delay: Duration,
    mut step: impl FnMut() -> io::Result<T>,
) -> io::Result<T> {
    let attempts = attempts.max(1);
    for _ in 1..attempts {
        match step() {
            Err(error) if is_refused(&error) => {
                if !delay.is_zero() {
                    std::thread::sleep(delay);
                }
            }
            done => return done,
        }
    }
    step()
}

pub(crate) fn is_refused(error: &io::Error) -> bool {
    error.kind() == io::ErrorKind::PermissionDenied || matches!(error.raw_os_error(), Some(32 | 33))
}

/// Rename a file or folder, retrying briefly while a virus scanner holds a handle.
pub fn rename_patiently(source: &Path, target: &Path) -> io::Result<()> {
    patiently(|| fs::rename(source, target))
}

/// Atomically replace `target` with `source`, retrying briefly on sharing violations.
pub fn replace_patiently(source: &Path, target: &Path) -> io::Result<()> {
    patiently(|| fs::rename(source, target))
}

/// Delete `path` if present, retrying briefly on sharing violations.
pub fn delete_patiently(path: &Path) -> io::Result<()> {
    match patiently(|| fs::remove_file(path)) {
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(()),
        done => done,
    }
}

/// Open `path` with `options`, retrying briefly on sharing violations.
pub fn open_patiently(path: &Path, options: &OpenOptions) -> io::Result<File> {
    patiently(|| options.open(path))
}

/// Flush `file` to the underlying storage device, ignoring unsupported-drive errors.
pub fn put_on_disk(file: &File) {
    let _ = file.sync_all();
}

/// Python Skryb writes the same files by way of `<file>.tmp`, maybe at this very moment.
const STAGED: &str = ".rust.tmp";

/// Write `text` to `path` via a sibling file and `swap`, optionally fsyncing before replacement.
pub fn write_atomic_with(
    path: &Path,
    text: &str,
    on_disk: bool,
    sync_fn: impl FnOnce(&File),
    swap: impl FnOnce(&Path, &Path) -> io::Result<()>,
) -> io::Result<()> {
    let tmp = with_added(path, STAGED);
    let mut opts = OpenOptions::new();
    opts.write(true).create(true).truncate(true);
    let write_res = (|| -> io::Result<()> {
        let mut file = open_patiently(&tmp, &opts)?;
        file.write_all(text.as_bytes())?;
        file.flush()?;
        if on_disk {
            sync_fn(&file);
        }
        Ok(())
    })();
    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp);
        return Err(err);
    }
    let swap_res = swap(&tmp, path);
    if swap_res.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    swap_res
}

/// Write `text` atomically to `path`, optionally moving the previous file to `keep_previous`.
pub fn write_atomic_keep_previous(path: &Path, text: &str, keep_previous: Option<&Path>) -> io::Result<()> {
    let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let file_name = path.file_name().and_then(|n| n.to_str()).unwrap_or("file");
    let tmp = path.with_file_name(format!("{file_name}.{}.{seq}.tmp", std::process::id()));
    let result = (|| -> io::Result<()> {
        fs::write(&tmp, text.as_bytes())?;
        if let Some(previous) = keep_previous
            && path.is_file()
        {
            replace_patiently(path, previous)?;
        }
        replace_patiently(&tmp, path)?;
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    result
}

pub(crate) fn with_added(path: &Path, ending: &str) -> PathBuf {
    let mut name = OsString::from(path);
    name.push(ending);
    name.into()
}

/// Whether `a` and `b` refer to the same existing file or folder, ignoring Windows case differences.
pub(crate) fn same_file(a: &Path, b: &Path) -> bool {
    match (fs::canonicalize(a), fs::canonicalize(b)) {
        (Ok(ca), Ok(cb)) => ca == cb,
        _ => false,
    }
}

/// Modification time in nanoseconds since the Unix epoch.
pub(crate) fn mtime_ns(meta: &fs::Metadata) -> io::Result<i64> {
    let modified = meta.modified()?;
    let ns = match modified.duration_since(UNIX_EPOCH) {
        Ok(d) => i64::try_from(d.as_nanos()).unwrap_or(i64::MAX),
        Err(e) => -i64::try_from(e.duration().as_nanos()).unwrap_or(i64::MAX),
    };
    Ok(ns)
}

/// `(mtime_ns, size)` for `path`, or `None` if unreadable.
pub(crate) fn stat_stamp(path: &Path) -> Option<(i64, u64)> {
    let meta = fs::metadata(path).ok()?;
    Some((mtime_ns(&meta).ok()?, meta.len()))
}

/// Format JSON with a single-space indent matching Python's `json.dumps(..., indent=1, ensure_ascii=False)`.
pub(crate) fn to_json_indent_1<T: Serialize>(value: &T) -> io::Result<String> {
    let mut buf = Vec::new();
    let mut ser = Serializer::with_formatter(&mut buf, PrettyFormatter::with_indent(b" "));
    value.serialize(&mut ser).map_err(io::Error::other)?;
    String::from_utf8(buf).map_err(io::Error::other)
}

/// Replace unpaired `\uD800`..`\uDFFF` escapes inside JSON strings with `?` so hand-edited files still parse.
pub(crate) fn sanitize_lone_surrogates(raw: &str) -> Cow<'_, str> {
    if !raw.contains("\\u") {
        return Cow::Borrowed(raw);
    }
    let bytes = raw.as_bytes();
    let mut out: Option<String> = None;
    let mut i = 0;
    let mut in_string = false;
    while i < bytes.len() {
        let b = bytes[i];
        if !in_string {
            if b == b'"' {
                in_string = true;
                if let Some(buf) = &mut out {
                    buf.push('"');
                }
                i += 1;
                continue;
            }
            let ch_len = raw[i..].chars().next().map_or(1, char::len_utf8);
            if let Some(buf) = &mut out {
                buf.push_str(&raw[i..i + ch_len]);
            }
            i += ch_len;
            continue;
        }
        if b == b'"' {
            in_string = false;
            if let Some(buf) = &mut out {
                buf.push('"');
            }
            i += 1;
            continue;
        }
        if b == b'\\' && i + 1 < bytes.len() {
            if bytes[i + 1] == b'u'
                && i + 6 <= bytes.len()
                && let Some(code) = parse_hex4(&bytes[i + 2..i + 6])
            {
                if (0xD800..=0xDBFF).contains(&code) {
                    if i + 12 <= bytes.len()
                        && bytes[i + 6] == b'\\'
                        && bytes[i + 7] == b'u'
                        && let Some(low) = parse_hex4(&bytes[i + 8..i + 12])
                        && (0xDC00..=0xDFFF).contains(&low)
                    {
                        if let Some(buf) = &mut out {
                            buf.push_str(&raw[i..i + 12]);
                        }
                        i += 12;
                        continue;
                    }
                    let buf = out.get_or_insert_with(|| raw[..i].to_owned());
                    buf.push('?');
                    i += 6;
                    continue;
                }
                if (0xDC00..=0xDFFF).contains(&code) {
                    let buf = out.get_or_insert_with(|| raw[..i].to_owned());
                    buf.push('?');
                    i += 6;
                    continue;
                }
            }
            let next_len = raw[i + 1..].chars().next().map_or(1, char::len_utf8);
            if let Some(buf) = &mut out {
                buf.push_str(&raw[i..i + 1 + next_len]);
            }
            i += 1 + next_len;
            continue;
        }
        let ch_len = raw[i..].chars().next().map_or(1, char::len_utf8);
        if let Some(buf) = &mut out {
            buf.push_str(&raw[i..i + ch_len]);
        }
        i += ch_len;
    }
    match out {
        Some(fixed) => Cow::Owned(fixed),
        None => Cow::Borrowed(raw),
    }
}

fn parse_hex4(bytes: &[u8]) -> Option<u16> {
    let mut val = 0u16;
    for &b in bytes {
        let digit = match b {
            b'0'..=b'9' => (b - b'0') as u16,
            b'a'..=b'f' => (b - b'a' + 10) as u16,
            b'A'..=b'F' => (b - b'A' + 10) as u16,
            _ => return None,
        };
        val = (val << 4) | digit;
    }
    Some(val)
}
