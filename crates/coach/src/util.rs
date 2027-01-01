//! Shared helpers for atomic files, local timestamps, text folding, base64, errors and saved meetings.

use std::error::Error;
use std::fs::{self, File};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde_json::Value;

use crate::models::TranscriptLine;

pub const IN_THE_LOGS: &str = "What went wrong is in Skryb's logs. You can open them in Settings.";
pub const NOTES_MD: &str = "notes.md";
pub const SUMMARY_MD: &str = "summary.md";
pub const PREVIOUS_SUMMARY_MD: &str = "summary.previous.md";
pub const TRANSCRIPT_JSON: &str = "transcript.json";
pub const TRANSCRIPT_JOURNAL: &str = "transcript.jsonl";

const DISK_FULL: &str = "The disk is full. Free up some space, then try again.";
const IN_USE: &str = "Another program is using the file. Close that program, then try again.";
const NOT_THERE: &str =
    "That file or folder isn't there. It may have been moved or deleted, or its drive is unplugged.";
const REFUSED: &str =
    "Windows won't let Skryb use that file or folder. Close any program that has it open, or pick another folder.";
const NO_MEMORY: &str = "There isn't enough memory. Close a few programs, then try again.";
const NO_GRAPHICS_MEMORY: &str =
    "There isn't enough graphics memory. Close a game or another program that uses it, then try again.";
const PART_MISSING: &str = "Part of Skryb is missing. Install Skryb again to get it back.";

const ATTEMPTS: usize = 20;
const RETRY: Duration = Duration::from_millis(50);

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Local wall-clock timestamp formatted as `YYYY-MM-DDTHH:MM:SS`.
pub fn local_iso_now() -> String {
    #[cfg(windows)]
    {
        // SAFETY: `GetLocalTime` returns a value by copy with no preconditions.
        let st = unsafe { windows::Win32::System::SystemInformation::GetLocalTime() };
        format!("{:04}-{:02}-{:02}T{:02}:{:02}:{:02}", st.wYear, st.wMonth, st.wDay, st.wHour, st.wMinute, st.wSecond)
    }
    #[cfg(not(windows))]
    {
        format_unix_seconds(SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_secs())
    }
}

pub fn format_system_time_iso(time: SystemTime) -> String {
    let secs = time.duration_since(UNIX_EPOCH).unwrap_or_default().as_secs();
    format_unix_seconds(secs)
}

fn format_unix_seconds(secs: u64) -> String {
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    let (year, month, day) = ymd_from_days(days);
    format!("{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}", rem / 3600, (rem % 3600) / 60, rem % 60)
}

fn ymd_from_days(days_since_epoch: i64) -> (i64, u32, u32) {
    let z = days_since_epoch + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    (y + i64::from(m <= 2), m as u32, d as u32)
}

pub fn fold(text: &str) -> String {
    if text.is_ascii() {
        return text.to_ascii_lowercase();
    }
    let mut folded = String::with_capacity(text.len());
    for ch in text.chars() {
        match ch {
            'ı' => folded.push(ch),
            'ẞ' => folded.push_str("ss"),
            _ if ch.is_ascii() => folded.push(ch.to_ascii_lowercase()),
            _ => folded.extend(ch.to_uppercase().flat_map(char::to_lowercase)),
        }
    }
    folded
}

pub fn is_space(ch: char) -> bool {
    ch.is_whitespace() || matches!(ch, '\u{1c}'..='\u{1f}')
}

pub fn strip(text: &str) -> &str {
    text.trim_matches(is_space)
}

pub fn collapse_spaces(text: &str) -> String {
    text.split(is_space).filter(|part| !part.is_empty()).collect::<Vec<_>>().join(" ")
}

pub fn take_chars(text: &str, max_chars: usize) -> String {
    text.chars().take(max_chars).collect()
}

pub fn rounded(value: f64, places: usize) -> f64 {
    format!("{value:.places$}").parse().unwrap_or(value)
}

pub fn write_atomic(path: &Path, text: &str, keep_previous: Option<&Path>) -> io::Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let seq = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let file_name = path.file_name().map(|name| name.to_string_lossy()).unwrap_or_default();
    let temp = path.with_file_name(format!("{file_name}.{}.{seq}.tmp", std::process::id()));
    let result = write_then_swap(&temp, path, text, keep_previous);
    if result.is_err() {
        let _ = fs::remove_file(&temp);
    }
    result
}

fn write_then_swap(temp: &Path, path: &Path, text: &str, keep_previous: Option<&Path>) -> io::Result<()> {
    {
        let mut file = File::create(temp)?;
        file.write_all(text.as_bytes())?;
        let _ = file.sync_all();
    }
    if let Some(prev) = keep_previous
        && path.is_file()
    {
        patiently(|| fs::rename(path, prev))?;
    }
    patiently(|| fs::rename(temp, path))
}

fn patiently<T>(mut step: impl FnMut() -> io::Result<T>) -> io::Result<T> {
    for _ in 1..ATTEMPTS {
        match step() {
            Err(error) if is_sharing_or_av_refusal(&error) => std::thread::sleep(RETRY),
            done => return done,
        }
    }
    step()
}

fn is_sharing_or_av_refusal(error: &io::Error) -> bool {
    error.kind() == io::ErrorKind::PermissionDenied || matches!(error.raw_os_error(), Some(32 | 33))
}

pub fn in_words(error: &(dyn Error + 'static)) -> String {
    let said = match error.downcast_ref::<io::Error>() {
        Some(io_error) => said_of_io(io_error),
        None => said_of_text(&error.to_string()),
    };
    said_or_logs(said, &error.to_string())
}

pub fn text_in_words(text: &str) -> String {
    said_or_logs(said_of_text(text), text)
}

fn said_or_logs(said: Option<String>, text: &str) -> String {
    match said {
        Some(said) => {
            if said != text {
                log::warn!("{said} It was {text}");
            }
            said
        }
        None => {
            log::warn!("No words for this error: {text}");
            IN_THE_LOGS.to_owned()
        }
    }
}

fn said_of_io(error: &io::Error) -> Option<String> {
    if error.kind() == io::ErrorKind::StorageFull {
        return Some(DISK_FULL.to_owned());
    }
    let by_number = error.raw_os_error().and_then(|code| match code {
        39 | 112 => Some(DISK_FULL),
        32 | 33 | 1224 => Some(IN_USE),
        21 | 59 | 64 | 1117 | 1167 => Some(NOT_THERE),
        8 | 14 | 1455 => Some(NO_MEMORY),
        _ => None,
    });
    if let Some(said) = by_number {
        return Some(said.to_owned());
    }
    if error.raw_os_error().is_none()
        && let Some(said) = said_of_text(&error.to_string())
    {
        return Some(said);
    }
    match error.kind() {
        io::ErrorKind::NotFound => Some(NOT_THERE.to_owned()),
        io::ErrorKind::PermissionDenied => Some(REFUSED.to_owned()),
        io::ErrorKind::StorageFull => Some(DISK_FULL.to_owned()),
        io::ErrorKind::OutOfMemory => Some(NO_MEMORY.to_owned()),
        _ => None,
    }
}

fn said_of_text(text: &str) -> Option<String> {
    let lower = text.to_lowercase();
    let says = |parts: &[&str]| parts.iter().any(|part| lower.contains(part));
    if says(&["part of skryb is missing (", "could not find module '"]) {
        return Some(PART_MISSING.to_owned());
    }
    if says(&["not enough memory", "bad allocation", "os error 1455"]) {
        return Some(NO_MEMORY.to_owned());
    }
    if says(&["out of memory"]) {
        return Some(NO_GRAPHICS_MEMORY.to_owned());
    }
    let is_a_sentence = text.ends_with('.') && !text.contains(": ") && !text.contains('\n');
    is_a_sentence.then(|| text.to_owned())
}

const B64_ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

pub fn base64_encode(input: &[u8]) -> String {
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    for chunk in input.chunks(3) {
        let b0 = u32::from(chunk[0]);
        let b1 = if chunk.len() > 1 { u32::from(chunk[1]) } else { 0 };
        let b2 = if chunk.len() > 2 { u32::from(chunk[2]) } else { 0 };
        let triple = (b0 << 16) | (b1 << 8) | b2;
        out.push(B64_ALPHABET[((triple >> 18) & 0x3f) as usize] as char);
        out.push(B64_ALPHABET[((triple >> 12) & 0x3f) as usize] as char);
        if chunk.len() > 1 {
            out.push(B64_ALPHABET[((triple >> 6) & 0x3f) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(B64_ALPHABET[(triple & 0x3f) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

pub fn base64_decode(input: &str) -> Result<Vec<u8>, String> {
    let bytes: Vec<u8> = input.bytes().filter(|b| !b.is_ascii_whitespace()).collect();
    if !bytes.len().is_multiple_of(4) {
        return Err("Invalid base64 length.".into());
    }
    let mut out = Vec::with_capacity(bytes.len() / 4 * 3);
    for (idx, chunk) in bytes.chunks_exact(4).enumerate() {
        let is_last = (idx + 1) * 4 == bytes.len();
        let pad = chunk.iter().rev().take_while(|&&b| b == b'=').count();
        if pad > 2 || (pad > 0 && !is_last) {
            return Err("Invalid base64 padding.".into());
        }
        let v0 = b64_val(chunk[0])?;
        let v1 = b64_val(chunk[1])?;
        let v2 = if chunk[2] == b'=' { 0 } else { b64_val(chunk[2])? };
        let v3 = if chunk[3] == b'=' { 0 } else { b64_val(chunk[3])? };
        if chunk[2] == b'=' && chunk[3] != b'=' {
            return Err("Invalid base64 padding.".into());
        }
        let triple = (u32::from(v0) << 18) | (u32::from(v1) << 12) | (u32::from(v2) << 6) | u32::from(v3);
        out.push(((triple >> 16) & 0xff) as u8);
        if chunk[2] != b'=' {
            out.push(((triple >> 8) & 0xff) as u8);
        }
        if chunk[3] != b'=' {
            out.push((triple & 0xff) as u8);
        }
    }
    Ok(out)
}

fn b64_val(byte: u8) -> Result<u8, String> {
    match byte {
        b'A'..=b'Z' => Ok(byte - b'A'),
        b'a'..=b'z' => Ok(byte - b'a' + 26),
        b'0'..=b'9' => Ok(byte - b'0' + 52),
        b'+' => Ok(62),
        b'/' => Ok(63),
        _ => Err("Invalid base64 byte.".into()),
    }
}

/// Resolve a meeting folder directly under `root` that holds `transcript.json`.
pub fn meeting_folder(root: &Path, meeting_id: &str) -> Option<PathBuf> {
    if meeting_id.is_empty() || meeting_id == "." || meeting_id == ".." || meeting_id.contains(['/', '\\', ':']) {
        return None;
    }
    let folder = root.join(meeting_id);
    folder.join(TRANSCRIPT_JSON).is_file().then_some(folder)
}

pub fn default_speaker_label(key: &str) -> String {
    let (track, speaker) = key.split_once(':').unwrap_or((key, ""));
    if track == "me" {
        return "Me".to_owned();
    }
    if speaker.is_ascii()
        && !speaker.is_empty()
        && let Ok(num) = speaker.parse::<u32>()
    {
        return format!("Speaker {}", num + 1);
    }
    "Speaker".to_owned()
}

pub fn is_speaker_key(key: &str) -> bool {
    let Some((track, speaker)) = key.split_once(':') else {
        return false;
    };
    matches!(track, "me" | "them") && !speaker.is_empty() && speaker.bytes().all(|b| b.is_ascii_digit())
}

/// A letter that isn't valid UTF-8 is replaced: an old editor saves the file in an encoding of its own.
pub fn read_notes(folder: &Path) -> String {
    fs::read(folder.join(NOTES_MD)).map(|notes| String::from_utf8_lossy(&notes).into_owned()).unwrap_or_default()
}

pub struct SavedTranscript {
    pub started: String,
    pub lines: Vec<TranscriptLine>,
}

/// Read `transcript.json` (plus any unmerged `transcript.jsonl` tail) from a meeting folder.
pub fn read_saved_transcript(folder: &Path) -> Result<SavedTranscript, io::Error> {
    let journal_bytes = fs::read(folder.join(TRANSCRIPT_JOURNAL)).unwrap_or_default();
    let text = fs::read(folder.join(TRANSCRIPT_JSON))?;
    let mut data: Value = serde_json::from_str(&String::from_utf8_lossy(&text))
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "The file is damaged."))?;
    let Some(obj) = data.as_object_mut() else {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "The file is damaged."));
    };

    if let Some(held) = obj.get("journal").and_then(Value::as_u64) {
        let held = held as usize;
        let tail = if held <= journal_bytes.len() { &journal_bytes[held..] } else { &[] };
        let existing = obj.get("entries").and_then(Value::as_array).cloned().unwrap_or_default();
        let merged = merge_journal_entries(&existing, tail);
        obj.insert("entries".to_owned(), Value::Array(merged));
    }

    let names = extract_names(obj.get("names"));
    let started = obj
        .get("started")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .map(|s| s.trim().to_owned())
        .unwrap_or_else(|| {
            fs::metadata(folder)
                .and_then(|m| m.modified())
                .map(format_system_time_iso)
                .unwrap_or_else(|_| local_iso_now())
        });

    let mut lines = Vec::new();
    if let Some(entries) = obj.get("entries").and_then(Value::as_array) {
        for raw in entries {
            if let Some(line) = parse_transcript_entry(raw, &names) {
                lines.push(line);
            }
        }
    }
    lines.sort_by(|a, b| a.start.total_cmp(&b.start));
    Ok(SavedTranscript { started, lines })
}

fn merge_journal_entries(existing: &[Value], tail: &[u8]) -> Vec<Value> {
    let mut by_id: std::collections::BTreeMap<String, Value> = std::collections::BTreeMap::new();
    for entry in existing {
        if let Some(obj) = entry.as_object() {
            let key = entry_id_key(obj.get("id"));
            by_id.insert(key, entry.clone());
        }
    }
    for raw_line in tail.split(|&b| b == b'\n') {
        let trimmed = raw_line.strip_suffix(b"\r").unwrap_or(raw_line);
        let cleaned = match trimmed.iter().rposition(|&b| b != 0) {
            Some(pos) => &trimmed[..=pos],
            None => continue,
        };
        let Ok(Value::Object(change)) = serde_json::from_slice::<Value>(cleaned) else {
            continue;
        };
        let key = entry_id_key(change.get("id"));
        if change.contains_key("text") {
            by_id.insert(key, Value::Object(change));
        } else {
            by_id.remove(&key);
        }
    }
    by_id.into_values().collect()
}

fn entry_id_key(id: Option<&Value>) -> String {
    match id {
        Some(Value::Number(n)) => n.to_string(),
        Some(Value::String(s)) => s.clone(),
        _ => "null".to_owned(),
    }
}

fn extract_names(raw: Option<&Value>) -> std::collections::HashMap<String, String> {
    let mut names = std::collections::HashMap::new();
    let Some(obj) = raw.and_then(Value::as_object) else {
        return names;
    };
    for (key, value) in obj {
        let Some(name) = value.as_str() else {
            continue;
        };
        if is_speaker_key(key) && !name.trim().is_empty() && name != default_speaker_label(key) {
            names.insert(key.clone(), name.to_owned());
        }
    }
    names
}

fn parse_transcript_entry(raw: &Value, names: &std::collections::HashMap<String, String>) -> Option<TranscriptLine> {
    let obj = raw.as_object()?;
    let track = obj.get("track")?.as_str()?;
    if !matches!(track, "me" | "them") {
        return None;
    }
    let id = obj.get("id")?.as_i64()?;
    let speaker_num = obj.get("speaker")?.as_i64()?;
    let start = obj.get("start")?.as_f64()?;
    if !start.is_finite() {
        return None;
    }
    let text = obj.get("text")?.as_str()?.to_owned();
    let moved = obj.get("speaker_key").and_then(Value::as_str).filter(|key| is_speaker_key(key));
    let key = moved.map(str::to_owned).unwrap_or_else(|| format!("{track}:{speaker_num}"));
    let speaker = names.get(&key).cloned().unwrap_or_else(|| default_speaker_label(&key));
    Some(TranscriptLine { id, speaker, start, text })
}

#[cfg(test)]
pub(crate) mod testing {
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU32, Ordering};

    pub struct Scratch(PathBuf);

    impl Scratch {
        pub fn new() -> Self {
            static NEXT: AtomicU32 = AtomicU32::new(0);
            let name = format!("skryb-coach-{}-{}", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed));
            let folder = std::env::temp_dir().join(name);
            std::fs::create_dir_all(&folder).unwrap();
            Self(folder)
        }
    }

    impl std::ops::Deref for Scratch {
        type Target = Path;
        fn deref(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
}
