//! Append-only crash-safe journal (`transcript.jsonl`) for a meeting still running.

use std::collections::HashMap;
use std::fmt;
use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::path::Path;
use std::time::SystemTime;

use serde_json::{Map, Value};

use crate::files::{delete_patiently, open_patiently, put_on_disk, sanitize_lone_surrogates};

pub const TRANSCRIPT_JSON: &str = "transcript.json";
pub const JOURNAL: &str = "transcript.jsonl";

/// Why reading a meeting transcript failed.
#[derive(Debug)]
pub enum ReadTranscriptError {
    Io(io::Error),
    Damaged(String),
}

impl fmt::Display for ReadTranscriptError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(err) => err.fmt(f),
            Self::Damaged(msg) => f.write_str(msg),
        }
    }
}

impl std::error::Error for ReadTranscriptError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(err) => Some(err),
            Self::Damaged(_) => None,
        }
    }
}

impl From<io::Error> for ReadTranscriptError {
    fn from(err: io::Error) -> Self {
        Self::Io(err)
    }
}

/// Append changed or deleted entries to `transcript.jsonl`, each preceded by a newline.
pub fn add(folder: &Path, changes: &[Value]) -> io::Result<()> {
    let mut opts = OpenOptions::new();
    opts.create(true).append(true);
    let mut file = open_patiently(&folder.join(JOURNAL), &opts)?;
    for change in changes {
        let encoded = serde_json::to_string(change).map_err(io::Error::other)?;
        file.write_all(b"\n")?;
        file.write_all(encoded.as_bytes())?;
    }
    file.flush()
}

/// Flush `transcript.jsonl` to storage so a power cut cannot drop appended lines.
pub fn flush(folder: &Path) {
    let mut opts = OpenOptions::new();
    opts.read(true).write(true);
    if let Ok(file) = open_patiently(&folder.join(JOURNAL), &opts) {
        put_on_disk(&file);
    }
}

/// Byte length of `transcript.jsonl`, creating an empty file if none exists yet.
pub fn length(folder: &Path) -> io::Result<u64> {
    let mut opts = OpenOptions::new();
    opts.create(true).append(true);
    let file = open_patiently(&folder.join(JOURNAL), &opts)?;
    Ok(file.metadata()?.len())
}

/// Whether `transcript.jsonl` currently exists in `folder`.
pub fn exists(folder: &Path) -> bool {
    folder.join(JOURNAL).is_file()
}

/// When a line was last added to `transcript.jsonl`, if there is one.
pub fn last_added(folder: &Path) -> Option<SystemTime> {
    fs::metadata(folder.join(JOURNAL)).and_then(|journal| journal.modified()).ok()
}

/// Remove `transcript.jsonl` once `transcript.json` holds every line.
pub fn remove(folder: &Path) {
    let _ = delete_patiently(&folder.join(JOURNAL));
}

/// Read `transcript.json`, replaying any uncheckpointed lines from `transcript.jsonl`.
pub fn read_transcript(folder: &Path) -> Result<Value, ReadTranscriptError> {
    // Read the journal first so lines flushed to transcript.json in between are still seen there.
    let journal_bytes = read_journal(folder)?;
    let raw_bytes = fs::read(folder.join(TRANSCRIPT_JSON))?;
    // An old editor saves it in an encoding of its own. One letter is no reason to lose the meeting.
    let raw_text = String::from_utf8_lossy(&raw_bytes);
    let sanitized = sanitize_lone_surrogates(&raw_text);
    let mut data: Value =
        serde_json::from_str(&sanitized).map_err(|_| ReadTranscriptError::Damaged("The file is damaged.".into()))?;
    if let Value::Object(ref mut map) = data
        && let Some(held) = map.get("journal").and_then(Value::as_i64)
    {
        let start = if held < 0 {
            journal_bytes.len().saturating_sub(held.unsigned_abs() as usize)
        } else {
            (held as usize).min(journal_bytes.len())
        };
        let replayed = apply_changes(map.get("entries"), parse_changes(&journal_bytes[start..]));
        map.insert("entries".into(), Value::Array(replayed));
    }
    Ok(data)
}

/// Recorded duration stored in a finished transcript, or `0.0` when absent or non-finite.
pub fn recorded_seconds(transcript: &Map<String, Value>) -> f64 {
    transcript.get("seconds").and_then(Value::as_f64).filter(|v| v.is_finite()).unwrap_or(0.0)
}

fn read_journal(folder: &Path) -> io::Result<Vec<u8>> {
    match fs::read(folder.join(JOURNAL)) {
        Ok(bytes) => Ok(bytes),
        Err(err) if err.kind() == io::ErrorKind::NotFound => Ok(Vec::new()),
        Err(err) => Err(err),
    }
}

fn parse_changes(slice: &[u8]) -> Vec<Map<String, Value>> {
    let mut changes = Vec::new();
    for line in slice.split(|&b| b == b'\n') {
        let mut trimmed = line;
        while trimmed.last() == Some(&0) {
            trimmed = &trimmed[..trimmed.len() - 1];
        }
        if trimmed.is_empty() {
            continue;
        }
        let Ok(text) = std::str::from_utf8(trimmed) else {
            continue;
        };
        let sanitized = sanitize_lone_surrogates(text);
        if let Ok(Value::Object(obj)) = serde_json::from_str::<Value>(&sanitized) {
            changes.push(obj);
        }
    }
    changes
}

fn apply_changes(entries: Option<&Value>, changes: Vec<Map<String, Value>>) -> Vec<Value> {
    let mut slots: Vec<Option<Value>> = Vec::new();
    let mut index_by_id: HashMap<String, usize> = HashMap::new();

    if let Some(Value::Array(items)) = entries {
        for item in items {
            if let Value::Object(obj) = item {
                let key = id_key(obj);
                if let Some(&pos) = index_by_id.get(&key) {
                    slots[pos] = Some(Value::Object(obj.clone()));
                } else {
                    let pos = slots.len();
                    index_by_id.insert(key, pos);
                    slots.push(Some(Value::Object(obj.clone())));
                }
            }
        }
    }

    for change in changes {
        let key = id_key(&change);
        if change.contains_key("text") {
            if let Some(&pos) = index_by_id.get(&key) {
                slots[pos] = Some(Value::Object(change));
            } else {
                let pos = slots.len();
                index_by_id.insert(key, pos);
                slots.push(Some(Value::Object(change)));
            }
        } else if let Some(pos) = index_by_id.remove(&key) {
            slots[pos] = None;
        }
    }

    slots.into_iter().flatten().collect()
}

fn id_key(obj: &Map<String, Value>) -> String {
    match obj.get("id") {
        Some(Value::Number(n)) => n.to_string(),
        Some(Value::String(s)) => s.clone(),
        Some(other) => other.to_string(),
        None => "None".to_owned(),
    }
}
