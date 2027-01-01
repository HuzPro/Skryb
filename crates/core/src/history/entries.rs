//! Dictations as the session logs hold them.

use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde_json::{Map, Value, json};

use super::Entries;
use crate::names::named;
use crate::time::Stamp;
use crate::words::{fold, strip};

named! {
    pub enum Status {
        Done = "",
        Cancelled = "Cancelled",
        Failed = "Failed",
        Empty = "Empty",
        NotSaved = "Not saved",
    }
}

/// One dictation or cancelled recording.
#[derive(Clone, Debug, PartialEq)]
pub struct Entry {
    /// Its session's folder and its line in the log there, which stay put when others are deleted.
    pub session: Arc<str>,
    pub line: usize,
    pub at: Stamp,
    /// What the engine heard.
    pub text: String,
    pub audio_seconds: f64,
    /// Where the recording should be in the session's folder. It may have been removed since.
    pub(super) audio: Option<String>,
    pub status: Status,
    pub error: Option<String>,
    /// The number the session gave the recording, which a deletion names.
    pub(super) seq: Option<i64>,
    pub(super) transcript: Option<String>,
    /// What was typed; empty where that wasn't saved.
    pub typed: String,
}

impl Entry {
    pub fn id(&self) -> String {
        format!("{}.{}", self.session, self.line)
    }

    /// What was typed where that was saved, else what the engine heard.
    pub fn shown_text(&self) -> &str {
        if self.typed.is_empty() { &self.text } else { &self.typed }
    }

    pub fn has_audio_path(&self) -> bool {
        self.audio.is_some()
    }

    /// The recording under the history folder `root`.
    pub fn audio_path(&self, root: &Path) -> Option<PathBuf> {
        self.audio.as_deref().map(|audio| in_folder(root.join(&*self.session), audio))
    }

    pub(super) fn transcript_path(&self, root: &Path) -> Option<PathBuf> {
        self.transcript.as_deref().map(|transcript| in_folder(root.join(&*self.session), transcript))
    }

    pub(super) fn newest_first(&self, other: &Self) -> std::cmp::Ordering {
        (other.at, &other.session, other.line).cmp(&(self.at, &self.session, self.line))
    }

    /// As one row of the file that remembers what the logs hold.
    pub(super) fn row(&self) -> Value {
        json!([
            self.line,
            self.at.iso_with("+00:00"),
            self.text,
            self.audio_seconds,
            self.audio,
            self.status.name(),
            self.error,
            self.seq,
            self.transcript,
            self.typed,
        ])
    }

    pub(super) fn from_row(session: &Arc<str>, row: Value) -> Option<Self> {
        let Value::Array(row) = row else { return None };
        let [line, at, text, seconds, audio, status, error, seq, transcript, typed] =
            <[Value; 10]>::try_from(row).ok()?;
        let (Value::String(text), Value::String(typed)) = (text, typed) else { return None };
        Some(Self {
            session: Arc::clone(session),
            line: usize::try_from(line.as_u64()?).ok()?,
            at: Stamp::parse_iso(at.as_str()?)?,
            text,
            audio_seconds: seconds_in(Some(&seconds)),
            audio: session_file(&audio),
            status: Status::from_name(status.as_str()?)?,
            error: error.as_str().map(str::to_owned),
            seq: seq.as_i64(),
            transcript: session_file(&transcript),
            typed,
        })
    }
}

fn in_folder(mut folder: PathBuf, file: &str) -> PathBuf {
    folder.extend(file.split('/'));
    folder
}

pub(super) struct Session {
    pub entries: Vec<Entry>,
    /// Whether the log alone says what they are, and not also a file beside it that may change.
    pub is_whole: bool,
}

/// Whether a folder is called as Skryb calls its sessions: `20260920T080001Z-0123abcd`.
pub(crate) fn is_session_name(name: &str) -> bool {
    let bytes = name.as_bytes();
    name.len() == 25
        && bytes[..8].iter().chain(&bytes[9..15]).all(u8::is_ascii_digit)
        && (bytes[8], bytes[15], bytes[16]) == (b'T', b'Z', b'-')
        && bytes[17..].iter().all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f'))
}

/// What one session's log holds. A line that can't be read, such as one still being written, is skipped.
pub(super) fn of_session(root: &Path, name: &str) -> Session {
    let mut session = Session { entries: Vec::new(), is_whole: true };
    // The name also comes from the window, and must not lead out of the history folder.
    if !is_session_name(name) {
        return session;
    }
    let folder = root.join(name);
    let (Some(started), Ok(log)) = (Stamp::parse_compact(&name[..16]), fs::read(folder.join("session.jsonl"))) else {
        return session;
    };
    let name: Arc<str> = name.into();
    let mut deleted = HashSet::new();
    for (number, line) in log.split(|byte| *byte == b'\n').enumerate() {
        let Some(event) = event_in(line) else { continue };
        if event.get("event").and_then(Value::as_str) == Some("history_deleted") {
            deleted.extend(event.get("seq").and_then(Value::as_i64));
            continue;
        }
        let Some((entry, is_whole)) = entry(event, &folder, &name, number, started) else { continue };
        session.is_whole &= is_whole;
        session.entries.push(entry);
    }
    session.entries.retain(|entry| entry.seq.is_none_or(|seq| !deleted.contains(&seq)));
    session
}

fn event_in(line: &[u8]) -> Option<Map<String, Value>> {
    let line = String::from_utf8_lossy(line);
    let is_about_history = ["\"transcription\"", "\"cancelled\"", "\"history_deleted\""];
    if !is_about_history.iter().any(|event| line.contains(event)) {
        return None;
    }
    serde_json::from_str(&line).ok()
}

/// The entry in one line, and whether the line alone says what it is.
fn entry(
    mut event: Map<String, Value>,
    folder: &Path,
    session: &Arc<str>,
    line: usize,
    started: Stamp,
) -> Option<(Entry, bool)> {
    if event.get("history_deleted") == Some(&Value::Bool(true)) {
        return None;
    }
    let is_cancelled = match event.get("event")?.as_str()? {
        "transcription" => false,
        "cancelled" => true,
        _ => return None,
    };
    let file = |key: &str| event.get(key).and_then(session_file);
    let (audio, transcript) = (file("audio_path"), file("transcript_path"));
    let when = event.get(if is_cancelled { "at" } else { "requested_at" });
    let at = when.and_then(Value::as_str).and_then(Stamp::parse_iso).unwrap_or(started);
    let error = event.get("error").and_then(Value::as_str).map(strip).filter(|error| !error.is_empty());
    let error = error.map(str::to_owned);
    let (audio_seconds, seq) = (seconds_in(event.get("audio_seconds")), event.get("index").and_then(Value::as_i64));
    let is_empty = event.get("is_empty").and_then(Value::as_bool);
    let mut take = |key: &str| match event.get_mut(key).map(Value::take) {
        Some(Value::String(text)) => text,
        _ => String::new(),
    };
    let (mut text, typed) = (if is_cancelled { String::new() } else { take("text") }, take("typed_text"));
    let mut is_whole = true;
    if !is_cancelled && is_blank(&text) {
        text.clear();
        if let Some(transcript) = &transcript {
            // The line lost its copy of the text, which the file beside it may still have.
            let path = in_folder(folder.to_path_buf(), transcript);
            match fs::read(&path) {
                Ok(content) => text = lines_ended_as_in_text(&String::from_utf8_lossy(&content)),
                Err(_) if is_empty == Some(false) && !path.is_file() => return None,
                Err(_) => {}
            }
            is_whole = is_empty == Some(true) && is_blank(&text);
        }
    }
    let status = match () {
        () if is_cancelled => Status::Cancelled,
        () if error.is_some() => Status::Failed,
        () if !is_blank(&text) => Status::Done,
        // Without its text saved, the log still says that there was one.
        () if is_empty == Some(false) => Status::NotSaved,
        () => Status::Empty,
    };
    let session = Arc::clone(session);
    Some((Entry { session, line, at, text, audio_seconds, audio, status, error, seq, transcript, typed }, is_whole))
}

fn is_blank(text: &str) -> bool {
    strip(text).is_empty()
}

fn lines_ended_as_in_text(content: &str) -> String {
    content.replace("\r\n", "\n").replace('\r', "\n")
}

/// The file inside its session's folder that a log line names, or None for one that leads out of there.
fn session_file(named: &Value) -> Option<String> {
    let file = strip(named.as_str()?);
    let stays_inside =
        !file.starts_with(['/', '\\']) && !file.contains(':') && file.split(['/', '\\']).all(|part| part != "..");
    (!file.is_empty() && stays_inside).then(|| file.replace('\\', "/"))
}

fn seconds_in(value: Option<&Value>) -> f64 {
    value.and_then(Value::as_f64).filter(|seconds| seconds.is_finite() && *seconds > 0.0).unwrap_or(0.0)
}

pub(super) fn matching(entries: &Entries, query: &str) -> Entries {
    let needle = fold(strip(query));
    if needle.is_empty() {
        return Arc::clone(entries);
    }
    let ascii_needle = needle.is_ascii().then_some(needle.as_bytes());
    let holds = |entry: &&Arc<Entry>| {
        if contains_folded(&entry.text, &needle, ascii_needle) {
            return true;
        }
        !entry.typed.is_empty()
            && entry.typed.as_bytes() != entry.text.as_bytes()
            && contains_folded(&entry.typed, &needle, ascii_needle)
    };
    Arc::new(entries.iter().filter(holds).cloned().collect())
}

#[inline]
fn contains_folded(haystack: &str, folded_needle: &str, ascii_needle: Option<&[u8]>) -> bool {
    if haystack.is_empty() {
        return false;
    }
    if let Some(needle) = ascii_needle
        && haystack.is_ascii()
    {
        return contains_ascii_ci(haystack.as_bytes(), needle);
    }
    fold(haystack).contains(folded_needle)
}

#[inline]
fn contains_ascii_ci(hay: &[u8], needle_lower: &[u8]) -> bool {
    let n = needle_lower.len();
    if n == 0 {
        return true;
    }
    if n > hay.len() {
        return false;
    }
    let first = needle_lower[0];
    let first_is_alpha = first.is_ascii_lowercase();
    if n == 1 {
        return if first_is_alpha { hay.iter().any(|&b| (b | 0x20) == first) } else { hay.contains(&first) };
    }
    let last = needle_lower[n - 1];
    let last_is_alpha = last.is_ascii_lowercase();
    let mid = &needle_lower[1..n - 1];
    let end = hay.len() - n;
    let mut i = 0;
    while i <= end {
        let b0 = hay[i];
        let first_ok = if first_is_alpha { (b0 | 0x20) == first } else { b0 == first };
        if first_ok {
            let bl = hay[i + n - 1];
            let last_ok = if last_is_alpha { (bl | 0x20) == last } else { bl == last };
            if last_ok && hay[i + 1..i + n - 1].iter().zip(mid).all(|(&a, &nb)| a.to_ascii_lowercase() == nb) {
                return true;
            }
        }
        i += 1;
    }
    false
}

#[cfg(test)]
mod tests {
    use super::super::testing::{dictation, session};
    use super::*;
    use crate::files::testing::Scratch;

    const NAME: &str = "20260920T080001Z-0123abcd";

    fn read(root: &Path) -> Vec<Entry> {
        of_session(root, NAME).entries
    }

    #[test]
    fn each_kind_of_line_becomes_the_entry_it_tells_of() {
        let root = Scratch::new();
        let folder = session(
            &root,
            NAME,
            &[
                json!({"event": "app_started", "model": "transcription"}),
                dictation(1, "2026-09-20T08:01:00.250000Z", "héllo there"),
                json!({"event": "cancelled", "index": 2, "at": "2026-09-20T08:02:00Z", "audio_seconds": -1, "audio_path": ""}),
                json!({"event": "transcription", "index": 3, "error": " no memory ", "audio_seconds": true}),
                json!({"event": "transcription", "index": 4, "text": "", "is_empty": true}),
                json!({"event": "transcription", "index": 5, "text": "", "is_empty": false}),
                json!({"event": "transcription", "index": 6, "text": " ", "is_empty": false, "transcript_path": "transcripts/0006.txt"}),
                json!({"event": "transcription", "index": 7, "text": " ", "is_empty": false, "transcript_path": "transcripts/gone.txt"}),
                json!({"event": "transcription", "index": 8, "text": "x", "history_deleted": true}),
                json!({"event": "transcription", "index": 9, "text": "deleted later"}),
                json!({"event": "history_deleted", "seq": 9}),
                json!(["transcription"]),
            ],
        );
        fs::write(folder.join("transcripts/0006.txt"), "from the file\r\ntwo").unwrap();
        let log = fs::read_to_string(folder.join("session.jsonl")).unwrap();
        fs::write(folder.join("session.jsonl"), log + "{\"event\": \"transcription\", \"text\": \"cut sh").unwrap();
        let entries = read(&root);
        let told: Vec<_> = entries.iter().map(|entry| (entry.line, entry.status, entry.text.as_str())).collect();
        assert_eq!(
            told,
            [
                (1, Status::Done, "héllo there"),
                (2, Status::Cancelled, ""),
                (3, Status::Failed, ""),
                (4, Status::Empty, ""),
                (5, Status::NotSaved, ""),
                (6, Status::Done, "from the file\ntwo"),
            ]
        );
        assert_eq!(entries[0].shown_text(), "HÉLLO THERE");
        assert_eq!(entries[0].at.utc_iso(), "2026-09-20T08:01:00.250000Z");
        assert_eq!((entries[1].audio_seconds, &entries[1].audio), (0.0, &None));
        assert_eq!(entries[2].error.as_deref(), Some("no memory"));
        assert_eq!(entries[2].at.utc_iso(), "2026-09-20T08:00:01Z");
        assert!(!of_session(&root, NAME).is_whole);
    }

    #[test]
    fn a_log_cannot_name_a_file_outside_its_session_and_an_id_cannot_name_one_outside_history() {
        for (named, kept) in [
            (json!(" audio\\0001.wav "), Some("audio/0001.wav")),
            (json!("audio/a..b.wav"), Some("audio/a..b.wav")),
            (json!("../../secret.txt"), None),
            (json!("C:/Windows/x.wav"), None),
            (json!("/etc/x"), None),
            (json!("\\\\server\\x"), None),
            (json!(" "), None),
            (json!(4), None),
        ] {
            assert_eq!(session_file(&named).as_deref(), kept, "{named}");
        }
        assert!(is_session_name(NAME));
        for name in [
            "",
            "..",
            "20260920T080001Z-0123ABCD",
            "20260920T080001Z-0123abcde",
            "x20260920T080001Z-0123abc",
            "é260920T080001Z-0123abcd",
        ] {
            assert!(!is_session_name(name), "{name}");
        }
    }

    #[test]
    fn a_row_of_the_cache_comes_back_as_the_same_entry() {
        let root = Scratch::new();
        session(&root, NAME, &[dictation(1, "2026-09-20T10:01:00.250000+02:00", "día 東京")]);
        let entry = read(&root).remove(0);
        assert_eq!(Entry::from_row(&entry.session, entry.row()), Some(entry.clone()));
        let mut short = entry.row();
        short.as_array_mut().unwrap().pop();
        assert_eq!(Entry::from_row(&entry.session, short), None);
    }

    #[test]
    fn a_search_finds_what_was_heard_or_typed_whatever_the_case() {
        let root = Scratch::new();
        session(&root, NAME, &[dictation(1, "", "Straße"), dictation(2, "", "naïve plan"), dictation(3, "", "plan B")]);
        let entries: Entries = Arc::new(read(&root).into_iter().map(Arc::new).collect());
        let found = |query: &str| matching(&entries, query).iter().map(|entry| entry.line).collect::<Vec<_>>();
        assert_eq!(found("STRASSE"), [0]);
        assert_eq!(found(" Plan "), [1, 2]);
        assert_eq!(found("NAÏVE"), [1]);
        assert_eq!(found("  "), [0, 1, 2]);
        assert_eq!(found("nothing"), Vec::<usize>::new());
    }
}
