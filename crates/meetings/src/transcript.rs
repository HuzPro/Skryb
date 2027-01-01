//! One meeting's growing transcript: lines, speaker names, echo dropping, merging, corrections, and undo.

use std::collections::{BTreeMap, HashSet, VecDeque};
use std::fmt;
use std::fs;
use std::io;
use std::os::windows::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, Weak};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use crate::files::{put_on_disk, replace_patiently, same_file, stat_stamp, to_json_indent_1, write_atomic_with};
use crate::journal::{self, ReadTranscriptError, TRANSCRIPT_JSON, read_transcript, recorded_seconds};
use crate::segmenter::Segment;
use crate::text_match::{
    find_ci_matches, fold, is_space, is_word_char, matching_block_total, rounded, split_words, strip,
};
use crate::time::MeetingDateTime;

pub const TRANSCRIPT_MD: &str = "transcript.md";
pub const FILES_EVERY_SECONDS: f64 = 300.0;
pub const MERGE_GAP_SECONDS: f64 = 2.0;
const ECHO_SHARE: f64 = 0.6;
const MERGE_MAX_SECONDS: f64 = 30.0;
const UNDO_STEPS: usize = 50;
const TRACKS: [&str; 2] = ["me", "them"];
const FILE_SHARE_READ: u32 = 0x0000_0001;
const PAUSE_WORDS: [&str; 17] =
    ["a", "an", "the", "and", "or", "but", "my", "your", "our", "their", "like", "ke", "ki", "ka", "aur", "se", "ko"];

pub type Event = Value;
pub type Publish = Arc<dyn Fn(Event) + Send + Sync>;
pub type English = Arc<dyn Fn(String, Box<dyn FnOnce(Translation) + Send>) + Send + Sync>;

/// An Arabic line's English translation and word-by-word glosses.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Translation {
    pub english: String,
    pub words: Vec<(String, String)>,
}

impl Translation {
    pub fn to_json(&self) -> Value {
        json!({"english": self.english, "words": self.words})
    }
}

/// Whether `c` is an Arabic script letter (excluding standalone punctuation such as `؟` and `،`).
pub fn is_arabic_letter(c: char) -> bool {
    matches!(
        c,
        '\u{0620}'..='\u{063f}'
            | '\u{0641}'..='\u{064a}'
            | '\u{066e}'..='\u{066f}'
            | '\u{0671}'..='\u{06d3}'
            | '\u{06d5}'
            | '\u{06ee}'..='\u{06ef}'
            | '\u{06fa}'..='\u{06fc}'
            | '\u{06ff}'
            | '\u{0750}'..='\u{077f}'
            | '\u{08a0}'..='\u{08c9}'
            | '\u{fb50}'..='\u{fdfb}'
            | '\u{fe70}'..='\u{fefc}'
    )
}

/// Whether `word` contains at least one Arabic letter.
pub fn is_arabic(word: &str) -> bool {
    word.chars().any(is_arabic_letter)
}

/// Whether `line` contains at least one word with an Arabic letter.
pub fn has_arabic(line: &str) -> bool {
    split_words(line).any(is_arabic)
}

/// Errors returned by transcript reads and manual corrections.
#[derive(Debug)]
pub enum TranscriptError {
    /// A valid request refused by transcript state (e.g. nothing to undo, first line join).
    Refused(String),
    /// Invalid input or damaged file.
    Invalid(String),
    /// Missing entry or speaker.
    NotFound(String),
    /// Underlying filesystem error.
    Io(io::Error),
}

impl fmt::Display for TranscriptError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Refused(msg) | Self::Invalid(msg) | Self::NotFound(msg) => f.write_str(msg),
            Self::Io(err) => err.fmt(f),
        }
    }
}

impl std::error::Error for TranscriptError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(err) => Some(err),
            _ => None,
        }
    }
}

impl From<io::Error> for TranscriptError {
    fn from(err: io::Error) -> Self {
        Self::Io(err)
    }
}

impl From<ReadTranscriptError> for TranscriptError {
    fn from(err: ReadTranscriptError) -> Self {
        match err {
            ReadTranscriptError::Io(e) => Self::Io(e),
            ReadTranscriptError::Damaged(msg) => Self::Invalid(msg),
        }
    }
}

/// Return speaker names not already present in `existing` (case-insensitive), preserving order.
pub fn extra_speaker_names<E: AsRef<str>, S: AsRef<str>>(
    existing: impl IntoIterator<Item = E>,
    names: impl IntoIterator<Item = S>,
) -> Vec<String> {
    let mut known: HashSet<String> = existing.into_iter().map(|w| fold(w.as_ref())).collect();
    let mut added = Vec::new();
    for raw in names {
        let name = strip(raw.as_ref());
        if !name.is_empty() && known.insert(fold(name)) {
            added.push(name.to_owned());
        }
    }
    added
}

/// One spoken line in a meeting transcript.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Entry {
    pub id: i64,
    pub track: String,
    pub speaker: u32,
    pub start: f64,
    pub end: f64,
    pub text: String,
    #[serde(default)]
    pub english: String,
    #[serde(default)]
    pub words: Vec<(String, String)>,
    #[serde(default)]
    pub heard: String,
    #[serde(default)]
    pub edited: bool,
    #[serde(default)]
    pub speaker_key: String,
}

impl Entry {
    /// Construct a fresh unedited entry with no translation or speaker override.
    pub fn new(id: i64, track: impl Into<String>, speaker: u32, start: f64, end: f64, text: impl Into<String>) -> Self {
        Self {
            id,
            track: track.into(),
            speaker,
            start,
            end,
            text: text.into(),
            english: String::new(),
            words: Vec::new(),
            heard: String::new(),
            edited: false,
            speaker_key: String::new(),
        }
    }

    /// Active speaker key: manual override when set, otherwise `{track}:{speaker}`.
    pub fn key(&self) -> String {
        if self.speaker_key.is_empty() { format!("{}:{}", self.track, self.speaker) } else { self.speaker_key.clone() }
    }

    /// Serialise in the exact on-disk `transcript.json` entry shape.
    pub fn to_json(&self) -> Value {
        json!({
            "id": self.id,
            "track": self.track,
            "speaker": self.speaker,
            "start": self.start,
            "end": self.end,
            "text": self.text,
            "english": self.english,
            "words": self.words,
            "heard": self.heard,
            "edited": self.edited,
            "speaker_key": self.speaker_key,
        })
    }

    /// Serialise in the UI view / SSE event shape (on-disk fields plus `key`).
    pub fn to_view(&self) -> Value {
        let mut obj = match self.to_json() {
            Value::Object(map) => map,
            _ => Map::new(),
        };
        obj.insert("key".into(), Value::String(self.key()));
        Value::Object(obj)
    }
}

/// Default display label for a speaker key: `"Me"` or `"Speaker N"`.
pub fn default_label(key: &str) -> String {
    let (track, speaker) = key.split_once(':').unwrap_or((key, "0"));
    if track == "me" {
        "Me".to_owned()
    } else {
        format!("Speaker {}", speaker.parse::<u64>().unwrap_or(0).saturating_add(1))
    }
}

/// Whether `key` has the strict form `(me|them):<ascii_digits>`.
pub fn is_speaker_key(key: &str) -> bool {
    let Some((track, speaker)) = key.split_once(':') else {
        return false;
    };
    TRACKS.contains(&track) && !speaker.is_empty() && speaker.bytes().all(|b| b.is_ascii_digit())
}

/// Whether a microphone line echoes an overlapping remote speaker line.
pub fn is_echo(mic: &Entry, speakers: &Entry) -> bool {
    if mic.end.min(speakers.end) <= mic.start.max(speakers.start) {
        return false;
    }
    let a = echo_words(&mic.text);
    let b = echo_words(&speakers.text);
    if a.is_empty() || b.is_empty() {
        return false;
    }
    let matched = matching_block_total(&a, &b);
    matched as f64 / a.len().min(b.len()) as f64 >= ECHO_SHARE
}

fn echo_words(text: &str) -> Vec<String> {
    let lower = text.to_lowercase();
    let mut words = Vec::new();
    let mut start: Option<usize> = None;
    for (idx, ch) in lower.char_indices() {
        if is_word_char(ch) || ch == '\'' {
            if start.is_none() {
                start = Some(idx);
            }
        } else if let Some(s) = start.take() {
            words.push(lower[s..idx].to_owned());
        }
    }
    if let Some(s) = start {
        words.push(lower[s..].to_owned());
    }
    words
}

/// Format elapsed seconds as `HH:MM:SS`.
pub(crate) fn clock(seconds: f64) -> String {
    let whole = seconds.max(0.0) as u64;
    format!("{:02}:{:02}:{:02}", whole / 3600, whole / 60 % 60, whole % 60)
}

#[cfg(test)]
pub(crate) type SwapHook = Arc<dyn Fn(&Path, &Path) -> io::Result<()> + Send + Sync>;
#[cfg(test)]
pub(crate) type SyncHook = Arc<dyn Fn(&fs::File) + Send + Sync>;
#[cfg(test)]
pub(crate) type WriteAtomicHook = Arc<dyn Fn(&Path, &str, bool) -> io::Result<()> + Send + Sync>;
#[cfg(test)]
pub(crate) type RemoveJournalHook = Arc<dyn Fn(&Path) + Send + Sync>;

#[cfg(test)]
#[derive(Clone, Default)]
pub(crate) struct TestHooks {
    pub files_every: Option<Duration>,
    pub swap: Option<SwapHook>,
    pub sync: Option<SyncHook>,
    pub write_atomic: Option<WriteAtomicHook>,
    pub remove_journal: Option<RemoveJournalHook>,
}

/// Every transcript at work or kept, by where its folder is. A second one for the same meeting would write over the
/// changes of the first.
static IN_USE: Mutex<Vec<(Place, Weak<TranscriptInner>)>> = Mutex::new(Vec::new());

/// Where a transcript's folder is, for who looks for it: looking must not keep the transcripts of other meetings alive.
type Place = Arc<Mutex<PathBuf>>;

struct TranscriptState {
    folder: PathBuf,
    started: MeetingDateTime,
    entries: Vec<Entry>,
    names: BTreeMap<String, String>,
    recorded: f64,
    english: Option<English>,
    next_id: i64,
    undo: VecDeque<(Vec<Entry>, BTreeMap<String, String>)>,
    written: Option<(i64, u64)>,
    running: bool,
    files_written_at: Option<Instant>,
    /// `transcript.json` while the meeting runs, so that no other program ends the meeting in it.
    held: Option<fs::File>,
    #[cfg(test)]
    hooks: TestHooks,
}

struct TranscriptInner {
    publish: Publish,
    place: Place,
    state: Mutex<TranscriptState>,
}

/// Thread-safe handle to one meeting's transcript, names, journal, and saved files.
#[derive(Clone)]
pub struct Transcript {
    inner: Arc<TranscriptInner>,
}

fn ignore_event(_event: Event) {}

impl Transcript {
    /// Create a new transcript handle with no event subscriber.
    pub fn new(folder: PathBuf, started: MeetingDateTime, running: bool) -> Self {
        Self::with_publish(folder, started, Arc::new(ignore_event), running)
    }

    /// Create a new transcript handle publishing changes to `publish`, each with the meeting's id.
    pub fn with_publish(folder: PathBuf, started: MeetingDateTime, publish: Publish, running: bool) -> Self {
        Self::make(folder, started, publish, running).put_in_use()
    }

    fn make(folder: PathBuf, started: MeetingDateTime, publish: Publish, running: bool) -> Self {
        let place = Arc::new(Mutex::new(folder.clone()));
        let state = TranscriptState {
            folder,
            started,
            entries: Vec::new(),
            names: BTreeMap::new(),
            recorded: 0.0,
            english: None,
            next_id: 0,
            undo: VecDeque::with_capacity(UNDO_STEPS),
            written: None,
            running,
            files_written_at: None,
            held: None,
            #[cfg(test)]
            hooks: TestHooks::default(),
        };
        Self { inner: Arc::new(TranscriptInner { publish, place, state: Mutex::new(state) }) }
    }

    /// The transcript in use for the meeting in `folder`, if there is one.
    pub fn in_use(folder: &Path) -> Option<Self> {
        let in_use = IN_USE.lock().unwrap_or_else(|e| e.into_inner()).clone();
        let lies_there = |place: &Place| same_file(&place.lock().unwrap_or_else(|e| e.into_inner()), folder);
        in_use
            .iter()
            .rev()
            .filter(|(place, inner)| inner.strong_count() > 0 && lies_there(place))
            .find_map(|(_, inner)| inner.upgrade())
            .map(|inner| Self { inner })
    }

    fn put_in_use(self) -> Self {
        let mut in_use = IN_USE.lock().unwrap_or_else(|e| e.into_inner());
        in_use.retain(|(_, other)| other.strong_count() > 0);
        in_use.push((Arc::clone(&self.inner.place), Arc::downgrade(&self.inner)));
        self
    }

    /// Load a saved meeting transcript from `folder` to look at, replaying any active journal.
    pub fn load(folder: &Path) -> Result<Self, TranscriptError> {
        Self::read(folder, Arc::new(ignore_event))
    }

    /// Load the transcript of a saved meeting that has none [in use](Self::in_use), to change it.
    pub fn open(folder: &Path, publish: Publish) -> Result<Self, TranscriptError> {
        Self::read(folder, publish).map(Self::put_in_use)
    }

    fn read(folder: &Path, publish: Publish) -> Result<Self, TranscriptError> {
        let written = stat_stamp(&folder.join(TRANSCRIPT_JSON));
        let loaded = read_state(folder)?;
        let transcript = Self::make(folder.to_path_buf(), loaded.started, publish, false);
        {
            let mut state = transcript.lock();
            state.take(loaded.entries, loaded.names, loaded.recorded, written);
        }
        Ok(transcript)
    }

    /// Reload a saved meeting if another program modified `transcript.json` since our last read or write.
    pub fn reload_if_changed(&self) -> Result<(), TranscriptError> {
        self.lock().reload_if_changed()
    }

    /// Lets `rename` move the folder while nothing is written, and goes on in the new one.
    pub(crate) fn follow(&self, rename: impl FnOnce() -> io::Result<PathBuf>) -> io::Result<PathBuf> {
        let mut state = self.lock();
        let mut place = self.inner.place.lock().unwrap_or_else(|e| e.into_inner());
        let renamed = rename()?;
        state.folder.clone_from(&renamed);
        place.clone_from(&renamed);
        Ok(renamed)
    }

    pub fn folder(&self) -> PathBuf {
        self.lock().folder.clone()
    }

    pub fn started(&self) -> MeetingDateTime {
        self.lock().started
    }

    pub fn entries(&self) -> Vec<Entry> {
        self.lock().entries.clone()
    }

    pub fn names(&self) -> BTreeMap<String, String> {
        self.lock().names.clone()
    }

    /// Meeting duration: recorded length, or the end of the last line when unrecorded.
    pub fn seconds(&self) -> f64 {
        self.lock().seconds()
    }

    /// Shown label for `key`: custom speaker name or default label.
    pub fn label(&self, key: &str) -> String {
        self.lock().label(key)
    }

    /// Every speaker key present in lines or custom names mapped to its shown label.
    pub fn name_view(&self) -> BTreeMap<String, String> {
        self.lock().name_view()
    }

    pub fn is_same(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner)
    }

    /// Whether letting go of this handle loses nothing: no other one is at work on it, and there is nothing to undo.
    pub fn is_idle(&self) -> bool {
        Arc::strong_count(&self.inner) == 1 && self.undoable() == 0
    }

    /// Number of manual edits currently available on the undo stack.
    pub fn undoable(&self) -> usize {
        self.lock().undo.len()
    }

    /// Full UI transcript payload matching `MeetingTranscript`.
    pub fn view(&self) -> Value {
        #[derive(Serialize)]
        struct EntryView<'a> {
            id: i64,
            track: &'a str,
            speaker: u32,
            start: f64,
            end: f64,
            text: &'a str,
            english: &'a str,
            words: &'a [(String, String)],
            heard: &'a str,
            edited: bool,
            speaker_key: &'a str,
            key: String,
        }
        #[derive(Serialize)]
        struct TranscriptView<'a> {
            folder: std::borrow::Cow<'a, str>,
            started: String,
            seconds: f64,
            names: BTreeMap<String, String>,
            entries: Vec<EntryView<'a>>,
            undoable: usize,
        }
        let state = self.lock();
        let entries = state
            .entries
            .iter()
            .map(|e| EntryView {
                id: e.id,
                track: &e.track,
                speaker: e.speaker,
                start: e.start,
                end: e.end,
                text: &e.text,
                english: &e.english,
                words: &e.words,
                heard: &e.heard,
                edited: e.edited,
                speaker_key: &e.speaker_key,
                key: e.key(),
            })
            .collect();
        serde_json::to_value(TranscriptView {
            folder: state.folder.to_string_lossy(),
            started: state.started.isoformat_seconds(),
            seconds: state.seconds(),
            names: state.name_view(),
            entries,
            undoable: state.undo.len(),
        })
        .unwrap_or_else(|_| json!({}))
    }

    /// Render the meeting as `transcript.md`.
    pub fn markdown(&self) -> String {
        self.lock().markdown()
    }

    /// Set or clear the live Arabic-to-English translator hook.
    pub fn set_english(&self, english: Option<English>) {
        self.lock().english = english;
    }

    /// Send every untranslated Arabic line to `english` and enable it for future lines; returns how many went.
    pub fn request_english(&self, english: English) -> usize {
        let waiting: Vec<(i64, String)> = {
            let mut state = self.lock();
            state.english = Some(Arc::clone(&english));
            state
                .entries
                .iter()
                .filter(|entry| entry.english.is_empty() && has_arabic(&entry.text))
                .map(|entry| (entry.id, entry.text.clone()))
                .collect()
        };
        let count = waiting.len();
        for (entry_id, text) in waiting {
            self.dispatch_english(&english, entry_id, text);
        }
        count
    }

    /// Store English translation and gloss for `entry_id` if its source text has not changed, then republish.
    pub fn annotate(&self, entry_id: i64, source: &str, translation: Translation) {
        let published_view = {
            let mut state = self.lock();
            if let Err(err) = state.reload_if_changed() {
                log::warn!("Could not read a meeting again to add its English: {err}");
                return;
            }
            let Some(pos) = state.entries.iter().position(|e| e.id == entry_id) else {
                return;
            };
            if state.entries[pos].text != source {
                return;
            }
            let prev_english = std::mem::replace(&mut state.entries[pos].english, translation.english);
            let prev_words = std::mem::replace(&mut state.entries[pos].words, translation.words);
            let change = state.entries[pos].to_json();
            let view = state.entries[pos].to_view();
            if let Err(err) = state.save_changes(&[change]) {
                state.entries[pos].english = prev_english;
                state.entries[pos].words = prev_words;
                log::warn!("Could not save English annotation: {err}");
                return;
            }
            state.annotate_undo_steps(pos);
            view
        };
        self.publish(json!({"type": "entry", "entry": published_view}));
    }

    /// Add one transcribed segment, handling echo removal, same-speaker turn merging, persistence, and events.
    pub fn add(&self, track: &str, segment: Segment, text: &str) -> io::Result<()> {
        let trimmed = strip(text);
        if trimmed.is_empty() {
            return Ok(());
        }
        let (echo_ids, published_view, arabic_job) = {
            let mut state = self.lock();
            let entry = Entry::new(
                state.next_id,
                track,
                segment.speaker,
                rounded(segment.start, 2),
                rounded(segment.end, 2),
                trimmed,
            );
            if track == "me" && state.entries.iter().any(|e| e.track != track && is_echo(&entry, e)) {
                log::info!("Dropped a microphone line that echoed the speakers.");
                return Ok(());
            }
            let echo_ids: Vec<i64> = if track == "them" {
                state
                    .entries
                    .iter()
                    .filter(|e| e.track != track && !e.edited && is_echo(e, &entry))
                    .map(|e| e.id)
                    .collect()
            } else {
                Vec::new()
            };
            if !echo_ids.is_empty() {
                state.entries.retain(|e| !echo_ids.contains(&e.id));
            }
            state.undo.clear();
            let (published_idx, was_new) = state.insert_or_merge(entry);
            let mut changes: Vec<Value> = echo_ids.iter().map(|&id| json!({"id": id})).collect();
            changes.push(state.entries[published_idx].to_json());
            state.save_changes(&changes)?;
            let published_view = state.entries[published_idx].to_view();
            let arabic_job = if was_new
                && let Some(english) = state.english.clone()
                && has_arabic(&state.entries[published_idx].text)
            {
                Some((english, state.entries[published_idx].id, state.entries[published_idx].text.clone()))
            } else {
                None
            };
            (echo_ids, published_view, arabic_job)
        };
        for id in echo_ids {
            self.publish(json!({"type": "remove", "entry_id": id}));
        }
        self.publish(json!({"type": "entry", "entry": published_view}));
        if let Some((english, entry_id, line_text)) = arabic_job {
            self.dispatch_english(&english, entry_id, line_text);
        }
        Ok(())
    }

    /// Rename a speaker key; blank or default label restores the default name.
    pub fn rename(&self, key: &str, name: &str) -> Result<(), TranscriptError> {
        if !is_speaker_key(key) {
            return Err(TranscriptError::Invalid("That speaker key isn't valid.".into()));
        }
        let cleaned = strip(name).to_owned();
        self.changing(|state| {
            if !cleaned.is_empty() && cleaned != default_label(key) {
                state.names.insert(key.to_owned(), cleaned);
            } else {
                state.names.remove(key);
            }
            Ok(())
        })?;
        let names = self.name_view();
        self.publish(json!({"type": "names", "names": names}));
        Ok(())
    }

    /// Replace a line's words while keeping what was first heard until reverted.
    pub fn edit(&self, entry_id: i64, text: &str) -> Result<(), TranscriptError> {
        let cleaned = strip(text).to_owned();
        if cleaned.is_empty() {
            return Err(TranscriptError::Invalid("A line can't be blank. Delete it instead.".into()));
        }
        self.changing(|state| {
            let line = state.line_mut(entry_id)?;
            retext(line, cleaned);
            Ok(())
        })
    }

    /// Restore a manually edited line to the words it was first heard as.
    pub fn revert(&self, entry_id: i64) -> Result<(), TranscriptError> {
        self.changing(|state| {
            let line = state.line_mut(entry_id)?;
            if !line.edited {
                return Err(TranscriptError::Refused("This line hasn't been changed.".into()));
            }
            let original = line.heard.clone();
            retext(line, original);
            Ok(())
        })
    }

    /// Remove a line from the transcript.
    pub fn delete(&self, entry_id: i64) -> Result<(), TranscriptError> {
        self.changing(|state| {
            let idx = state.line_index(entry_id)?;
            state.entries.remove(idx);
            Ok(())
        })
    }

    /// Attribute a line to an existing speaker key or `"new"` for the lowest unused remote speaker.
    pub fn move_speaker(&self, entry_id: i64, key: &str) -> Result<(), TranscriptError> {
        self.changing(|state| {
            let idx = state.line_index(entry_id)?;
            let target = if key == "new" { state.new_speaker() } else { state.check_speaker(key)?.to_owned() };
            attribute(&mut state.entries[idx], &target);
            Ok(())
        })
    }

    /// Append a line's words onto the line immediately above it.
    pub fn join(&self, entry_id: i64) -> Result<(), TranscriptError> {
        self.changing(|state| {
            let idx = state.line_index(entry_id)?;
            if idx == 0 {
                return Err(TranscriptError::Refused(
                    "This is the first line, so there's nothing above it to join.".into(),
                ));
            }
            let entry = state.entries.remove(idx);
            let above = &mut state.entries[idx - 1];
            let above_heard = if above.heard.is_empty() { above.text.clone() } else { above.heard.clone() };
            let entry_heard = if entry.heard.is_empty() { entry.text.clone() } else { entry.heard.clone() };
            above.heard = format!("{above_heard} {entry_heard}");
            above.text = format!("{} {}", above.text, entry.text);
            above.end = above.end.max(entry.end);
            above.edited = true;
            Ok(())
        })
    }

    /// Replace every whole-word match of `find` (case-insensitive) with `replacement`; returns lines changed.
    pub fn replace(&self, find: &str, replacement: &str) -> Result<usize, TranscriptError> {
        let find = strip(find).to_owned();
        let replacement = strip(replacement).to_owned();
        if find.is_empty() {
            return Err(TranscriptError::Invalid("Say which words to replace.".into()));
        }
        let mut changed = 0usize;
        self.changing(|state| {
            for entry in &mut state.entries {
                let matches = find_ci_matches(&entry.text, &find, true);
                if matches.is_empty() {
                    continue;
                }
                let mut rebuilt = String::with_capacity(entry.text.len());
                let mut cursor = 0;
                for (start, end) in matches {
                    rebuilt.push_str(&entry.text[cursor..start]);
                    rebuilt.push_str(&replacement);
                    cursor = end;
                }
                rebuilt.push_str(&entry.text[cursor..]);
                let collapsed = split_words(&rebuilt).collect::<Vec<_>>().join(" ");
                if !collapsed.is_empty() && collapsed != entry.text {
                    retext(entry, collapsed);
                    changed += 1;
                }
            }
            Ok(())
        })?;
        Ok(changed)
    }

    /// Reassign every line from `source` to `target` and remove `source`'s custom name.
    pub fn merge(&self, source: &str, target: &str) -> Result<(), TranscriptError> {
        self.changing(|state| {
            let names = state.name_view();
            if source == target || !names.contains_key(source) || !names.contains_key(target) {
                return Err(TranscriptError::Invalid("Pick two different speakers in this meeting to merge.".into()));
            }
            for entry in &mut state.entries {
                if entry.key() == source {
                    attribute(entry, target);
                }
            }
            state.names.remove(source);
            Ok(())
        })
    }

    /// Restore lines and speaker names to before the last change or rename.
    pub fn undo(&self) -> Result<(), TranscriptError> {
        let mut state = self.lock();
        let Some(previous) = state.undo.back().cloned() else {
            return Err(TranscriptError::Refused("Nothing to undo.".into()));
        };
        let now = (state.entries.clone(), state.names.clone());
        state.entries = previous.0;
        state.names = previous.1;
        if let Err(err) = state.save_changes(&[]) {
            state.entries = now.0;
            state.names = now.1;
            return Err(TranscriptError::Io(err));
        }
        state.undo.pop_back();
        Ok(())
    }

    /// Save both `transcript.json` and `transcript.md` to disk.
    pub fn save(&self) -> io::Result<()> {
        self.lock().save_changes(&[])
    }

    /// Mark a running meeting finished, writing recorded duration and removing `transcript.jsonl`.
    pub fn finish(&self, recorded: f64) {
        let mut state = self.lock();
        state.running = false;
        state.held = None;
        let rounded_recorded = rounded(recorded, 2);
        if rounded_recorded.is_finite() && rounded_recorded != 0.0 {
            state.recorded = rounded_recorded;
        }
        if journal::exists(&state.folder) {
            state.bring_files_up_to_date();
        }
    }

    fn changing<F>(&self, op: F) -> Result<(), TranscriptError>
    where
        F: FnOnce(&mut TranscriptState) -> Result<(), TranscriptError>,
    {
        let arabic_jobs: Vec<(English, i64, String)> = {
            let mut state = self.lock();
            let before = (state.entries.clone(), state.names.clone());
            if let Err(err) = op(&mut state) {
                state.entries = before.0;
                state.names = before.1;
                return Err(err);
            }
            if state.entries == before.0 && state.names == before.1 {
                return Ok(());
            }
            let said: BTreeMap<i64, &str> = before.0.iter().map(|e| (e.id, e.text.as_str())).collect();
            let mut retexted_arabic = Vec::new();
            for entry in &mut state.entries {
                if said.get(&entry.id).copied().unwrap_or(entry.text.as_str()) != entry.text.as_str() {
                    entry.english.clear();
                    entry.words.clear();
                    if has_arabic(&entry.text) {
                        retexted_arabic.push((entry.id, entry.text.clone()));
                    }
                }
            }
            if let Err(err) = state.save_changes(&[]) {
                state.entries = before.0;
                state.names = before.1;
                return Err(TranscriptError::Io(err));
            }
            if state.undo.len() == UNDO_STEPS {
                state.undo.pop_front();
            }
            state.undo.push_back(before);
            match state.english.clone() {
                Some(english) => {
                    retexted_arabic.into_iter().map(|(id, text)| (Arc::clone(&english), id, text)).collect()
                }
                None => Vec::new(),
            }
        };
        for (english, entry_id, text) in arabic_jobs {
            self.dispatch_english(&english, entry_id, text);
        }
        Ok(())
    }

    fn dispatch_english(&self, english: &English, entry_id: i64, text: String) {
        let handle = self.clone();
        let source = text.clone();
        let done = Box::new(move |translation: Translation| {
            handle.annotate(entry_id, &source, translation);
        });
        english(text, done);
    }

    /// The meeting's id is its folder's name, which can change while its English is still on the way.
    fn publish(&self, mut event: Event) {
        let id = self.folder().file_name().map(|name| name.to_string_lossy().into_owned());
        event["id"] = id.unwrap_or_default().into();
        (self.inner.publish)(event);
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, TranscriptState> {
        self.inner.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    #[cfg(test)]
    pub(crate) fn set_hooks(&self, hooks: TestHooks) {
        self.lock().hooks = hooks;
    }

    #[cfg(test)]
    pub(crate) fn seed_entries(&self, entries: Vec<Entry>, next_id: i64) {
        let mut state = self.lock();
        state.entries = entries;
        state.next_id = next_id;
    }
}

impl TranscriptState {
    fn take(
        &mut self,
        entries: Vec<Entry>,
        names: BTreeMap<String, String>,
        recorded: f64,
        written: Option<(i64, u64)>,
    ) {
        self.next_id = entries.iter().map(|e| e.id).max().map_or(0, |id| id.saturating_add(1));
        self.entries = entries;
        self.names = names;
        self.recorded = recorded;
        self.written = written;
        self.undo.clear();
    }

    fn reload_if_changed(&mut self) -> Result<(), TranscriptError> {
        let written = stat_stamp(&self.folder.join(TRANSCRIPT_JSON));
        if self.running || written == self.written {
            return Ok(());
        }
        let loaded = read_state(&self.folder)?;
        self.started = loaded.started;
        self.take(loaded.entries, loaded.names, loaded.recorded, written);
        Ok(())
    }

    /// Undoing an earlier change must not take away the English that the line at `pos` has got since.
    fn annotate_undo_steps(&mut self, pos: usize) {
        let line = &self.entries[pos];
        for (entries, _) in &mut self.undo {
            if let Some(before) = entries.iter_mut().find(|e| e.id == line.id && e.text == line.text) {
                before.english.clone_from(&line.english);
                before.words.clone_from(&line.words);
            }
        }
    }

    fn seconds(&self) -> f64 {
        self.entries.iter().map(|e| e.end).fold(0.0_f64.max(self.recorded), f64::max)
    }

    fn label(&self, key: &str) -> String {
        self.names.get(key).filter(|name| !name.is_empty()).cloned().unwrap_or_else(|| default_label(key))
    }

    fn name_view(&self) -> BTreeMap<String, String> {
        let mut keys: Vec<String> = self.entries.iter().map(Entry::key).collect();
        keys.extend(self.names.keys().cloned());
        keys.sort();
        keys.dedup();
        keys.into_iter()
            .map(|key| {
                let label = self.label(&key);
                (key, label)
            })
            .collect()
    }

    fn markdown(&self) -> String {
        let mut lines = vec![format!("# Meeting {}", self.started.markdown_stamp()), String::new()];
        let mut previous: Option<String> = None;
        for entry in &self.entries {
            let key = entry.key();
            if previous.as_deref() != Some(key.as_str()) {
                lines.push(String::new());
                lines.push(format!("**{}** [{}]", self.label(&key), clock(entry.start)));
                previous = Some(key);
            }
            lines.push(entry.text.clone());
            if !entry.english.is_empty() {
                lines.push(format!("> {}", entry.english));
            }
            if !entry.words.is_empty() {
                let gloss = entry
                    .words
                    .iter()
                    .map(|(word, meaning)| format!("{word} = {meaning}"))
                    .collect::<Vec<_>>()
                    .join(" · ");
                lines.push(format!("> {gloss}"));
            }
        }
        format!("{}\n", lines.join("\n").trim())
    }

    fn insert_or_merge(&mut self, entry: Entry) -> (usize, bool) {
        let mut pos = self.entries.len();
        while pos > 0 && self.entries[pos - 1].start > entry.start {
            pos -= 1;
        }
        if pos > 0 && self.can_merge(&self.entries[pos - 1], &entry) {
            let prev = &mut self.entries[pos - 1];
            prev.end = prev.end.max(entry.end);
            prev.text = join_turn_text(&prev.text, &entry.text);
            return (pos - 1, false);
        }
        self.next_id = self.next_id.saturating_add(1);
        self.entries.insert(pos, entry);
        (pos, true)
    }

    fn can_merge(&self, prev: &Entry, entry: &Entry) -> bool {
        if prev.key() != entry.key() || prev.edited {
            return false;
        }
        if entry.start - prev.end > MERGE_GAP_SECONDS + 1e-9 {
            return false;
        }
        if prev.end.max(entry.end) - prev.start > MERGE_MAX_SECONDS + 1e-9 {
            return false;
        }
        if !prev.english.is_empty() || !prev.words.is_empty() || !entry.english.is_empty() || !entry.words.is_empty() {
            return false;
        }
        if self.english.is_some() && (has_arabic(&prev.text) || has_arabic(&entry.text)) {
            return false;
        }
        true
    }

    fn line_index(&self, entry_id: i64) -> Result<usize, TranscriptError> {
        self.entries
            .iter()
            .position(|e| e.id == entry_id)
            .ok_or_else(|| TranscriptError::NotFound("That line isn't in this meeting any more.".into()))
    }

    fn line_mut(&mut self, entry_id: i64) -> Result<&mut Entry, TranscriptError> {
        let idx = self.line_index(entry_id)?;
        Ok(&mut self.entries[idx])
    }

    fn check_speaker<'a>(&self, key: &'a str) -> Result<&'a str, TranscriptError> {
        if key != "me:0" && !self.name_view().contains_key(key) {
            return Err(TranscriptError::NotFound("That speaker isn't in this meeting.".into()));
        }
        Ok(key)
    }

    fn new_speaker(&self) -> String {
        let used = self.name_view();
        for n in 0u64.. {
            let candidate = format!("them:{n}");
            if !used.contains_key(&candidate) {
                return candidate;
            }
        }
        unreachable!()
    }

    fn files_every(&self) -> Duration {
        #[cfg(test)]
        if let Some(d) = self.hooks.files_every {
            return d;
        }
        Duration::from_secs_f64(FILES_EVERY_SECONDS)
    }

    fn save_changes(&mut self, changes: &[Value]) -> io::Result<()> {
        if !self.running || changes.is_empty() || self.files_written_at.is_none() {
            return self.write_files(true);
        }
        journal::add(&self.folder, changes)?;
        if let Some(last) = self.files_written_at
            && last.elapsed() >= self.files_every()
        {
            self.bring_files_up_to_date();
        }
        Ok(())
    }

    fn bring_files_up_to_date(&mut self) {
        let patient = !self.running;
        if let Err(err) = self.write_files(patient) {
            log::warn!("Could not bring a meeting's files up to date; its journal keeps the lines: {err}");
        }
    }

    fn write_files(&mut self, patient: bool) -> io::Result<()> {
        let mut data = Map::new();
        data.insert("started".into(), Value::String(self.started.isoformat_seconds()));
        data.insert("names".into(), json!(self.name_view()));
        data.insert("entries".into(), Value::Array(self.entries.iter().map(Entry::to_json).collect()));
        let journaled = self.running || journal::exists(&self.folder);
        if self.running {
            data.insert("journal".into(), json!(journal::length(&self.folder)?));
        } else if self.recorded != 0.0 {
            data.insert("seconds".into(), json!(self.recorded));
        }
        let json_text = to_json_indent_1(&Value::Object(data))?;
        let json_path = self.folder.join(TRANSCRIPT_JSON);
        let held = self.held.take();
        let written = self.write_one_file(&json_path, &json_text, patient, journaled, held);
        if self.running {
            self.held = fs::File::options().read(true).share_mode(FILE_SHARE_READ).open(&json_path).ok();
        }
        written?;
        self.written = stat_stamp(&json_path);
        self.files_written_at = Some(Instant::now());
        let md_path = self.folder.join(TRANSCRIPT_MD);
        let md_text = self.markdown();
        self.write_one_file(&md_path, &md_text, patient, journaled, None)?;
        if journaled && !self.running {
            #[cfg(test)]
            if let Some(ref remove_fn) = self.hooks.remove_journal {
                remove_fn(&self.folder);
                return Ok(());
            }
            journal::remove(&self.folder);
        }
        Ok(())
    }

    /// `held` keeps other programs from replacing the file, and is let go of only for the moment it is replaced.
    fn write_one_file(
        &self,
        path: &Path,
        text: &str,
        patient: bool,
        on_disk: bool,
        held: Option<fs::File>,
    ) -> io::Result<()> {
        #[cfg(test)]
        if let Some(ref hook) = self.hooks.write_atomic {
            return hook(path, text, on_disk);
        }
        let sync_fn = |file: &fs::File| {
            #[cfg(test)]
            if let Some(ref hook) = self.hooks.sync {
                hook(file);
                return;
            }
            put_on_disk(file);
        };
        let swap_fn = |src: &Path, dst: &Path| -> io::Result<()> {
            drop(held);
            #[cfg(test)]
            if let Some(ref hook) = self.hooks.swap {
                return hook(src, dst);
            }
            if patient { replace_patiently(src, dst) } else { fs::rename(src, dst) }
        };
        write_atomic_with(path, text, on_disk, sync_fn, swap_fn)
    }
}

fn retext(entry: &mut Entry, text: String) {
    let heard = if entry.heard.is_empty() { entry.text.clone() } else { entry.heard.clone() };
    entry.text = text;
    if entry.text == heard {
        entry.heard.clear();
        entry.edited = false;
    } else {
        entry.heard = heard;
        entry.edited = true;
    }
}

fn attribute(entry: &mut Entry, key: &str) {
    if key == format!("{}:{}", entry.track, entry.speaker) {
        entry.speaker_key.clear();
    } else {
        entry.speaker_key = key.to_owned();
    }
}

fn join_turn_text(first: &str, second: &str) -> String {
    let Some(merged) = strip_dangling_pause(first) else {
        return format!("{first} {second}");
    };
    let Some(word) = leading_word(second) else {
        return format!("{merged} {second}");
    };
    let combined = format!("{first} {second}");
    let mid_caps = mid_sentence_capitals(&combined);
    let keep_case = word == "I"
        || word.starts_with("I'")
        || word.starts_with("I’")
        || word.chars().skip(1).any(char::is_uppercase)
        || mid_caps.contains(word);
    if let Some(first_ch) = second.chars().next()
        && first_ch.is_uppercase()
        && !keep_case
    {
        let lowered: String = first_ch.to_lowercase().collect();
        return format!("{merged} {lowered}{}", &second[first_ch.len_utf8()..]);
    }
    format!("{merged} {second}")
}

fn strip_dangling_pause(first: &str) -> Option<&str> {
    let without_dot = first.strip_suffix('.')?;
    let ws_idx = without_dot.rfind(is_space)?;
    let ws_ch = without_dot[ws_idx..].chars().next()?;
    let tail = &without_dot[ws_idx + ws_ch.len_utf8()..];
    if tail.is_empty() || !tail.chars().all(|c| c.is_alphabetic()) {
        return None;
    }
    PAUSE_WORDS.contains(&tail).then_some(without_dot)
}

fn leading_word(text: &str) -> Option<&str> {
    let mut chars = text.char_indices();
    let (_, first) = chars.next()?;
    if !first.is_alphabetic() {
        return None;
    }
    let mut end = first.len_utf8();
    for (idx, ch) in chars {
        if is_word_char(ch) || ch == '\'' || ch == '’' {
            end = idx + ch.len_utf8();
        } else {
            break;
        }
    }
    Some(&text[..end])
}

fn mid_sentence_capitals(text: &str) -> HashSet<&str> {
    let mut found = HashSet::new();
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    for pos in 1..chars.len().saturating_sub(1) {
        if chars[pos].1 != ' ' {
            continue;
        }
        let prev = chars[pos - 1].1;
        if !(is_word_char(prev) || matches!(prev, ',' | ';' | ':')) {
            continue;
        }
        let (word_start, next_ch) = chars[pos + 1];
        if !next_ch.is_ascii_uppercase() {
            continue;
        }
        let mut word_end = word_start + next_ch.len_utf8();
        for &(idx, ch) in &chars[pos + 2..] {
            if is_word_char(ch) || ch == '\'' || ch == '’' {
                word_end = idx + ch.len_utf8();
            } else {
                break;
            }
        }
        found.insert(&text[word_start..word_end]);
    }
    found
}

struct LoadedState {
    started: MeetingDateTime,
    entries: Vec<Entry>,
    names: BTreeMap<String, String>,
    recorded: f64,
}

#[derive(Deserialize)]
struct FastSavedTranscript {
    #[serde(default)]
    journal: Option<Value>,
    #[serde(default)]
    started: Option<String>,
    #[serde(default)]
    seconds: Option<f64>,
    #[serde(default)]
    names: Option<BTreeMap<String, String>>,
    #[serde(default)]
    entries: Option<Vec<FastSavedEntry>>,
}

#[derive(Deserialize)]
struct FastSavedEntry {
    #[serde(default)]
    id: Option<i64>,
    #[serde(default)]
    track: Option<String>,
    #[serde(default)]
    speaker: Option<u64>,
    #[serde(default)]
    start: Option<f64>,
    #[serde(default)]
    end: Option<f64>,
    #[serde(default)]
    text: Option<String>,
    #[serde(default)]
    english: Option<String>,
    #[serde(default)]
    words: Option<Vec<(String, String)>>,
    #[serde(default)]
    heard: Option<String>,
    #[serde(default)]
    edited: Option<bool>,
    #[serde(default)]
    speaker_key: Option<String>,
}

fn read_state(folder: &Path) -> Result<LoadedState, TranscriptError> {
    // Typed fast path when no transcript.jsonl journal exists; falls back to DOM Value parser on any edge case.
    if !folder.join(journal::JOURNAL).is_file()
        && let Ok(bytes) = fs::read(folder.join(TRANSCRIPT_JSON))
        && let Ok(text) = String::from_utf8(bytes)
    {
        let clean = crate::files::sanitize_lone_surrogates(&text);
        if let Ok(raw) = serde_json::from_str::<FastSavedTranscript>(&clean)
            && raw.journal.is_none()
        {
            let raw_entries = raw.entries.unwrap_or_default();
            let mut entries = Vec::with_capacity(raw_entries.len());
            for item in raw_entries {
                let (Some(id), Some(track), Some(speaker_u64), Some(start), Some(end), Some(text)) =
                    (item.id, item.track, item.speaker, item.start, item.end, item.text)
                else {
                    continue;
                };
                if !TRACKS.contains(&track.as_str()) || !start.is_finite() || !end.is_finite() {
                    continue;
                }
                let Ok(speaker) = u32::try_from(speaker_u64) else {
                    continue;
                };
                let mut entry = Entry::new(id, track, speaker, start, end, text);
                entry.english = item.english.unwrap_or_default();
                entry.words = item.words.unwrap_or_default();
                if let Some(heard) = item.heard
                    && !strip(&heard).is_empty()
                    && item.edited == Some(true)
                {
                    entry.heard = heard;
                    entry.edited = true;
                }
                if let Some(speaker_key) = item.speaker_key
                    && is_speaker_key(&speaker_key)
                {
                    attribute(&mut entry, &speaker_key);
                }
                entries.push(entry);
            }
            entries.sort_by(|a, b| a.start.total_cmp(&b.start));
            let mut names = BTreeMap::new();
            for (key, val) in raw.names.unwrap_or_default() {
                if is_speaker_key(&key) && !strip(&val).is_empty() && val != default_label(&key) {
                    names.insert(key, val);
                }
            }
            let started = raw.started.as_deref().and_then(MeetingDateTime::parse_iso).unwrap_or_else(|| {
                fs::metadata(folder)
                    .and_then(|m| m.modified())
                    .map(MeetingDateTime::from_system_time)
                    .unwrap_or_else(|_| MeetingDateTime::now())
            });
            let recorded = raw.seconds.filter(|v| v.is_finite()).unwrap_or(0.0);
            return Ok(LoadedState { started, entries, names, recorded });
        }
    }

    let data = read_transcript(folder)?;
    let Value::Object(obj) = data else {
        return Err(TranscriptError::Invalid("The file is damaged.".into()));
    };
    let mut entries: Vec<Entry> = obj
        .get("entries")
        .and_then(Value::as_array)
        .map(|items| items.iter().filter_map(parse_entry).collect())
        .unwrap_or_default();
    entries.sort_by(|a, b| a.start.total_cmp(&b.start));

    let mut names = BTreeMap::new();
    if let Some(Value::Object(raw_names)) = obj.get("names") {
        for (key, val) in raw_names {
            let name = match val {
                Value::String(s) => s.clone(),
                other => other.to_string(),
            };
            if is_speaker_key(key) && !strip(&name).is_empty() && name != default_label(key) {
                names.insert(key.clone(), name);
            }
        }
    }

    let started =
        obj.get("started").and_then(Value::as_str).and_then(MeetingDateTime::parse_iso).unwrap_or_else(|| {
            fs::metadata(folder)
                .and_then(|m| m.modified())
                .map(MeetingDateTime::from_system_time)
                .unwrap_or_else(|_| MeetingDateTime::now())
        });

    let recorded = recorded_seconds(&obj);
    Ok(LoadedState { started, entries, names, recorded })
}

fn parse_entry(raw: &Value) -> Option<Entry> {
    let obj = raw.as_object()?;
    let id = obj.get("id")?.as_i64()?;
    let track = obj.get("track")?.as_str()?;
    if !TRACKS.contains(&track) {
        return None;
    }
    let speaker = u32::try_from(obj.get("speaker")?.as_u64()?).ok()?;
    let start = obj.get("start")?.as_f64().filter(|v| v.is_finite())?;
    let end = obj.get("end")?.as_f64().filter(|v| v.is_finite())?;
    let text = obj.get("text")?.as_str()?;
    let english = obj.get("english").and_then(Value::as_str).unwrap_or("");
    let words = parse_word_pairs(obj.get("words"));
    let mut entry = Entry::new(id, track, speaker, start, end, text);
    entry.english = english.to_owned();
    entry.words = words;
    if let Some(heard) = obj.get("heard").and_then(Value::as_str)
        && !strip(heard).is_empty()
        && obj.get("edited") == Some(&Value::Bool(true))
    {
        entry.heard = heard.to_owned();
        entry.edited = true;
    }
    if let Some(speaker_key) = obj.get("speaker_key").and_then(Value::as_str)
        && is_speaker_key(speaker_key)
    {
        attribute(&mut entry, speaker_key);
    }
    Some(entry)
}

fn parse_word_pairs(raw: Option<&Value>) -> Vec<(String, String)> {
    let Some(Value::Array(items)) = raw else {
        return Vec::new();
    };
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        let Value::Array(pair) = item else {
            return Vec::new();
        };
        if pair.len() != 2 {
            return Vec::new();
        }
        let stringify = |v: &Value| match v {
            Value::String(s) => s.clone(),
            other => other.to_string(),
        };
        out.push((stringify(&pair[0]), stringify(&pair[1])));
    }
    out
}
