//! Meeting folder layout, naming, safe renames, listing, and stat-keyed summary cache.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use crate::files::{mtime_ns, rename_patiently, same_file};
use crate::journal::{JOURNAL, TRANSCRIPT_JSON};
use crate::text_match::{rounded, split_words};
use crate::time::{MeetingDateTime, leading_folder_stamp};
use crate::transcript::Transcript;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

pub const THUMBNAIL_JPG: &str = "thumbnail.jpg";
pub const LANGUAGES: [&str; 4] = ["en", "ur", "auto", "ar"];

const NAME_CHARS: usize = 80;
const MEETINGS_CACHE_VERSION: u32 = 1;
const SECOND_DRIVE: &str = "D:/";

/// Resolved meeting settings read from configuration.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MeetingSettings {
    pub folder: PathBuf,
    pub record_microphone: bool,
    pub language: String,
}

/// `D:\Meetings` when a `D:` drive exists, otherwise `Documents\Skryb Meetings`.
pub fn default_meetings_folder() -> PathBuf {
    default_meetings_folder_with(|p| p.exists(), None)
}

/// Configurable version of `default_meetings_folder` for tests.
pub fn default_meetings_folder_with(drive_exists: impl Fn(&Path) -> bool, home: Option<&Path>) -> PathBuf {
    if drive_exists(Path::new(SECOND_DRIVE)) {
        return PathBuf::from(r"D:\Meetings");
    }
    let base = home.map(Path::to_path_buf).or_else(std::env::home_dir).unwrap_or_default();
    base.join("Documents").join("Skryb Meetings")
}

/// Choose an unused folder path `YYYY-MM-DD HH-MM[ <safe name>][ (N)]` under `root`.
pub fn new_meeting_folder(root: &Path, started: MeetingDateTime, name: &str) -> PathBuf {
    let stamp = started.folder_stamp();
    let safe = folder_safe(name);
    let combined = if safe.is_empty() { stamp } else { format!("{stamp} {safe}") };
    unused(root.join(combined), None)
}

/// Rename a meeting folder while keeping its leading date/time stamp; errors never include `name`. A transcript in use
/// goes on in the renamed folder.
pub fn rename_meeting(folder: &Path, name: &str) -> io::Result<PathBuf> {
    let rename = || rename_meeting_with(folder, name, rename_patiently);
    match Transcript::in_use(folder) {
        Some(transcript) => transcript.follow(rename),
        None => rename(),
    }
}

pub(crate) fn rename_meeting_with(
    folder: &Path,
    name: &str,
    rename_fn: impl Fn(&Path, &Path) -> io::Result<()>,
) -> io::Result<PathBuf> {
    let current_name = folder.file_name().and_then(|n| n.to_str()).unwrap_or("");
    let stamp = leading_folder_stamp(current_name);
    let safe = folder_safe(name);
    let new_name = match (stamp, safe.is_empty()) {
        (Some(s), true) => s.to_owned(),
        (Some(s), false) => format!("{s} {safe}"),
        (None, false) => safe,
        (None, true) => "Meeting".to_owned(),
    };
    let wanted = folder.with_file_name(new_name);
    moved(folder, &wanted, rename_fn).map_err(|err| sanitize_rename_error(folder, err))
}

fn moved(folder: &Path, wanted: &Path, rename_fn: impl Fn(&Path, &Path) -> io::Result<()>) -> io::Result<PathBuf> {
    let target = unused_checked(wanted.to_path_buf(), Some(folder))?;
    // Compare exact file names so a case-only change on Windows still triggers a rename.
    if target.file_name() != folder.file_name() {
        rename_fn(folder, &target)?;
    }
    Ok(target)
}

/// Windows' own errors stay as they are: by their number whoever tells them knows what to say, and they quote no name.
fn sanitize_rename_error(folder: &Path, err: io::Error) -> io::Error {
    let err = if err.raw_os_error().is_some() { err } else { err.kind().into() };
    log::warn!("{} isn't renamed: {err}", folder.display());
    err
}

fn unused(folder: PathBuf, owner: Option<&Path>) -> PathBuf {
    let mut candidate = folder.clone();
    let base_name = folder.file_name().and_then(|n| n.to_str()).unwrap_or("").to_owned();
    let mut n = 2usize;
    while candidate.exists() && !owner.is_some_and(|own| same_file(&candidate, own)) {
        candidate = folder.with_file_name(format!("{base_name} ({n})"));
        n += 1;
    }
    candidate
}

fn unused_checked(folder: PathBuf, owner: Option<&Path>) -> io::Result<PathBuf> {
    let mut candidate = folder.clone();
    let base_name = folder.file_name().and_then(|n| n.to_str()).unwrap_or("").to_owned();
    let mut n = 2usize;
    loop {
        let exists = candidate.try_exists()?;
        if !exists || owner.is_some_and(|own| same_file(&candidate, own)) {
            return Ok(candidate);
        }
        candidate = folder.with_file_name(format!("{base_name} ({n})"));
        n += 1;
    }
}

/// Sanitise a user-supplied name for a Windows folder name: single line, max 80 chars, no trailing spaces/dots.
pub fn folder_safe(name: &str) -> String {
    let cleaned: String = name
        .chars()
        .map(|ch| {
            if matches!(ch, '<' | '>' | ':' | '"' | '/' | '\\' | '|' | '?' | '*') || (ch as u32) < 32 {
                ' '
            } else {
                ch
            }
        })
        .collect();
    let collapsed = split_words(&cleaned).collect::<Vec<_>>().join(" ");
    let truncated: String = collapsed.chars().take(NAME_CHARS).collect();
    truncated.trim_end_matches([' ', '.']).to_owned()
}

/// Summary of one saved meeting, matching `MeetingSummary` in `ui/src/lib/types.ts`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MeetingSummary {
    pub id: String,
    pub started: String,
    pub seconds: f64,
    pub speakers: usize,
    pub lines: usize,
    pub words: usize,
    pub has_audio: bool,
    pub has_thumbnail: bool,
    pub me_seconds: f64,
    pub talk_seconds: f64,
}

impl MeetingSummary {
    /// Serialise to the UI JSON shape (with `me_seconds` and `talk_seconds` rounded to 1 decimal place).
    pub fn to_json(&self) -> Value {
        json!({
            "id": self.id,
            "started": self.started,
            "seconds": self.seconds,
            "speakers": self.speakers,
            "lines": self.lines,
            "words": self.words,
            "has_audio": self.has_audio,
            "has_thumbnail": self.has_thumbnail,
            "me_seconds": rounded(self.me_seconds, 1),
            "talk_seconds": rounded(self.talk_seconds, 1),
        })
    }
}

/// Resolve a direct child meeting folder under `root`, rejecting path traversal and missing transcripts.
pub fn meeting_folder(root: &Path, meeting_id: &str) -> Option<PathBuf> {
    if meeting_id.is_empty() || meeting_id == "." || meeting_id == ".." || meeting_id.contains(['/', '\\', ':']) {
        return None;
    }
    let folder = root.join(meeting_id);
    folder.join(TRANSCRIPT_JSON).is_file().then_some(folder)
}

/// List every readable meeting directly under `root`, newest first.
pub fn list_meetings(root: &Path) -> Vec<MeetingSummary> {
    let Some(folders) = scan_meeting_dirs(root) else {
        return Vec::new();
    };
    let mut summaries: Vec<MeetingSummary> = folders
        .into_iter()
        .filter_map(|(name, folder)| {
            if !folder.join(TRANSCRIPT_JSON).is_file() {
                return None;
            }
            let has_audio = folder.join("them.flac").is_file() || folder.join("me.flac").is_file();
            let has_thumbnail = folder.join(THUMBNAIL_JPG).is_file();
            summary_for_folder(&folder, name, has_audio, has_thumbnail)
        })
        .collect();
    sort_summaries_newest_first(&mut summaries);
    summaries
}

fn sort_summaries_newest_first(summaries: &mut [MeetingSummary]) {
    summaries.sort_by(|a, b| (&b.started, &b.id).cmp(&(&a.started, &a.id)));
}

fn summary_for_folder(
    folder: &Path,
    meeting_id: String,
    has_audio: bool,
    has_thumbnail: bool,
) -> Option<MeetingSummary> {
    let transcript = Transcript::load(folder).ok()?;
    let entries = transcript.entries();
    let speakers: HashSet<String> = entries.iter().map(|e| e.key()).collect();
    let words: usize = entries.iter().map(|e| split_words(&e.text).count()).sum();
    let me_seconds: f64 =
        entries.iter().filter(|e| e.key().starts_with("me:")).map(|e| (e.end - e.start).max(0.0)).sum();
    let talk_seconds: f64 = entries.iter().map(|e| (e.end - e.start).max(0.0)).sum();
    Some(MeetingSummary {
        id: meeting_id,
        started: transcript.started().isoformat_seconds(),
        seconds: transcript.seconds(),
        speakers: speakers.len(),
        lines: entries.len(),
        words,
        has_audio,
        has_thumbnail,
        me_seconds,
        talk_seconds,
    })
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Probe {
    mtime_ns: i64,
    size: u64,
    has_audio: bool,
    has_thumbnail: bool,
}

fn probe_meeting_folder(folder: &Path) -> Option<Probe> {
    let entries = fs::read_dir(folder).ok()?;
    let mut has_transcript = false;
    let mut max_mtime = i64::MIN;
    let mut total_size = 0u64;
    let mut has_audio = false;
    let mut has_thumbnail = false;

    for child in entries.flatten() {
        let Some(name) = child.file_name().to_str().map(str::to_ascii_lowercase) else {
            continue;
        };
        let is_transcript = name == TRANSCRIPT_JSON || name == JOURNAL;
        let is_audio = name == "them.flac" || name == "me.flac";
        let is_thumb = name == THUMBNAIL_JPG;
        if !(is_transcript || is_audio || is_thumb) {
            continue;
        }
        let Ok(meta) = child.metadata() else {
            continue;
        };
        if !meta.is_file() {
            continue;
        }
        if is_transcript {
            if name == TRANSCRIPT_JSON {
                has_transcript = true;
            }
            if let Ok(ns) = mtime_ns(&meta) {
                max_mtime = max_mtime.max(ns);
            }
            total_size = total_size.saturating_add(meta.len());
        } else if is_audio {
            has_audio = true;
        } else if is_thumb {
            has_thumbnail = true;
        }
    }
    if !has_transcript {
        return None;
    }
    Some(Probe { mtime_ns: max_mtime, size: total_size, has_audio, has_thumbnail })
}

fn scan_meeting_dirs(root: &Path) -> Option<Vec<(String, PathBuf)>> {
    let entries = fs::read_dir(root).ok()?;
    let mut dirs = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir()
            && let Some(name) = entry.file_name().to_str()
        {
            dirs.push((name.to_owned(), path));
        }
    }
    Some(dirs)
}

struct CacheState {
    root: Option<String>,
    loaded_disk: bool,
    entries: HashMap<String, (Probe, MeetingSummary)>,
}

/// Stat-keyed cache for `list_meetings` with optional asynchronous NVMe JSON persistence.
pub struct MeetingSummaryCache {
    cache_path: Option<PathBuf>,
    state: Mutex<CacheState>,
    write_lock: Arc<Mutex<()>>,
    write_gen: Arc<AtomicU64>,
}

impl MeetingSummaryCache {
    /// Create a cache, optionally backed by `cache_path` on disk.
    pub fn new(cache_path: Option<PathBuf>) -> Self {
        Self {
            cache_path,
            state: Mutex::new(CacheState { root: None, loaded_disk: false, entries: HashMap::new() }),
            write_lock: Arc::new(Mutex::new(())),
            write_gen: Arc::new(AtomicU64::new(0)),
        }
    }

    /// Preload the persisted cache for `root` without touching `root` itself.
    pub fn warm_from_disk(&self, root: &Path) {
        let Some(ref cache_path) = self.cache_path else {
            return;
        };
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let root_key = root.to_string_lossy().into_owned();
        if state.root.as_deref() == Some(root_key.as_str()) && state.loaded_disk {
            return;
        }
        state.entries.clear();
        state.root = Some(root_key.clone());
        state.loaded_disk = true;
        load_disk_cache(cache_path, &root_key, &mut state.entries);
    }

    /// List every readable meeting under `root`, rereading only folders whose probe changed.
    pub fn list_meetings(&self, root: &Path) -> Vec<MeetingSummary> {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let root_key = root.to_string_lossy().into_owned();
        if state.root.as_deref() != Some(root_key.as_str()) {
            state.entries.clear();
            state.root = Some(root_key.clone());
            state.loaded_disk = false;
        }
        if !state.loaded_disk {
            state.loaded_disk = true;
            if let Some(ref cache_path) = self.cache_path {
                load_disk_cache(cache_path, &root_key, &mut state.entries);
            }
        }
        let Some(folders) = scan_meeting_dirs(root) else {
            return Vec::new();
        };
        let mut active = HashSet::new();
        let mut summaries = Vec::new();
        let mut dirty = false;

        for (name, folder) in folders {
            let Some(probe) = probe_meeting_folder(&folder) else {
                continue;
            };
            active.insert(name.clone());
            if let Some((cached_probe, summary)) = state.entries.get(&name)
                && *cached_probe == probe
            {
                summaries.push(summary.clone());
                continue;
            }
            if let Some(summary) = summary_for_folder(&folder, name.clone(), probe.has_audio, probe.has_thumbnail) {
                state.entries.insert(name, (probe, summary.clone()));
                summaries.push(summary);
                dirty = true;
            }
        }

        let before = state.entries.len();
        state.entries.retain(|name, _| active.contains(name));
        if state.entries.len() != before {
            dirty = true;
        }

        if dirty && let Some(cache_path) = self.cache_path.clone() {
            let payload = encode_cache_payload(&root_key, &state.entries);
            let write_lock = Arc::clone(&self.write_lock);
            let write_gen = Arc::clone(&self.write_gen);
            let my_gen = write_gen.fetch_add(1, Ordering::AcqRel) + 1;
            let _ = std::thread::Builder::new().name("meetings-index-save".into()).spawn(move || {
                let _guard = write_lock.lock().unwrap_or_else(|e| e.into_inner());
                if write_gen.load(Ordering::Acquire) == my_gen {
                    write_disk_cache_atomic(&cache_path, &payload);
                }
            });
        }

        sort_summaries_newest_first(&mut summaries);
        summaries
    }
}

fn encode_cache_payload(root_key: &str, entries: &HashMap<String, (Probe, MeetingSummary)>) -> Value {
    let mut meetings = Map::new();
    for (name, (probe, s)) in entries {
        meetings.insert(
            name.clone(),
            json!([
                probe.mtime_ns,
                probe.size,
                probe.has_audio,
                probe.has_thumbnail,
                [
                    s.id,
                    s.started,
                    s.seconds,
                    s.speakers,
                    s.lines,
                    s.words,
                    s.has_audio,
                    s.has_thumbnail,
                    s.me_seconds,
                    s.talk_seconds,
                ],
            ]),
        );
    }
    json!({
        "v": MEETINGS_CACHE_VERSION,
        "root": root_key,
        "meetings": meetings,
    })
}

fn load_disk_cache(cache_path: &Path, root_key: &str, out: &mut HashMap<String, (Probe, MeetingSummary)>) {
    let Ok(bytes) = fs::read(cache_path) else {
        return;
    };
    let Ok(Value::Object(data)) = serde_json::from_slice::<Value>(&bytes) else {
        return;
    };
    if data.get("v").and_then(Value::as_u64) != Some(u64::from(MEETINGS_CACHE_VERSION))
        || data.get("root").and_then(Value::as_str) != Some(root_key)
    {
        return;
    }
    let Some(Value::Object(raw)) = data.get("meetings") else {
        return;
    };
    for (name, row) in raw {
        let Some(arr) = row.as_array() else {
            continue;
        };
        if arr.len() != 5 {
            continue;
        }
        let (Some(mtime_ns), Some(size), Some(has_audio), Some(has_thumbnail)) =
            (arr[0].as_i64(), arr[1].as_u64(), arr[2].as_bool(), arr[3].as_bool())
        else {
            continue;
        };
        if let Some(summary) = decode_meeting_summary(&arr[4]) {
            out.insert(name.clone(), (Probe { mtime_ns, size, has_audio, has_thumbnail }, summary));
        }
    }
}

fn decode_meeting_summary(row: &Value) -> Option<MeetingSummary> {
    let arr = row.as_array()?;
    if arr.len() != 10 {
        return None;
    }
    Some(MeetingSummary {
        id: arr[0].as_str()?.to_owned(),
        started: arr[1].as_str()?.to_owned(),
        seconds: arr[2].as_f64()?,
        speakers: usize::try_from(arr[3].as_u64()?).ok()?,
        lines: usize::try_from(arr[4].as_u64()?).ok()?,
        words: usize::try_from(arr[5].as_u64()?).ok()?,
        has_audio: arr[6].as_bool()?,
        has_thumbnail: arr[7].as_bool()?,
        me_seconds: arr[8].as_f64()?,
        talk_seconds: arr[9].as_f64()?,
    })
}

fn write_disk_cache_atomic(path: &Path, payload: &Value) {
    if let Some(parent) = path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    let tid =
        format!("{:?}", std::thread::current().id()).chars().filter(|c| c.is_ascii_alphanumeric()).collect::<String>();
    let temp = path.with_extension(format!("{}.{tid}.tmp", std::process::id()));
    let Ok(bytes) = serde_json::to_vec(payload) else {
        return;
    };
    if fs::write(&temp, bytes).is_err() || fs::rename(&temp, path).is_err() {
        let _ = fs::remove_file(&temp);
    }
}
