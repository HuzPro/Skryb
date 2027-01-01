//! One start of Skryb: the folder it logs to, and in it every dictation with its text and sound.

use std::error::Error;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex};

use serde_json::{Map, Value, json};
use windows::Wdk::System::SystemServices::RtlGetVersion;
use windows::Win32::System::SystemInformation::OSVERSIONINFOW;

use crate::audio::{self, Sound};
use crate::config::Config;
use crate::files::with_windows_lines;
use crate::history::is_session_name;
use crate::profiler::LatencyProfiler;
use crate::settings::saves_dictations;
use crate::time::Stamp;
use crate::timing::Timing;
use crate::words::{in_words, rounded, split_words, strip};
use crate::{jsonl, random, unpoisoned};

const MARKER: &str = ".skryb-session";
const DEFAULT_SESSIONS: i64 = 50;
/// Short enough that the quietest tenth of the stretches is room noise and not speech.
const LEVEL_SECONDS: f64 = 0.02;

/// What turns speech into text at the moment.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Running {
    pub model: String,
    pub engine: String,
    /// `auto` until the engine has said which it is.
    pub device: String,
}

pub struct Session {
    root: PathBuf,
    folder: PathBuf,
    name: String,
    id: String,
    started: Stamp,
    config: Arc<Config>,
    running: Mutex<Running>,
    recordings: AtomicU32,
    timing: Timing,
    profiler: Arc<LatencyProfiler>,
    is_over: AtomicBool,
}

/// Optional per-dictation diagnostic flags recorded alongside [`Dictation`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DictationExtras {
    /// Model flagged low confidence on this utterance.
    pub unsure: bool,
    /// Milliseconds spent after the engine returned text.
    pub after_engine_ms: Option<f64>,
}

/// What an engine made of a recording.
#[derive(Clone, Debug, Default)]
pub struct Heard<'a> {
    pub text: &'a str,
    pub engine_seconds: f64,
    pub language_probability: f64,
    pub question_probability: Option<f64>,
}

/// One dictation that is over, however it went.
pub struct Dictation<'a> {
    pub sound: Option<Sound<'a>>,
    pub outcome: Result<Heard<'a>, &'a (dyn Error + 'static)>,
    pub requested_at: Stamp,
    /// The part of the wait after the engine, which the time estimate leaves out.
    pub output_seconds: f64,
    /// What was typed. None where nothing got that far.
    pub typed: Option<&'a str>,
    /// It went into a password box, so nothing of it is kept.
    pub is_secret: bool,
}

struct Levels {
    rms: f64,
    peak: f64,
    noise_floor: f64,
}

impl Session {
    /// Start a session in the history folder `root`, for the program that started at `started`.
    pub fn begin(root: &Path, config: Arc<Config>, running: Running, started: Stamp) -> io::Result<Self> {
        let id = random::hex::<16>()?;
        let name = format!("{}-{}", started.compact(), &id[..8]);
        let folder = root.join(&name);
        fs::create_dir_all(root)?;
        fs::create_dir(&folder)?;
        fs::write(folder.join(MARKER), &id)?;
        let session = Self {
            root: root.to_path_buf(),
            folder,
            name,
            id,
            started,
            config,
            running: Mutex::new(running),
            recordings: AtomicU32::new(0),
            timing: Timing::default(),
            profiler: Arc::new(LatencyProfiler::disabled()),
            is_over: AtomicBool::new(false),
        };
        let running = session.running();
        let hardware_kind = session
            .config
            .read(|data| data.text("hardware.probe.kind").filter(|k| !k.is_empty()).unwrap_or("unprobed").to_owned());
        session.log(json!({
            "event": "app_started",
            "started_at": started.utc_iso(),
            "app_version": session.config.app_version(),
            "model": running.model,
            "engine": running.engine,
            "device": running.device,
            "hardware_kind": hardware_kind,
            "os": windows_version(),
        }));
        Ok(session)
    }

    pub fn with_profiler(mut self, profiler: Arc<LatencyProfiler>) -> Self {
        self.profiler = profiler;
        self
    }

    pub fn folder(&self) -> &Path {
        &self.folder
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn id(&self) -> &str {
        &self.id
    }

    pub fn running(&self) -> Running {
        unpoisoned(&self.running).clone()
    }

    /// Delete old sessions without dictations, and learn from the others how long a transcription takes. It reads many
    /// files, so it is for a thread of its own once the app is ready.
    pub fn tidy_up_and_learn(&self) {
        self.delete_old_sessions();
        self.timing.learn(&self.root, &self.folder, &self.running().key());
    }

    /// How long a transcription of that much sound should take; None without enough past ones.
    pub fn estimate(&self, audio_seconds: f64) -> Option<f64> {
        self.timing.estimate(&self.running().key(), audio_seconds)
    }

    pub fn engine_loaded(&self, running: Running, seconds: f64) {
        self.log(json!({
            "event": "engine_loaded",
            "at": Stamp::now().utc_iso(),
            "model": running.model,
            "engine": running.engine,
            "device": running.device,
            "seconds": seconds,
            "error": null,
        }));
        let mut details = Map::new();
        details.insert("model".into(), json!(running.model));
        details.insert("engine".into(), json!(running.engine));
        details.insert("device".into(), json!(running.device));
        details.insert("seconds".into(), json!(rounded(seconds, 3)));
        *unpoisoned(&self.running) = running;
        self.profiler.record_engine_event("engine_loaded", details);
    }

    pub fn engine_load_failed(&self, tried: &Running, seconds: f64, error: &str) {
        self.log(json!({
            "event": "engine_load_failed",
            "at": Stamp::now().utc_iso(),
            "model": tried.model,
            "engine": tried.engine,
            "device": tried.device,
            "seconds": seconds,
            "error": error,
        }));
        let mut details = Map::new();
        details.insert("model".into(), json!(tried.model));
        details.insert("engine".into(), json!(tried.engine));
        details.insert("device".into(), json!(tried.device));
        details.insert("seconds".into(), json!(rounded(seconds, 3)));
        self.profiler.record_engine_event("engine_load_failed", details);
    }

    /// Keep a cancelled recording, so that a stray cancel can be undone.
    pub fn cancelled(&self, sound: Option<Sound>) {
        let index = self.next_index();
        let audio_path = format!("audio/{index:04}.flac");
        let kept = sound.filter(|_| self.config.read(saves_dictations));
        if let Some(sound) = kept {
            self.save(&audio_path, |path| audio::save_flac(path, sound));
        }
        let running = self.running();
        self.log(json!({
            "event": "cancelled",
            "index": index,
            "at": Stamp::now().utc_iso(),
            "model": running.model,
            "engine": running.engine,
            "audio_seconds": sound.map_or(0.0, Sound::seconds),
            "audio_path": if kept.is_some() { &audio_path } else { "" },
        }));
        log::info!("recording cancelled index={index}");
    }

    /// Put a dictation into history. Returns the file its sound is in, if that was saved.
    pub fn finished(&self, dictation: &Dictation) -> Option<PathBuf> {
        self.finished_with_extras(dictation, &DictationExtras::default())
    }

    /// Put a dictation into history with extra diagnostic flags (`unsure`, `after_engine_ms`).
    pub fn finished_with_extras(&self, dictation: &Dictation, extras: &DictationExtras) -> Option<PathBuf> {
        let index = self.next_index();
        let finished_at = Stamp::now();
        let wall_seconds = finished_at.seconds_since(dictation.requested_at);
        let running = self.running();
        let (heard, error) = match &dictation.outcome {
            Ok(heard) => (heard.clone(), None),
            Err(error) => (Heard::default(), Some(in_words(*error))),
        };
        let audio_seconds = dictation.sound.map_or(0.0, Sound::seconds);
        if dictation.sound.is_some() && error.is_none() {
            self.timing.record(running.key(), audio_seconds, wall_seconds - dictation.output_seconds);
        }
        // Not even the length of what went into a password box is on record.
        let text = if dictation.is_secret { "" } else { heard.text };
        let is_kept = !dictation.is_secret && self.config.read(saves_dictations);
        let audio_path = format!("audio/{index:04}.flac");
        let transcript_path = format!("transcripts/{index:04}.txt");
        let kept_sound = dictation.sound.filter(|_| is_kept);
        let sound_is_saved =
            kept_sound.is_some_and(|sound| self.save(&audio_path, |path| audio::save_flac(path, sound)));
        if is_kept {
            self.save(&transcript_path, |path| fs::write(path, with_windows_lines(text)));
        }
        let (characters, words) = (text.chars().count(), split_words(text).count());
        let engine_seconds = error.is_none().then_some(heard.engine_seconds);
        if self.is_logging() {
            let levels = dictation.sound.map_or(Levels { rms: 0.0, peak: 0.0, noise_floor: 0.0 }, Levels::of);
            let mut event = json!({
                "event": "transcription",
                "index": index,
                "requested_at": dictation.requested_at.utc_iso(),
                "finished_at": finished_at.utc_iso(),
                "wall_seconds": wall_seconds,
                "output_seconds": dictation.output_seconds,
                "engine_seconds": engine_seconds,
                "model": running.model,
                "engine": running.engine,
                "device": running.device,
                "audio_seconds": audio_seconds,
                "sample_rate": dictation.sound.map_or(0, |sound| sound.rate),
                "audio_rms": levels.rms,
                "audio_peak": levels.peak,
                "audio_noise_floor": levels.noise_floor,
                "language_probability": heard.language_probability,
                "unsure": error.is_none() && extras.unsure,
                "audio_path": if kept_sound.is_some() { &audio_path } else { "" },
                "text": if is_kept { text } else { "" },
                "transcript_path": if is_kept { &transcript_path } else { "" },
                "char_count": characters,
                "word_count": words,
                "is_empty": strip(heard.text).is_empty(),
                "error": error,
            });
            if let Some(probability) = heard.question_probability {
                event["question_probability"] = rounded(probability, 4).into();
            }
            if let Some(after_engine_ms) = extras.after_engine_ms {
                event["after_engine_ms"] = rounded(after_engine_ms, 2).into();
            }
            if is_kept && let Some(typed) = dictation.typed {
                event["typed_text"] = typed.into();
            }
            self.log(event);
        }
        let engine_seconds = engine_seconds.map_or("n/a".to_owned(), |seconds| format!("{seconds:.3}"));
        log::info!(
            "transcription index={index} audio_seconds={audio_seconds:.3} engine_seconds={engine_seconds} \
             char_count={characters} word_count={words}"
        );
        sound_is_saved.then(|| self.path_of(&audio_path))
    }

    /// The last line of the session. Only the first call counts.
    pub fn end(&self) {
        if self.is_over.swap(true, Ordering::Relaxed) {
            return;
        }
        let now = Stamp::now();
        self.log(json!({
            "event": "app_stopped",
            "stopped_at": now.utc_iso(),
            "uptime_seconds": now.seconds_since(self.started),
            "transcription_count": self.recordings.load(Ordering::Relaxed),
        }));
    }

    fn next_index(&self) -> u32 {
        self.recordings.fetch_add(1, Ordering::Relaxed) + 1
    }

    fn path_of(&self, file: &str) -> PathBuf {
        let mut path = self.folder.clone();
        path.extend(file.split('/'));
        path
    }

    fn is_logging(&self) -> bool {
        self.config.read(|data| data.is_on("diagnostics.enabled"))
    }

    fn log(&self, event: Value) {
        if self.is_logging()
            && let Err(error) = jsonl::append(&self.folder.join("session.jsonl"), std::slice::from_ref(&event))
        {
            log::warn!("Diagnostics write failed for {}: {error}", event["event"]);
        }
    }

    fn save(&self, file: &str, write: impl FnOnce(&Path) -> io::Result<()>) -> bool {
        let path = self.path_of(file);
        let made = path.parent().map_or(Ok(()), fs::create_dir_all);
        let saved = made.and_then(|()| write(&path));
        if let Err(error) = &saved {
            log::warn!("Diagnostics write failed for {file}: {error}");
        }
        saved.is_ok()
    }

    /// Sessions with dictations stay as long as history is kept.
    fn delete_old_sessions(&self) {
        let kept = self.config.read(|data| data.get("diagnostics.retain_sessions").and_then(Value::as_i64));
        let Ok(kept @ 1..) = usize::try_from(kept.unwrap_or(DEFAULT_SESSIONS)) else { return };
        let folders = match fs::read_dir(&self.root) {
            Ok(folders) => folders,
            Err(error) => return log::warn!("Diagnostics session scan failed: {error}"),
        };
        let mut earlier: Vec<PathBuf> = folders
            .flatten()
            .map(|folder| folder.path())
            .filter(|path| *path != self.folder && is_ours(path))
            .collect();
        earlier.sort_unstable();
        let expired = (earlier.len() + 1).saturating_sub(kept);
        for path in earlier.iter().take(expired).filter(|path| !holds_dictations(path)) {
            if let Err(error) = fs::remove_dir_all(path) {
                log::warn!("Diagnostics write failed for prune {}: {error}", path.display());
            }
        }
    }
}

impl Running {
    fn key(&self) -> String {
        format!("{}|{}|{}", self.model, self.engine, self.device)
    }
}

impl Levels {
    fn of(sound: Sound) -> Self {
        let rms = |samples: &[f32]| {
            let power: f64 = samples.iter().map(|sample| f64::from(*sample).powi(2)).sum();
            (power / samples.len().max(1) as f64).sqrt()
        };
        let whole = rms(sound.samples);
        let stretch = ((f64::from(sound.rate) * LEVEL_SECONDS) as usize).max(1);
        let mut stretches: Vec<f64> = sound.samples.chunks_exact(stretch).map(rms).collect();
        stretches.sort_unstable_by(f64::total_cmp);
        Self { rms: whole, peak: sound.peak().into(), noise_floor: quietest_tenth(&stretches).unwrap_or(whole) }
    }
}

fn quietest_tenth(sorted: &[f64]) -> Option<f64> {
    let place = sorted.len().checked_sub(1)? as f64 * 0.1;
    let (below, above) = (sorted[place as usize], sorted[place.ceil() as usize]);
    Some(below + (above - below) * place.fract())
}

/// Whether Skryb made this session's folder, and it is no link to somewhere else.
fn is_ours(folder: &Path) -> bool {
    let marker = folder.join(MARKER);
    let is_real = |path: &Path| {
        fs::symlink_metadata(path).is_ok_and(|item| !crate::files::is_symlink_or_junction_with_meta(path, &item))
    };
    let Some(name) = folder.file_name().and_then(|name| name.to_str()) else { return false };
    is_session_name(name)
        && is_real(folder)
        && is_real(&marker)
        && fs::read_to_string(marker).is_ok_and(|id| {
            id.len() == 32 && id.bytes().all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f')) && id[..8] == name[17..]
        })
}

fn holds_dictations(session: &Path) -> bool {
    let has_files = |folder: &str| fs::read_dir(session.join(folder)).is_ok_and(|mut files| files.next().is_some());
    has_files("audio") || has_files("transcripts")
}

pub(crate) fn windows_version() -> String {
    let mut version = OSVERSIONINFOW { dwOSVersionInfoSize: size_of::<OSVERSIONINFOW>() as u32, ..Default::default() };
    // SAFETY: the call only fills `version`, which says how large it is.
    let _ = unsafe { RtlGetVersion(&mut version) };
    let (major, minor, build) = (version.dwMajorVersion, version.dwMinorVersion, version.dwBuildNumber);
    let release = if major == 10 && build >= 22000 { 11 } else { major };
    format!("Windows-{release}-{major}.{minor}.{build}")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::files::testing::Scratch;
    use crate::history::{History, Status};

    fn running() -> Running {
        Running { model: "parakeet-ultra".into(), engine: "native_parakeet".into(), device: "vulkan".into() }
    }

    fn config(root: &Scratch, saves: bool) -> Arc<Config> {
        let config = Config::load(root.join("config.json"), "1.2.3").unwrap();
        config.set("diagnostics.capture_content", saves);
        Arc::new(config)
    }

    fn begun(root: &Scratch, saves: bool) -> Session {
        let started = Stamp::parse_iso("2026-09-20T08:00:01Z").unwrap();
        Session::begin(&root.join("diagnostics"), config(root, saves), running(), started).unwrap()
    }

    fn heard(text: &str) -> Dictation<'_> {
        Dictation {
            sound: Some(Sound { samples: &[0.25; 16000], rate: 16000 }),
            outcome: Ok(Heard {
                text,
                engine_seconds: 0.2,
                language_probability: 1.0,
                question_probability: Some(0.123456),
            }),
            requested_at: Stamp::parse_iso("2026-09-20T08:01:00Z").unwrap(),
            output_seconds: 0.1,
            typed: Some("Typed."),
            is_secret: false,
        }
    }

    fn history(session: &Session, root: &Scratch) -> History {
        History::new(session.root.clone(), root.join("index.json"))
    }

    fn lines(session: &Session) -> Vec<Value> {
        let log = fs::read_to_string(session.folder.join("session.jsonl")).unwrap();
        log.lines().map(|line| serde_json::from_str(line).unwrap()).collect()
    }

    #[test]
    fn every_way_a_dictation_can_end_is_in_history_with_its_sound() {
        let root = Scratch::new();
        let session = begun(&root, true);
        assert!(is_ours(session.folder()) && session.name().starts_with("20260920T080001Z-"));
        let saved = session.finished(&heard("heard\nthis día")).unwrap();
        assert_eq!(audio::load(&saved).unwrap().0.len(), 16000);
        session.cancelled(Some(Sound { samples: &[0.5; 8000], rate: 16000 }));
        let error = io::Error::other("Skryb closed before it wrote this down.");
        session.finished(&Dictation { outcome: Err(&error), typed: None, ..heard("") });
        session.finished(&heard(" "));
        session.end();
        session.end();
        let entries = history(&session, &root).entries();
        let mut told: Vec<_> = entries.iter().map(|entry| (entry.line, entry.status, entry.audio_seconds)).collect();
        told.sort_unstable_by_key(|entry| entry.0);
        assert_eq!(
            told,
            [(1, Status::Done, 1.0), (2, Status::Cancelled, 0.5), (3, Status::Failed, 1.0), (4, Status::Empty, 1.0)]
        );
        assert!(entries.iter().all(|entry| entry.audio_path(&session.root).unwrap().is_file()));
        let lines = lines(&session);
        assert_eq!(
            (lines.len(), &lines[5]["event"], &lines[5]["transcription_count"]),
            (6, &json!("app_stopped"), &json!(4))
        );
        assert_eq!(lines[0]["app_version"], "1.2.3");
        assert_eq!((&lines[1]["text"], &lines[1]["typed_text"]), (&json!("heard\nthis día"), &json!("Typed.")));
        assert_eq!((&lines[1]["char_count"], &lines[1]["question_probability"]), (&json!(14), &json!(0.1235)));
        assert_eq!((&lines[1]["audio_rms"], &lines[1]["audio_noise_floor"]), (&json!(0.25), &json!(0.25)));
        assert_eq!(fs::read(session.path_of("transcripts/0001.txt")).unwrap(), "heard\r\nthis día".as_bytes());
    }

    #[test]
    fn nothing_that_was_said_is_kept_with_saving_off_or_from_a_password_box() {
        let root = Scratch::new();
        let session = begun(&root, false);
        assert_eq!(session.finished(&heard("private words")), None);
        session.cancelled(Some(Sound { samples: &[0.5; 8000], rate: 16000 }));
        session.config.set("diagnostics.capture_content", true);
        assert_eq!(session.finished(&Dictation { is_secret: true, ..heard("hunter2") }), None);
        let log = fs::read_to_string(session.folder.join("session.jsonl")).unwrap();
        assert!(!log.contains("private") && !log.contains("hunter2") && !log.contains("Typed"));
        assert!(!holds_dictations(&session.folder));
        let lines = lines(&session);
        assert_eq!(
            (&lines[1]["word_count"], &lines[3]["word_count"], &lines[3]["is_empty"]),
            (&json!(2), &json!(0), &json!(false))
        );
        let statuses: Vec<_> = history(&session, &root).entries().iter().map(|entry| entry.status).collect();
        assert_eq!(statuses, [Status::Cancelled, Status::NotSaved, Status::NotSaved]);
        session.config.set("diagnostics.enabled", false);
        session.finished(&heard("x"));
        assert_eq!(self::lines(&session).len(), 4);
    }

    #[test]
    fn old_sessions_go_but_never_one_with_dictations_or_a_folder_that_is_not_skrybs() {
        let root = Scratch::new();
        let session = begun(&root, true);
        let earlier = |day: u32, marked: bool| {
            let folder = session.root.join(format!("202608{day:02}T080001Z-0123abcd"));
            fs::create_dir_all(folder.join("audio")).unwrap();
            if marked {
                fs::write(folder.join(MARKER), "0123abcd".repeat(4)).unwrap();
            }
            folder
        };
        let folders: Vec<_> = (1..=6).map(|day| earlier(day, day != 2)).collect();
        fs::write(folders[2].join("audio").join("0001.flac"), "x").unwrap();
        session.config.set("diagnostics.retain_sessions", 0);
        session.delete_old_sessions();
        assert!(folders.iter().all(|folder| folder.exists()));
        session.config.set("diagnostics.retain_sessions", 3);
        session.delete_old_sessions();
        let left: Vec<_> = folders.iter().map(|folder| folder.exists()).collect();
        assert_eq!(left, [false, true, true, false, true, true]);
    }

    #[test]
    fn the_estimate_is_of_the_engine_in_use() {
        let root = Scratch::new();
        let session = begun(&root, true);
        for _ in 0..3 {
            session.finished(&Dictation { requested_at: Stamp::now(), output_seconds: -2.0, ..heard("x") });
        }
        let estimate = session.estimate(1.0).unwrap();
        assert!((2.0..3.0).contains(&estimate), "{estimate}");
        session.engine_loaded(Running { device: "cpu".into(), ..running() }, 1.5);
        assert_eq!(session.estimate(1.0), None);
        session.engine_load_failed(&running(), 0.5, "no memory");
        assert_eq!(session.running().device, "cpu");
        assert_eq!(lines(&session)[5]["error"], "no memory");
    }

    #[test]
    fn the_quietest_tenth_lies_between_two_stretches_where_it_falls() {
        assert_eq!(quietest_tenth(&[]), None);
        assert_eq!(quietest_tenth(&[3.0]), Some(3.0));
        assert_eq!(quietest_tenth(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]), Some(1.5));
    }

    #[test]
    fn app_started_records_real_hardware_kind_and_dictation_records_unsure_flag() {
        let root = Scratch::new();
        let cfg = config(&root, true);
        cfg.set("hardware.probe.kind", "amd_rocm");
        let started = Stamp::parse_iso("2026-09-20T08:00:01Z").unwrap();
        let session = Session::begin(&root.join("diagnostics"), cfg, running(), started).unwrap();
        session.finished_with_extras(&heard("maybe"), &DictationExtras { unsure: true, after_engine_ms: Some(12.345) });
        let logged = lines(&session);
        assert_eq!(logged[0]["hardware_kind"], "amd_rocm");
        assert_eq!(logged[1]["unsure"], true);
        assert_eq!(logged[1]["after_engine_ms"], 12.35);
    }
}
