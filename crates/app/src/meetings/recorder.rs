//! Starts and stops meeting recordings and file transcriptions, one at a time, coordinating Coach and Translation hooks.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, Weak};

use serde_json::{Map, Value, json};
use skryb_core::host::LiveMeetingHandle;
use skryb_listen::media_file::check as check_media_file;
use skryb_meetings::{
    English, MeetingDateTime, MeetingSettings, Publish, Transcript, new_meeting_folder, rename_meeting,
};

use crate::meetings::asr::Models;
use crate::meetings::file_session::{
    DecodePiecesFn, FileSession, ThumbnailFn, default_decode_pieces, default_thumbnail,
};
use crate::meetings::session::{LiveCapture, Session};
use crate::unpoisoned;

const FILE_BUSY: &str = "Skryb is transcribing a file. Cancel it on the Meetings page first.";
const LIVE_BUSY: &str = "A meeting is being recorded. Stop it before transcribing a file.";
const STILL_RECORDING: &str = "This meeting is still being recorded or transcribed. Stop it first.";
const FILE_LANGUAGES: [&str; 3] = ["en", "ur", "ar"];

pub type MeetingSettingsFn = Arc<dyn Fn() -> MeetingSettings + Send + Sync>;
pub type MissingModelsFn = Arc<dyn Fn(&str) -> Vec<String> + Send + Sync>;
pub type MakeModelsFn = Arc<dyn Fn(&MeetingSettings) -> Box<dyn Models> + Send + Sync>;
pub type MakeCaptureFn = Arc<dyn Fn(bool) -> Box<dyn LiveCapture> + Send + Sync>;
pub type CheckFileFn = Arc<dyn Fn(&Path) -> Result<(), String> + Send + Sync>;
pub type DecodeFactoryFn = Arc<dyn Fn() -> DecodePiecesFn + Send + Sync>;
pub type ThumbnailFactoryFn = Arc<dyn Fn() -> ThumbnailFn + Send + Sync>;
pub type SessionStartedFn = Arc<dyn Fn(&str, PathBuf, bool) + Send + Sync>;
pub type SessionStoppingFn = Arc<dyn Fn(&str) + Send + Sync>;
pub type SessionSavedFn = Arc<dyn Fn(&str, &str, PathBuf, bool) + Send + Sync>;

/// Dependency hooks wired into [`MeetingRecorder`].
pub struct MeetingRecorderConfig {
    pub settings: MeetingSettingsFn,
    pub missing_models: MissingModelsFn,
    pub make_models: MakeModelsFn,
    pub make_capture: MakeCaptureFn,
    pub publish: Publish,
    pub people: PathBuf,
    pub on_change: Arc<dyn Fn(bool) + Send + Sync>,
    pub clock: Arc<dyn Fn() -> MeetingDateTime + Send + Sync>,
    pub check_file: CheckFileFn,
    pub make_decode_file: DecodeFactoryFn,
    pub make_thumbnail: ThumbnailFactoryFn,
    pub english: Arc<dyn Fn() -> Option<English> + Send + Sync>,
    pub on_session_started: SessionStartedFn,
    pub on_session_stopping: SessionStoppingFn,
    pub on_session_saved: SessionSavedFn,
}

impl MeetingRecorderConfig {
    pub fn default_check_file() -> CheckFileFn {
        Arc::new(|path| check_media_file(path).map_err(|e| e.to_string()))
    }

    pub fn default_decode_factory() -> DecodeFactoryFn {
        Arc::new(default_decode_pieces)
    }

    pub fn default_thumbnail_factory() -> ThumbnailFactoryFn {
        Arc::new(default_thumbnail)
    }
}

#[derive(Clone)]
enum ActiveSession {
    Live(Arc<Session>),
    File(Arc<FileSession>),
}

impl ActiveSession {
    fn is_file(&self) -> bool {
        matches!(self, Self::File(_))
    }

    fn folder(&self) -> &Path {
        match self {
            Self::Live(s) => s.folder(),
            Self::File(s) => s.folder(),
        }
    }

    fn id(&self) -> &str {
        match self {
            Self::Live(s) => s.id(),
            Self::File(s) => s.id(),
        }
    }

    fn transcript(&self) -> &Transcript {
        match self {
            Self::Live(s) => s.transcript(),
            Self::File(s) => s.transcript(),
        }
    }

    fn status(&self) -> String {
        match self {
            Self::Live(s) => s.status(),
            Self::File(s) => s.status(),
        }
    }

    fn state(&self) -> Value {
        match self {
            Self::Live(s) => s.state(),
            Self::File(s) => s.state(),
        }
    }

    fn stop(&self) {
        match self {
            Self::Live(s) => s.stop(),
            Self::File(s) => s.stop(),
        }
    }

    fn close_quickly(&self) {
        match self {
            Self::Live(s) => s.close_quickly(),
            Self::File(s) => s.close_quickly(),
        }
    }

    fn ptr_eq_file(&self, file: &Arc<FileSession>) -> bool {
        matches!(self, Self::File(existing) if Arc::ptr_eq(existing, file))
    }

    fn ptr_eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Live(a), Self::Live(b)) => Arc::ptr_eq(a, b),
            (Self::File(a), Self::File(b)) => Arc::ptr_eq(a, b),
            _ => false,
        }
    }
}

#[derive(Default)]
struct HandoverState {
    current: Option<ActiveSession>,
    last: Option<ActiveSession>,
    later_name: Option<String>,
}

/// Coordinates live meeting recordings and media file transcriptions so only one runs at a time.
pub struct MeetingRecorder {
    cfg: MeetingRecorderConfig,
    /// Serializes `start`, `transcribe_file`, and `stop`.
    turn: Mutex<()>,
    /// Protects `current`, `last`, and deferred rename handover.
    handover: Mutex<HandoverState>,
}

impl MeetingRecorder {
    pub fn new(cfg: MeetingRecorderConfig) -> Arc<Self> {
        Arc::new(Self { cfg, turn: Mutex::new(()), handover: Mutex::default() })
    }

    pub fn is_recording(&self) -> bool {
        unpoisoned(&self.handover).current.is_some()
    }

    pub fn transcribing_file(&self) -> bool {
        unpoisoned(&self.handover).current.as_ref().is_some_and(ActiveSession::is_file)
    }

    /// Live meeting snapshot matching `LiveMeeting` in the UI, or `None` once saved.
    pub fn live(&self) -> Option<Value> {
        let (session, is_current, later_name) = {
            let guard = unpoisoned(&self.handover);
            if let Some(cur) = &guard.current {
                (cur.clone(), true, guard.later_name.clone())
            } else if let Some(last) = &guard.last {
                (last.clone(), false, guard.later_name.clone())
            } else {
                return None;
            }
        };
        if !is_current && session.status() == "Saved" {
            return None;
        }
        let mut map = match session.state() {
            Value::Object(m) => m,
            _ => Map::new(),
        };
        map.insert("recording".into(), Value::Bool(is_current));
        map.insert("name".into(), later_name.map_or(Value::Null, Value::String));
        Some(Value::Object(map))
    }

    /// Active or recently finished handle for `meeting_id` used by HTTP endpoints and Coach.
    pub fn live_session(&self, meeting_id: &str) -> Option<LiveMeetingHandle> {
        let guard = unpoisoned(&self.handover);
        let (session, is_recording) = match (&guard.current, &guard.last) {
            (Some(cur), _) if cur.id() == meeting_id => (cur, true),
            // The window must not open the sound of one that still gets its name: that would keep the folder from it.
            (None, Some(last)) if last.id() == meeting_id => {
                (last, last.status() != "Saved" || guard.later_name.is_some())
            }
            _ => return None,
        };
        Some(LiveMeetingHandle {
            folder: session.folder().to_path_buf(),
            transcript: session.transcript().clone(),
            is_recording,
        })
    }

    /// Stores a folder rename while the meeting is still recording; applied once saved.
    pub fn name_later(&self, meeting_id: &str, name: &str) -> bool {
        let mut guard = unpoisoned(&self.handover);
        let session = guard.current.as_ref().or(guard.last.as_ref());
        let Some(session) = session else { return false };
        if session.id() != meeting_id || session.status() == "Saved" {
            return false;
        }
        guard.later_name = Some(name.to_owned());
        true
    }

    /// Releases a saved meeting before its folder is renamed or deleted; refuses if still active.
    pub fn let_go(&self, meeting_id: &str) -> Result<(), String> {
        let mut guard = unpoisoned(&self.handover);
        if guard.current.as_ref().is_some_and(|s| s.id() == meeting_id) {
            return Err(STILL_RECORDING.to_owned());
        }
        if guard.last.as_ref().is_some_and(|s| s.id() == meeting_id) {
            guard.last = None;
        }
        Ok(())
    }

    /// Starts a live meeting recording. Idempotent if a live meeting is already recording.
    pub fn start(self: &Arc<Self>) -> Result<(), String> {
        let (session, state_snapshot) = {
            let _turn = unpoisoned(&self.turn);
            {
                let guard = unpoisoned(&self.handover);
                if let Some(cur) = &guard.current {
                    if cur.is_file() {
                        return Err(FILE_BUSY.to_owned());
                    }
                    return Ok(());
                }
            }
            let settings = (self.cfg.settings)();
            let missing = (self.cfg.missing_models)(&settings.language);
            if !missing.is_empty() {
                return Err(format!("Download the meeting models first. You still need {}.", missing.join(" and ")));
            }

            let started = (self.cfg.clock)();
            let folder = new_meeting_folder(&settings.folder, started, "");
            let session = Arc::new(Session::new(
                folder,
                started,
                (self.cfg.make_capture)(settings.record_microphone),
                (self.cfg.make_models)(&settings),
                self.cfg.people.clone(),
                Arc::clone(&self.cfg.publish),
                settings.record_microphone,
            ));
            session.transcript().set_english((self.cfg.english)());
            if let Err(err) = session.start() {
                log::error!("Couldn't start a meeting recording: {err}");
                return Err(format!("Couldn't start recording. {err}"));
            }
            unpoisoned(&self.handover).current = Some(ActiveSession::Live(Arc::clone(&session)));
            log::info!("Meeting recording started in {}", session.folder().display());
            let state = session.state();
            (session, state)
        };

        (self.cfg.on_session_started)(session.id(), session.folder().to_path_buf(), false);
        self.publish_started(state_snapshot);
        (self.cfg.on_change)(true);
        Ok(())
    }

    /// Starts transcribing a media file as a meeting in `language` (`"en"`, `"ur"`, `"ar"`).
    pub fn transcribe_file(self: &Arc<Self>, path: PathBuf, language: String) -> Result<(), String> {
        if !FILE_LANGUAGES.contains(&language.as_str()) {
            return Err("Pick English, Urdu or Arabic for the file.".to_owned());
        }
        let (session, state_snapshot) = {
            let _turn = unpoisoned(&self.turn);
            {
                let guard = unpoisoned(&self.handover);
                if let Some(cur) = &guard.current {
                    return Err(if cur.is_file() { FILE_BUSY } else { LIVE_BUSY }.to_owned());
                }
            }
            let missing = (self.cfg.missing_models)(&language);
            if !missing.is_empty() {
                return Err(format!("Download the meeting models first. You still need {}.", missing.join(" and ")));
            }
            (self.cfg.check_file)(&path)?;

            let mut settings = (self.cfg.settings)();
            settings.language = language;
            let started = (self.cfg.clock)();
            let stem = path.file_stem().and_then(|s| s.to_str());
            let folder = new_meeting_folder(&settings.folder, started, stem.unwrap_or(""));
            let weak: Weak<Self> = Arc::downgrade(self);
            let session = FileSession::new(
                folder,
                started,
                path.clone(),
                (self.cfg.make_models)(&settings),
                self.cfg.people.clone(),
                Arc::clone(&self.cfg.publish),
                move |finished| {
                    if let Some(recorder) = weak.upgrade() {
                        recorder.file_done(finished);
                    }
                },
                (self.cfg.make_decode_file)(),
                (self.cfg.make_thumbnail)(),
            );
            session.transcript().set_english((self.cfg.english)());
            if let Err(err) = session.start() {
                return Err(format!("Couldn't make a folder for this meeting. {err}"));
            }
            unpoisoned(&self.handover).current = Some(ActiveSession::File(Arc::clone(&session)));
            log::info!("Transcribing {} into {}", path.display(), session.folder().display());
            let state = session.state();
            (session, state)
        };

        (self.cfg.on_session_started)(session.id(), session.folder().to_path_buf(), true);
        self.publish_started(state_snapshot);
        session.begin();
        Ok(())
    }

    fn file_done(&self, session: Arc<FileSession>) {
        let active = {
            let mut guard = unpoisoned(&self.handover);
            if !guard.current.as_ref().is_some_and(|c| c.ptr_eq_file(&session)) {
                return;
            }
            let current = guard.current.take().expect("checked");
            guard.last = Some(current.clone());
            current
        };
        log::info!("Transcribed {} into {}", session.source().display(), session.folder().display());
        (self.cfg.on_session_stopping)(active.id());
        let saved = self.finalize_saved(&active);
        (self.cfg.publish)(saved.clone());
        self.notify_saved(&active, &saved, true);
    }

    /// Stops the running live meeting or cancels the running file transcription. Idempotent when idle.
    pub fn stop(&self) {
        let (session, is_file, saved) = {
            let _turn = unpoisoned(&self.turn);
            let session = {
                let mut guard = unpoisoned(&self.handover);
                let Some(cur) = guard.current.take() else { return };
                guard.last = Some(cur.clone());
                cur
            };
            let is_file = session.is_file();
            if !is_file {
                (self.cfg.on_change)(false);
            }
            session.stop();
            log::info!("Meeting saved in {}", session.folder().display());
            (self.cfg.on_session_stopping)(session.id());
            let saved = self.finalize_saved(&session);
            (session, is_file, saved)
        };
        (self.cfg.publish)(saved.clone());
        self.notify_saved(&session, &saved, is_file);
    }

    /// Toggles live meeting recording (refuses if a file transcription is running).
    pub fn toggle(self: &Arc<Self>) -> Result<(), String> {
        if self.transcribing_file() {
            return Err(FILE_BUSY.to_owned());
        }
        if self.is_recording() {
            self.stop();
            Ok(())
        } else {
            self.start()
        }
    }

    /// Fast quit path: closes FLAC files cleanly without blocking on queued ASR work.
    pub fn dispose(&self) {
        let session = {
            let guard = unpoisoned(&self.handover);
            guard.current.clone().or_else(|| guard.last.clone())
        };
        if let Some(session) = session {
            session.close_quickly();
        }
    }

    fn publish_started(&self, state: Value) {
        let mut map = match state {
            Value::Object(m) => m,
            _ => Map::new(),
        };
        map.insert("type".into(), Value::String("started".into()));
        (self.cfg.publish)(Value::Object(map));
    }

    fn finalize_saved(&self, session: &ActiveSession) -> Value {
        let later_name = unpoisoned(&self.handover).later_name.clone();
        let old_id = session.id().to_owned();
        let Some(name) = later_name else {
            return json!({ "type": "saved", "id": old_id });
        };
        let renamed = rename_meeting(session.folder(), &name);
        let mut guard = unpoisoned(&self.handover);
        guard.later_name.take_if(|later| *later == name);
        match renamed {
            Ok(renamed) => {
                if guard.last.as_ref().is_some_and(|last| last.ptr_eq(session)) {
                    guard.last = None;
                }
                let saved_as = renamed.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or(old_id.clone());
                json!({
                    "type": "saved",
                    "id": old_id,
                    "saved_as": saved_as,
                    "folder": renamed.to_string_lossy(),
                })
            }
            Err(err) => {
                log::warn!("Couldn't give {} the name it got while recording: {err}", session.folder().display());
                json!({ "type": "saved", "id": old_id })
            }
        }
    }

    fn notify_saved(&self, session: &ActiveSession, saved: &Value, is_file: bool) {
        let old_id = saved.get("id").and_then(Value::as_str).unwrap_or_else(|| session.id());
        let final_id = saved.get("saved_as").and_then(Value::as_str).unwrap_or(old_id);
        let final_folder = saved
            .get("folder")
            .and_then(Value::as_str)
            .map(PathBuf::from)
            .unwrap_or_else(|| session.folder().to_path_buf());
        (self.cfg.on_session_saved)(old_id, final_id, final_folder, is_file);
    }
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::io::{Read, Write};
    use std::net::TcpStream;
    use std::sync::OnceLock;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::thread;
    use std::time::Duration;

    use skryb_core::Core;
    use skryb_core::api::Api;
    use skryb_core::testing::TestHost;
    use skryb_listen::{Labeller, SILENCE};
    use skryb_meetings::Translation;
    use skryb_text::Term;

    use super::*;
    use crate::meetings::asr::MeetingSpeechError;
    use crate::testing::wait_until;

    struct IdleCapture {
        sent: bool,
    }

    impl LiveCapture for IdleCapture {
        fn start(&mut self) -> Result<(), String> {
            Ok(())
        }
        fn stop(&mut self) {}
        fn read_them(&mut self) -> Vec<f32> {
            if !self.sent {
                self.sent = true;
                // 1s speech + 1s silence so one line gets emitted.
                let mut v = vec![0.3f32; 16_000];
                v.extend(std::iter::repeat_n(0.0f32, 16_000));
                v
            } else {
                Vec::new()
            }
        }
        fn read_me(&mut self) -> Vec<f32> {
            Vec::new()
        }
        fn output_name(&self) -> Option<String> {
            Some("Speakers".into())
        }
        fn take_warning(&mut self) -> Option<String> {
            None
        }
    }

    struct HalfSecLabeller;
    impl Labeller for HalfSecLabeller {
        fn frame_seconds(&self) -> f64 {
            0.5
        }
        fn push(&mut self, audio: &[f32], _last: bool) -> skryb_listen::Result<Vec<i32>> {
            Ok(audio
                .chunks(8000)
                .map(|c| if c.iter().map(|s| s.abs()).fold(0.0f32, f32::max) > 0.05 { 0 } else { SILENCE })
                .collect())
        }
    }

    struct StubModels(String);
    impl Models for StubModels {
        fn voice_detector(&self) -> Box<dyn Labeller> {
            Box::new(HalfSecLabeller)
        }
        fn speaker_labeller(&mut self, _: bool) -> Result<(Box<dyn Labeller>, Option<String>), MeetingSpeechError> {
            Ok((Box::new(HalfSecLabeller), None))
        }
        fn lines_ahead(&self) -> usize {
            0
        }
        fn expect(&mut self, _: Vec<Vec<f32>>) {}
        fn transcribe(&mut self, _: &[f32], _: &[Term]) -> Result<String, MeetingSpeechError> {
            Ok(self.0.clone())
        }
        fn take_news(&mut self) -> Option<String> {
            None
        }
        fn release(&mut self) {}
    }

    #[test]
    fn mutual_exclusion_deferred_rename_let_go_and_coach_translation_hooks() {
        let dir = crate::testing::home("recorder-lifecycle");
        let meetings_dir = dir.join("meetings");
        fs::create_dir_all(&meetings_dir).unwrap();
        let sample = dir.join("clip.wav");
        fs::write(&sample, b"fake").unwrap();

        let hook_log = Arc::new(Mutex::new(Vec::<String>::new()));
        let translated = Arc::new(AtomicBool::new(false));
        let recording_changes = Arc::new(Mutex::new(Vec::<bool>::new()));

        let hl_started = Arc::clone(&hook_log);
        let hl_stopping = Arc::clone(&hook_log);
        let hl_saved = Arc::clone(&hook_log);
        let tr_flag = Arc::clone(&translated);
        let changes_cl = Arc::clone(&recording_changes);
        let mdir = meetings_dir.clone();

        let recorder = MeetingRecorder::new(MeetingRecorderConfig {
            settings: Arc::new(move || MeetingSettings {
                folder: mdir.clone(),
                record_microphone: false,
                language: "ar".into(),
            }),
            missing_models: Arc::new(|_| Vec::new()),
            make_models: Arc::new(|_| Box::new(StubModels("مرحبا بالجميع".into()))),
            make_capture: Arc::new(|_| Box::new(IdleCapture { sent: false })),
            publish: Arc::new(|_| {}),
            people: dir.join("people.json"),
            on_change: Arc::new(move |rec| unpoisoned(&changes_cl).push(rec)),
            clock: Arc::new(MeetingDateTime::now),
            check_file: Arc::new(|_| Ok(())),
            make_decode_file: Arc::new(|| {
                Box::new(|_, on_progress, _, on_piece| {
                    on_progress(0.5);
                    on_piece(vec![0.3; 16_000]);
                    on_piece(vec![0.0; 40_000]);
                    on_progress(1.0);
                    Ok(())
                })
            }),
            make_thumbnail: Arc::new(|| Box::new(|_, _| {})),
            english: Arc::new(move || {
                let flag = Arc::clone(&tr_flag);
                Some(Arc::new(move |_arabic: String, done: Box<dyn FnOnce(Translation) + Send>| {
                    flag.store(true, Ordering::Release);
                    done(Translation { english: "Hello everyone".into(), words: Vec::new() });
                }))
            }),
            on_session_started: Arc::new(move |id, _, is_file| {
                unpoisoned(&hl_started).push(format!("started:{id}:{is_file}"));
            }),
            on_session_stopping: Arc::new(move |id| {
                unpoisoned(&hl_stopping).push(format!("stopping:{id}"));
            }),
            on_session_saved: Arc::new(move |old_id, final_id, _, is_file| {
                unpoisoned(&hl_saved).push(format!("saved:{old_id}->{final_id}:{is_file}"));
            }),
        });

        // Start live meeting.
        recorder.start().unwrap();
        assert!(recorder.is_recording());
        // Starting again is idempotent.
        recorder.start().unwrap();

        let live = recorder.live().expect("live snapshot");
        let id = live["id"].as_str().unwrap().to_owned();
        assert_eq!(live["recording"], Value::Bool(true));

        // File transcription refused while live meeting is recording.
        let busy = recorder.transcribe_file(sample.clone(), "en".into()).unwrap_err();
        assert!(busy.contains("being recorded"));

        // let_go refused while recording.
        assert!(recorder.let_go(&id).is_err());

        // Defer rename while recording.
        assert!(recorder.name_later(&id, "Design Review"));
        assert_eq!(recorder.live().unwrap()["name"].as_str(), Some("Design Review"));

        thread::sleep(Duration::from_millis(250));
        recorder.stop();
        assert!(!recorder.is_recording());
        assert_eq!(*unpoisoned(&recording_changes), vec![true, false]);
        assert!(translated.load(Ordering::Acquire), "Arabic meeting line should trigger English translator hook");

        // Coach lifecycle hooks fired with renamed final ID!
        let hooks = unpoisoned(&hook_log).clone();
        assert!(hooks.iter().any(|h| h == &format!("started:{id}:false")));
        assert!(hooks.iter().any(|h| h == &format!("stopping:{id}")));
        assert!(hooks.iter().any(|h| h.starts_with(&format!("saved:{id}->")) && h.contains("Design Review")));

        // Calling stop when idle is idempotent.
        recorder.stop();

        // After stopping, file transcription can start, and live start is refused while file runs.
        recorder.transcribe_file(sample, "en".into()).unwrap();
        // Wait briefly for the short fake file to finish.
        for _ in 0..50 {
            if !recorder.is_recording() {
                break;
            }
            thread::sleep(Duration::from_millis(20));
        }
        assert!(!recorder.is_recording());

        let _ = fs::remove_dir_all(dir);
    }
    /// Speech at 0 and at 4 seconds, then silence.
    struct TwoLines(Vec<f32>);
    impl LiveCapture for TwoLines {
        fn start(&mut self) -> Result<(), String> {
            let line = [vec![0.3f32; 16_000], vec![0.0; 48_000]].concat();
            self.0 = [&line[..], &line[..]].concat();
            Ok(())
        }
        fn stop(&mut self) {}
        fn read_them(&mut self) -> Vec<f32> {
            std::mem::take(&mut self.0)
        }
        fn read_me(&mut self) -> Vec<f32> {
            Vec::new()
        }
        fn output_name(&self) -> Option<String> {
            None
        }
        fn take_warning(&mut self) -> Option<String> {
            None
        }
    }

    /// The window in front of a recorder: what it asks goes over the real API.
    struct Window {
        recorder: Arc<MeetingRecorder>,
        host: Arc<TestHost>,
        api: Arc<Api>,
    }

    impl Window {
        fn open(home: &Path, recorder: &Arc<MeetingRecorder>) -> Self {
            let paths = skryb_core::paths::Paths::at(home);
            let core = Core::open(paths, "test", skryb_core::time::Stamp::now(), &crate::ENGINES).unwrap();
            core.config.set("meetings.folder", home.join("meetings").to_string_lossy());
            let host = Arc::new(TestHost::default());
            let api = Api::start(Arc::new(core), host.clone(), false).unwrap();
            Self { recorder: Arc::clone(recorder), host, api }
        }

        fn post(&self, id: &str, what: &str, body: Value) -> (u16, Value) {
            *unpoisoned(&self.host.live_sessions) =
                self.recorder.live_session(id).map(|session| (id.to_owned(), session)).into_iter().collect();
            let (path, body) = (format!("/api/meetings/{}/{what}", id.replace(' ', "%20")), body.to_string());
            let mut server = TcpStream::connect(("127.0.0.1", self.api.port())).unwrap();
            server.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
            let (token, length) = (self.api.token(), body.len());
            write!(
                server,
                "POST {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\nAuthorization: Bearer {token}\r\nContent-Length: {length}\r\n\r\n{body}"
            )
            .unwrap();
            let mut answer = String::new();
            server.read_to_string(&mut answer).unwrap();
            let (head, body) = answer.split_once("\r\n\r\n").unwrap();
            (head[9..12].parse().unwrap(), serde_json::from_str(body).unwrap())
        }
    }

    /// Records a meeting, which gets `name` meanwhile, and starts the next one. The window then corrects the first one's
    /// first line, and only after that comes the English for both of its lines.
    fn correct_before_the_english_comes(name: Option<&str>) {
        let home = crate::testing::home("recorder-late-english");
        let meetings = home.join("meetings");
        let folder = meetings.clone();
        let line = "مرحبا بالجميع";
        type Late = Vec<Box<dyn FnOnce(Translation) + Send>>;
        let late = Arc::new(Mutex::new(Late::new()));
        let events = Arc::new(Mutex::new(Vec::<Value>::new()));
        let is_closed = Arc::new(AtomicBool::new(false));
        let itself = Arc::new(OnceLock::<Weak<MeetingRecorder>>::new());

        let (late_sink, event_sink) = (Arc::clone(&late), Arc::clone(&events));
        let (closed, recorder_then) = (Arc::clone(&is_closed), Arc::clone(&itself));
        let recorder = MeetingRecorder::new(MeetingRecorderConfig {
            settings: Arc::new(move || MeetingSettings {
                folder: folder.clone(),
                record_microphone: false,
                language: "ar".into(),
            }),
            missing_models: Arc::new(|_| Vec::new()),
            make_models: Arc::new(move |_| Box::new(StubModels(line.into()))),
            make_capture: Arc::new(|_| Box::new(TwoLines(Vec::new()))),
            publish: Arc::new(move |event| unpoisoned(&event_sink).push(event)),
            people: home.join("people.json"),
            on_change: Arc::new(|_| {}),
            clock: Arc::new(|| MeetingDateTime::new(2026, 12, 1, 10, 0, 0).unwrap()),
            check_file: Arc::new(|_| Ok(())),
            make_decode_file: MeetingRecorderConfig::default_decode_factory(),
            make_thumbnail: MeetingRecorderConfig::default_thumbnail_factory(),
            english: Arc::new(move || {
                let late = Arc::clone(&late_sink);
                Some(Arc::new(move |_, done| unpoisoned(&late).push(done)))
            }),
            on_session_started: Arc::new(|_, _, _| {}),
            on_session_stopping: Arc::new(move |id| {
                let recorder = recorder_then.get().and_then(Weak::upgrade).unwrap();
                closed.store(recorder.live_session(id).unwrap().is_recording, Ordering::Release);
            }),
            on_session_saved: Arc::new(|_, _, _, _| {}),
        });
        itself.set(Arc::downgrade(&recorder)).unwrap();

        recorder.start().unwrap();
        let mut first = recorder.live().unwrap()["id"].as_str().unwrap().to_owned();
        if let Some(name) = name {
            assert!(recorder.name_later(&first, name));
            first = format!("{first} {name}");
        }
        wait_until(|| unpoisoned(&late).len() == 2);
        recorder.stop();
        assert_eq!(
            is_closed.load(Ordering::Acquire),
            name.is_some(),
            "nothing may open the folder before its new name"
        );
        recorder.start().unwrap();
        let second = recorder.live().unwrap()["id"].as_str().unwrap().to_owned();
        assert_ne!(first, second);

        let window = Window::open(&home, &recorder);
        let (status, view) = window.post(&first, "lines/0/text", json!({"text": "Hello, all of you."}));
        assert_eq!(status, 200, "{view}");
        let of_the_first: Late = unpoisoned(&late).drain(..2).collect();
        for done in of_the_first {
            done(Translation { english: "Hello everyone".into(), words: Vec::new() });
        }
        let saved = |id: &str| -> Vec<(String, String)> {
            let lines = Transcript::load(&meetings.join(id)).unwrap().entries();
            lines.into_iter().map(|line| (line.text, line.english)).collect()
        };
        let both = |first: &str, second: &str, english: &str| {
            [(first.to_owned(), String::new()), (second.to_owned(), english.to_owned())]
        };
        assert_eq!(saved(&first), both("Hello, all of you.", line, "Hello everyone"));
        let translated =
            unpoisoned(&events).iter().rfind(|event| event["entry"]["english"] == "Hello everyone").cloned();
        assert_eq!(translated.unwrap()["id"], first);

        // And the other way round: what the window saves last keeps the English, and can still be undone.
        assert_eq!(window.post(&first, "lines/1/text", json!({"text": "And you."})).0, 200);
        assert_eq!(saved(&first), both("Hello, all of you.", "And you.", ""));
        assert_eq!(window.post(&first, "undo", json!({})).0, 200);
        assert_eq!(saved(&first), both("Hello, all of you.", line, "Hello everyone"));

        wait_until(|| unpoisoned(&late).len() == 2);
        recorder.stop();
        assert_eq!(saved(&second), both(line, line, ""));
        window.api.close();
        let _ = fs::remove_dir_all(home);
    }

    #[test]
    fn late_english_keeps_what_the_window_corrected_while_the_next_meeting_records() {
        correct_before_the_english_comes(None);
    }

    #[test]
    fn late_english_reaches_a_meeting_that_was_named_while_it_recorded() {
        correct_before_the_english_comes(Some("Design review"));
    }
}
