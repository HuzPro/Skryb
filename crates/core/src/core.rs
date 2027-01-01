//! Everything Skryb keeps, opened for one start of it.

use std::io;
use std::path::PathBuf;
use std::sync::Arc;

use serde_json::{Map, json};

use crate::api::setup::memory_of_this_pc;
use crate::config::{Config, Data};
use crate::dictionary::DictionaryFile;
use crate::events::{Bus, Event};
use crate::files::{ReadError, put_aside};
use crate::history::{History, Pruner};
use crate::license::LicensePolicy;
use crate::migrations;
use crate::models::{Engine, EngineDescriptor, HardwareProfile, best_model_left, engine_for};
use crate::paths::Paths;
use crate::people::PeopleFile;
use crate::profiler::{LatencyProfiler, PROFILE_FILE_NAME};
use crate::rule_counts::RuleCounts;
use crate::session::{Dictation, Running, Session, windows_version};
use crate::settings::{Settings, retention_days, saves_dictations};
use crate::state::{AppState, StateMachine};
use crate::time::Stamp;
use crate::unfinished::{self, UnfinishedRecording};
use crate::words::rounded;

pub struct Core {
    pub paths: Paths,
    pub config: Arc<Config>,
    pub bus: Arc<Bus>,
    pub state: Arc<StateMachine>,
    pub session: Session,
    pub history: Arc<History>,
    pub dictionary: DictionaryFile,
    pub people: PeopleFile,
    pub rule_counts: RuleCounts,
    pub pruner: Arc<Pruner>,
    pub profiler: Arc<LatencyProfiler>,
    pub licenses: Arc<LicensePolicy>,
    /// What the settings are called now that couldn't be read, so that Skryb started with its defaults.
    pub old_settings: Option<String>,
}

impl Core {
    /// Open the settings and start a session, for a program that started at `started` and has these engines.
    ///
    /// Settings that can't be opened at all are an error, as nothing may be saved over them.
    pub fn open(paths: Paths, app_version: &str, started: Stamp, engines: &[Engine]) -> io::Result<Self> {
        let (config, old_settings) = settings(&paths, app_version)?;
        config.change(|data| {
            migrations::bring_up_to_date(data, |data| best_model_left(data, &paths.models()).to_owned());
            migrations::forget_unknown_engine(data, |name| Engine::from_name(name).filter(|one| engines.contains(one)));
        });
        let root = paths.diagnostics(
            config.read(|data| data.text("diagnostics.directory").unwrap_or_default().to_owned()).as_str(),
        )?;
        let config = Arc::new(config);
        let running = config.read(|data| running(data, engines));
        let session = Session::begin(&root, Arc::clone(&config), running.clone(), started)?;
        let profile_path = session.folder().join(PROFILE_FILE_NAME);
        let session_id = session.id().to_owned();
        let cfg_for_flag = Arc::clone(&config);
        let cfg_for_ctx = Arc::clone(&config);
        let profiler = Arc::new(LatencyProfiler::new(
            Some(profile_path),
            move || cfg_for_flag.read(|data| data.is_on("diagnostics.capture_profile")),
            move || {
                let settings = cfg_for_ctx.read(Settings::from_config);
                let gigabytes = |bytes: u64| rounded(bytes as f64 / f64::from(1 << 30), 1);
                Map::from_iter([
                    ("session_id".into(), json!(session_id)),
                    ("app_version".into(), json!(cfg_for_ctx.app_version())),
                    ("os".into(), json!(windows_version())),
                    ("cpu_logical".into(), json!(std::thread::available_parallelism().ok())),
                    ("memory_gb".into(), json!(memory_of_this_pc().map(gigabytes))),
                    ("boost_quiet_speech".into(), json!(settings.boost_quiet_speech)),
                    ("shortcuts".into(), json!(settings.hotkey_bindings)),
                ])
            },
        ));
        let session = session.with_profiler(Arc::clone(&profiler));
        let licenses = Arc::new(LicensePolicy::new(Arc::clone(&config)));
        config.set_session(session.id());
        let bus = Arc::new(Bus::default());
        let history = Arc::new(History::new(root, paths.history_index()));
        Ok(Self {
            state: Arc::new(StateMachine::new(Arc::clone(&bus), AppState::Loading)),
            pruner: Pruner::start_when_ready(Arc::clone(&history), Arc::clone(&config), &bus),
            dictionary: DictionaryFile::new(paths.dictionary()),
            people: PeopleFile::new(paths.people()),
            rule_counts: RuleCounts::new(paths.rule_counts()),
            profiler,
            licenses,
            paths,
            config,
            bus,
            session,
            history,
            old_settings,
        })
    }

    /// Go back to automatic when the engine picked under "Runs on" isn't among `here`. An NPU may yet get OpenVINO, and so
    /// may a PC nobody has looked at so far.
    pub fn forget_missing_engine(&self, here: &[EngineDescriptor], hardware: Option<&HardwareProfile>) {
        let may_get_openvino = hardware.is_none_or(|hardware| hardware.has_npu);
        self.config.change(|data| migrations::forget_missing_engine(data, here, may_get_openvino));
    }

    pub fn settings(&self) -> Settings {
        self.config.read(Settings::from_config)
    }

    /// A file for a recording that starts now. `into_password_box` says whether the caret is in one.
    pub fn unfinished_recording(&self, into_password_box: impl Fn() -> bool + Send + 'static) -> UnfinishedRecording {
        let config = Arc::clone(&self.config);
        let wanted = move || config.read(saves_dictations);
        UnfinishedRecording::start(self.history.root(), self.session.name(), into_password_box, wanted)
    }

    /// Put what was said before Skryb closed without its text into history. Returns the newest, to be offered once
    /// nobody dictates.
    pub fn bring_back_unfinished(&self) -> Option<Event> {
        let root = self.history.root();
        if !self.config.read(saves_dictations) {
            unfinished::delete(root, None);
            return None;
        }
        if let Ok(days @ 1..) = u64::try_from(self.config.read(retention_days)) {
            let longest = std::time::Duration::from_secs(days.saturating_mul(86_400));
            unfinished::delete(root, Some(Stamp::now().minus(longest)));
        }
        let never_written = io::Error::other("Skryb closed before it wrote this down.");
        let (recording, audio_seconds) = unfinished::bring_back(root, self.session.name(), |sound, at| {
            self.session.finished(&Dictation {
                sound: Some(sound),
                outcome: Err(&never_written),
                requested_at: at,
                output_seconds: 0.0,
                typed: None,
                is_secret: false,
            })
        })?;
        Some(Event::DictationBroughtBack { recording, audio_seconds })
    }
}

fn settings(paths: &Paths, app_version: &str) -> io::Result<(Config, Option<String>)> {
    let path = paths.config();
    let why = match Config::load(path.clone(), app_version) {
        Ok(config) => return Ok((config, None)),
        Err(ReadError::Closed(error)) => return Err(error),
        Err(ReadError::Damaged(why)) => why,
    };
    let aside: PathBuf = put_aside(&path)?;
    let name = aside.file_name().unwrap_or_default().to_string_lossy().into_owned();
    log::warn!("The settings can't be read, so they are kept as {name}: {why}");
    let config = Config::load(path, app_version).map_err(io::Error::other)?;
    config.change(|data| {
        let best = best_model_left(data, &paths.models());
        data.set("transcription.model_size", best);
    });
    config.save()?;
    Ok((config, Some(name)))
}

/// What will most likely run, by what an earlier start found out about this PC.
fn running(data: &Data, engines: &[Engine]) -> Running {
    let settings = Settings::from_config(data);
    let hardware = HardwareProfile::from_config(data).map(|profile| profile.to_hardware());
    let engine = engine_for(&settings, hardware.as_ref(), engines);
    Running {
        engine: engine.map_or("unknown", Engine::name).to_owned(),
        model: settings.model_size,
        device: settings.device,
    }
}

#[cfg(test)]
mod tests {
    use std::fs;

    use super::*;
    use crate::files::testing::Scratch;
    use crate::history::Status;
    use crate::models::testing::install;

    fn opened(home: &Scratch) -> Core {
        Core::open(Paths::at(home.to_path_buf()), "1.2.3", Stamp::now(), &[Engine::NativeParakeet]).unwrap()
    }

    #[test]
    fn a_first_start_has_the_defaults_and_says_nothing_of_old_settings() {
        let home = Scratch::new();
        let core = opened(&home);
        assert_eq!((core.old_settings.as_ref(), core.settings().model_size.as_str()), (None, "parakeet-ultra"));
        assert!(!home.join("config.json").exists());
        core.config.save_if_changed().unwrap();
        assert!(home.join("config.json").exists());
        assert!(core.state.is_loading());
    }

    #[test]
    fn damaged_settings_are_kept_aside_and_the_model_that_is_there_is_used() {
        let home = Scratch::new();
        install(&home.join("models"), "phonon-2.5-english");
        fs::write(home.join("config.json"), "{\"ui\": {").unwrap();
        let core = opened(&home);
        let kept = core.old_settings.as_deref().unwrap();
        assert_eq!(fs::read_to_string(home.join(kept)).unwrap(), "{\"ui\": {");
        assert_eq!(core.settings().model_size, "phonon-2.5-english");
        assert_eq!(opened(&home).old_settings, None);
    }

    #[test]
    fn an_engine_this_app_does_not_have_gives_way_to_automatic() {
        let home = Scratch::new();
        fs::write(home.join("config.json"), r#"{"transcription": {"engine": "nano_parakeet"}}"#).unwrap();
        assert_eq!(opened(&home).settings().engine, "auto");
        fs::write(home.join("config.json"), r#"{"transcription": {"engine": "native_parakeet"}}"#).unwrap();
        let core = opened(&home);
        assert_eq!(
            (core.settings().engine.as_str(), core.session.running().engine.as_str()),
            ("native_parakeet", "native_parakeet")
        );
    }

    #[test]
    fn what_was_said_before_a_crash_is_in_history_at_the_next_start() {
        let home = Scratch::new();
        let first = opened(&home);
        first.config.set("diagnostics.capture_content", true);
        first.config.save().unwrap();
        let recording = first.unfinished_recording(|| false);
        recording.feed(&[0.25; 16000]);
        recording.leave(std::time::Duration::from_secs(10));
        assert_eq!(first.bring_back_unfinished(), None);
        let second = opened(&home);
        let Some(Event::DictationBroughtBack { recording, audio_seconds }) = second.bring_back_unfinished() else {
            panic!("nothing came back")
        };
        assert!(recording.is_file() && audio_seconds == 1.0);
        let entries = second.history.entries();
        assert_eq!((entries.len(), entries[0].status), (1, Status::Failed));
        assert_eq!(entries[0].error.as_deref(), Some("Skryb closed before it wrote this down."));
        assert_eq!(second.bring_back_unfinished(), None);
    }
}
