//! Coordinates the pre-meeting brief, live coaching session and on-demand/auto meeting summaries.

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::thread;

use serde_json::Value;

use crate::models::{COACH_DRAFT_JSON, CoachBrief, CoachEvent, CoachSettings, CoachState, CoachStatus, POINT_STATUSES};
use crate::prompt::{SUMMARY_SYSTEM_PROMPT, build_summary_prompt};
use crate::provider::{AnthropicApiProvider, CoachProvider, CoachProviderError};
use crate::secrets::{SecretError, SecretStore};
use crate::session::{ClockFn, LiveCoachOptions, LiveCoachSession, PublishFn, SessionError, SettingsFn};
use crate::storage::{clear_draft, load_coach_state, load_draft, save_coach_state_with, save_draft_with};
use crate::util::{
    PREVIOUS_SUMMARY_MD, SUMMARY_MD, in_words, local_iso_now, meeting_folder, read_notes, read_saved_transcript,
    text_in_words, write_atomic,
};

pub type FolderFn = Arc<dyn Fn() -> PathBuf + Send + Sync>;
pub type ProviderBuilder = Arc<dyn Fn(&str) -> Arc<dyn CoachProvider> + Send + Sync>;
pub(crate) type AtomicWriteFn = Arc<dyn Fn(&Path, &str, Option<&Path>) -> io::Result<()> + Send + Sync>;

#[derive(Debug)]
pub enum CoordinatorError {
    NotFound(String),
    PointNotFound(String),
    NotLive(String),
    Invalid(String),
    Io(io::Error),
}

impl fmt::Display for CoordinatorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotFound(msg) | Self::PointNotFound(msg) | Self::NotLive(msg) | Self::Invalid(msg) => {
                f.write_str(msg)
            }
            Self::Io(err) => err.fmt(f),
        }
    }
}

impl std::error::Error for CoordinatorError {}

impl From<SessionError> for CoordinatorError {
    fn from(err: SessionError) -> Self {
        match err {
            SessionError::Invalid(msg) => Self::Invalid(msg),
            SessionError::PointNotFound(id) => Self::PointNotFound(id),
        }
    }
}

impl From<io::Error> for CoordinatorError {
    fn from(err: io::Error) -> Self {
        Self::Io(err)
    }
}

#[derive(Debug)]
pub enum SummaryError {
    NotFound(String),
    Empty(String),
    Provider(CoachProviderError),
    Io(io::Error),
}

impl fmt::Display for SummaryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotFound(msg) | Self::Empty(msg) => f.write_str(msg),
            Self::Provider(err) => err.fmt(f),
            Self::Io(err) => err.fmt(f),
        }
    }
}

impl std::error::Error for SummaryError {}

impl SummaryError {
    pub fn in_words(&self) -> String {
        match self {
            Self::Provider(err) => in_words(err),
            Self::Io(err) => in_words(err),
            Self::NotFound(msg) | Self::Empty(msg) => text_in_words(msg),
        }
    }
}

struct CoordinatorInner {
    live: Option<Arc<LiveCoachSession>>,
    summarizing: HashSet<String>,
    summary_errors: HashMap<String, String>,
    cached_key: Option<String>,
    cached_provider: Option<Arc<dyn CoachProvider>>,
}

struct CoordinatorShared {
    secrets: Arc<SecretStore>,
    draft_path: PathBuf,
    settings: SettingsFn,
    meetings_folder: FolderFn,
    publish: PublishFn,
    provider_builder: ProviderBuilder,
    clock: ClockFn,
    writer: AtomicWriteFn,
    inner: Mutex<CoordinatorInner>,
}

/// Owns the staged brief, current live coach session and summary worker jobs.
pub struct CoachCoordinator {
    shared: Arc<CoordinatorShared>,
}

impl CoachCoordinator {
    pub fn new(
        secrets: Arc<SecretStore>,
        draft_path: PathBuf,
        settings: SettingsFn,
        meetings_folder: FolderFn,
        publish: PublishFn,
    ) -> Self {
        Self::with_builder(
            secrets,
            draft_path,
            settings,
            meetings_folder,
            publish,
            Arc::new(|key| Arc::new(AnthropicApiProvider::new(key))),
            Arc::new(local_iso_now),
        )
    }

    pub fn with_builder(
        secrets: Arc<SecretStore>,
        draft_path: PathBuf,
        settings: SettingsFn,
        meetings_folder: FolderFn,
        publish: PublishFn,
        provider_builder: ProviderBuilder,
        clock: ClockFn,
    ) -> Self {
        Self::with_writer(
            secrets,
            draft_path,
            settings,
            meetings_folder,
            publish,
            provider_builder,
            clock,
            Arc::new(write_atomic),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn with_writer(
        secrets: Arc<SecretStore>,
        draft_path: PathBuf,
        settings: SettingsFn,
        meetings_folder: FolderFn,
        publish: PublishFn,
        provider_builder: ProviderBuilder,
        clock: ClockFn,
        writer: AtomicWriteFn,
    ) -> Self {
        Self {
            shared: Arc::new(CoordinatorShared {
                secrets,
                draft_path,
                settings,
                meetings_folder,
                publish,
                provider_builder,
                clock,
                writer,
                inner: Mutex::new(CoordinatorInner {
                    live: None,
                    summarizing: HashSet::new(),
                    summary_errors: HashMap::new(),
                    cached_key: None,
                    cached_provider: None,
                }),
            }),
        }
    }

    pub fn status(&self) -> CoachStatus {
        let cfg: CoachSettings = (self.shared.settings)();
        let secret = self.shared.secrets.status();
        CoachStatus {
            enabled: cfg.enabled,
            configured: secret.configured,
            ready: cfg.enabled && secret.configured,
            hint: secret.hint,
            model: cfg.model,
            interval_seconds: cfg.interval_seconds,
            max_cost_usd: cfg.max_cost_usd,
            auto_summarize: cfg.auto_summarize,
        }
    }

    pub fn publish_status(&self) {
        (self.shared.publish)(CoachEvent::Status { status: self.status() });
    }

    pub fn set_api_key(&self, key: &str) -> Result<CoachStatus, SecretError> {
        self.shared.secrets.set_api_key(key)?;
        drop_cached_provider(&self.shared);
        let status = self.status();
        (self.shared.publish)(CoachEvent::Status { status: status.clone() });
        Ok(status)
    }

    pub fn clear_api_key(&self) -> CoachStatus {
        self.shared.secrets.clear_api_key();
        drop_cached_provider(&self.shared);
        let status = self.status();
        (self.shared.publish)(CoachEvent::Status { status: status.clone() });
        status
    }

    pub fn test_connection(&self) -> Result<String, CoachProviderError> {
        let Some(provider) = make_provider(&self.shared) else {
            return Err(CoachProviderError::auth_failed("Save your Claude API key first."));
        };
        provider.test_connection(&(self.shared.settings)().model)
    }

    pub fn get_draft(&self) -> CoachBrief {
        load_draft(&self.shared.draft_path)
    }

    pub fn save_draft(&self, brief: CoachBrief) -> io::Result<CoachBrief> {
        let writer = Arc::clone(&self.shared.writer);
        save_draft_with(&self.shared.draft_path, &brief, |p, text| writer(p, text, None))?;
        (self.shared.publish)(CoachEvent::Draft { draft: brief.clone() });
        Ok(brief)
    }

    pub fn on_meeting_started(&self, meeting_id: &str, folder: PathBuf, is_file: bool) {
        if is_file {
            return;
        }
        let brief = load_draft(&self.shared.draft_path);
        if !brief.is_empty() {
            clear_draft(&self.shared.draft_path);
            (self.shared.publish)(CoachEvent::Draft { draft: CoachBrief::default() });
        }
        let factory_shared = Arc::clone(&self.shared);
        let mut options = LiveCoachOptions::new(
            Arc::clone(&self.shared.settings),
            Arc::new(move || make_provider(&factory_shared)),
            Arc::clone(&self.shared.publish),
        );
        options.clock = Arc::clone(&self.shared.clock);
        let session = Arc::new(LiveCoachSession::new(meeting_id, folder, brief, options));
        let prior = {
            let mut inner = self.shared.inner.lock().unwrap_or_else(|e| e.into_inner());
            inner.live.replace(Arc::clone(&session))
        };
        if let Some(old) = prior {
            old.finish();
        }
        (self.shared.publish)(CoachEvent::State { id: meeting_id.to_owned(), coach: Box::new(session.snapshot()) });
    }

    pub fn on_meeting_event(&self, event: &Value) {
        let Some(obj) = event.as_object() else {
            return;
        };
        let event_type = obj.get("type").and_then(Value::as_str).unwrap_or("");
        let meeting_id = obj.get("id").and_then(Value::as_str).unwrap_or("");
        let Some(live) = self.live_for(meeting_id) else {
            return;
        };
        match event_type {
            "entry" => {
                if let Some(entry) = obj.get("entry") {
                    live.on_entry_json(entry);
                }
            }
            "names" => {
                if let Some(names_obj) = obj.get("names").and_then(Value::as_object) {
                    let names: HashMap<String, String> =
                        names_obj.iter().filter_map(|(k, v)| Some((k.clone(), v.as_str()?.to_owned()))).collect();
                    live.on_names(names);
                }
            }
            _ => {}
        }
    }

    /// Stop background writes before the meeting folder may be renamed on save.
    pub fn on_meeting_stopping(&self, meeting_id: &str) {
        if let Some(live) = self.live_for(meeting_id) {
            live.finish();
        }
    }

    pub fn on_meeting_saved(&self, old_id: &str, final_id: &str, final_folder: PathBuf, is_file: bool) {
        let candidate = self.shared.inner.lock().unwrap_or_else(|e| e.into_inner()).live.clone();
        let live = match candidate {
            Some(candidate) if candidate.meeting_id() == old_id => {
                let mut inner = self.shared.inner.lock().unwrap_or_else(|e| e.into_inner());
                if inner.live.as_ref().is_some_and(|current| Arc::ptr_eq(current, &candidate)) {
                    inner.live.take()
                } else {
                    None
                }
            }
            _ => None,
        };
        if let Some(live) = live {
            live.finish();
            if final_id != old_id || final_folder != live.folder() {
                live.rebind_folder(final_id, final_folder.clone());
            }
            (self.shared.publish)(CoachEvent::State { id: final_id.to_owned(), coach: Box::new(live.snapshot()) });
        }
        if is_file {
            return;
        }
        let cfg = (self.shared.settings)();
        if cfg.enabled && cfg.auto_summarize && self.shared.secrets.api_key().is_some() {
            self.start_summary_in_background(final_id, final_folder);
        }
    }

    pub fn dispose(&self) {
        let live = {
            let mut inner = self.shared.inner.lock().unwrap_or_else(|e| e.into_inner());
            inner.live.take()
        };
        if let Some(live) = live {
            live.finish();
        }
        drop_cached_provider(&self.shared);
    }

    pub fn state_for(&self, meeting_id: &str, folder: Option<&Path>) -> CoachState {
        if let Some(live) = self.live_for(meeting_id) {
            return with_summary_flags(&self.shared, live.snapshot(), meeting_id);
        }
        let loaded =
            folder.and_then(|dir| load_coach_state(dir, meeting_id)).unwrap_or_else(|| CoachState::idle(meeting_id));
        with_summary_flags(&self.shared, loaded, meeting_id)
    }

    pub fn update_brief(
        &self,
        meeting_id: &str,
        folder: Option<&Path>,
        brief: CoachBrief,
    ) -> Result<CoachState, CoordinatorError> {
        if let Some(live) = self.live_for(meeting_id) {
            return Ok(with_summary_flags(&self.shared, live.update_brief(brief), meeting_id));
        }
        let Some(folder) = folder else {
            return Err(CoordinatorError::NotFound(meeting_id.to_owned()));
        };
        let mut state = load_coach_state(folder, meeting_id).unwrap_or_else(|| CoachState::saved(meeting_id));
        state.context = brief.context;
        state.points = brief.points;
        let writer = Arc::clone(&self.shared.writer);
        save_coach_state_with(folder, &state, |p, text| writer(p, text, None))?;
        let payload = with_summary_flags(&self.shared, state, meeting_id);
        (self.shared.publish)(CoachEvent::State { id: meeting_id.to_owned(), coach: Box::new(payload.clone()) });
        Ok(payload)
    }

    pub fn set_point_status(
        &self,
        meeting_id: &str,
        folder: Option<&Path>,
        point_id: &str,
        status: &str,
    ) -> Result<CoachState, CoordinatorError> {
        if let Some(live) = self.live_for(meeting_id) {
            let state = live.set_point_status(point_id, status)?;
            return Ok(with_summary_flags(&self.shared, state, meeting_id));
        }
        if !POINT_STATUSES.contains(&status) {
            return Err(CoordinatorError::Invalid(format!("Unknown point status: {status}")));
        }
        let Some(folder) = folder else {
            return Err(CoordinatorError::NotFound(meeting_id.to_owned()));
        };
        let Some(mut state) = load_coach_state(folder, meeting_id) else {
            return Err(CoordinatorError::PointNotFound(point_id.to_owned()));
        };
        let Some(target) = state.points.iter_mut().find(|p| p.id == point_id) else {
            return Err(CoordinatorError::PointNotFound(point_id.to_owned()));
        };
        target.status = status.to_owned();
        target.manual = true;
        let writer = Arc::clone(&self.shared.writer);
        save_coach_state_with(folder, &state, |p, text| writer(p, text, None))?;
        let payload = with_summary_flags(&self.shared, state, meeting_id);
        (self.shared.publish)(CoachEvent::State { id: meeting_id.to_owned(), coach: Box::new(payload.clone()) });
        Ok(payload)
    }

    pub fn dismiss_suggestion(&self, meeting_id: &str, suggestion_id: &str) -> Result<CoachState, CoordinatorError> {
        let Some(live) = self.live_for(meeting_id) else {
            return Err(CoordinatorError::NotLive("You can only do that while the meeting is running.".to_owned()));
        };
        Ok(with_summary_flags(&self.shared, live.dismiss_suggestion(suggestion_id), meeting_id))
    }

    pub fn nudge(&self, meeting_id: &str) -> Result<CoachState, CoordinatorError> {
        let Some(live) = self.live_for(meeting_id) else {
            return Err(CoordinatorError::NotLive("You can only do that while the meeting is running.".to_owned()));
        };
        Ok(with_summary_flags(&self.shared, live.request_nudge()?, meeting_id))
    }

    pub fn pause(&self, meeting_id: &str) -> Result<CoachState, CoordinatorError> {
        let Some(live) = self.live_for(meeting_id) else {
            return Err(CoordinatorError::NotLive("You can only do that while the meeting is running.".to_owned()));
        };
        Ok(with_summary_flags(&self.shared, live.pause(), meeting_id))
    }

    pub fn resume(&self, meeting_id: &str) -> Result<CoachState, CoordinatorError> {
        let Some(live) = self.live_for(meeting_id) else {
            return Err(CoordinatorError::NotLive("You can only do that while the meeting is running.".to_owned()));
        };
        Ok(with_summary_flags(&self.shared, live.resume()?, meeting_id))
    }

    /// Start generating `summary.md` on a background thread; returns `false` if already running.
    pub fn start_summary_in_background(&self, meeting_id: &str, folder: PathBuf) -> bool {
        {
            let mut inner = self.shared.inner.lock().unwrap_or_else(|e| e.into_inner());
            if inner.summarizing.contains(meeting_id) {
                return false;
            }
            inner.summarizing.insert(meeting_id.to_owned());
            inner.summary_errors.remove(meeting_id);
        }
        (self.shared.publish)(CoachEvent::Summary {
            id: meeting_id.to_owned(),
            status: "generating".to_owned(),
            error: String::new(),
        });
        let shared = Arc::clone(&self.shared);
        let id = meeting_id.to_owned();
        let short: String = meeting_id.chars().take(16).collect();
        if let Err(err) = thread::Builder::new()
            .name(format!("coach-summary-{short}"))
            .spawn(move || run_summary_job(&shared, &id, &folder))
        {
            let message = format!("Couldn't start the summary. {}", crate::util::in_words(&err));
            {
                let mut inner = self.shared.inner.lock().unwrap_or_else(|e| e.into_inner());
                inner.summarizing.remove(meeting_id);
                inner.summary_errors.insert(meeting_id.to_owned(), message.clone());
            }
            (self.shared.publish)(CoachEvent::Summary {
                id: meeting_id.to_owned(),
                status: "error".to_owned(),
                error: message,
            });
            return false;
        }
        true
    }

    /// Generate and write `summary.md` synchronously.
    pub fn generate_summary(&self, meeting_id: &str, folder: Option<&Path>) -> Result<String, SummaryError> {
        generate_summary_shared(&self.shared, meeting_id, folder)
    }

    fn live_for(&self, meeting_id: &str) -> Option<Arc<LiveCoachSession>> {
        let live = self.shared.inner.lock().unwrap_or_else(|e| e.into_inner()).live.clone()?;
        (live.meeting_id() == meeting_id).then_some(live)
    }
}

fn generate_summary_shared(
    shared: &CoordinatorShared,
    meeting_id: &str,
    folder: Option<&Path>,
) -> Result<String, SummaryError> {
    let target_folder =
        folder.map(Path::to_path_buf).or_else(|| meeting_folder(&(shared.meetings_folder)(), meeting_id));
    let Some(target_folder) = target_folder.filter(|dir| dir.is_dir()) else {
        return Err(SummaryError::NotFound("That meeting isn't in your meetings folder any more.".to_owned()));
    };
    let Some(provider) = make_provider(shared) else {
        return Err(SummaryError::Provider(CoachProviderError::auth_failed(
            "Add your Claude API key in Settings first.",
        )));
    };
    let transcript = read_saved_transcript(&target_folder).map_err(SummaryError::Io)?;
    if transcript.lines.is_empty() {
        return Err(SummaryError::Empty("This meeting has no text to summarise yet.".to_owned()));
    }
    let notes = read_notes(&target_folder);
    let mut coach_state = load_coach_state(&target_folder, meeting_id);
    let prompt = build_summary_prompt(meeting_id, &transcript.started, &transcript.lines, &notes, coach_state.as_ref());
    let model = (shared.settings)().model;
    let reply = provider.summarize(SUMMARY_SYSTEM_PROMPT, &prompt, &model).map_err(SummaryError::Provider)?;
    let summary_text = format!("{}\n", reply.markdown.trim_end());
    let summary_path = target_folder.join(SUMMARY_MD);
    let prev_path = target_folder.join(PREVIOUS_SUMMARY_MD);
    (shared.writer)(&summary_path, &summary_text, Some(&prev_path)).map_err(SummaryError::Io)?;
    if let Some(ref mut state) = coach_state {
        state.usage.add(&reply.model, &reply.usage, false);
        let writer = Arc::clone(&shared.writer);
        save_coach_state_with(&target_folder, state, |p, text| writer(p, text, None)).map_err(SummaryError::Io)?;
    }
    Ok(reply.markdown)
}

struct SummaryCleanup<'a> {
    shared: &'a CoordinatorShared,
    meeting_id: &'a str,
}

impl Drop for SummaryCleanup<'_> {
    fn drop(&mut self) {
        finish_summary_job(self.shared, self.meeting_id);
    }
}

fn run_summary_job(shared: &CoordinatorShared, meeting_id: &str, folder: &Path) {
    let _cleanup = SummaryCleanup { shared, meeting_id };
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        generate_summary_shared(shared, meeting_id, Some(folder))
    }));
    match outcome {
        Ok(Ok(_)) => {
            finish_summary_job(shared, meeting_id);
            (shared.publish)(CoachEvent::Summary {
                id: meeting_id.to_owned(),
                status: "ready".to_owned(),
                error: String::new(),
            });
        }
        Ok(Err(err)) => {
            let message = format!("Couldn't write the summary. {}", err.in_words());
            {
                let mut inner = shared.inner.lock().unwrap_or_else(|e| e.into_inner());
                inner.summary_errors.insert(meeting_id.to_owned(), message.clone());
                inner.summarizing.remove(meeting_id);
            }
            (shared.publish)(CoachEvent::Summary {
                id: meeting_id.to_owned(),
                status: "error".to_owned(),
                error: message,
            });
        }
        Err(_) => {
            log::error!("Summary job panicked for meeting {meeting_id}.");
            let message =
                "Couldn't write the summary. What went wrong is in Skryb's logs. You can open them in Settings."
                    .to_owned();
            {
                let mut inner = shared.inner.lock().unwrap_or_else(|e| e.into_inner());
                inner.summary_errors.insert(meeting_id.to_owned(), message.clone());
                inner.summarizing.remove(meeting_id);
            }
            (shared.publish)(CoachEvent::Summary {
                id: meeting_id.to_owned(),
                status: "error".to_owned(),
                error: message,
            });
        }
    }
}

fn finish_summary_job(shared: &CoordinatorShared, meeting_id: &str) {
    shared.inner.lock().unwrap_or_else(|e| e.into_inner()).summarizing.remove(meeting_id);
}

fn with_summary_flags(shared: &CoordinatorShared, mut state: CoachState, meeting_id: &str) -> CoachState {
    let inner = shared.inner.lock().unwrap_or_else(|e| e.into_inner());
    state.summarizing = inner.summarizing.contains(meeting_id);
    state.summary_error = inner.summary_errors.get(meeting_id).cloned().unwrap_or_default();
    state
}

fn make_provider(shared: &CoordinatorShared) -> Option<Arc<dyn CoachProvider>> {
    let Some(key) = shared.secrets.api_key() else {
        drop_cached_provider(shared);
        return None;
    };
    let mut inner = shared.inner.lock().unwrap_or_else(|e| e.into_inner());
    if inner.cached_key.as_deref() == Some(key.as_str())
        && let Some(provider) = inner.cached_provider.as_ref()
    {
        return Some(Arc::clone(provider));
    }
    let provider = (shared.provider_builder)(&key);
    inner.cached_key = Some(key);
    inner.cached_provider = Some(Arc::clone(&provider));
    Some(provider)
}

fn drop_cached_provider(shared: &CoordinatorShared) {
    let mut inner = shared.inner.lock().unwrap_or_else(|e| e.into_inner());
    inner.cached_key = None;
    inner.cached_provider = None;
}

pub fn default_draft_path(base: &Path) -> PathBuf {
    base.join(COACH_DRAFT_JSON)
}
