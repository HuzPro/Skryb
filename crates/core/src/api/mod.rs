//! What the settings window talks to: its requests, answered from [`Core`] and the [`Host`], and the events it is sent.

mod capture;
mod coach;
mod history;
mod http;
mod hub;
mod intelligence;
mod meetings;
mod settings;
pub(crate) mod setup;
mod telemetry;
mod translation;

use std::collections::HashMap;
use std::io;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::RecvTimeoutError;
use std::sync::{Arc, Mutex, Weak};
use std::time::{Duration, Instant};

use serde::Serialize;
use serde_json::{Value, json};

use crate::core::Core;
use crate::downloads::{self, Downloads, Prepare};
use crate::events::Event;
use crate::fields::Fields;
use crate::host::{Host, UpdateRefused};
use crate::models::Model;
use crate::settings::{Changes, PILL_POSITION, Settings};
use crate::state::AppState;
use crate::telemetry::Telemetry;
use crate::{random, unpoisoned};
use capture::Capture;
use coach::CoachState;
use http::{Refusal, Reply, Request, Server, Service};
use hub::Hub;
use intelligence::IntelligenceState;
use meetings::MeetingState;

const HEARTBEAT: Duration = Duration::from_secs(15);
/// The window's level meter gets about twenty readings a second.
const METER: Duration = Duration::from_millis(50);

type Answer = Result<Reply, Refusal>;

/// Answers the window from the moment it is started.
pub struct Api {
    core: Arc<Core>,
    host: Arc<dyn Host>,
    hub: Arc<Hub>,
    token: String,
    engine: Mutex<EngineStatus>,
    /// Requests that change something run one at a time.
    saving: Mutex<()>,
    /// Saved settings that take effect once the model they need has loaded.
    waiting: Mutex<Option<Changes>>,
    is_probing: Arc<AtomicBool>,
    capture: Capture,
    telemetry: Telemetry,
    downloads: Arc<Downloads>,
    /// Download states published by external jobs (such as translation) keyed by job name.
    external_downloads: Arc<Mutex<HashMap<String, Value>>>,
    meetings: MeetingState,
    intelligence: IntelligenceState,
    coach: CoachState,
    /// Setup is open: nothing loads or listens yet.
    first_run: AtomicBool,
    /// The model dictation currently runs on: stays on the old one until a switch completes.
    live_model: Mutex<String>,
    /// The loudest of the dictation setup tries.
    loudest: Arc<Mutex<f64>>,
    server: std::sync::OnceLock<Server>,
}

#[derive(Clone, Debug, Default, Serialize)]
struct EngineStatus {
    loading: bool,
    ready: bool,
    error: Option<String>,
    model: String,
    #[serde(skip)]
    is_first: bool,
}

struct ByHost(Arc<dyn Host>);

impl Prepare for ByHost {
    fn room(&self, model: &Model, snapshot: &Path) -> u64 {
        self.0.room_to_make_ready(model, snapshot)
    }

    fn prepare(&self, model: &Model, snapshot: &Path, stop: &dyn Fn() -> bool) -> io::Result<()> {
        self.0.make_ready(model, snapshot, stop)
    }

    fn extra_bytes(&self, model: &Model) -> u64 {
        self.0.comes_along_bytes(model)
    }

    fn extra_room(&self, model: &Model) -> u64 {
        self.0.comes_along_room(model)
    }

    fn bring_extra(
        &self,
        model: &Model,
        on_progress: &(dyn Fn(u64, u64) + Sync),
        stop: &(dyn Fn() -> bool + Sync),
    ) -> Result<(), skryb_download::Failure> {
        self.0.bring_comes_along(model, on_progress, stop)
    }

    fn discard_extra(&self, model: &Model) {
        self.0.discard_comes_along(model);
    }
}

impl Api {
    /// Serve on a free port of this PC. The host has to be ready to be asked. In a `first_run` the window sets Skryb
    /// up, and the host is told once that is done.
    pub fn start(core: Arc<Core>, host: Arc<dyn Host>, first_run: bool) -> io::Result<Arc<Self>> {
        Self::start_with(core, host, first_run, downloads::hub())
    }

    fn start_with(
        core: Arc<Core>,
        host: Arc<dyn Host>,
        first_run: bool,
        hub_of_models: String,
    ) -> io::Result<Arc<Self>> {
        let hub = Arc::new(Hub::default());
        let (telling, following) = (Arc::clone(&hub), Arc::clone(&hub));
        let is_loading = core.state.state() == AppState::Loading && !first_run;
        let initial_model = core.settings().model_size;
        let engine = EngineStatus {
            loading: is_loading,
            model: initial_model.clone(),
            is_first: is_loading,
            ..EngineStatus::default()
        };
        let meetings_cache = core.paths.local.join("cache").join("meetings-index-v1.json");
        let intelligence = IntelligenceState::new(Arc::clone(&core));
        let coach = CoachState::new(Arc::clone(&core), Arc::clone(&host), Arc::clone(&hub));
        let external_downloads: Arc<Mutex<HashMap<String, Value>>> = Arc::default();
        let external_for_room = Arc::clone(&external_downloads);
        let api = Arc::new(Self {
            capture: Capture::new(Arc::clone(&host), move |event| telling.publish("capture", event)),
            telemetry: Telemetry::new(core.history.root(), Arc::clone(&core.config)),
            token: random::hex::<32>()?,
            engine: Mutex::new(engine),
            saving: Mutex::default(),
            waiting: Mutex::default(),
            downloads: Arc::new(
                Downloads::new(
                    core.paths.models(),
                    hub_of_models,
                    Box::new(ByHost(Arc::clone(&host))),
                    Box::new(move |event| following.publish("download", event)),
                )
                .with_external_to_come(Arc::new(move |exclude| {
                    unpoisoned(&external_for_room)
                        .iter()
                        .filter(|(name, v)| {
                            name.as_str() != exclude
                                && matches!(v.get("state").and_then(Value::as_str), Some("queued" | "downloading"))
                        })
                        .map(|(_, v)| {
                            let total = v.get("bytes_total").and_then(Value::as_u64).unwrap_or(0);
                            let done = v.get("bytes_done").and_then(Value::as_u64).unwrap_or(0);
                            total.saturating_sub(done)
                        })
                        .fold(0u64, u64::saturating_add)
                })),
            ),
            external_downloads,
            meetings: MeetingState::new(meetings_cache),
            intelligence,
            coach,
            first_run: AtomicBool::new(first_run),
            live_model: Mutex::new(if first_run { String::new() } else { initial_model }),
            loudest: Arc::default(),
            is_probing: Arc::default(),
            server: std::sync::OnceLock::new(),
            core,
            host,
            hub,
        });
        let listening: Weak<Self> = Arc::downgrade(&api);
        api.core.bus.subscribe(move |event| {
            if let Some(api) = listening.upgrade() {
                api.heard(event);
            }
        });
        let _ = api.server.set(Server::start(Arc::clone(&api) as Arc<dyn Service>)?);
        Ok(api)
    }

    pub fn port(&self) -> u16 {
        self.server.get().map_or(0, Server::port)
    }

    /// What a program has to know to be answered.
    pub fn token(&self) -> &str {
        &self.token
    }

    /// How many windows are listening. One that is gone counts until its next event, at most 15 seconds.
    pub fn windows(&self) -> usize {
        self.hub.clients()
    }

    /// Ask the open windows to show `page`. False without any.
    pub fn show(&self, page: &str) -> bool {
        self.hub.publish("show", &json!({"page": page}));
        self.windows() > 0
    }

    /// The model currently loaded for dictation, falling back to the picked setting before the first load finishes.
    pub(super) fn active_dictation_model(&self) -> String {
        self.host.active_model().filter(|m| !m.is_empty()).unwrap_or_else(|| self.core.settings().model_size)
    }

    /// Ask the open windows to close.
    pub fn ask_to_close(&self) {
        self.hub.publish("quit", &json!({}));
    }

    /// Setup is over, and the model it chose loads.
    pub fn end_first_run(&self) {
        if self.first_run.swap(false, Ordering::AcqRel) {
            let model = self.core.settings().model_size;
            *unpoisoned(&self.live_model) = model.clone();
            self.engine_is(|engine| (engine.loading, engine.is_first, engine.model) = (true, true, model));
            self.publish_app();
        }
    }

    /// Stop every download so that the next start of Skryb goes on from there.
    pub fn pause_downloads(&self, longest: Duration) {
        self.downloads.pause_all(longest);
    }

    /// Stop answering.
    pub fn close(&self) {
        if let Some(server) = self.server.get() {
            server.close();
        }
        self.hub.close();
    }

    /// Tell the windows how the app is, for when the device dictation runs on has changed.
    pub fn publish_app(&self) {
        if self.windows() > 0 {
            self.hub.publish("app", &self.app_info());
        }
    }

    /// Publish updated hardware capability state (for example after a background runtime download finishes).
    pub fn publish_hardware(&self) {
        self.hub.publish("hardware", &self.hardware());
    }

    /// Whether any model or translation download is currently queued or active.
    pub fn is_downloading(&self) -> bool {
        if self.downloads.has_active() {
            return true;
        }
        unpoisoned(&self.external_downloads)
            .values()
            .any(|v| matches!(v.get("state").and_then(Value::as_str), Some("queued" | "downloading")))
    }

    /// Publish a `meeting` SSE event (status, entry, remove, names, started, saved).
    pub fn publish_meeting(&self, event: &Value) {
        self.hub.publish("meeting", event);
    }

    /// Pre-load the meetings summary cache from disk in the background.
    pub fn warm_meetings_cache(&self) {
        self.meetings.warm_cache_in_background(self.meetings_folder());
    }

    /// Free the meeting transcripts nobody works on and the search index while no window is open and no meeting is live.
    pub fn rest_when_quiet(&self) {
        if self.windows() == 0 && !self.host.meeting_recording() && self.host.live_meeting().is_none() {
            self.meetings.rest();
            self.intelligence.close();
        }
    }

    /// Publish a `coach` SSE event (status, draft, state, summary).
    pub fn publish_coach(&self, event: &Value) {
        self.hub.publish("coach", event);
    }

    /// Publish a `download` SSE event for an external job (such as Show English) and cache its current state.
    pub fn publish_download(&self, event: &Value) {
        if let Some(name) = event.get("name").and_then(Value::as_str) {
            let state = event.get("state").and_then(Value::as_str).unwrap_or("");
            let mut external = unpoisoned(&self.external_downloads);
            if matches!(state, "queued" | "downloading" | "paused" | "failed") {
                external.insert(
                    name.to_owned(),
                    json!({
                        "state": state,
                        "bytes_done": event.get("bytes_done").cloned().unwrap_or_else(|| json!(0)),
                        "bytes_total": event.get("bytes_total").cloned().unwrap_or_else(|| json!(0)),
                        "minutes_left": event.get("minutes_left").cloned().unwrap_or(Value::Null),
                        "silent": event.get("silent").cloned().unwrap_or_else(|| json!(false)),
                        "error": event.get("error").cloned().unwrap_or_else(|| json!("")),
                    }),
                );
            } else {
                external.remove(name);
            }
        }
        self.hub.publish("download", event);
    }

    /// Current download snapshot for `name`, checking model downloads first and then external jobs.
    pub fn download_shown(&self, name: &str) -> Value {
        let model_dl = self.downloads.shown(name);
        if !model_dl.is_null() {
            return model_dl;
        }
        unpoisoned(&self.external_downloads).get(name).cloned().unwrap_or(Value::Null)
    }

    /// How many bytes the model downloads beside the job `job_id` have yet to bring.
    pub fn others_to_come(&self, job_id: &str) -> u64 {
        self.downloads.others_to_come(job_id)
    }

    /// Tell the windows of settings changed outside of them. Their next save would put back what they last saw.
    pub fn publish_settings(&self) {
        let settings = self.core.settings();
        self.hub.publish("settings", &settings);
        self.coach.publish_status();
    }

    /// Save what was picked outside the window, with everything a save in it does. An error is a sentence for people.
    pub fn change_settings(&self, change: impl FnOnce(&Settings) -> Settings) -> Result<(), String> {
        let _saving = unpoisoned(&self.saving);
        self.save(&change(&self.core.settings())).map(drop).map_err(|refusal| refusal.error)
    }

    /// Save a microphone picked outside the window. The next recording opens it, so this works during one.
    pub fn choose_microphone(&self, name: &str) -> io::Result<()> {
        let _saving = unpoisoned(&self.saving);
        self.core.config.set("audio.input_device", name);
        self.core.config.save()?;
        self.publish_settings();
        log::info!("Microphone set to {:?}.", if name.is_empty() { "the Windows default" } else { name });
        Ok(())
    }

    fn app_info(&self) -> Value {
        let (device, note) = self.host.engine_device();
        let mut engine = json!(*unpoisoned(&self.engine));
        engine["device"] = device.into();
        engine["device_note"] = note.into();
        let folder = self.core.history.root().to_string_lossy();
        json!({
            "version": self.core.config.app_version(),
            // Nothing loads during setup.
            "state": if self.is_first_run() { AppState::Idle } else { self.core.state.state() },
            "engine": engine,
            "first_run": self.is_first_run(),
            "diagnostics_directory": folder,
            "history_directory": folder,
            "pill_default_position": PILL_POSITION,
            "update": self.host.update_status(),
            "meeting_recording": self.host.meeting_recording(),
        })
    }

    fn heard(&self, event: &Event) {
        match event {
            Event::StateChanged { new, .. } => {
                // Idle for the first time: the first model is there, or has failed and said so.
                if *new == AppState::Idle {
                    let is_ready = {
                        let mut engine = unpoisoned(&self.engine);
                        std::mem::take(&mut engine.is_first) && engine.error.is_none()
                    };
                    if is_ready {
                        self.engine_is(|engine| (engine.loading, engine.ready) = (false, true));
                    }
                }
                self.publish_app();
            }
            Event::EngineLoadStarted { model } => self.engine_changed(model, |engine| {
                (engine.loading, engine.ready, engine.error) = (true, false, None);
            }),
            Event::EngineLoadCompleted { model } => {
                self.engine_changed(model, |engine| {
                    (engine.loading, engine.ready, engine.error) = (false, true, None);
                });
                if !model.is_empty() {
                    *unpoisoned(&self.live_model) = model.clone();
                    let waiting = unpoisoned(&self.waiting).take();
                    if let Some(changes) = waiting {
                        self.now_in_effect(changes);
                    }
                }
            }
            Event::EngineLoadFailed { model, error } => {
                self.engine_changed(model, |engine| {
                    (engine.loading, engine.ready, engine.error) = (false, false, Some(error.clone()));
                });
                if !model.is_empty() {
                    unpoisoned(&self.waiting).take();
                }
            }
            Event::TranscriptionCompleted { .. }
            | Event::TranscriptionFailed { .. }
            | Event::RecordingCancelled { .. }
            | Event::DictationBroughtBack { .. } => self.history_changed(),
            Event::MicrophoneConnected { name, will_be_used } => {
                self.hub.publish("microphones", &json!({"name": name, "will_be_used": will_be_used}));
            }
            _ => {}
        }
    }

    fn engine_changed(&self, model: &str, change: impl FnOnce(&mut EngineStatus)) {
        if model.is_empty() && unpoisoned(&self.engine).loading {
            return; // how the old model is doing says nothing about the one that loads in its place
        }
        self.engine_is(|engine| {
            change(engine);
            if !model.is_empty() {
                model.clone_into(&mut engine.model);
            }
        });
        self.publish_app();
    }

    fn engine_is(&self, change: impl FnOnce(&mut EngineStatus)) {
        let engine = {
            let mut engine = unpoisoned(&self.engine);
            change(&mut engine);
            engine.clone()
        };
        let state = match (engine.loading, engine.ready) {
            (true, _) => "loading",
            (_, true) => "ready",
            _ => "failed",
        };
        let mut event = json!(engine);
        event["state"] = state.into();
        self.hub.publish("engine", &event);
    }

    fn history_changed(&self) {
        self.hub.publish("history", &json!({"event": "changed"}));
    }

    /// The loudest of what is heard, sent to the window now and then.
    fn meter(&self) -> Box<dyn FnMut(f64) + Send> {
        let hub = Arc::clone(&self.hub);
        let (mut peak, mut sent) = (0.0f64, None::<Instant>);
        Box::new(move |level| {
            peak = peak.max(level);
            if sent.is_none_or(|sent| sent.elapsed() >= METER) {
                hub.publish("meter", &json!({"level": peak}));
                (peak, sent) = (0.0, Some(Instant::now()));
            }
        })
    }

    fn route(&self, request: &Request) -> Answer {
        let path: Vec<&str> = request.path.iter().map(String::as_str).collect();
        let ["api", path @ ..] = &path[..] else { return Err(nothing_there()) };
        if path.contains(&"") {
            return Err(nothing_there());
        }
        // These never wait behind a save: somebody who starts to dictate is already talking,
        // and downloads, meetings, translation, coach, telemetry, and try-it run concurrently.
        match (request.method.as_str(), path) {
            ("GET", ["app"]) => return Reply::json(&self.app_info()),
            ("GET", ["settings"]) => return Reply::json(&self.core.settings()),
            ("GET", ["models"]) => return self.models(),
            ("GET", ["engines"]) => return self.engines(request),
            ("GET", ["microphones"]) => return self.microphones(request),
            ("GET", ["dictionary"]) => return self.dictionary(),
            ("GET", ["history"]) => return self.refuse_history_in_setup().and_then(|()| self.list_history(request)),
            ("GET", ["history", "usage"]) => {
                return self.refuse_history_in_setup().and_then(|()| Reply::json(&*self.core.history.usage()));
            }
            ("GET", ["history", id]) => return self.refuse_history_in_setup().and_then(|()| self.history_entry(id)),
            ("POST", ["dictation", action]) => return self.dictate(action),
            ("POST", ["updates", "check"]) => return self.check_for_updates(),
            ("POST", ["updates", "install"]) => return self.install_update(),
            ("GET", ["telemetry"]) => return self.telemetry_counts(),
            ("POST", ["telemetry"]) => return self.record_telemetry(request),
            ("POST", ["telemetry", "export"]) => return self.export_telemetry(request),
            ("DELETE", ["telemetry"]) => return self.clear_telemetry(),
            ("POST", ["setup", "try"]) => return self.try_dictation(request),
            ("POST", ["models", "pytorch", "download" | "pause" | "resume" | "cancel"]) => {
                return self.pytorch_refused();
            }
            ("POST", ["models", name, "download"]) => return self.start_model_download(name),
            _ => {}
        }
        if !self.is_first_run() {
            if let Some(answer) = self.route_meetings(&request.method, path, request) {
                return answer;
            }
            if let Some(answer) = self.route_intelligence(&request.method, path, request) {
                return answer;
            }
            if let Some(answer) = self.route_translation(&request.method, path, request) {
                return answer;
            }
            if let ["meetings", id, "coach", ..] = path
                && request.method != "GET"
            {
                self.refuse_meeting_live_elsewhere(id)?;
            }
            if let Some(answer) = self.coach.handle(&request.method, path, request) {
                return answer;
            }
        }
        let _saving = unpoisoned(&self.saving);
        match (request.method.as_str(), path) {
            ("PUT", ["settings"]) => self.put_settings(request),
            ("POST", ["license", "accept"]) => self.accept_license(request),
            ("POST", ["settings", "export"]) => self.export_settings(request),
            ("POST", ["settings", "import"]) => self.import_settings(request),
            ("PUT", ["dictionary"]) => self.put_dictionary(request),
            ("POST", ["people", "suggestions", heard, "accept"]) => self.settle(|people| people.accept(heard)),
            ("DELETE", ["people", "suggestions", heard]) => self.settle(|people| people.dismiss(heard)),
            ("POST", ["hardware", "probe"]) => self.probe_hardware(),
            ("POST", ["microphones", "meter"]) => self.set_meter(request),
            ("POST", ["windows-settings"]) => self.open_windows_settings(request),
            ("POST", ["sounds", "preview"]) => self.preview_cue(request),
            ("POST", ["shortcuts", "capture"]) => self.set_capture(request),
            ("POST", ["shortcuts", "validate"]) => self.check_shortcuts(request),
            ("POST", ["logs", "open"]) => self.open_logs(),
            ("PUT", ["logs", "directory"]) => self.set_logs_folder(request),
            ("POST", ["pill", "reset-position"]) => self.reset_pill_position(),
            ("POST", ["setup", "check"]) => self.check_this_pc(request),
            ("POST", ["setup", "done"]) => self.finish_setup(),
            ("POST", ["models", name, verb @ ("pause" | "resume" | "cancel" | "delete")]) => {
                self.act_on_model(name, verb)
            }
            ("DELETE", ["history"]) => self.refuse_history_in_setup().and_then(|()| self.delete_all_history()),
            ("POST", ["history", "export"]) => {
                self.refuse_history_in_setup().and_then(|()| self.export_history(request))
            }
            ("DELETE", ["history", id]) => self.refuse_history_in_setup().and_then(|()| self.delete_history_entry(id)),
            ("POST", ["history", id, "play"]) => self.refuse_history_in_setup().and_then(|()| self.play(id)),
            ("POST", ["history", _, "stop"]) => self.refuse_history_in_setup().and_then(|()| {
                self.host.stop_playing();
                Reply::done()
            }),
            ("POST", ["history", id, "retry"]) => self.refuse_history_in_setup().and_then(|()| self.retry(id, request)),
            ("POST", ["history", id, "export"]) => {
                self.refuse_history_in_setup().and_then(|()| self.export_recording(id, request))
            }
            _ => Err(nothing_there()),
        }
    }

    fn check_for_updates(&self) -> Answer {
        if self.host.check_for_updates() {
            Reply::accepted()
        } else {
            Err(Refusal::new(404, "This copy runs from its source code, so update it with git."))
        }
    }

    fn install_update(&self) -> Answer {
        match self.host.install_update() {
            Ok(()) => Reply::accepted(),
            Err(UpdateRefused::Unavailable) => {
                Err(Refusal::new(404, "This copy runs from its source code, so update it with git."))
            }
            Err(UpdateRefused::NotReady) => Err(Refusal::new(409, "There's no update to install yet.")),
        }
    }
}

impl Service for Api {
    fn token(&self) -> &str {
        &self.token
    }

    fn answer(&self, request: &Request) -> Answer {
        self.route(request)
    }

    fn stream(&self, send: &mut dyn FnMut(&[u8]) -> io::Result<()>) -> io::Result<()> {
        // Joined before anything is sent, so that nothing published after the window sees the stream open is missed.
        let events = self.hub.connect();
        let sent = send(&hub::frame("app", &self.app_info())).and_then(|()| {
            loop {
                match events.frames.recv_timeout(HEARTBEAT) {
                    Ok(frame) => send(&frame)?,
                    Err(RecvTimeoutError::Timeout) => send(b"event: heartbeat\ndata: {}\n\n")?,
                    Err(RecvTimeoutError::Disconnected) => return Ok(()),
                }
            }
        });
        // A window that crashed would otherwise leave the microphone open, or every key swallowed.
        if self.hub.disconnect(&events) {
            self.host.stop_meter();
            if let Err(error) = self.host.finish_take(None) {
                log::warn!("Couldn't end the dictation to try: {error}");
            }
            self.capture.stop();
        }
        sent
    }
}

fn nothing_there() -> Refusal {
    Refusal::new(404, "There is nothing at that address.")
}

/// What `parse` makes of the request's body, or `problem` with what is wrong with it.
fn read<T>(request: &Request, problem: &str, parse: impl FnOnce(&Fields) -> Result<T, String>) -> Result<T, Refusal> {
    Fields::new(&request.body, "body")
        .and_then(|body| parse(&body))
        .map_err(|error| Refusal::new(400, problem).with_detail(error))
}

fn path_in(request: &Request) -> Result<std::path::PathBuf, Refusal> {
    const WHICH: &str = "Say which file to use.";
    let path = read(request, WHICH, |body| body.text("path").map(str::to_owned))?;
    if crate::words::strip(&path).is_empty() {
        return Err(Refusal::new(400, WHICH));
    }
    Ok(path.into())
}

#[cfg(test)]
mod contract_tests;
#[cfg(test)]
mod tests;
