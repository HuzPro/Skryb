//! One live meeting's coach worker: cadence, delta tracking, backoff, cost cap and atomic saves.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use serde_json::Value;

use crate::models::{
    CoachBrief, CoachEvent, CoachPoint, CoachReply, CoachSettings, CoachState, CoachSuggestion, MAX_DISMISSED,
    MAX_SUGGESTIONS, POINT_STATUSES, PointUpdate, SuggestionDraft, TranscriptLine, normalize_suggestion_key,
};
use crate::prompt::{
    COACH_SYSTEM_PROMPT, ChatMessage, MAX_CONVERSATION_CHARS, build_delta_turn, build_initial_turn,
    coach_response_schema, compact_conversation_if_needed, format_brief_block,
};
use crate::provider::{CoachProvider, CoachProviderError};
use crate::storage::save_coach_state;
use crate::util::{default_speaker_label, local_iso_now, strip};

const MIN_NEW_WORDS: usize = 20;
const QUIET_TURN_SECONDS: f64 = 45.0;
const NUDGE_COOLDOWN_SECONDS: f64 = 180.0;
const BACKOFF_SCHEDULE: [f64; 3] = [30.0, 60.0, 120.0];
const FINISH_JOIN_TIMEOUT: Duration = Duration::from_secs(3);
const POLL_SLICE: Duration = Duration::from_secs(1);

pub type PublishFn = Arc<dyn Fn(CoachEvent) + Send + Sync>;
pub type SettingsFn = Arc<dyn Fn() -> CoachSettings + Send + Sync>;
pub type ProviderFactory = Arc<dyn Fn() -> Option<Arc<dyn CoachProvider>> + Send + Sync>;
pub type ClockFn = Arc<dyn Fn() -> String + Send + Sync>;
pub type MonotonicFn = Arc<dyn Fn() -> f64 + Send + Sync>;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SessionError {
    Invalid(String),
    PointNotFound(String),
}

impl fmt::Display for SessionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(msg) => f.write_str(msg),
            Self::PointNotFound(id) => write!(f, "Unknown point: {id}"),
        }
    }
}

impl std::error::Error for SessionError {}

pub struct LiveCoachOptions {
    pub settings: SettingsFn,
    pub provider_factory: ProviderFactory,
    pub publish: PublishFn,
    pub clock: ClockFn,
    pub monotonic: MonotonicFn,
    pub start_worker: bool,
}

impl LiveCoachOptions {
    pub fn new(settings: SettingsFn, provider_factory: ProviderFactory, publish: PublishFn) -> Self {
        Self {
            settings,
            provider_factory,
            publish,
            clock: Arc::new(local_iso_now),
            monotonic: Arc::new(default_monotonic),
            start_worker: true,
        }
    }
}

fn default_monotonic() -> f64 {
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_secs_f64() + 1.0
}

struct SessionInner {
    folder: PathBuf,
    state: CoachState,
    entries: BTreeMap<i64, TranscriptLine>,
    entry_keys: HashMap<i64, String>,
    names: HashMap<String, String>,
    conversation: Vec<ChatMessage>,
    last_sent_entry_id: i64,
    last_check_monotonic: Option<f64>,
    next_retry_at: f64,
    failures: usize,
    brief_dirty: bool,
    pending_dismissals: Vec<String>,
    manual_requested: bool,
    suggestion_counter: u64,
    point_nudge_cooldown_until: HashMap<String, f64>,
    recent_suggestion_until: HashMap<String, f64>,
}

struct SessionShared {
    inner: Mutex<SessionInner>,
    settings: SettingsFn,
    provider_factory: ProviderFactory,
    publish: PublishFn,
    clock: ClockFn,
    monotonic: MonotonicFn,
    wake: (Mutex<bool>, Condvar),
    stopping: AtomicBool,
    finished: (Mutex<bool>, Condvar),
}

struct CheckPlan {
    provider: Arc<dyn CoachProvider>,
    model: String,
    messages: Vec<ChatMessage>,
    highest_id: i64,
    is_first: bool,
    delta_turn: String,
    manual: bool,
}

/// Runs background coaching checks for one live meeting without blocking recording.
pub struct LiveCoachSession {
    shared: Arc<SessionShared>,
    worker: Mutex<Option<JoinHandle<()>>>,
}

impl LiveCoachSession {
    pub fn new(meeting_id: impl Into<String>, folder: PathBuf, brief: CoachBrief, options: LiveCoachOptions) -> Self {
        let cfg = (options.settings)();
        let can_auto_start = cfg.enabled && !brief.is_empty() && (options.provider_factory)().is_some();
        let mut state = CoachState::with_status(meeting_id, if can_auto_start { "watching" } else { "idle" });
        state.active = can_auto_start;
        state.context = brief.context.clone();
        state.points = brief.points.clone();

        if !brief.is_empty() {
            persist_state(&folder, &state);
        }

        let shared = Arc::new(SessionShared {
            inner: Mutex::new(SessionInner {
                folder,
                state,
                entries: BTreeMap::new(),
                entry_keys: HashMap::new(),
                names: HashMap::new(),
                conversation: Vec::new(),
                last_sent_entry_id: -1,
                last_check_monotonic: None,
                next_retry_at: 0.0,
                failures: 0,
                brief_dirty: false,
                pending_dismissals: Vec::new(),
                manual_requested: false,
                suggestion_counter: 0,
                point_nudge_cooldown_until: HashMap::new(),
                recent_suggestion_until: HashMap::new(),
            }),
            settings: options.settings,
            provider_factory: options.provider_factory,
            publish: options.publish,
            clock: options.clock,
            monotonic: options.monotonic,
            wake: (Mutex::new(false), Condvar::new()),
            stopping: AtomicBool::new(false),
            finished: (Mutex::new(!options.start_worker), Condvar::new()),
        });

        let handle = if options.start_worker {
            let worker_shared = Arc::clone(&shared);
            thread::Builder::new().name("meeting-coach".into()).spawn(move || run_worker(&worker_shared)).ok()
        } else {
            None
        };

        Self { shared, worker: Mutex::new(handle) }
    }

    pub fn meeting_id(&self) -> String {
        self.shared.inner.lock().unwrap_or_else(|e| e.into_inner()).state.meeting_id.clone()
    }

    pub fn folder(&self) -> PathBuf {
        self.shared.inner.lock().unwrap_or_else(|e| e.into_inner()).folder.clone()
    }

    pub fn snapshot(&self) -> CoachState {
        self.shared.inner.lock().unwrap_or_else(|e| e.into_inner()).state.clone()
    }

    /// Record a new or updated transcript utterance from the live meeting.
    pub fn on_entry(&self, id: i64, key: &str, start: f64, text: &str) {
        let trimmed = strip(text);
        if trimmed.is_empty() {
            return;
        }
        let start_s = if start.is_finite() { start } else { 0.0 };
        {
            let mut inner = self.shared.inner.lock().unwrap_or_else(|e| e.into_inner());
            let speaker = speaker_label_locked(&inner.names, key);
            inner.entry_keys.insert(id, key.to_owned());
            inner.entries.insert(id, TranscriptLine { id, speaker, start: start_s, text: trimmed.to_owned() });
        }
        wake_worker(&self.shared);
    }

    pub fn on_entry_json(&self, raw: &Value) {
        let Some(obj) = raw.as_object() else {
            return;
        };
        let Some(id) = obj.get("id").and_then(Value::as_i64) else {
            return;
        };
        let text = obj.get("text").and_then(Value::as_str).unwrap_or("");
        let key = obj.get("key").and_then(Value::as_str).unwrap_or("");
        let start = obj.get("start").and_then(Value::as_f64).unwrap_or(0.0);
        self.on_entry(id, key, start, text);
    }

    pub fn on_names(&self, names: HashMap<String, String>) {
        let mut inner = self.shared.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.names = names;
        let ids: Vec<i64> = inner.entries.keys().copied().collect();
        for id in ids {
            if let Some(key) = inner.entry_keys.get(&id).cloned()
                && !key.is_empty()
            {
                let label = speaker_label_locked(&inner.names, &key);
                if let Some(line) = inner.entries.get_mut(&id) {
                    line.speaker = label;
                }
            }
        }
    }

    /// Edit goal/context or points mid-meeting, preserving existing statuses for matching point IDs.
    pub fn update_brief(&self, brief: CoachBrief) -> CoachState {
        let payload = {
            let mut inner = self.shared.inner.lock().unwrap_or_else(|e| e.into_inner());
            let existing: HashMap<String, CoachPoint> =
                inner.state.points.iter().map(|p| (p.id.clone(), p.clone())).collect();
            let merged: Vec<CoachPoint> = brief
                .points
                .into_iter()
                .map(|point| match existing.get(&point.id) {
                    Some(prior) => CoachPoint {
                        id: point.id,
                        text: point.text,
                        status: prior.status.clone(),
                        note: prior.note.clone(),
                        entry_id: prior.entry_id,
                        entry_time: prior.entry_time,
                        manual: prior.manual,
                    },
                    None => point,
                })
                .collect();
            inner.state.context = brief.context;
            inner.state.points = merged;
            inner.brief_dirty = true;
            inner.point_nudge_cooldown_until.clear();
            if !inner.state.active && inner.state.status == "idle" && inner.state.has_brief() {
                let cfg = (self.shared.settings)();
                if cfg.enabled && (self.shared.provider_factory)().is_some() {
                    inner.state.active = true;
                    inner.state.status = "watching".to_owned();
                    inner.state.error.clear();
                }
            }
            persist_state(&inner.folder, &inner.state);
            inner.state.clone()
        };
        publish_state(&self.shared, payload.clone());
        wake_worker(&self.shared);
        payload
    }

    pub fn set_point_status(&self, point_id: &str, status: &str) -> Result<CoachState, SessionError> {
        if !POINT_STATUSES.contains(&status) {
            return Err(SessionError::Invalid(format!("Unknown point status: {status}")));
        }
        let payload = {
            let mut inner = self.shared.inner.lock().unwrap_or_else(|e| e.into_inner());
            let Some(target) = inner.state.points.iter_mut().find(|p| p.id == point_id) else {
                return Err(SessionError::PointNotFound(point_id.to_owned()));
            };
            target.status = status.to_owned();
            target.manual = true;
            if status == "open" {
                target.note.clear();
                target.entry_id = None;
                target.entry_time = None;
            }
            inner.brief_dirty = true;
            persist_state(&inner.folder, &inner.state);
            inner.state.clone()
        };
        publish_state(&self.shared, payload.clone());
        Ok(payload)
    }

    pub fn dismiss_suggestion(&self, suggestion_id: &str) -> CoachState {
        let payload = {
            let mut inner = self.shared.inner.lock().unwrap_or_else(|e| e.into_inner());
            let mut kept = Vec::new();
            let existing = std::mem::take(&mut inner.state.suggestions);
            for item in existing {
                if item.id == suggestion_id {
                    let key = normalize_suggestion_key(&item.text);
                    if !key.is_empty() && !inner.state.dismissed.contains(&key) {
                        inner.state.dismissed.push(key);
                        if inner.state.dismissed.len() > MAX_DISMISSED {
                            let drop_count = inner.state.dismissed.len() - MAX_DISMISSED;
                            inner.state.dismissed.drain(..drop_count);
                        }
                        inner.pending_dismissals.push(item.text);
                    }
                } else {
                    kept.push(item);
                }
            }
            inner.state.suggestions = kept;
            persist_state(&inner.folder, &inner.state);
            inner.state.clone()
        };
        publish_state(&self.shared, payload.clone());
        payload
    }

    pub fn pause(&self) -> CoachState {
        let payload = {
            let mut inner = self.shared.inner.lock().unwrap_or_else(|e| e.into_inner());
            inner.state.active = false;
            inner.state.status = "paused".to_owned();
            inner.state.error.clear();
            inner.manual_requested = false;
            persist_state(&inner.folder, &inner.state);
            inner.state.clone()
        };
        publish_state(&self.shared, payload.clone());
        payload
    }

    pub fn resume(&self) -> Result<CoachState, SessionError> {
        let payload = {
            let mut inner = self.shared.inner.lock().unwrap_or_else(|e| e.into_inner());
            if !(self.shared.settings)().enabled {
                return Err(SessionError::Invalid("Turn on the coach in Settings first.".to_owned()));
            }
            if (self.shared.provider_factory)().is_none() {
                return Err(SessionError::Invalid("Add your Claude API key in Settings first.".to_owned()));
            }
            inner.state.active = true;
            inner.state.status = "watching".to_owned();
            inner.state.error.clear();
            inner.failures = 0;
            inner.next_retry_at = 0.0;
            persist_state(&inner.folder, &inner.state);
            inner.state.clone()
        };
        publish_state(&self.shared, payload.clone());
        wake_worker(&self.shared);
        Ok(payload)
    }

    /// Trigger an immediate check right now, bypassing interval and word thresholds.
    pub fn request_nudge(&self) -> Result<CoachState, SessionError> {
        let payload = {
            let mut inner = self.shared.inner.lock().unwrap_or_else(|e| e.into_inner());
            if !(self.shared.settings)().enabled {
                return Err(SessionError::Invalid("Turn on the coach in Settings first.".to_owned()));
            }
            if (self.shared.provider_factory)().is_none() {
                return Err(SessionError::Invalid("Add your Claude API key in Settings first.".to_owned()));
            }
            if inner.state.status == "cap_reached" {
                return Err(SessionError::Invalid(
                    "This meeting reached your spending limit. Raise it in Settings to carry on.".to_owned(),
                ));
            }
            inner.state.active = true;
            if inner.state.status != "thinking" {
                inner.state.status = "watching".to_owned();
            }
            inner.state.error.clear();
            inner.next_retry_at = 0.0;
            inner.manual_requested = true;
            persist_state(&inner.folder, &inner.state);
            inner.state.clone()
        };
        publish_state(&self.shared, payload.clone());
        wake_worker(&self.shared);
        Ok(payload)
    }

    /// Execute one coaching cycle if due; exposed for deterministic unit testing.
    pub fn run_once(&self) -> bool {
        run_once_shared(&self.shared)
    }

    /// Stop background checks and flush final `coach.json` before the meeting folder may be renamed.
    pub fn finish(&self) {
        self.shared.stopping.store(true, Ordering::Release);
        wake_worker(&self.shared);
        let worker = self.worker.lock().unwrap_or_else(|e| e.into_inner()).take();
        if let Some(handle) = worker {
            let (lock, cvar) = &self.shared.finished;
            let guard = lock.lock().unwrap_or_else(|e| e.into_inner());
            let (done, _) = cvar
                .wait_timeout_while(guard, FINISH_JOIN_TIMEOUT, |finished| !*finished)
                .unwrap_or_else(|e| e.into_inner());
            if *done {
                let _ = handle.join();
            }
        }
        let payload = {
            let mut inner = self.shared.inner.lock().unwrap_or_else(|e| e.into_inner());
            inner.state.active = false;
            if inner.state.has_brief() || inner.state.usage.checks > 0 {
                inner.state.status = "saved".to_owned();
                persist_state(&inner.folder, &inner.state);
            }
            inner.state.clone()
        };
        publish_state(&self.shared, payload);
    }

    /// Follow a meeting folder after a rename on save.
    pub fn rebind_folder(&self, new_id: impl Into<String>, new_folder: PathBuf) {
        let mut inner = self.shared.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.state.meeting_id = new_id.into();
        inner.folder = new_folder;
        if inner.state.has_brief() || inner.state.usage.checks > 0 {
            persist_state(&inner.folder, &inner.state);
        }
    }
}

fn wake_worker(shared: &SessionShared) {
    let (lock, cvar) = &shared.wake;
    let mut woken = lock.lock().unwrap_or_else(|e| e.into_inner());
    *woken = true;
    cvar.notify_all();
}

struct FinishedGuard<'a>(&'a SessionShared);

impl Drop for FinishedGuard<'_> {
    fn drop(&mut self) {
        let (lock, cvar) = &self.0.finished;
        let mut done = lock.lock().unwrap_or_else(|e| e.into_inner());
        *done = true;
        cvar.notify_all();
    }
}

fn run_worker(shared: &SessionShared) {
    let _done = FinishedGuard(shared);
    while !shared.stopping.load(Ordering::Acquire) {
        {
            let (lock, cvar) = &shared.wake;
            let mut woken = lock.lock().unwrap_or_else(|e| e.into_inner());
            if !*woken {
                let (guard, _) = cvar.wait_timeout(woken, POLL_SLICE).unwrap_or_else(|e| e.into_inner());
                woken = guard;
            }
            *woken = false;
        }
        if shared.stopping.load(Ordering::Acquire) {
            break;
        }
        if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            run_once_shared(shared);
        }))
        .is_err()
        {
            log::error!("Meeting coach check recovered from an unexpected panic.");
            let snapshot = {
                let mut inner = shared.inner.lock().unwrap_or_else(|e| e.into_inner());
                if shared.stopping.load(Ordering::Acquire) {
                    continue;
                }
                let backoff = BACKOFF_SCHEDULE[inner.failures.min(BACKOFF_SCHEDULE.len() - 1)];
                inner.failures += 1;
                inner.next_retry_at = (shared.monotonic)() + backoff;
                inner.state.error = "Meeting coach ran into an unexpected error and will retry shortly.".to_owned();
                if inner.state.status == "thinking" || inner.state.active {
                    inner.state.status = if inner.state.active { "watching".to_owned() } else { "paused".to_owned() };
                }
                persist_state(&inner.folder, &inner.state);
                inner.state.clone()
            };
            publish_state(shared, snapshot);
        }
    }
}

fn run_once_shared(shared: &SessionShared) -> bool {
    let Some(plan) = plan_next_check(shared) else {
        return false;
    };
    let schema = coach_response_schema();
    match plan.provider.check(COACH_SYSTEM_PROMPT, &plan.messages, &schema, &plan.model) {
        Ok(reply) => {
            apply_reply(shared, reply, plan.highest_id, plan.is_first, plan.delta_turn, plan.manual);
            true
        }
        Err(err) => {
            record_provider_error(shared, &err, &plan.model);
            false
        }
    }
}

fn plan_next_check(shared: &SessionShared) -> Option<CheckPlan> {
    let (plan, to_publish) = plan_next_check_locked(shared);
    if let Some(state) = to_publish {
        publish_state(shared, state);
    }
    plan
}

fn plan_next_check_locked(shared: &SessionShared) -> (Option<CheckPlan>, Option<CoachState>) {
    let mut inner = shared.inner.lock().unwrap_or_else(|e| e.into_inner());
    if shared.stopping.load(Ordering::Acquire) || !inner.state.active {
        return (None, None);
    }
    let cfg = (shared.settings)();
    if !cfg.enabled {
        inner.state.active = false;
        inner.state.status = "paused".to_owned();
        return (None, None);
    }
    if cfg.max_cost_usd > 0.0 && inner.state.usage.estimated_cost_usd >= cfg.max_cost_usd {
        inner.state.active = false;
        inner.state.status = "cap_reached".to_owned();
        inner.state.error = format!(
            "This meeting reached your ${:.2} spending limit. Raise it in Settings to carry on.",
            cfg.max_cost_usd
        );
        persist_state(&inner.folder, &inner.state);
        return (None, Some(inner.state.clone()));
    }

    let now = (shared.monotonic)();
    let manual = inner.manual_requested;
    if !manual && now < inner.next_retry_at {
        return (None, None);
    }
    let ordered: Vec<TranscriptLine> = inner.entries.values().cloned().collect();
    let new_lines: Vec<TranscriptLine> =
        ordered.iter().filter(|line| line.id > inner.last_sent_entry_id).cloned().collect();
    let new_words: usize = new_lines.iter().map(|line| line.text.split_whitespace().count()).sum();
    let interval = f64::from(cfg.interval_seconds);
    let elapsed = match inner.last_check_monotonic {
        Some(prev) => now - prev,
        None => interval,
    };

    if !manual {
        if new_lines.is_empty() {
            return (None, None);
        }
        let quiet_ready = elapsed >= QUIET_TURN_SECONDS.max(interval);
        if elapsed < interval || (new_words < MIN_NEW_WORDS && !quiet_ready) {
            return (None, None);
        }
    } else if new_lines.is_empty() && !inner.state.has_brief() && ordered.is_empty() {
        inner.manual_requested = false;
        return (None, None);
    }

    let Some(provider) = (shared.provider_factory)() else {
        inner.manual_requested = false;
        inner.state.active = false;
        inner.state.status = "error".to_owned();
        inner.state.error = "Add your Claude API key in Settings.".to_owned();
        persist_state(&inner.folder, &inner.state);
        return (None, Some(inner.state.clone()));
    };

    let mut is_first = inner.conversation.is_empty();
    let (delta_turn, request_messages) = if is_first {
        let turn =
            build_initial_turn(&inner.state.context, &inner.state.points, &ordered, &inner.state.dismissed, manual);
        let msgs = vec![ChatMessage::user(turn.clone())];
        (turn, msgs)
    } else {
        let brief_delta = if inner.brief_dirty {
            format_brief_block(&inner.state.context, &inner.state.points)
        } else {
            String::new()
        };
        let turn = build_delta_turn(&new_lines, &brief_delta, &inner.pending_dismissals, manual);
        let base = compact_conversation_if_needed(
            inner.conversation.clone(),
            &inner.state.context,
            &inner.state.points,
            &ordered,
            &inner.state.dismissed,
            MAX_CONVERSATION_CHARS,
        );
        if base.len() == 1 && inner.conversation.len() > 1 {
            is_first = true;
            let rebuilt_turn = base[0].content.clone();
            (rebuilt_turn, base)
        } else {
            let mut msgs = base;
            msgs.push(ChatMessage::user(turn.clone()));
            (turn, msgs)
        }
    };

    inner.manual_requested = false;
    inner.state.status = "thinking".to_owned();
    inner.state.error.clear();
    let highest_id = ordered.last().map_or(inner.last_sent_entry_id, |line| line.id);
    let thinking = inner.state.clone();
    (
        Some(CheckPlan {
            provider,
            model: cfg.model,
            messages: request_messages,
            highest_id,
            is_first,
            delta_turn,
            manual,
        }),
        Some(thinking),
    )
}

fn apply_reply(
    shared: &SessionShared,
    reply: CoachReply,
    highest_id: i64,
    is_first: bool,
    user_turn: String,
    manual: bool,
) {
    let payload = {
        let mut inner = shared.inner.lock().unwrap_or_else(|e| e.into_inner());
        if shared.stopping.load(Ordering::Acquire) {
            return;
        }
        let now = (shared.monotonic)();
        inner.last_check_monotonic = Some(now);
        inner.last_sent_entry_id = inner.last_sent_entry_id.max(highest_id);
        inner.failures = 0;
        inner.next_retry_at = 0.0;
        inner.brief_dirty = false;
        inner.pending_dismissals.clear();

        if is_first {
            inner.conversation = vec![ChatMessage::user(user_turn), ChatMessage::assistant(reply.raw_text)];
        } else {
            inner.conversation.push(ChatMessage::user(user_turn));
            inner.conversation.push(ChatMessage::assistant(reply.raw_text));
        }

        let changed_points = apply_point_updates_locked(&mut inner, &reply.point_updates);
        let stamp = (shared.clock)();
        apply_suggestions_locked(&mut inner, &reply.suggestions, now, manual, &changed_points, &stamp);

        inner.state.usage.add(&reply.model, &reply.usage, true);
        inner.state.last_checked_at = stamp;
        inner.state.error.clear();

        let cap = (shared.settings)().max_cost_usd;
        if cap > 0.0 && inner.state.usage.estimated_cost_usd >= cap {
            inner.state.active = false;
            inner.state.status = "cap_reached".to_owned();
            inner.state.error =
                format!("This meeting reached your ${cap:.2} spending limit. Raise it in Settings to carry on.");
        } else {
            inner.state.status = if inner.state.active { "watching".to_owned() } else { "paused".to_owned() };
        }
        persist_state(&inner.folder, &inner.state);
        inner.state.clone()
    };
    publish_state(shared, payload);
}

fn apply_point_updates_locked(inner: &mut SessionInner, updates: &[PointUpdate]) -> HashSet<String> {
    let mut changed = HashSet::new();
    for update in updates {
        let Some(point) = inner.state.points.iter_mut().find(|p| p.id == update.id) else {
            continue;
        };
        if point.manual {
            continue;
        }
        if point.status != update.status {
            changed.insert(point.id.clone());
        }
        point.status = update.status.clone();
        point.note = update.note.clone();
        if let Some(entry_id) = update.entry_id
            && let Some(line) = inner.entries.get(&entry_id)
        {
            point.entry_id = Some(entry_id);
            point.entry_time = Some(line.start);
        } else if update.status == "open" {
            point.entry_id = None;
            point.entry_time = None;
        }
    }
    changed
}

fn apply_suggestions_locked(
    inner: &mut SessionInner,
    drafts: &[SuggestionDraft],
    now: f64,
    manual: bool,
    changed_points: &HashSet<String>,
    stamp: &str,
) {
    for point_id in changed_points {
        inner.point_nudge_cooldown_until.remove(point_id);
    }
    inner.recent_suggestion_until.retain(|_, until| *until > now);

    let dismissed_keys: HashSet<&str> = inner.state.dismissed.iter().map(String::as_str).collect();
    let existing_by_key: HashMap<String, CoachSuggestion> =
        inner.state.suggestions.iter().map(|item| (normalize_suggestion_key(&item.text), item.clone())).collect();
    let valid_points: HashSet<&str> = inner.state.points.iter().map(|p| p.id.as_str()).collect();
    let mut seen_keys = HashSet::new();
    let mut fresh = Vec::new();

    for draft in drafts {
        let key = normalize_suggestion_key(&draft.text);
        if key.is_empty() || dismissed_keys.contains(key.as_str()) || seen_keys.contains(&key) {
            continue;
        }
        let point_id = draft.point_id.as_deref().filter(|pid| valid_points.contains(pid)).map(str::to_owned);
        if !manual {
            if let Some(pid) = point_id.as_deref()
                && now < *inner.point_nudge_cooldown_until.get(pid).unwrap_or(&0.0)
            {
                continue;
            }
            if now < *inner.recent_suggestion_until.get(&key).unwrap_or(&0.0) {
                continue;
            }
        }
        seen_keys.insert(key.clone());
        inner.recent_suggestion_until.insert(key.clone(), now + NUDGE_COOLDOWN_SECONDS);
        if let Some(pid) = &point_id {
            inner.point_nudge_cooldown_until.insert(pid.clone(), now + NUDGE_COOLDOWN_SECONDS);
        }
        if let Some(prior) = existing_by_key.get(&key) {
            fresh.push(CoachSuggestion {
                id: prior.id.clone(),
                kind: draft.kind.clone(),
                text: draft.text.clone(),
                point_id,
                created_at: prior.created_at.clone(),
            });
        } else {
            inner.suggestion_counter += 1;
            fresh.push(CoachSuggestion {
                id: format!("s{}", inner.suggestion_counter),
                kind: draft.kind.clone(),
                text: draft.text.clone(),
                point_id,
                created_at: stamp.to_owned(),
            });
        }
        if fresh.len() >= MAX_SUGGESTIONS {
            break;
        }
    }
    inner.state.suggestions = fresh;
}

fn record_provider_error(shared: &SessionShared, err: &CoachProviderError, model: &str) {
    let payload = {
        let mut inner = shared.inner.lock().unwrap_or_else(|e| e.into_inner());
        if shared.stopping.load(Ordering::Acquire) {
            return;
        }
        if let Some(usage) = err.usage {
            inner.state.usage.add(model, &usage, false);
        }
        inner.state.error = err.message.clone();
        if err.auth_failed || !err.retryable {
            inner.state.active = false;
            inner.state.status = "error".to_owned();
        } else {
            let backoff = BACKOFF_SCHEDULE[inner.failures.min(BACKOFF_SCHEDULE.len() - 1)];
            inner.failures += 1;
            inner.next_retry_at = (shared.monotonic)() + backoff;
            inner.state.status = if inner.state.active { "watching".to_owned() } else { "paused".to_owned() };
        }
        persist_state(&inner.folder, &inner.state);
        inner.state.clone()
    };
    publish_state(shared, payload);
}

fn speaker_label_locked(names: &HashMap<String, String>, key: &str) -> String {
    if let Some(name) = names.get(key) {
        let trimmed = strip(name);
        if !trimmed.is_empty() {
            return trimmed.to_owned();
        }
    }
    default_speaker_label(key)
}

fn persist_state(folder: &Path, state: &CoachState) {
    if let Err(error) = save_coach_state(folder, state) {
        log::warn!("Could not save coach state to {}: {error}", folder.display());
    }
}

fn publish_state(shared: &SessionShared, state: CoachState) {
    let id = state.meeting_id.clone();
    (shared.publish)(CoachEvent::State { id, coach: Box::new(state) });
}
