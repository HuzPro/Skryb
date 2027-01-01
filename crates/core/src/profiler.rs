//! Opt-in structured millisecond latency profiler (`profile.jsonl`), zero overhead when off.
//!
//! Never records dictated text, audio, window titles, or typed letters.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use serde_json::{Map, Value, json};

use crate::time::Stamp;
use crate::words::rounded;
use crate::{jsonl, unpoisoned};

pub const PROFILE_FILE_NAME: &str = "profile.jsonl";
pub const PROFILE_FORMAT: &str = "skryb-profile/1";
const ANOMALY_MIN_INTERVAL_SECONDS: f64 = 1.0;

type EnabledFn = Box<dyn Fn() -> bool + Send + Sync>;
type ContextFn = Box<dyn Fn() -> Map<String, Value> + Send + Sync>;
type ClockFn = Box<dyn Fn() -> f64 + Send + Sync>;

struct State {
    header_written: bool,
    last_hotkey_at: f64,
    last_hotkey_late_ms: f64,
    last_anomaly_at: HashMap<String, f64>,
    copilot_repeats_ignored: u64,
}

impl Default for State {
    fn default() -> Self {
        Self {
            header_written: false,
            last_hotkey_at: 0.0,
            last_hotkey_late_ms: 0.0,
            last_anomaly_at: HashMap::new(),
            copilot_repeats_ignored: 0,
        }
    }
}

/// Zero-overhead-when-off structured JSONL latency profiler for one Skryb session.
pub struct LatencyProfiler {
    path: Option<PathBuf>,
    enabled: EnabledFn,
    session_context: ContextFn,
    more_context: OnceLock<ContextFn>,
    clock: ClockFn,
    state: Mutex<State>,
}

impl LatencyProfiler {
    pub fn new(
        path: Option<PathBuf>,
        enabled: impl Fn() -> bool + Send + Sync + 'static,
        session_context: impl Fn() -> Map<String, Value> + Send + Sync + 'static,
    ) -> Self {
        let origin = Instant::now();
        Self::with_clock(path, enabled, session_context, move || origin.elapsed().as_secs_f64())
    }

    pub fn with_clock(
        path: Option<PathBuf>,
        enabled: impl Fn() -> bool + Send + Sync + 'static,
        session_context: impl Fn() -> Map<String, Value> + Send + Sync + 'static,
        clock: impl Fn() -> f64 + Send + Sync + 'static,
    ) -> Self {
        Self {
            path,
            enabled: Box::new(enabled),
            session_context: Box::new(session_context),
            more_context: OnceLock::new(),
            clock: Box::new(clock),
            state: Mutex::default(),
        }
    }

    pub fn disabled() -> Self {
        Self::new(None, || false, Map::new)
    }

    /// What else the first line of the file says about this PC and session. Only the first call counts.
    pub fn also_describe(&self, context: impl Fn() -> Map<String, Value> + Send + Sync + 'static) {
        let _ = self.more_context.set(Box::new(context));
    }

    pub fn is_enabled(&self) -> bool {
        self.path.is_some() && (self.enabled)()
    }

    /// Current profiler clock timestamp in seconds, matching `consume_shortcut_trigger().0`.
    pub fn now(&self) -> f64 {
        (self.clock)()
    }

    /// Remember when a shortcut fired on the hook thread so dispatch delay can be measured.
    pub fn note_shortcut_triggered(&self, late_by_seconds: f64) {
        let now = (self.clock)();
        let late_ms = (late_by_seconds * 1000.0).max(0.0);
        {
            let mut state = unpoisoned(&self.state);
            state.last_hotkey_at = now;
            state.last_hotkey_late_ms = late_ms;
        }
        if self.is_enabled() && late_ms >= 30.0 {
            let mut details = Map::new();
            details.insert("late_by_ms".into(), json!(rounded(late_ms, 1)));
            self.record_hotkey_anomaly("late_shortcut", details);
        }
    }

    /// Return `(triggered_at, late_ms)` from the most recent shortcut, or `(0.0, 0.0)`.
    pub fn consume_shortcut_trigger(&self) -> (f64, f64) {
        let mut state = unpoisoned(&self.state);
        let pair = (state.last_hotkey_at, state.last_hotkey_late_ms);
        state.last_hotkey_at = 0.0;
        state.last_hotkey_late_ms = 0.0;
        pair
    }

    pub fn note_copilot_repeat_ignored(&self) {
        if !self.is_enabled() {
            return;
        }
        unpoisoned(&self.state).copilot_repeats_ignored += 1;
    }

    pub fn take_copilot_repeats_ignored(&self) -> u64 {
        let mut state = unpoisoned(&self.state);
        std::mem::take(&mut state.copilot_repeats_ignored)
    }

    pub fn record_dictation(&self, record: Map<String, Value>) {
        if !self.is_enabled() {
            return;
        }
        let copilot_repeats = self.take_copilot_repeats_ignored();
        let mut payload = Map::new();
        payload.insert("event".into(), json!("dictation"));
        payload.insert("at".into(), json!(Stamp::now().utc_iso()));
        for (key, value) in record {
            payload.insert(key, value);
        }
        if copilot_repeats > 0 {
            payload.insert("copilot_f23_repeats_ignored".into(), json!(copilot_repeats));
        }
        self.append(Value::Object(payload));
    }

    pub fn record_hotkey_anomaly(&self, kind: &str, details: Map<String, Value>) {
        if !self.is_enabled() {
            return;
        }
        let now = (self.clock)();
        {
            let mut state = unpoisoned(&self.state);
            if kind == "late_hook"
                && state.last_anomaly_at.get(kind).is_some_and(|&prev| now - prev < ANOMALY_MIN_INTERVAL_SECONDS)
            {
                return;
            }
            state.last_anomaly_at.insert(kind.to_owned(), now);
        }
        let mut payload = Map::new();
        payload.insert("event".into(), json!("hotkey_anomaly"));
        payload.insert("at".into(), json!(Stamp::now().utc_iso()));
        payload.insert("kind".into(), json!(kind));
        for (key, value) in details {
            payload.insert(key, value);
        }
        self.append(Value::Object(payload));
    }

    pub fn record_pill_show(&self, scale: f64, prepare_ms: f64, cold: bool) {
        if !self.is_enabled() {
            return;
        }
        self.append(json!({
            "event": "pill_show",
            "at": Stamp::now().utc_iso(),
            "scale": scale,
            "prepare_ms": rounded(prepare_ms, 2),
            "cold": cold,
        }));
    }

    pub fn record_engine_event(&self, kind: &str, details: Map<String, Value>) {
        if !self.is_enabled() {
            return;
        }
        let mut payload = Map::new();
        payload.insert("event".into(), json!(kind));
        payload.insert("at".into(), json!(Stamp::now().utc_iso()));
        for (key, value) in details {
            payload.insert(key, value);
        }
        self.append(Value::Object(payload));
    }

    fn append(&self, event: Value) {
        let Some(path) = self.path.as_ref() else { return };
        let mut state = unpoisoned(&self.state);
        if !state.header_written {
            let mut header = Map::new();
            header.insert("event".into(), json!("profile_session"));
            header.insert("format".into(), json!(PROFILE_FORMAT));
            header.insert("at".into(), json!(Stamp::now().utc_iso()));
            header.extend((self.session_context)());
            if let Some(more) = self.more_context.get() {
                header.extend(more());
            }
            if write_event(path, &Value::Object(header)) {
                state.header_written = true;
            }
        }
        write_event(path, &event);
    }
}

fn write_event(path: &Path, event: &Value) -> bool {
    if let Some(parent) = path.parent()
        && let Err(error) = fs::create_dir_all(parent)
    {
        log::warn!("Profile write failed for {}: {error}", event["event"]);
        return false;
    }
    if let Err(error) = jsonl::append(path, std::slice::from_ref(event)) {
        log::warn!("Profile write failed for {}: {error}", event["event"]);
        return false;
    }
    true
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    use super::*;
    use crate::files::testing::Scratch;

    fn read_lines(path: &std::path::Path) -> Vec<Value> {
        fs::read_to_string(path)
            .unwrap()
            .lines()
            .filter(|line| !line.trim().is_empty())
            .map(|line| serde_json::from_str(line).unwrap())
            .collect()
    }

    #[test]
    fn disabled_profiler_creates_no_file_and_never_reads_context() {
        let dir = Scratch::new();
        let path = dir.join(PROFILE_FILE_NAME);
        let calls = Arc::new(AtomicUsize::new(0));
        let count = Arc::clone(&calls);
        let profiler = LatencyProfiler::new(
            Some(path.clone()),
            || false,
            move || {
                count.fetch_add(1, Ordering::Relaxed);
                Map::from_iter([("model".into(), json!("cohere"))])
            },
        );

        profiler.note_shortcut_triggered(0.1);
        profiler.note_copilot_repeat_ignored();
        profiler.record_dictation(Map::from_iter([("outcome".into(), json!("completed"))]));
        profiler.record_hotkey_anomaly("late_hook", Map::from_iter([("late_by_ms".into(), json!(80))]));
        profiler.record_pill_show(1.5, 12.3, true);
        profiler.record_engine_event("engine_loaded", Map::from_iter([("seconds".into(), json!(0.5))]));

        assert!(!path.exists());
        assert_eq!(calls.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn enabled_profiler_writes_header_once_rate_limits_hooks_and_respects_live_toggle() {
        let dir = Scratch::new();
        let path = dir.join("nested").join(PROFILE_FILE_NAME);
        let on = Arc::new(AtomicBool::new(true));
        let clock = Arc::new(Mutex::new(10.0f64));
        let (on_flag, clock_read) = (Arc::clone(&on), Arc::clone(&clock));

        let profiler = LatencyProfiler::with_clock(
            Some(path.clone()),
            move || on_flag.load(Ordering::Acquire),
            || Map::from_iter([("model".into(), json!("cohere-transcribe-2.0")), ("screen_scale".into(), json!(1.5))]),
            move || *unpoisoned(&clock_read),
        );
        profiler.also_describe(|| Map::from_iter([("device".into(), json!("AMD GPU"))]));

        profiler.note_copilot_repeat_ignored();
        profiler.note_copilot_repeat_ignored();
        profiler.record_dictation(Map::from_iter([
            ("outcome".into(), json!("completed")),
            ("audio_seconds".into(), json!(4.2)),
            ("word_count".into(), json!(9)),
        ]));
        profiler.record_pill_show(1.5, 0.954, false);
        profiler.record_hotkey_anomaly("late_hook", Map::from_iter([("late_by_ms".into(), json!(70))]));
        *unpoisoned(&clock) = 10.2;
        profiler.record_hotkey_anomaly("late_hook", Map::from_iter([("late_by_ms".into(), json!(85))]));

        on.store(false, Ordering::Release);
        profiler.record_dictation(Map::from_iter([("outcome".into(), json!("completed"))]));

        let events = read_lines(&path);
        let kinds: Vec<&str> = events.iter().map(|e| e["event"].as_str().unwrap()).collect();
        assert_eq!(kinds, ["profile_session", "dictation", "pill_show", "hotkey_anomaly"]);
        assert_eq!(events[0]["format"], PROFILE_FORMAT);
        assert_eq!((&events[0]["screen_scale"], &events[0]["device"]), (&json!(1.5), &json!("AMD GPU")));
        assert_eq!(events[1]["copilot_f23_repeats_ignored"], 2);
        assert_eq!(
            (&events[2]["scale"], &events[2]["prepare_ms"], &events[2]["cold"]),
            (&json!(1.5), &json!(0.95), &json!(false))
        );
        assert_eq!((&events[3]["kind"], &events[3]["late_by_ms"]), (&json!("late_hook"), &json!(70)));
    }

    #[test]
    fn write_failures_are_swallowed_without_panicking() {
        let dir = Scratch::new();
        let bad = dir.join("already_a_dir");
        fs::create_dir(&bad).unwrap();
        let profiler = LatencyProfiler::new(Some(bad), || true, Map::new);
        profiler.record_dictation(Map::from_iter([("outcome".into(), json!("completed"))]));
    }
}
