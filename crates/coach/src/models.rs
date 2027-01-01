//! Data types, settings, pricing and JSON serialization for the meeting coach.

use std::collections::HashSet;

use serde::{Deserialize, Serialize, Serializer};
use serde_json::Value;

use crate::util::{fold, rounded, strip, take_chars};

pub const COACH_MODELS: [&str; 4] = ["claude-sonnet-5-6", "claude-opus-5-5", "claude-opus-5-6", "claude-fable-5-2"];
pub const DEFAULT_COACH_MODEL: &str = "claude-opus-5-5";
pub const DEFAULT_INTERVAL_SECONDS: u32 = 25;
pub const MIN_INTERVAL_SECONDS: u32 = 10;
pub const MAX_INTERVAL_SECONDS: u32 = 120;
pub const DEFAULT_MAX_COST_USD: f64 = 2.5;
pub const MAX_SUGGESTIONS: usize = 3;
pub const MAX_DISMISSED: usize = 50;
pub const MAX_CONTEXT_CHARS: usize = 8_000;
pub const MAX_POINTS: usize = 40;
pub const MAX_POINT_CHARS: usize = 240;
pub const POINT_STATUSES: [&str; 3] = ["open", "partial", "covered"];
pub const SUGGESTION_KINDS: [&str; 3] = ["ask", "steer", "watch"];
pub const COACH_JSON: &str = "coach.json";
pub const COACH_DRAFT_JSON: &str = "coach_draft.json";

/// Reasoning effort paired with `model` for live coaching and summaries.
pub fn effort_for_model(model: &str) -> &'static str {
    match model {
        "claude-fable-5-2" => "medium",
        _ => "low",
    }
}

/// Migrate retired model IDs to their same-price replacement.
pub fn migrate_coach_model(model: &str) -> &str {
    match model {
        "claude-sonnet-5-5" => "claude-sonnet-5-6",
        other => other,
    }
}

/// Whether `model` is one of the currently offered coach models.
pub fn is_allowed_coach_model(model: &str) -> bool {
    COACH_MODELS.contains(&model)
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CoachSettings {
    pub enabled: bool,
    pub model: String,
    pub interval_seconds: u32,
    pub max_cost_usd: f64,
    pub auto_summarize: bool,
}

impl Default for CoachSettings {
    fn default() -> Self {
        Self {
            enabled: false,
            model: DEFAULT_COACH_MODEL.to_owned(),
            interval_seconds: DEFAULT_INTERVAL_SECONDS,
            max_cost_usd: DEFAULT_MAX_COST_USD,
            auto_summarize: false,
        }
    }
}

impl CoachSettings {
    /// Read coach settings from a dotted-key getter, falling back to safe defaults for missing or bad values.
    pub fn from_getter(get: impl Fn(&str) -> Option<Value>) -> Self {
        let enabled = get("coach.enabled") == Some(Value::Bool(true));
        let model = get("coach.model")
            .and_then(|v| v.as_str().map(str::to_owned))
            .map(|m| migrate_coach_model(&m).to_owned())
            .filter(|m| is_allowed_coach_model(m))
            .unwrap_or_else(|| DEFAULT_COACH_MODEL.to_owned());
        let interval_seconds = clamp_interval(get("coach.interval_seconds").as_ref());
        let max_cost_usd = clamp_cost(get("coach.max_cost_usd").as_ref());
        let auto_summarize = get("coach.auto_summarize") == Some(Value::Bool(true));
        Self { enabled, model, interval_seconds, max_cost_usd, auto_summarize }
    }
}

fn clamp_interval(raw: Option<&Value>) -> u32 {
    let Some(Value::Number(num)) = raw else {
        return DEFAULT_INTERVAL_SECONDS;
    };
    let Some(val) = num.as_f64().filter(|v| v.is_finite()) else {
        return DEFAULT_INTERVAL_SECONDS;
    };
    let truncated = val.trunc();
    if truncated <= f64::from(MIN_INTERVAL_SECONDS) {
        MIN_INTERVAL_SECONDS
    } else if truncated >= f64::from(MAX_INTERVAL_SECONDS) {
        MAX_INTERVAL_SECONDS
    } else {
        truncated as u32
    }
}

fn clamp_cost(raw: Option<&Value>) -> f64 {
    let Some(Value::Number(num)) = raw else {
        return DEFAULT_MAX_COST_USD;
    };
    let Some(val) = num.as_f64().filter(|v| v.is_finite() && *v >= 0.0) else {
        return DEFAULT_MAX_COST_USD;
    };
    rounded(val, 4)
}

/// USD per million tokens: `(input, cache_write_5m, cache_read, output)`.
fn model_rates(model: &str) -> (f64, f64, f64, f64) {
    match model {
        "claude-fable-5-2" => (8.00, 10.00, 0.20, 40.00),
        "claude-opus-5-6" | "claude-opus-5-5" => (4.00, 5.00, 0.20, 20.00),
        "claude-sonnet-5-6" | "claude-sonnet-5-5" => (2.00, 2.50, 0.10, 10.00),
        "claude-haiku-5-5" => (0.10, 0.125, 0.01, 0.50),
        _ => (4.00, 5.00, 0.20, 20.00),
    }
}

/// Estimated Anthropic API cost in USD for one request.
pub fn estimate_cost_usd(
    model: &str,
    input_tokens: u64,
    cache_write_tokens: u64,
    cache_read_tokens: u64,
    output_tokens: u64,
) -> f64 {
    let (in_rate, write_rate, read_rate, out_rate) = model_rates(model);
    let total_input = input_tokens.saturating_add(cache_write_tokens).saturating_add(cache_read_tokens);
    let scale = if model == "claude-haiku-5-5" && total_input > 100_000 { 5.0 } else { 1.0 };
    let cost = (input_tokens as f64 * in_rate * scale
        + cache_write_tokens as f64 * write_rate * scale
        + cache_read_tokens as f64 * read_rate * scale
        + output_tokens as f64 * out_rate * scale)
        / 1_000_000.0;
    cost.max(0.0)
}

/// Canonical lowercase key used to suppress duplicate and dismissed suggestions.
pub fn normalize_suggestion_key(text: &str) -> String {
    let folded = fold(text);
    let mut cleaned = String::with_capacity(folded.len());
    let mut prev_space = true;
    for ch in folded.chars() {
        let keep = ch.is_alphanumeric() || ch == '_';
        if keep {
            cleaned.push(ch);
            prev_space = false;
        } else if !prev_space {
            cleaned.push(' ');
            prev_space = true;
        }
    }
    cleaned.trim_end().to_owned()
}

#[derive(Clone, Debug, PartialEq)]
pub struct TranscriptLine {
    pub id: i64,
    pub speaker: String,
    pub start: f64,
    pub text: String,
}

fn serialize_entry_time<S: Serializer>(value: &Option<f64>, serializer: S) -> Result<S::Ok, S::Error> {
    match value {
        Some(v) => serializer.serialize_f64(rounded(*v, 1)),
        None => serializer.serialize_none(),
    }
}

fn serialize_cost_4dp<S: Serializer>(value: &f64, serializer: S) -> Result<S::Ok, S::Error> {
    serializer.serialize_f64(rounded(*value, 4))
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct CoachPoint {
    pub id: String,
    pub text: String,
    pub status: String,
    pub note: String,
    pub entry_id: Option<i64>,
    #[serde(serialize_with = "serialize_entry_time")]
    pub entry_time: Option<f64>,
    pub manual: bool,
}

impl CoachPoint {
    pub fn open(id: impl Into<String>, text: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            text: text.into(),
            status: "open".to_owned(),
            note: String::new(),
            entry_id: None,
            entry_time: None,
            manual: false,
        }
    }

    pub fn from_json(raw: &Value, fallback_id: &str) -> Option<Self> {
        let obj = raw.as_object()?;
        let text = take_chars(strip(&value_as_string(obj.get("text"))), MAX_POINT_CHARS);
        if text.is_empty() {
            return None;
        }
        let raw_id = strip(&value_as_string(obj.get("id"))).to_owned();
        let id = if raw_id.is_empty() { fallback_id.to_owned() } else { raw_id };
        let status = obj
            .get("status")
            .and_then(Value::as_str)
            .filter(|s| POINT_STATUSES.contains(s))
            .unwrap_or("open")
            .to_owned();
        let note = take_chars(strip(&value_as_string(obj.get("note"))), 240);
        let entry_id = obj.get("entry_id").and_then(Value::as_i64).filter(|&id| id >= 0);
        let entry_time = obj.get("entry_time").and_then(Value::as_f64).filter(|v| v.is_finite()).map(|v| v.max(0.0));
        let manual = obj.get("manual") == Some(&Value::Bool(true));
        Some(Self { id, text, status, note, entry_id, entry_time, manual })
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct CoachSuggestion {
    pub id: String,
    pub kind: String,
    pub text: String,
    pub point_id: Option<String>,
    pub created_at: String,
}

impl CoachSuggestion {
    pub fn from_json(raw: &Value, fallback_id: &str) -> Option<Self> {
        let obj = raw.as_object()?;
        let text = take_chars(strip(&value_as_string(obj.get("text"))), 240);
        if text.is_empty() {
            return None;
        }
        let kind = obj
            .get("kind")
            .and_then(Value::as_str)
            .filter(|k| SUGGESTION_KINDS.contains(k))
            .unwrap_or("steer")
            .to_owned();
        let raw_id = strip(&value_as_string(obj.get("id"))).to_owned();
        let id = if raw_id.is_empty() { fallback_id.to_owned() } else { raw_id };
        let point_id =
            obj.get("point_id").and_then(Value::as_str).map(strip).filter(|s| !s.is_empty()).map(str::to_owned);
        let created_at = strip(&value_as_string(obj.get("created_at"))).to_owned();
        Some(Self { id, kind, text, point_id, created_at })
    }
}

#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct CoachUsage {
    pub checks: u64,
    pub input_tokens: u64,
    pub cache_read_tokens: u64,
    pub cache_write_tokens: u64,
    pub output_tokens: u64,
    #[serde(serialize_with = "serialize_cost_4dp")]
    pub estimated_cost_usd: f64,
}

impl CoachUsage {
    pub fn add(&mut self, model: &str, used: &TokenUsage, count_check: bool) -> f64 {
        let delta = estimate_cost_usd(
            model,
            used.input_tokens,
            used.cache_write_tokens,
            used.cache_read_tokens,
            used.output_tokens,
        );
        if count_check {
            self.checks = self.checks.saturating_add(1);
        }
        self.input_tokens = self.input_tokens.saturating_add(used.input_tokens);
        self.cache_write_tokens = self.cache_write_tokens.saturating_add(used.cache_write_tokens);
        self.cache_read_tokens = self.cache_read_tokens.saturating_add(used.cache_read_tokens);
        self.output_tokens = self.output_tokens.saturating_add(used.output_tokens);
        self.estimated_cost_usd = rounded(self.estimated_cost_usd + delta, 6);
        delta
    }

    pub fn from_json(raw: Option<&Value>) -> Self {
        let Some(obj) = raw.and_then(Value::as_object) else {
            return Self::default();
        };
        Self {
            checks: nonneg_u64(obj.get("checks")),
            input_tokens: nonneg_u64(obj.get("input_tokens")),
            cache_read_tokens: nonneg_u64(obj.get("cache_read_tokens")),
            cache_write_tokens: nonneg_u64(obj.get("cache_write_tokens")),
            output_tokens: nonneg_u64(obj.get("output_tokens")),
            estimated_cost_usd: nonneg_f64(obj.get("estimated_cost_usd")),
        }
    }
}

fn nonneg_u64(raw: Option<&Value>) -> u64 {
    raw.and_then(Value::as_u64).unwrap_or(0)
}

fn nonneg_f64(raw: Option<&Value>) -> f64 {
    raw.and_then(Value::as_f64).filter(|v| v.is_finite() && *v >= 0.0).unwrap_or(0.0)
}

fn value_as_string(raw: Option<&Value>) -> String {
    match raw {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(s)) => s.clone(),
        Some(other) => other.to_string(),
    }
}

/// Pre-meeting or mid-meeting brief: freeform goal/context plus numbered points to hit.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct CoachBrief {
    pub context: String,
    pub points: Vec<CoachPoint>,
}

impl CoachBrief {
    pub fn is_empty(&self) -> bool {
        strip(&self.context).is_empty() && self.points.is_empty()
    }

    pub fn from_json(raw: &Value) -> Self {
        let Some(obj) = raw.as_object() else {
            return Self::default();
        };
        let context = take_chars(strip(&value_as_string(obj.get("context"))), MAX_CONTEXT_CHARS);
        let mut points = Vec::new();
        let mut seen_ids = HashSet::new();
        if let Some(raw_points) = obj.get("points").and_then(Value::as_array) {
            for (offset, item) in raw_points.iter().enumerate() {
                if points.len() >= MAX_POINTS {
                    break;
                }
                let index = offset + 1;
                if let Some(raw_text) = item.as_str() {
                    let text = take_chars(strip(raw_text), MAX_POINT_CHARS);
                    if text.is_empty() {
                        continue;
                    }
                    let id = unique_point_id(&format!("p{index}"), &mut seen_ids);
                    points.push(CoachPoint::open(id, text));
                } else if let Some(mut parsed) = CoachPoint::from_json(item, &format!("p{index}")) {
                    parsed.id = unique_point_id(&parsed.id, &mut seen_ids);
                    points.push(parsed);
                }
            }
        }
        Self { context, points }
    }
}

fn unique_point_id(candidate: &str, seen: &mut HashSet<String>) -> String {
    let mut point_id = candidate.to_owned();
    let mut suffix = 2u32;
    while seen.contains(&point_id) {
        point_id = format!("{candidate}_{suffix}");
        suffix += 1;
    }
    seen.insert(point_id.clone());
    point_id
}

/// Coach readiness and current configuration reported by `/api/coach/status`.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct CoachStatus {
    pub enabled: bool,
    pub configured: bool,
    pub ready: bool,
    pub hint: String,
    pub model: String,
    pub interval_seconds: u32,
    pub max_cost_usd: f64,
    pub auto_summarize: bool,
}

/// Full live or saved state of the coach for one meeting.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct CoachState {
    pub meeting_id: String,
    pub status: String,
    pub active: bool,
    pub context: String,
    pub points: Vec<CoachPoint>,
    pub suggestions: Vec<CoachSuggestion>,
    pub dismissed: Vec<String>,
    pub usage: CoachUsage,
    pub error: String,
    pub last_checked_at: String,
    pub summarizing: bool,
    pub summary_error: String,
}

impl CoachState {
    pub fn idle(meeting_id: impl Into<String>) -> Self {
        Self::with_status(meeting_id, "idle")
    }

    pub fn saved(meeting_id: impl Into<String>) -> Self {
        Self::with_status(meeting_id, "saved")
    }

    pub fn with_status(meeting_id: impl Into<String>, status: impl Into<String>) -> Self {
        Self {
            meeting_id: meeting_id.into(),
            status: status.into(),
            active: false,
            context: String::new(),
            points: Vec::new(),
            suggestions: Vec::new(),
            dismissed: Vec::new(),
            usage: CoachUsage::default(),
            error: String::new(),
            last_checked_at: String::new(),
            summarizing: false,
            summary_error: String::new(),
        }
    }

    pub fn has_brief(&self) -> bool {
        !strip(&self.context).is_empty() || !self.points.is_empty()
    }

    pub fn from_json(raw: &Value, meeting_id: &str) -> Option<Self> {
        let obj = raw.as_object()?;
        let brief = CoachBrief::from_json(raw);
        let mut suggestions = Vec::new();
        if let Some(raw_suggestions) = obj.get("suggestions").and_then(Value::as_array) {
            for (offset, item) in raw_suggestions.iter().enumerate() {
                if let Some(parsed) = CoachSuggestion::from_json(item, &format!("s{}", offset + 1)) {
                    suggestions.push(parsed);
                }
                if suggestions.len() >= MAX_SUGGESTIONS {
                    break;
                }
            }
        }
        let mut dismissed: Vec<String> = obj
            .get("dismissed")
            .and_then(Value::as_array)
            .map(|items| {
                items.iter().filter_map(Value::as_str).map(strip).filter(|s| !s.is_empty()).map(str::to_owned).collect()
            })
            .unwrap_or_default();
        if dismissed.len() > MAX_DISMISSED {
            dismissed = dismissed.split_off(dismissed.len() - MAX_DISMISSED);
        }
        let status_raw = strip(&value_as_string(obj.get("status"))).to_owned();
        let status = if status_raw.is_empty() { "saved".to_owned() } else { status_raw };
        Some(Self {
            meeting_id: meeting_id.to_owned(),
            status,
            active: obj.get("active") == Some(&Value::Bool(true)),
            context: brief.context,
            points: brief.points,
            suggestions,
            dismissed,
            usage: CoachUsage::from_json(obj.get("usage")),
            error: strip(&value_as_string(obj.get("error"))).to_owned(),
            last_checked_at: strip(&value_as_string(obj.get("last_checked_at"))).to_owned(),
            summarizing: false,
            summary_error: String::new(),
        })
    }
}

/// Server-sent `coach` event shapes emitted to the UI.
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum CoachEvent {
    Status { status: CoachStatus },
    Draft { draft: CoachBrief },
    State { id: String, coach: Box<CoachState> },
    Summary { id: String, status: String, error: String },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PointUpdate {
    pub id: String,
    pub status: String,
    pub note: String,
    pub entry_id: Option<i64>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SuggestionDraft {
    pub kind: String,
    pub text: String,
    pub point_id: Option<String>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TokenUsage {
    pub input_tokens: u64,
    pub cache_write_tokens: u64,
    pub cache_read_tokens: u64,
    pub output_tokens: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CoachReply {
    pub raw_text: String,
    pub point_updates: Vec<PointUpdate>,
    pub suggestions: Vec<SuggestionDraft>,
    pub usage: TokenUsage,
    pub model: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SummaryReply {
    pub markdown: String,
    pub usage: TokenUsage,
    pub model: String,
}
