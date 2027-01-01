//! Prompt templates, static JSON schema, cache-friendly conversation builder and reply parser.

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::models::{
    CoachPoint, CoachState, MAX_SUGGESTIONS, POINT_STATUSES, PointUpdate, SUGGESTION_KINDS, SuggestionDraft,
    TranscriptLine,
};
use crate::util::{collapse_spaces, strip, take_chars};

pub const MAX_CONVERSATION_CHARS: usize = 280_000;
const SUMMARY_NOTES_MAX_CHARS: usize = 20_000;
const SUMMARY_TRANSCRIPT_MAX_CHARS: usize = 240_000;

pub const COACH_SYSTEM_PROMPT: &str = "\
You are a quiet, glanceable live meeting coach running alongside a real-time speech transcript.
The user is actively talking in the meeting and can only spare half a second to glance at your output.

Rules:
- Transcripts come from live speech recognition and may include minor typos or mixed English, Roman Urdu or Arabic.
- Speaker 'Me' is the user. Other speakers are the people they are talking with.
- Track the user's numbered points to hit. In point_updates, include ONLY points whose status or note changed, or points being evaluated for the first time. Use status 'open', 'partial' or 'covered'. Keep note under 10 words (empty string if open). Set entry_id to the transcript line id where it was covered or partially covered, or -1 if none.
- Never revert a point marked as manually overridden by the user.
- In suggestions, output 0 to 3 ultra-short nudges, each 5 to 15 words, plain language, no markdown.
- Suggestion kinds: 'ask' (a question to uncover missing info or hit an open point), 'steer' (transition, wrap-up or bring conversation back on track), 'watch' (risk, contradiction or commitment just made).
- Set point_id to the related point id (like 'p2') or '' if general.
- Silence beats filler: if the conversation is flowing well and nothing urgent needs saying, return an empty suggestions array.
- Never repeat or rephrase a nudge you already gave in an earlier turn unless the conversation genuinely changed.
- Do not keep nagging about the same open brief point on consecutive checks. Mention it once when there is a natural opening or near wrap-up, then stay quiet on it.
- Only surface things the user should say or catch right now. Skip post-call follow-ups (like things someone already promised to send later); those belong in the summary.
- Never repeat a suggestion the user already dismissed.";

pub const SUMMARY_SYSTEM_PROMPT: &str = "\
You write crisp, factual meeting summaries in clean Markdown.
Rules:
- Be concise and scannable: use short bullet points, not walls of prose.
- Ground every claim in the transcript and notes. Do not invent facts, dates or commitments.
- Transcripts come from speech recognition and may contain minor spelling errors or mixed languages.
- Use these Markdown sections (omit any section that has nothing to report):
  ## Overview (2 to 3 sentences)
  ## Key points
  ## Decisions
  ## Action items (who does what, and when if mentioned)
  ## Brief checklist (only if a pre-meeting brief or points to hit were provided: list what was covered and what stayed open)
- Output Markdown only, with no preamble.";

/// Static schema for Anthropic GA structured outputs (`output_config.format`).
pub fn coach_response_schema() -> Value {
    json!({
        "type": "object",
        "additionalProperties": false,
        "required": ["point_updates", "suggestions"],
        "properties": {
            "point_updates": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": false,
                    "required": ["id", "status", "note", "entry_id"],
                    "properties": {
                        "id": {"type": "string"},
                        "status": {"type": "string", "enum": POINT_STATUSES},
                        "note": {"type": "string"},
                        "entry_id": {"type": "integer"}
                    }
                }
            },
            "suggestions": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": false,
                    "required": ["kind", "text", "point_id"],
                    "properties": {
                        "kind": {"type": "string", "enum": SUGGESTION_KINDS},
                        "text": {"type": "string"},
                        "point_id": {"type": "string"}
                    }
                }
            }
        }
    })
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

impl ChatMessage {
    pub fn user(content: impl Into<String>) -> Self {
        Self { role: "user".to_owned(), content: content.into() }
    }

    pub fn assistant(content: impl Into<String>) -> Self {
        Self { role: "assistant".to_owned(), content: content.into() }
    }
}

pub fn format_timestamp(seconds: f64) -> String {
    let whole = if seconds.is_finite() && seconds > 0.0 { seconds as u64 } else { 0 };
    let hours = whole / 3600;
    let rem = whole % 3600;
    let minutes = rem / 60;
    let secs = rem % 60;
    if hours > 0 { format!("{hours}:{minutes:02}:{secs:02}") } else { format!("{minutes:02}:{secs:02}") }
}

pub fn format_transcript_lines(lines: &[TranscriptLine]) -> String {
    lines
        .iter()
        .filter(|line| !strip(&line.text).is_empty())
        .map(|line| format!("[id={} {} {}] {}", line.id, format_timestamp(line.start), line.speaker, line.text))
        .collect::<Vec<_>>()
        .join("\n")
}

pub fn format_brief_block(context: &str, points: &[CoachPoint]) -> String {
    let mut parts = Vec::new();
    let trimmed_context = strip(context);
    if !trimmed_context.is_empty() {
        parts.push(format!("Goal & context:\n{trimmed_context}"));
    }
    if !points.is_empty() {
        let rows: Vec<String> = points
            .iter()
            .map(|point| {
                let tag = if point.manual { format!("{}, manual", point.status) } else { point.status.clone() };
                let note = if point.note.is_empty() { String::new() } else { format!(" \u{2014} {}", point.note) };
                format!("- [{}] ({tag}) {}{note}", point.id, point.text)
            })
            .collect();
        parts.push(format!("Points to hit:\n{}", rows.join("\n")));
    }
    if parts.is_empty() {
        "(No pre-meeting brief was provided; offer only high-signal nudges.)".to_owned()
    } else {
        parts.join("\n\n")
    }
}

pub fn build_initial_turn(
    context: &str,
    points: &[CoachPoint],
    lines: &[TranscriptLine],
    dismissed: &[String],
    manual_request: bool,
) -> String {
    let mut sections = vec!["=== Meeting Brief ===".to_owned(), format_brief_block(context, points)];
    if !dismissed.is_empty() {
        let items = dismissed.iter().map(|item| format!("- {item}")).collect::<Vec<_>>().join("\n");
        sections.push(format!("=== Dismissed suggestions (do not repeat) ===\n{items}"));
    }
    let transcript_text = format_transcript_lines(lines);
    let transcript_body = if transcript_text.is_empty() { "(No speech transcribed yet.)" } else { &transcript_text };
    sections.push(format!("=== Transcript so far ===\n{transcript_body}"));
    if manual_request {
        sections.push(
            "The user clicked 'Nudge now'. Give the most helpful immediate point updates and 1 to 3 concise nudges."
                .to_owned(),
        );
    } else {
        sections.push("Update point statuses and return 0 to 3 short nudges if helpful right now.".to_owned());
    }
    sections.join("\n\n")
}

pub fn build_delta_turn(
    new_lines: &[TranscriptLine],
    brief_delta: &str,
    newly_dismissed: &[String],
    manual_request: bool,
) -> String {
    let mut sections = Vec::new();
    if !brief_delta.is_empty() {
        sections.push(format!("=== Brief / checklist update ===\n{brief_delta}"));
    }
    if !newly_dismissed.is_empty() {
        let items = newly_dismissed.iter().map(|item| format!("- {item}")).collect::<Vec<_>>().join("\n");
        sections.push(format!("=== Newly dismissed suggestions (do not repeat) ===\n{items}"));
    }
    let transcript_text = format_transcript_lines(new_lines);
    if transcript_text.is_empty() {
        sections.push("=== New transcript lines ===\n(No new lines since the last check.)".to_owned());
    } else {
        sections.push(format!("=== New transcript lines ===\n{transcript_text}"));
    }
    if manual_request {
        sections.push(
            "The user clicked 'Nudge now'. Give the most helpful immediate point updates and 1 to 3 concise nudges."
                .to_owned(),
        );
    } else {
        sections.push(
            "Update any changed point statuses and return ONLY genuinely new, urgent nudges triggered by the latest lines (or [] if nothing new needs saying)."
                .to_owned(),
        );
    }
    sections.join("\n\n")
}

/// Rebuild a compact single-turn base if a marathon meeting grows past `max_chars`.
pub fn compact_conversation_if_needed(
    messages: Vec<ChatMessage>,
    context: &str,
    points: &[CoachPoint],
    all_lines: &[TranscriptLine],
    dismissed: &[String],
    max_chars: usize,
) -> Vec<ChatMessage> {
    let total: usize = messages.iter().map(|m| m.content.chars().count()).sum();
    if total <= max_chars {
        return messages;
    }
    let budget = (max_chars / 2).max(20_000);
    let mut kept = Vec::new();
    let mut used = 0usize;
    for line in all_lines.iter().rev() {
        let size = line.text.chars().count() + 32;
        if used + size > budget {
            break;
        }
        kept.push(line.clone());
        used += size;
    }
    kept.reverse();
    let rebuilt = build_initial_turn(context, points, &kept, dismissed, false);
    vec![ChatMessage::user(rebuilt)]
}

/// Parse structured JSON from the model, clamping lengths and dropping invalid entries.
pub fn parse_coach_reply(raw_text: &str) -> Result<(Vec<PointUpdate>, Vec<SuggestionDraft>), String> {
    let payload = decode_json_object(raw_text)?;
    let mut updates = Vec::new();
    if let Some(raw_updates) = payload.get("point_updates").and_then(Value::as_array) {
        for item in raw_updates {
            if let Some(parsed) = parse_point_update(item) {
                updates.push(parsed);
            }
        }
    }
    let mut suggestions = Vec::new();
    if let Some(raw_suggestions) = payload.get("suggestions").and_then(Value::as_array) {
        for item in raw_suggestions {
            if let Some(parsed) = parse_suggestion(item) {
                suggestions.push(parsed);
            }
            if suggestions.len() >= MAX_SUGGESTIONS {
                break;
            }
        }
    }
    Ok((updates, suggestions))
}

fn decode_json_object(raw_text: &str) -> Result<serde_json::Map<String, Value>, String> {
    let mut cleaned = strip(raw_text);
    if cleaned.starts_with("```") {
        cleaned = cleaned.trim_matches('`');
        cleaned = cleaned.strip_prefix("json").unwrap_or(cleaned);
        cleaned = strip(cleaned);
    }
    let parsed: Value = serde_json::from_str(cleaned).map_err(|e| e.to_string())?;
    match parsed {
        Value::Object(map) => Ok(map),
        _ => Err("Model reply was not a JSON object.".to_owned()),
    }
}

fn parse_point_update(raw: &Value) -> Option<PointUpdate> {
    let obj = raw.as_object()?;
    let id = obj.get("id").and_then(Value::as_str).map(strip).unwrap_or("");
    let status = obj.get("status").and_then(Value::as_str)?;
    if id.is_empty() || !POINT_STATUSES.contains(&status) {
        return None;
    }
    let note_raw = match obj.get("note") {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(s)) => s.clone(),
        Some(other) => other.to_string(),
    };
    let note = take_chars(&collapse_spaces(&note_raw), 160);
    let entry_id = obj.get("entry_id").and_then(Value::as_i64).filter(|&eid| eid >= 0);
    Some(PointUpdate { id: id.to_owned(), status: status.to_owned(), note, entry_id })
}

fn parse_suggestion(raw: &Value) -> Option<SuggestionDraft> {
    let obj = raw.as_object()?;
    let kind = obj.get("kind").and_then(Value::as_str).filter(|k| SUGGESTION_KINDS.contains(k)).unwrap_or("steer");
    let text_raw = match obj.get("text") {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(s)) => s.clone(),
        Some(other) => other.to_string(),
    };
    let text = take_chars(&collapse_spaces(&text_raw), 180);
    if text.is_empty() {
        return None;
    }
    let point_id = obj.get("point_id").and_then(Value::as_str).map(strip).filter(|s| !s.is_empty()).map(str::to_owned);
    Some(SuggestionDraft { kind: kind.to_owned(), text, point_id })
}

pub fn build_summary_prompt(
    title: &str,
    started: &str,
    lines: &[TranscriptLine],
    notes: &str,
    coach_state: Option<&CoachState>,
) -> String {
    let mut sections = vec![format!("Meeting: {title}\nStarted: {started}")];
    if let Some(state) = coach_state
        && state.has_brief()
    {
        sections.push(format!(
            "=== Pre-meeting brief & checklist ===\n{}",
            format_brief_block(&state.context, &state.points)
        ));
    }
    let trimmed_notes = strip(notes);
    if !trimmed_notes.is_empty() {
        sections.push(format!("=== User's notes ===\n{}", take_chars(trimmed_notes, SUMMARY_NOTES_MAX_CHARS)));
    }
    let mut formatted = format_transcript_lines(lines);
    if formatted.chars().count() > SUMMARY_TRANSCRIPT_MAX_CHARS {
        formatted = format!(
            "{}\n... (earlier/later portion truncated for length)",
            take_chars(&formatted, SUMMARY_TRANSCRIPT_MAX_CHARS)
        );
    }
    let body = if formatted.is_empty() { "(Empty transcript)" } else { &formatted };
    sections.push(format!("=== Transcript ===\n{body}"));
    sections.join("\n\n")
}
