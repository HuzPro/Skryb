//! Export a meeting's lines as plain text, Markdown, JSON, SRT, or WebVTT subtitles.

use serde_json::{Map, Value, json};

use crate::files::to_json_indent_1;
use crate::query::{Line, Meeting, QueryError, clock, line_text};

pub const FORMATS: [&str; 5] = ["txt", "md", "json", "srt", "vtt"];
const SHORTEST_CUE_SECONDS: f64 = 1.0;

/// Supported meeting export formats.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Format {
    Txt,
    Md,
    Json,
    Srt,
    Vtt,
}

impl Format {
    /// Parse a format name (`txt`, `md`, `json`, `srt`, `vtt`).
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "txt" => Some(Self::Txt),
            "md" => Some(Self::Md),
            "json" => Some(Self::Json),
            "srt" => Some(Self::Srt),
            "vtt" => Some(Self::Vtt),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Txt => "txt",
            Self::Md => "md",
            Self::Json => "json",
            Self::Srt => "srt",
            Self::Vtt => "vtt",
        }
    }
}

/// Render `lines` of `meeting` in the requested `format`.
pub fn render(meeting: &Meeting, lines: &[Line], format: Format) -> String {
    match format {
        Format::Txt => render_text(lines),
        Format::Md => render_markdown(meeting, lines),
        Format::Json => render_json(meeting, lines),
        Format::Srt => render_srt(lines),
        Format::Vtt => render_vtt(lines),
    }
}

/// Render `lines` of `meeting` by format name (`txt`, `md`, `json`, `srt`, `vtt`).
pub fn render_by_name(meeting: &Meeting, lines: &[Line], format: &str) -> Result<String, QueryError> {
    let parsed =
        Format::from_name(format).ok_or_else(|| QueryError::Invalid(format!("Unknown format \"{format}\".")))?;
    Ok(render(meeting, lines, parsed))
}

fn render_text(lines: &[Line]) -> String {
    lines.iter().map(line_text).collect()
}

fn render_markdown(meeting: &Meeting, lines: &[Line]) -> String {
    let mut out = vec![
        format!("# {}", meeting.title()),
        String::new(),
        format!("Meeting {}, started {}.", meeting.id, meeting.started),
    ];
    let mut previous: Option<&str> = None;
    for line in lines {
        if previous != Some(line.key.as_str()) {
            out.push(String::new());
            out.push(format!("**{}** [{}]", line.speaker, clock(line.start)));
            previous = Some(&line.key);
        }
        out.push(line.text.clone());
        if !line.english.is_empty() {
            out.push(format!("> {}", line.english));
        }
    }
    let mut rendered = out.join("\n");
    rendered.push('\n');
    rendered
}

fn render_json(meeting: &Meeting, lines: &[Line]) -> String {
    let mut doc = match meeting.summary_json() {
        Value::Object(map) => map,
        _ => Map::new(),
    };
    let line_values: Vec<Value> = lines
        .iter()
        .map(|line| {
            json!({
                "entry_id": line.entry_id,
                "key": line.key,
                "speaker": line.speaker,
                "start": line.start,
                "end": line.end,
                "text": line.text,
                "english": line.english,
            })
        })
        .collect();
    doc.insert("lines".into(), Value::Array(line_values));
    let mut text = to_json_indent_1(&Value::Object(doc)).unwrap_or_else(|_| "{}".into());
    text.push('\n');
    text
}

fn render_srt(lines: &[Line]) -> String {
    let mut cues = Vec::with_capacity(lines.len());
    for (idx, line) in lines.iter().enumerate() {
        let english = if line.english.is_empty() { String::new() } else { format!("\n{}", line.english) };
        cues.push(format!(
            "{}\n{} --> {}\n{}: {}{english}\n",
            idx + 1,
            cue_time(line.start, ','),
            cue_time(cue_end(line), ','),
            line.speaker,
            line.text,
        ));
    }
    cues.join("\n")
}

fn render_vtt(lines: &[Line]) -> String {
    let mut cues = Vec::with_capacity(lines.len() + 1);
    cues.push("WEBVTT\n".to_owned());
    for line in lines {
        let english = if line.english.is_empty() { String::new() } else { format!("\n{}", escape_vtt(&line.english)) };
        cues.push(format!(
            "{} --> {}\n<v {}>{}{english}\n",
            cue_time(line.start, '.'),
            cue_time(cue_end(line), '.'),
            escape_vtt(&line.speaker),
            escape_vtt(&line.text),
        ));
    }
    cues.join("\n")
}

fn cue_end(line: &Line) -> f64 {
    if line.end > line.start { line.end } else { line.start + SHORTEST_CUE_SECONDS }
}

fn cue_time(seconds: f64, separator: char) -> String {
    let milliseconds = (seconds * 1000.0).round_ties_even().max(0.0) as u64;
    let whole = milliseconds / 1000;
    let fraction = milliseconds % 1000;
    format!("{:02}:{:02}:{:02}{separator}{:03}", whole / 3600, whole / 60 % 60, whole % 60, fraction,)
}

fn escape_vtt(text: &str) -> String {
    text.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;")
}
