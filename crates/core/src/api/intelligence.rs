//! Search across every saved meeting, a meeting's notes and summary, and the MCP config an agent needs.

use std::path::PathBuf;
use std::sync::Arc;

use serde_json::{Value, json};
use skryb_meetings::{MeetingLibrary, NOTES_MAX_BYTES, QueryError, read_notes, read_summary, write_notes};
use skryb_place::Place;

use super::http::{Refusal, Reply, Request};
use super::{Answer, Api, read};
use crate::core::Core;
use crate::words::{in_words, strip};

const DEFAULT_HITS: usize = 50;
const MAX_HITS: usize = 200;

pub(super) struct IntelligenceState {
    library: MeetingLibrary,
}

impl IntelligenceState {
    pub(super) fn new(core: Arc<Core>) -> Self {
        Self { library: MeetingLibrary::new(move || PathBuf::from(core.settings().meetings.folder)) }
    }

    pub(super) fn close(&self) {
        self.library.close();
    }
}

impl Api {
    pub(super) fn route_intelligence(&self, method: &str, path: &[&str], request: &Request) -> Option<Answer> {
        Some(match (method, path) {
            ("GET", ["meeting-search"]) => self.meeting_search(request),
            ("GET", ["meetings", id, "notes"]) => self.get_meeting_notes(id),
            ("PUT", ["meetings", id, "notes"]) => self.put_meeting_notes(id, request),
            ("GET", ["meetings", id, "summary"]) => self.get_meeting_summary(id),
            ("GET", ["agents", "setup"]) => self.agent_setup(),
            _ => return None,
        })
    }

    fn meeting_search(&self, request: &Request) -> Answer {
        let query = request.query("q").unwrap_or("");
        let limit = parse_limit(request.query("limit"))?;
        let (hits, more) = self.intelligence.library.search(query, limit, None).map_err(|err| match err {
            QueryError::NotFound(msg) => Refusal::new(404, msg),
            QueryError::Invalid(msg) => Refusal::new(400, msg),
            QueryError::Io(io_err) => Refusal::failed(&io_err),
        })?;
        let hits: Vec<Value> = hits.iter().map(|hit| hit.to_json()).collect();
        Reply::json(&json!({"hits": hits, "more": more}))
    }

    fn get_meeting_notes(&self, id: &str) -> Answer {
        let folder = self.live_or_saved_meeting_folder(id)?;
        Reply::json(&json!({"text": read_notes(&folder)}))
    }

    fn put_meeting_notes(&self, id: &str, request: &Request) -> Answer {
        let text = read(request, "Send the notes as text.", |body| body.text("text").map(str::to_owned))?;
        if text.len() > NOTES_MAX_BYTES {
            return Err(Refusal::new(400, "Notes can't be longer than 1 MB."));
        }
        self.refuse_meeting_live_elsewhere(id)?;
        let folder = self.live_or_saved_meeting_folder(id)?;
        write_notes(&folder, &text).map_err(|err| match err {
            QueryError::Invalid(msg) => Refusal::new(400, msg),
            QueryError::NotFound(msg) => Refusal::new(404, msg),
            QueryError::Io(io_err) => Refusal::new(400, format!("Couldn't save your notes. {}", in_words(&io_err))),
        })?;
        Reply::done()
    }

    fn get_meeting_summary(&self, id: &str) -> Answer {
        let folder = self.live_or_saved_meeting_folder(id)?;
        Reply::json(&json!({"text": read_summary(&folder)}))
    }

    fn agent_setup(&self) -> Answer {
        let command = Place::here().terminal_program();
        let command_str = command.to_string_lossy();
        let config = json!({"mcpServers": {"skryb": {"command": command_str, "args": ["mcp"]}}});
        let config_json = serde_json::to_string_pretty(&config).unwrap_or_else(|_| format!("{config:#}"));
        Reply::json(&json!({
            "command": command_str,
            "args": ["mcp"],
            "config_json": config_json,
            "command_line": format!("\"{command_str}\" mcp"),
        }))
    }
}

fn parse_limit(raw: Option<&str>) -> Result<usize, Refusal> {
    let Some(raw) = raw else {
        return Ok(DEFAULT_HITS);
    };
    let trimmed = strip(raw);
    if trimmed.is_empty() {
        return Ok(DEFAULT_HITS);
    }
    if !trimmed.bytes().all(|b| b.is_ascii_digit()) {
        return Err(Refusal::new(400, "The number of hits must be a whole number.").with_detail(format!("limit={raw}")));
    }
    let parsed = trimmed.parse::<usize>().unwrap_or(MAX_HITS);
    Ok(parsed.clamp(1, MAX_HITS))
}
