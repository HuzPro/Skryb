//! Disk persistence for the pre-meeting brief draft and per-meeting coach state.

use std::fs;
use std::io;
use std::path::Path;

use serde_json::Value;

use crate::models::{COACH_JSON, CoachBrief, CoachState};
use crate::util::write_atomic;

/// Read the staged pre-meeting brief, returning an empty brief when missing or unreadable.
pub fn load_draft(path: &Path) -> CoachBrief {
    if !path.is_file() {
        return CoachBrief::default();
    }
    match read_draft_file(path) {
        Ok(brief) => brief,
        Err(error) => {
            log::warn!("Could not read staged meeting brief {}: {error}", path.display());
            CoachBrief::default()
        }
    }
}

fn read_draft_file(path: &Path) -> Result<CoachBrief, String> {
    let text = fs::read_to_string(path).map_err(|e| e.to_string())?;
    let raw: Value = serde_json::from_str(&text).map_err(|e| e.to_string())?;
    Ok(CoachBrief::from_json(&raw))
}

/// Save the staged pre-meeting brief atomically; an empty brief clears the draft file.
pub fn save_draft(path: &Path, brief: &CoachBrief) -> io::Result<()> {
    save_draft_with(path, brief, |target, text| write_atomic(target, text, None))
}

pub(crate) fn save_draft_with(
    path: &Path,
    brief: &CoachBrief,
    write: impl FnOnce(&Path, &str) -> io::Result<()>,
) -> io::Result<()> {
    if brief.is_empty() {
        clear_draft(path);
        return Ok(());
    }
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let text = format!("{}\n", serde_json::to_string_pretty(brief).map_err(io::Error::other)?);
    write(path, &text)
}

pub fn clear_draft(path: &Path) {
    if let Err(error) = fs::remove_file(path)
        && error.kind() != io::ErrorKind::NotFound
    {
        log::warn!("Could not clear staged meeting brief {}: {error}", path.display());
    }
}

/// Read `coach.json` from a meeting folder, or `None` when the meeting has no coach record.
pub fn load_coach_state(folder: &Path, meeting_id: &str) -> Option<CoachState> {
    let target = folder.join(COACH_JSON);
    if !target.is_file() {
        return None;
    }
    match read_state_file(&target, meeting_id) {
        Ok(state) => state,
        Err(error) => {
            log::warn!("Could not read {}: {error}", target.display());
            None
        }
    }
}

fn read_state_file(path: &Path, meeting_id: &str) -> Result<Option<CoachState>, String> {
    let text = fs::read_to_string(path).map_err(|e| e.to_string())?;
    let raw: Value = serde_json::from_str(&text).map_err(|e| e.to_string())?;
    Ok(CoachState::from_json(&raw, meeting_id))
}

/// Write `coach.json` atomically inside the meeting folder.
pub fn save_coach_state(folder: &Path, state: &CoachState) -> io::Result<()> {
    save_coach_state_with(folder, state, |target, text| write_atomic(target, text, None))
}

pub(crate) fn save_coach_state_with(
    folder: &Path,
    state: &CoachState,
    write: impl FnOnce(&Path, &str) -> io::Result<()>,
) -> io::Result<()> {
    if !folder.is_dir() {
        return Ok(());
    }
    let text = format!("{}\n", serde_json::to_string_pretty(state).map_err(io::Error::other)?);
    write(&folder.join(COACH_JSON), &text)
}
