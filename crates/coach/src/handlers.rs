//! HTTP route handlers and request validation for the 14 meeting coach endpoints.

use std::path::PathBuf;
use std::sync::Arc;

use serde_json::{Value, json};

use crate::coordinator::{CoachCoordinator, CoordinatorError, FolderFn};
use crate::models::{CoachBrief, POINT_STATUSES};
use crate::util::{in_words, meeting_folder, text_in_words};

pub type LiveFolderFn = Arc<dyn Fn(&str) -> Option<PathBuf> + Send + Sync>;
pub type IsRecordingFn = Arc<dyn Fn(&str) -> bool + Send + Sync>;

#[derive(Clone, Debug, PartialEq)]
pub struct ApiResponse {
    pub status: u16,
    pub body: Value,
}

impl ApiResponse {
    pub fn ok(body: Value) -> Self {
        Self { status: 200, body }
    }

    pub fn accepted(body: Value) -> Self {
        Self { status: 202, body }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ApiError {
    pub status: u16,
    pub error: String,
    pub detail: String,
}

impl ApiError {
    pub fn new(status: u16, error: impl Into<String>) -> Self {
        Self { status, error: error.into(), detail: String::new() }
    }

    pub fn with_detail(mut self, detail: impl Into<String>) -> Self {
        self.detail = detail.into();
        self
    }

    pub fn json(&self) -> Value {
        if self.detail.is_empty() {
            json!({"error": self.error})
        } else {
            json!({"error": self.error, "detail": self.detail})
        }
    }
}

/// Routes under `/api/coach/...` and `/api/meetings/{id}/coach/...`.
pub struct CoachApi {
    coordinator: Arc<CoachCoordinator>,
    folder: FolderFn,
    live_folder: LiveFolderFn,
    is_recording: IsRecordingFn,
}

impl CoachApi {
    pub fn new(
        coordinator: Arc<CoachCoordinator>,
        folder: FolderFn,
        live_folder: LiveFolderFn,
        is_recording: IsRecordingFn,
    ) -> Self {
        Self { coordinator, folder, live_folder, is_recording }
    }

    pub fn publish_status(&self) {
        self.coordinator.publish_status();
    }

    /// Dispatch a request whose `path` starts after `"api"`. Returns `None` for non-coach routes.
    pub fn handle(&self, method: &str, path: &[&str], body: &Value) -> Option<Result<ApiResponse, ApiError>> {
        Some(match (method, path) {
            ("GET", ["coach", "status"]) => self.status(),
            ("PUT", ["coach", "api-key"]) => self.set_api_key(body),
            ("DELETE", ["coach", "api-key"]) => self.clear_api_key(),
            ("POST", ["coach", "test"]) => self.test_connection(),
            ("GET", ["coach", "draft"]) => self.get_draft(),
            ("PUT", ["coach", "draft"]) => self.put_draft(body),
            ("GET", ["meetings", id, "coach"]) => self.meeting_state(id),
            ("PUT", ["meetings", id, "coach", "brief"]) => self.update_brief(id, body),
            ("POST", ["meetings", id, "coach", "points", point_id, "status"]) => {
                self.set_point_status(id, point_id, body)
            }
            ("POST", ["meetings", id, "coach", "suggestions", suggestion_id, "dismiss"]) => {
                self.dismiss_suggestion(id, suggestion_id)
            }
            ("POST", ["meetings", id, "coach", "nudge"]) => self.nudge(id),
            ("POST", ["meetings", id, "coach", "pause"]) => self.pause(id),
            ("POST", ["meetings", id, "coach", "resume"]) => self.resume(id),
            ("POST", ["meetings", id, "coach", "summary"]) => self.generate_summary(id),
            _ => return None,
        })
    }

    pub fn status(&self) -> Result<ApiResponse, ApiError> {
        Ok(ApiResponse::ok(to_value(&self.coordinator.status())?))
    }

    pub fn set_api_key(&self, body: &Value) -> Result<ApiResponse, ApiError> {
        let key = required_text(body, "key", "Send the API key as text.")?;
        let status = self.coordinator.set_api_key(key).map_err(|err| ApiError::new(400, err.0))?;
        Ok(ApiResponse::ok(to_value(&status)?))
    }

    pub fn clear_api_key(&self) -> Result<ApiResponse, ApiError> {
        Ok(ApiResponse::ok(to_value(&self.coordinator.clear_api_key())?))
    }

    pub fn test_connection(&self) -> Result<ApiResponse, ApiError> {
        let message = self.coordinator.test_connection().map_err(|err| ApiError::new(400, err.message))?;
        Ok(ApiResponse::ok(json!({"message": message})))
    }

    pub fn get_draft(&self) -> Result<ApiResponse, ApiError> {
        Ok(ApiResponse::ok(to_value(&self.coordinator.get_draft())?))
    }

    pub fn put_draft(&self, body: &Value) -> Result<ApiResponse, ApiError> {
        let brief = parse_brief_body(body)?;
        let saved = self
            .coordinator
            .save_draft(brief)
            .map_err(|err| ApiError::new(400, format!("Couldn't save what you wrote. {}", in_words(&err))))?;
        Ok(ApiResponse::ok(to_value(&saved)?))
    }

    pub fn meeting_state(&self, meeting_id: &str) -> Result<ApiResponse, ApiError> {
        let folder = self.resolve_folder(meeting_id)?;
        let state = self.coordinator.state_for(meeting_id, Some(&folder));
        Ok(ApiResponse::ok(to_value(&state)?))
    }

    pub fn update_brief(&self, meeting_id: &str, body: &Value) -> Result<ApiResponse, ApiError> {
        let folder = self.resolve_folder(meeting_id)?;
        let brief = parse_brief_body(body)?;
        let state = self.coordinator.update_brief(meeting_id, Some(&folder), brief).map_err(|err| match err {
            CoordinatorError::NotFound(_) => ApiError::new(404, "That meeting isn't in your meetings folder any more."),
            CoordinatorError::Io(io_err) => {
                ApiError::new(400, format!("Couldn't save what you wrote. {}", in_words(&io_err)))
            }
            other => ApiError::new(400, text_in_words(&other.to_string())),
        })?;
        Ok(ApiResponse::ok(to_value(&state)?))
    }

    pub fn set_point_status(&self, meeting_id: &str, point_id: &str, body: &Value) -> Result<ApiResponse, ApiError> {
        let folder = self.resolve_folder(meeting_id)?;
        let status = required_status(body)?;
        let state =
            self.coordinator.set_point_status(meeting_id, Some(&folder), point_id, status).map_err(
                |err| match err {
                    CoordinatorError::PointNotFound(_) => {
                        ApiError::new(404, "That isn't on this meeting's list any more.")
                    }
                    CoordinatorError::Io(io_err) => {
                        ApiError::new(400, format!("Couldn't save that change. {}", in_words(&io_err)))
                    }
                    CoordinatorError::Invalid(msg) => {
                        ApiError::new(400, format!("Couldn't save that change. {}", text_in_words(&msg)))
                    }
                    CoordinatorError::NotFound(_) => {
                        ApiError::new(404, "That meeting isn't in your meetings folder any more.")
                    }
                    CoordinatorError::NotLive(msg) => ApiError::new(400, msg),
                },
            )?;
        Ok(ApiResponse::ok(to_value(&state)?))
    }

    pub fn dismiss_suggestion(&self, meeting_id: &str, suggestion_id: &str) -> Result<ApiResponse, ApiError> {
        let state = self
            .coordinator
            .dismiss_suggestion(meeting_id, suggestion_id)
            .map_err(|err| ApiError::new(400, err.to_string()))?;
        Ok(ApiResponse::ok(to_value(&state)?))
    }

    pub fn nudge(&self, meeting_id: &str) -> Result<ApiResponse, ApiError> {
        let state = self.coordinator.nudge(meeting_id).map_err(|err| ApiError::new(400, err.to_string()))?;
        Ok(ApiResponse::ok(to_value(&state)?))
    }

    pub fn pause(&self, meeting_id: &str) -> Result<ApiResponse, ApiError> {
        let state = self.coordinator.pause(meeting_id).map_err(|err| ApiError::new(400, err.to_string()))?;
        Ok(ApiResponse::ok(to_value(&state)?))
    }

    pub fn resume(&self, meeting_id: &str) -> Result<ApiResponse, ApiError> {
        let state = self.coordinator.resume(meeting_id).map_err(|err| ApiError::new(400, err.to_string()))?;
        Ok(ApiResponse::ok(to_value(&state)?))
    }

    pub fn generate_summary(&self, meeting_id: &str) -> Result<ApiResponse, ApiError> {
        if (self.is_recording)(meeting_id) {
            return Err(ApiError::new(400, "Stop the meeting first, then summarise it."));
        }
        let folder = self.resolve_folder(meeting_id)?;
        if !self.coordinator.status().configured {
            return Err(ApiError::new(400, "Add your Claude API key in Settings first."));
        }
        let started = self.coordinator.start_summary_in_background(meeting_id, folder);
        Ok(ApiResponse::accepted(json!({"started": started})))
    }

    fn resolve_folder(&self, meeting_id: &str) -> Result<PathBuf, ApiError> {
        (self.live_folder)(meeting_id)
            .or_else(|| meeting_folder(&(self.folder)(), meeting_id))
            .ok_or_else(|| ApiError::new(404, "That meeting isn't in your meetings folder any more."))
    }
}

fn to_value(item: &impl serde::Serialize) -> Result<Value, ApiError> {
    serde_json::to_value(item).map_err(|err| {
        log::warn!("Coach response serialization failed: {err}");
        ApiError::new(500, text_in_words(&err.to_string()))
    })
}

pub fn required_text<'a>(body: &'a Value, name: &str, message: &str) -> Result<&'a str, ApiError> {
    let obj = body.as_object().ok_or_else(|| ApiError::new(400, message).with_detail("body must be an object."))?;
    let val =
        obj.get(name).ok_or_else(|| ApiError::new(400, message).with_detail(format!("body.{name} is missing.")))?;
    val.as_str().ok_or_else(|| ApiError::new(400, message).with_detail(format!("body.{name} must be text.")))
}

pub fn required_status(body: &Value) -> Result<&'static str, ApiError> {
    const MSG: &str = "Pick open, partial or covered.";
    let value = required_text(body, "status", MSG)?;
    POINT_STATUSES.iter().find(|&&choice| choice == value).copied().ok_or_else(|| {
        ApiError::new(400, MSG).with_detail(format!("body.status must be one of {}.", POINT_STATUSES.join(", ")))
    })
}

pub fn parse_brief_body(body: &Value) -> Result<CoachBrief, ApiError> {
    let obj = body.as_object().ok_or_else(|| ApiError::new(400, "Send the meeting brief as a JSON object."))?;
    let context = match obj.get("context") {
        None => "",
        Some(val) => val.as_str().ok_or_else(|| ApiError::new(400, "Meeting context must be text."))?,
    };
    let points = match obj.get("points") {
        None => Vec::new(),
        Some(val) => val.as_array().cloned().ok_or_else(|| ApiError::new(400, "Meeting points must be a list."))?,
    };
    Ok(CoachBrief::from_json(&json!({"context": context, "points": points})))
}
