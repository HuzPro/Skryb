//! HTTP API shapes, validation and route handlers for `/api/translation` and `/api/translation/download`.

use serde::Serialize;
use serde_json::Value;

use crate::service::{TranslationService, TranslationStatus};
use crate::translator::{TranslateError, Translation};

pub const MAX_TEXT_CHARS: usize = 60_000;

/// Response body for `POST /api/translation`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct TranslateResponse {
    pub lines: Vec<Option<Translation>>,
}

/// HTTP error shape matching Skryb's local API refusals.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ApiError {
    pub status: u16,
    pub error: String,
    pub detail: Option<String>,
}

impl ApiError {
    pub fn new(status: u16, error: impl Into<String>) -> Self {
        Self { status, error: error.into(), detail: None }
    }

    pub fn with_detail(mut self, detail: impl Into<String>) -> Self {
        self.detail = Some(detail.into());
        self
    }

    pub fn body(&self) -> Value {
        match &self.detail {
            Some(detail) => serde_json::json!({"error": self.error, "detail": detail}),
            None => serde_json::json!({"error": self.error}),
        }
    }
}

/// Validate the `POST /api/translation` request body and enforce the 60,000-character limit.
pub fn parse_translate_text(body: &Value) -> Result<&str, ApiError> {
    let Some(object) = body.as_object() else {
        return Err(ApiError::new(400, "Say which text to translate.").with_detail("body must be an object."));
    };
    let Some(value) = object.get("text") else {
        return Err(ApiError::new(400, "Say which text to translate.").with_detail("body.text is missing."));
    };
    let Some(text) = value.as_str() else {
        return Err(ApiError::new(400, "Say which text to translate.").with_detail("body.text must be text."));
    };
    if text.chars().count() > MAX_TEXT_CHARS {
        return Err(ApiError::new(400, "That dictation is too long to translate here."));
    }
    Ok(text)
}

/// Handle `GET /api/translation`.
pub fn handle_status(service: &TranslationService, download: Value) -> TranslationStatus {
    service.status(download)
}

/// Handle `POST /api/translation/download`.
pub fn handle_download(service: &TranslationService, enabled: bool) -> Result<(), ApiError> {
    if !enabled {
        return Err(ApiError::new(409, "Turn on Show English first."));
    }
    service.install();
    Ok(())
}

/// Handle `POST /api/translation`.
pub fn handle_translate(
    service: &TranslationService,
    enabled: bool,
    body: &Value,
) -> Result<TranslateResponse, ApiError> {
    let text = parse_translate_text(body)?;
    if !enabled {
        return Err(ApiError::new(409, "Show English under Arabic is off."));
    }
    if !service.installed() {
        return Err(ApiError::new(409, "The translation model is still downloading."));
    }
    match service.translate_text(text) {
        Ok(lines) => Ok(TranslateResponse { lines }),
        Err(TranslateError::TooLong) => Err(ApiError::new(400, "That dictation is too long to translate here.")),
        Err(TranslateError::Server(error)) => Err(ApiError::new(503, format!("Couldn't translate this. {error}"))),
        Err(TranslateError::BadAnswer(_)) => {
            Err(ApiError::new(503, "Couldn't translate this. Skryb couldn't read the translation model's answer."))
        }
    }
}
