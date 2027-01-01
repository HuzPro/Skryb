//! Pluggable LLM provider trait and Anthropic Messages API adapter over WinHTTP.

use std::fmt;
use std::sync::Arc;

use serde_json::{Value, json};

use crate::models::{CoachReply, SummaryReply, TokenUsage, effort_for_model};
use crate::prompt::{ChatMessage, parse_coach_reply};
use crate::util::fold;

pub const ANTHROPIC_MESSAGES_URL: &str = "https://api.anthropic.com/v1/messages";
pub const ANTHROPIC_VERSION: &str = "2023-06-01";
pub const CHECK_TIMEOUT_MS: u32 = 25_000;
pub const SUMMARY_TIMEOUT_MS: u32 = 75_000;
pub const TEST_TIMEOUT_MS: u32 = 15_000;
const CHECK_MAX_TOKENS: u32 = 2048;
const SUMMARY_MAX_TOKENS: u32 = 8192;
const UNREADABLE: &str = "Skryb couldn't read Claude's answer. It will ask again at the next check.";

/// A provider call failed; `message` is safe to show, `usage` is what the failed answer still cost.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CoachProviderError {
    pub message: String,
    pub retryable: bool,
    pub auth_failed: bool,
    pub status_code: Option<u16>,
    pub usage: Option<TokenUsage>,
}

impl CoachProviderError {
    pub fn new(message: impl Into<String>) -> Self {
        Self { message: message.into(), retryable: false, auth_failed: false, status_code: None, usage: None }
    }

    pub fn retryable(message: impl Into<String>) -> Self {
        Self { retryable: true, ..Self::new(message) }
    }

    pub fn auth_failed(message: impl Into<String>) -> Self {
        Self { auth_failed: true, ..Self::new(message) }
    }

    pub fn with_status(mut self, status_code: u16) -> Self {
        self.status_code = Some(status_code);
        self
    }

    pub fn with_usage(mut self, usage: TokenUsage) -> Self {
        self.usage = Some(usage);
        self
    }
}

impl fmt::Display for CoachProviderError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for CoachProviderError {}

pub trait CoachProvider: Send + Sync {
    fn check(
        &self,
        system_prompt: &str,
        messages: &[ChatMessage],
        schema: &Value,
        model: &str,
    ) -> Result<CoachReply, CoachProviderError>;

    fn summarize(
        &self,
        system_prompt: &str,
        user_prompt: &str,
        model: &str,
    ) -> Result<SummaryReply, CoachProviderError>;

    fn test_connection(&self, model: &str) -> Result<String, CoachProviderError>;
}

#[derive(Clone, Debug)]
pub struct HttpRequest {
    pub url: String,
    pub headers: Vec<(String, String)>,
    pub body: Value,
    pub timeout_ms: u32,
}

#[derive(Clone, Debug)]
pub struct HttpResponse {
    pub status_code: u16,
    pub body: Vec<u8>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TransportError {
    Timeout,
    Network(String),
}

pub trait HttpTransport: Send + Sync {
    fn post_json(&self, request: &HttpRequest) -> Result<HttpResponse, TransportError>;
}

/// Direct Anthropic Messages API client with ephemeral prompt caching and structured JSON outputs.
pub struct AnthropicApiProvider {
    api_key: String,
    base_url: String,
    transport: Arc<dyn HttpTransport>,
}

impl AnthropicApiProvider {
    pub fn new(api_key: impl Into<String>) -> Self {
        Self::with_transport(api_key, ANTHROPIC_MESSAGES_URL, Arc::new(WinHttpTransport::new()))
    }

    pub fn with_transport(
        api_key: impl Into<String>,
        base_url: impl Into<String>,
        transport: Arc<dyn HttpTransport>,
    ) -> Self {
        Self { api_key: api_key.into(), base_url: base_url.into(), transport }
    }

    fn send(&self, payload: Value, timeout_ms: u32, again: &str) -> Result<Value, CoachProviderError> {
        let request = HttpRequest {
            url: self.base_url.clone(),
            headers: vec![
                ("x-api-key".to_owned(), self.api_key.clone()),
                ("anthropic-version".to_owned(), ANTHROPIC_VERSION.to_owned()),
                ("content-type".to_owned(), "application/json".to_owned()),
            ],
            body: payload,
            timeout_ms,
        };
        let response = self.transport.post_json(&request).map_err(|err| match err {
            TransportError::Timeout => {
                CoachProviderError::retryable("Claude took too long to answer. Try again in a moment.")
            }
            TransportError::Network(_) => {
                CoachProviderError::retryable("Couldn't reach Claude. Check your internet connection.")
            }
        })?;
        decode_response(&response, again)
    }
}

impl CoachProvider for AnthropicApiProvider {
    fn check(
        &self,
        system_prompt: &str,
        messages: &[ChatMessage],
        schema: &Value,
        model: &str,
    ) -> Result<CoachReply, CoachProviderError> {
        let payload = json!({
            "model": model,
            "max_tokens": CHECK_MAX_TOKENS,
            "system": [
                {
                    "type": "text",
                    "text": system_prompt,
                    "cache_control": {"type": "ephemeral"}
                }
            ],
            "messages": with_cache_breakpoint(messages),
            "output_config": {
                "effort": effort_for_model(model),
                "format": {
                    "type": "json_schema",
                    "schema": schema
                }
            }
        });
        let data = self.send(payload, CHECK_TIMEOUT_MS, "Skryb will try again by itself.")?;
        let usage = extract_usage(&data);
        let stop_reason = data.get("stop_reason").and_then(Value::as_str);
        if stop_reason == Some("refusal") {
            return Err(CoachProviderError::new("Claude refused to answer this time.").with_usage(usage));
        }
        if stop_reason == Some("schema_enforcement_failed") {
            return Err(CoachProviderError::retryable(UNREADABLE).with_usage(usage));
        }
        let raw_text = extract_text(&data);
        let (point_updates, suggestions) = parse_coach_reply(&raw_text).map_err(|_| {
            if stop_reason == Some("max_tokens") {
                CoachProviderError::retryable("Claude's answer was cut off. Skryb will ask again at the next check.")
                    .with_usage(usage)
            } else {
                CoachProviderError::retryable(UNREADABLE).with_usage(usage)
            }
        })?;
        Ok(CoachReply { raw_text, point_updates, suggestions, usage, model: model.to_owned() })
    }

    fn summarize(
        &self,
        system_prompt: &str,
        user_prompt: &str,
        model: &str,
    ) -> Result<SummaryReply, CoachProviderError> {
        let payload = json!({
            "model": model,
            "max_tokens": SUMMARY_MAX_TOKENS,
            "system": system_prompt,
            "messages": [{"role": "user", "content": user_prompt}],
            "output_config": {"effort": effort_for_model(model)}
        });
        let data = self.send(payload, SUMMARY_TIMEOUT_MS, "Try again in a moment.")?;
        if data.get("stop_reason").and_then(Value::as_str) == Some("refusal") {
            return Err(CoachProviderError::new("Claude refused to summarise this meeting."));
        }
        let markdown = extract_text(&data).trim().to_owned();
        if markdown.is_empty() {
            return Err(CoachProviderError::retryable("Claude sent back an empty summary. Try again."));
        }
        Ok(SummaryReply { markdown, usage: extract_usage(&data), model: model.to_owned() })
    }

    fn test_connection(&self, model: &str) -> Result<String, CoachProviderError> {
        let payload = json!({
            "model": model,
            "max_tokens": 16,
            "messages": [{"role": "user", "content": "Reply with OK."}],
            "output_config": {"effort": "low"}
        });
        self.send(payload, TEST_TIMEOUT_MS, "Try again in a moment.")?;
        Ok("It works. Skryb can reach Claude.".to_owned())
    }
}

fn with_cache_breakpoint(messages: &[ChatMessage]) -> Vec<Value> {
    let last_user = messages.iter().rposition(|msg| msg.role == "user");
    messages
        .iter()
        .enumerate()
        .map(|(index, msg)| {
            if Some(index) == last_user {
                json!({
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": msg.content,
                            "cache_control": {"type": "ephemeral"}
                        }
                    ]
                })
            } else {
                json!({"role": msg.role, "content": msg.content})
            }
        })
        .collect()
}

fn decode_response(response: &HttpResponse, again: &str) -> Result<Value, CoachProviderError> {
    let status = response.status_code;
    let body: Option<Value> = serde_json::from_slice(&response.body).ok();
    if status == 200
        && let Some(val @ Value::Object(_)) = body
    {
        return Ok(val);
    }
    let detail = body.as_ref().map(error_message).unwrap_or_default();
    if matches!(status, 401 | 403) {
        return Err(CoachProviderError::auth_failed("Claude didn't accept your API key. Check it in Settings.")
            .with_status(status));
    }
    if status == 429 {
        return Err(
            CoachProviderError::retryable(format!("Claude is asking Skryb to slow down. {again}")).with_status(status)
        );
    }
    if matches!(status, 500 | 502 | 503 | 529) {
        return Err(CoachProviderError::retryable(format!("Claude is busy. {again}")).with_status(status));
    }
    if status == 400 && fold(&detail).contains("credit") {
        return Err(CoachProviderError::auth_failed(
            "Your Anthropic account has run out of credit. Add some there to carry on.",
        )
        .with_status(status));
    }
    log::warn!("Claude answered with error {status}: {detail}");
    Err(CoachProviderError::new(format!("Claude answered with error {status}. Try again in a moment."))
        .with_status(status))
}

fn error_message(body: &Value) -> String {
    body.as_object()
        .and_then(|obj| obj.get("error"))
        .and_then(Value::as_object)
        .and_then(|err| err.get("message"))
        .and_then(Value::as_str)
        .map(str::trim)
        .unwrap_or("")
        .to_owned()
}

fn extract_text(body: &Value) -> String {
    let Some(content) = body.get("content").and_then(Value::as_array) else {
        return String::new();
    };
    content
        .iter()
        .filter_map(|block| {
            let obj = block.as_object()?;
            (obj.get("type")?.as_str()? == "text").then_some(obj.get("text")?.as_str()?)
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn extract_usage(body: &Value) -> TokenUsage {
    let Some(usage) = body.get("usage").and_then(Value::as_object) else {
        return TokenUsage::default();
    };
    TokenUsage {
        input_tokens: usage.get("input_tokens").and_then(Value::as_u64).unwrap_or(0),
        cache_write_tokens: usage.get("cache_creation_input_tokens").and_then(Value::as_u64).unwrap_or(0),
        cache_read_tokens: usage.get("cache_read_input_tokens").and_then(Value::as_u64).unwrap_or(0),
        output_tokens: usage.get("output_tokens").and_then(Value::as_u64).unwrap_or(0),
    }
}

struct Place<'a> {
    is_secure: bool,
    server: &'a str,
    port: u16,
    path: String,
}

impl<'a> Place<'a> {
    fn of(url: &'a str) -> Option<Self> {
        let (is_secure, rest) = match url.split_once("://")? {
            ("https", rest) => (true, rest),
            ("http", rest) => (false, rest),
            _ => return None,
        };
        let (authority, path) = rest.split_once('/').unwrap_or((rest, ""));
        let (server, port) = match authority.split_once(':') {
            Some((host, port)) => (host, port.parse().ok()?),
            None => (authority, if is_secure { 443 } else { 80 }),
        };
        (!server.is_empty()).then(|| Self { is_secure, server, port, path: format!("/{path}") })
    }
}

#[cfg(windows)]
mod winhttp {
    use std::ffi::c_void;
    use std::sync::{Arc, Mutex};

    use windows::Win32::Networking::WinHttp::{
        ERROR_WINHTTP_TIMEOUT, WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY, WINHTTP_FLAG_SECURE, WINHTTP_OPEN_REQUEST_FLAGS,
        WINHTTP_QUERY_FLAG_NUMBER, WINHTTP_QUERY_STATUS_CODE, WinHttpCloseHandle, WinHttpConnect, WinHttpOpen,
        WinHttpOpenRequest, WinHttpQueryDataAvailable, WinHttpQueryHeaders, WinHttpReadData, WinHttpReceiveResponse,
        WinHttpSendRequest, WinHttpSetTimeouts, WinHttpWriteData,
    };
    use windows::core::{Error, HSTRING, PCWSTR, w};

    use super::{HttpRequest, HttpResponse, HttpTransport, Place, TransportError};

    const MAX_RESPONSE_BYTES: usize = 16 * 1024 * 1024;

    struct Handle(*mut c_void);

    // SAFETY: WinHTTP handles may be used across threads; each connection/request handle is used by one thread.
    unsafe impl Send for Handle {}
    unsafe impl Sync for Handle {}

    impl Handle {
        fn new(raw: *mut c_void) -> Result<Self, TransportError> {
            if raw.is_null() { Err(map_winhttp_error(Error::from_thread())) } else { Ok(Self(raw)) }
        }
    }

    impl Drop for Handle {
        fn drop(&mut self) {
            // SAFETY: handle belongs solely to this wrapper.
            let _ = unsafe { WinHttpCloseHandle(self.0) };
        }
    }

    fn map_winhttp_error(error: Error) -> TransportError {
        let code = error.code().0 as u32 & 0xffff;
        if code == ERROR_WINHTTP_TIMEOUT { TransportError::Timeout } else { TransportError::Network(error.to_string()) }
    }

    /// Windows WinHTTP JSON transport using the system proxy and certificate store.
    pub struct WinHttpTransport {
        session: Mutex<Option<Arc<Handle>>>,
    }

    impl WinHttpTransport {
        pub fn new() -> Self {
            Self { session: Mutex::new(None) }
        }

        fn session(&self) -> Result<Arc<Handle>, TransportError> {
            let mut guard = self.session.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(existing) = guard.as_ref() {
                return Ok(Arc::clone(existing));
            }
            // SAFETY: string literal outlives the call.
            let opened = Handle::new(unsafe {
                WinHttpOpen(w!("Skryb"), WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY, PCWSTR::null(), PCWSTR::null(), 0)
            })?;
            let shared = Arc::new(opened);
            *guard = Some(Arc::clone(&shared));
            Ok(shared)
        }
    }

    impl Default for WinHttpTransport {
        fn default() -> Self {
            Self::new()
        }
    }

    impl HttpTransport for WinHttpTransport {
        fn post_json(&self, request: &HttpRequest) -> Result<HttpResponse, TransportError> {
            let place =
                Place::of(&request.url).ok_or_else(|| TransportError::Network("Invalid request URL.".to_owned()))?;
            let session = self.session()?;
            let body_bytes = serde_json::to_vec(&request.body).map_err(|e| TransportError::Network(e.to_string()))?;
            let total_len = u32::try_from(body_bytes.len())
                .map_err(|_| TransportError::Network("Request body too large.".to_owned()))?;
            let headers_text: String = request.headers.iter().map(|(k, v)| format!("{k}: {v}\r\n")).collect();
            let headers_u16: Vec<u16> = headers_text.encode_utf16().collect();
            let flags = if place.is_secure { WINHTTP_FLAG_SECURE } else { WINHTTP_OPEN_REQUEST_FLAGS(0) };
            let timeout_ms = i32::try_from(request.timeout_ms).unwrap_or(i32::MAX);
            let connect_ms = timeout_ms.min(15_000);

            // SAFETY: strings and buffers remain valid across each WinHTTP call; handles drop in reverse order.
            unsafe {
                let connection = Handle::new(WinHttpConnect(session.0, &HSTRING::from(place.server), place.port, 0))?;
                let req = Handle::new(WinHttpOpenRequest(
                    connection.0,
                    w!("POST"),
                    &HSTRING::from(place.path),
                    PCWSTR::null(),
                    PCWSTR::null(),
                    std::ptr::null(),
                    flags,
                ))?;
                WinHttpSetTimeouts(req.0, connect_ms, connect_ms, timeout_ms, timeout_ms).map_err(map_winhttp_error)?;
                WinHttpSendRequest(req.0, (!headers_u16.is_empty()).then_some(&headers_u16), None, 0, total_len, 0)
                    .map_err(map_winhttp_error)?;

                let mut written = 0usize;
                while written < body_bytes.len() {
                    let mut chunk = 0u32;
                    let remaining = (body_bytes.len() - written) as u32;
                    WinHttpWriteData(req.0, Some(body_bytes[written..].as_ptr().cast()), remaining, &mut chunk)
                        .map_err(map_winhttp_error)?;
                    if chunk == 0 {
                        return Err(TransportError::Network("Failed to write request body.".to_owned()));
                    }
                    written += chunk as usize;
                }

                WinHttpReceiveResponse(req.0, std::ptr::null_mut()).map_err(map_winhttp_error)?;

                let mut status = 0u32;
                let mut status_len = size_of::<u32>() as u32;
                WinHttpQueryHeaders(
                    req.0,
                    WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER,
                    PCWSTR::null(),
                    Some((&raw mut status).cast()),
                    &mut status_len,
                    std::ptr::null_mut(),
                )
                .map_err(map_winhttp_error)?;

                let mut response_body = Vec::new();
                loop {
                    let mut available = 0u32;
                    WinHttpQueryDataAvailable(req.0, &mut available).map_err(map_winhttp_error)?;
                    if available == 0 {
                        break;
                    }
                    let room = MAX_RESPONSE_BYTES.saturating_sub(response_body.len());
                    let wanted = (available as usize).min(room);
                    if wanted == 0 {
                        return Err(TransportError::Network("Response exceeded size limit.".to_owned()));
                    }
                    let offset = response_body.len();
                    response_body.resize(offset + wanted, 0);
                    let mut read = 0u32;
                    let res =
                        WinHttpReadData(req.0, response_body[offset..].as_mut_ptr().cast(), wanted as u32, &mut read);
                    response_body.truncate(offset + read as usize);
                    res.map_err(map_winhttp_error)?;
                    if read == 0 {
                        break;
                    }
                }

                Ok(HttpResponse { status_code: status as u16, body: response_body })
            }
        }
    }
}

#[cfg(windows)]
pub use winhttp::WinHttpTransport;

#[cfg(not(windows))]
pub struct WinHttpTransport;

#[cfg(not(windows))]
impl WinHttpTransport {
    pub fn new() -> Self {
        Self
    }
}

#[cfg(not(windows))]
impl Default for WinHttpTransport {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(not(windows))]
impl HttpTransport for WinHttpTransport {
    fn post_json(&self, _request: &HttpRequest) -> Result<HttpResponse, TransportError> {
        Err(TransportError::Network("WinHTTP is only available on Windows.".to_owned()))
    }
}
