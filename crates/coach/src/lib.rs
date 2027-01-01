//! Live meeting coach: DPAPI secrets, Anthropic WinHTTP client, prompt builder, live worker and HTTP handlers.

pub mod coordinator;
pub mod handlers;
pub mod models;
pub mod prompt;
pub mod provider;
pub mod secrets;
pub mod session;
pub mod storage;
mod util;

pub use coordinator::{CoachCoordinator, CoordinatorError, SummaryError, default_draft_path};
pub use handlers::{ApiError, ApiResponse, CoachApi, parse_brief_body};
pub use models::{
    COACH_DRAFT_JSON, COACH_JSON, COACH_MODELS, CoachBrief, CoachEvent, CoachPoint, CoachReply, CoachSettings,
    CoachState, CoachStatus, CoachSuggestion, CoachUsage, DEFAULT_COACH_MODEL, DEFAULT_INTERVAL_SECONDS,
    DEFAULT_MAX_COST_USD, MAX_CONTEXT_CHARS, MAX_DISMISSED, MAX_INTERVAL_SECONDS, MAX_POINT_CHARS, MAX_POINTS,
    MAX_SUGGESTIONS, MIN_INTERVAL_SECONDS, POINT_STATUSES, PointUpdate, SUGGESTION_KINDS, SuggestionDraft,
    SummaryReply, TokenUsage, TranscriptLine, effort_for_model, estimate_cost_usd, is_allowed_coach_model,
    migrate_coach_model, normalize_suggestion_key,
};
pub use prompt::{
    COACH_SYSTEM_PROMPT, ChatMessage, MAX_CONVERSATION_CHARS, SUMMARY_SYSTEM_PROMPT, build_delta_turn,
    build_initial_turn, build_summary_prompt, coach_response_schema, compact_conversation_if_needed,
    format_brief_block, format_timestamp, format_transcript_lines, parse_coach_reply,
};
pub use provider::{
    ANTHROPIC_MESSAGES_URL, ANTHROPIC_VERSION, AnthropicApiProvider, CHECK_TIMEOUT_MS, CoachProvider,
    CoachProviderError, HttpRequest, HttpResponse, HttpTransport, SUMMARY_TIMEOUT_MS, TEST_TIMEOUT_MS, TransportError,
    WinHttpTransport,
};
#[cfg(windows)]
pub use secrets::WindowsDpapiCipher;
pub use secrets::{
    PassthroughCipher, SecretCipher, SecretError, SecretStatus, SecretStore, default_cipher, mask_api_key,
    validate_api_key,
};
pub use session::{LiveCoachOptions, LiveCoachSession, PublishFn, SessionError};
pub use storage::{clear_draft, load_coach_state, load_draft, save_coach_state, save_draft};

#[cfg(test)]
mod tests;
