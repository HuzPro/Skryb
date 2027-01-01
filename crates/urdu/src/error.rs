//! Error types for native Roman Urdu speech-to-text and punctuation restoration.

use thiserror::Error;

/// Crate-wide error type for `skryb-urdu`.
#[derive(Debug, Error)]
pub enum UrduError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("JSON parse error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("safetensors error: {0}")]
    Safetensors(String),

    #[error("configuration error: {0}")]
    Config(String),

    #[error("tokenizer error: {0}")]
    Tokenizer(String),

    #[error("model error: {0}")]
    Model(String),

    #[error("ONNX error: {0}")]
    Onnx(String),

    #[error("archive error: {0}")]
    Archive(String),

    #[error("invalid input: {0}")]
    InvalidInput(String),
}

/// Convenience result alias for `skryb-urdu`.
pub type Result<T> = std::result::Result<T, UrduError>;
