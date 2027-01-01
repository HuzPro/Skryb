//! Error types returned across the streaming pipeline and native engines.

use thiserror::Error;

/// Errors produced by streaming sessions, model loaders, and audio capture hooks.
#[derive(Debug, Error)]
pub enum StreamingError {
    #[error("{0}")]
    NotLoaded(String),
    #[error("{0}")]
    UnsupportedDevice(String),
    #[error("{0}")]
    InvalidInput(String),
    #[error("archive error: {0}")]
    Archive(String),
    #[error("unsafe checkpoint pickle: {0}")]
    UnsafePickle(String),
    #[error("checkpoint pickle error: {0}")]
    Pickle(String),
    #[error("model error: {0}")]
    Model(String),
    #[error("audio capture error: {0}")]
    Audio(String),
    #[error("engine error: {0}")]
    Engine(String),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

pub type Result<T> = std::result::Result<T, StreamingError>;
