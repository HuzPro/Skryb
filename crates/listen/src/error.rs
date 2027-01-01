//! Errors returned by meeting audio, decoding, playback, and diarization components.

use std::fmt;
use std::io;

/// An error from meeting capture, media decoding, playback, or diarization.
#[derive(Debug)]
pub enum ListenError {
    /// A user-facing sentence about a media file that cannot be read.
    MediaFile(String),
    /// A GPU diarizer failure that callers may fall back from onto the CPU.
    GpuEngine(String),
    /// A diarizer or model error that does not trigger GPU->CPU fallback.
    Diarization(String),
    /// A missing recording or file.
    NotFound(String),
    /// Invalid or mismatched audio data, range, or container.
    InvalidData(String),
    /// A general runtime or capture failure.
    Runtime(String),
    /// Underlying I/O error.
    Io(io::Error),
}

impl ListenError {
    pub fn message(&self) -> String {
        self.to_string()
    }
}

impl fmt::Display for ListenError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MediaFile(msg)
            | Self::GpuEngine(msg)
            | Self::Diarization(msg)
            | Self::NotFound(msg)
            | Self::InvalidData(msg)
            | Self::Runtime(msg) => f.write_str(msg),
            Self::Io(err) => err.fmt(f),
        }
    }
}

impl std::error::Error for ListenError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(err) => Some(err),
            _ => None,
        }
    }
}

impl From<io::Error> for ListenError {
    fn from(err: io::Error) -> Self {
        Self::Io(err)
    }
}

pub type Result<T> = std::result::Result<T, ListenError>;
