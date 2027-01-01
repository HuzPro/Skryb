//! Bringing large files from the internet: with several connections, and from where a stopped download got to.

pub mod archives;
mod file;
mod repo;
#[cfg(any(test, feature = "testing"))]
pub mod testing;
mod web;

use std::fmt;
use std::io;

pub use archives::{
    Archive, ArchiveDownloader, ArchivesJob, JobsInOrder, UnpackOptions, sha256_of, unpack, unpack_with_options,
};
pub use file::{Wanted, fetch, reserve, room_at, room_taken, room_taken_in};
pub use repo::{HUGGING_FACE, Repo, RepoFile, resolve, resolve_until};
pub use web::{Web, WebError};

/// Why a download ended before its file was there.
#[derive(Debug)]
pub enum Failure {
    /// Because it was asked to.
    Stopped,
    Web(WebError),
    Disk(io::Error),
    /// A sentence for people.
    Unfit(String),
}

impl fmt::Display for Failure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Stopped => f.write_str("The download was stopped."),
            Self::Web(error) => error.fmt(f),
            Self::Disk(error) => error.fmt(f),
            Self::Unfit(why) => f.write_str(why),
        }
    }
}

impl std::error::Error for Failure {}

impl From<WebError> for Failure {
    fn from(error: WebError) -> Self {
        match error {
            WebError::Cancelled => Self::Stopped,
            other => Self::Web(other),
        }
    }
}

impl From<io::Error> for Failure {
    fn from(error: io::Error) -> Self {
        Self::Disk(error)
    }
}
