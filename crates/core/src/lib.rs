//! Settings, history and the local HTTP API behind the settings window.

use std::sync::{Mutex, MutexGuard, PoisonError};

pub mod api;
pub mod audio;
pub mod bindings;
pub mod config;
mod core;
pub mod dictionary;
pub mod downloads;
pub mod events;
mod fields;
pub mod files;
pub mod history;
pub mod host;
mod jsonl;
pub mod launcher;
pub mod legacy_migrate;
pub mod license;
mod migrations;
pub mod models;
mod names;
pub mod paths;
pub mod people;
pub mod profiler;
pub mod python_leftovers;
mod random;
pub mod rule_counts;
pub mod session;
pub mod session_log;
pub mod settings;
pub mod state;
mod telemetry;
#[cfg(any(test, feature = "testing"))]
pub mod testing;
pub mod time;
mod timing;
pub mod unfinished;
mod words;

pub use crate::core::Core;
pub use words::{in_words, rounded, text_in_words};

/// A lock that a panic elsewhere doesn't take away: what it guards is always whole between statements.
pub(crate) fn unpoisoned<T: ?Sized>(lock: &Mutex<T>) -> MutexGuard<'_, T> {
    lock.lock().unwrap_or_else(PoisonError::into_inner)
}
