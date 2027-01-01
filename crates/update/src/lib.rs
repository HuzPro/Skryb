//! In-app updates: check for a newer release, download and verify its installer, and hand over to setup.

mod hash;
pub mod installed_versions;
mod release;
mod setup;
mod updater;

use std::sync::{Mutex, MutexGuard, PoisonError};

pub use hash::sha256_of;
pub use installed_versions::{
    DELETED_PREFIX, FORGOTTEN_AFTER, STARTS_FILE, TRIED_MARKER, WORKS_MARKER, did_not_come_up, flush_file_no_sync,
    flush_tree_to_disk, it_works, read_starts, take_over, tidy_up,
};
pub use release::{
    INSTALLER_PREFIX, MAX_INSTALLER_BYTES, RELEASES_URL, Release, is_newer, parse_version, release_from_github,
};
pub use setup::{RunningSetup, run_installer};
pub use updater::{
    CHECK_EVERY, FIRST_CHECK, Options, PENDING_FILE, PROGRESS_FILE, RESTORE_WITHIN, Source, StartInstaller,
    UpdateState, UpdateStatus, Updater, WINDOW_FILE,
};

pub(crate) fn unpoisoned<T: ?Sized>(lock: &Mutex<T>) -> MutexGuard<'_, T> {
    lock.lock().unwrap_or_else(PoisonError::into_inner)
}
