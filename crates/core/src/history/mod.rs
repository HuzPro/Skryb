//! Past dictations: read back from the session logs, counted, deleted and exported.

mod entries;
mod index;
mod manage;
mod retention;
mod usage;

use std::io;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

pub(crate) use entries::is_session_name;
pub use entries::{Entry, Status};
pub use retention::Pruner;
pub use usage::{Reliability, Report, Usage};

use crate::time::{Day, Stamp};
use crate::unpoisoned;
use index::Index;

/// Every dictation that is kept, newest first.
pub type Entries = Arc<Vec<Arc<Entry>>>;

pub struct History {
    root: PathBuf,
    index: Index,
    report: Mutex<Option<(Entries, Day, Arc<Report>)>>,
}

impl History {
    /// The history in the folder `root`, with what it holds remembered in the file `cache` between starts.
    pub fn new(root: PathBuf, cache: PathBuf) -> Self {
        Self { index: Index::new(root.clone(), cache), root, report: Mutex::default() }
    }

    /// Read-only history view that never reads or writes a disk cache file.
    pub fn read_only(root: PathBuf) -> Self {
        Self { index: Index::read_only(root.clone()), root, report: Mutex::default() }
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Read what the last start remembered, so that the first look at the history is quick.
    pub fn warm_up(&self) {
        self.index.warm_up();
    }

    pub fn entries(&self) -> Entries {
        self.index.entries()
    }

    /// The entries with `query` in what was heard or typed.
    pub fn matching(&self, query: &str) -> Entries {
        entries::matching(&self.entries(), query)
    }

    /// Home's numbers, the days counted by this PC's clock.
    pub fn usage(&self) -> Arc<Report> {
        let (entries, today) = (self.entries(), Day::today());
        let mut last = unpoisoned(&self.report);
        if let Some((counted, day, report)) = &*last
            && Arc::ptr_eq(counted, &entries)
            && *day == today
        {
            return Arc::clone(report);
        }
        let report = Arc::new(Report::of(&entries, today));
        *last = Some((entries, today, Arc::clone(&report)));
        report
    }

    /// The entry an id such as `20260920T080001Z-0123abcd.7` names, read from its own session's log.
    pub fn find(&self, id: &str) -> Option<Entry> {
        let (session, line) = id.rsplit_once('.')?;
        let digits = !line.is_empty() && line.bytes().all(|byte| byte.is_ascii_digit());
        let line: usize = digits.then(|| line.parse().ok())??;
        entries::of_session(&self.root, session).entries.into_iter().find(|entry| entry.line == line)
    }

    pub fn delete(&self, entry: &Entry) {
        manage::delete(&self.root, std::iter::once(entry), Stamp::now());
        self.index.forget_session(&entry.session);
    }

    /// Delete everything and return `(deleted_count, all_succeeded)`.
    pub fn delete_all_checked(&self) -> (usize, bool) {
        crate::unfinished::delete(&self.root, None);
        let entries = self.entries();
        let (deleted, all_ok) = manage::delete_checked(&self.root, entries.iter().map(Arc::as_ref), Stamp::now());
        self.index.clear();
        *unpoisoned(&self.report) = None;
        (deleted, all_ok)
    }

    /// Delete what is older than `days`; an entry exactly that old stays. 0 keeps everything.
    pub fn prune(&self, days: i64) -> usize {
        self.prune_at(days, Stamp::now())
    }

    fn prune_at(&self, days: i64, now: Stamp) -> usize {
        let Ok(days @ 1..) = u64::try_from(days) else { return 0 };
        let before = now.minus(std::time::Duration::from_secs(days.saturating_mul(86_400)));
        crate::unfinished::delete(&self.root, Some(before));
        let entries = self.entries();
        manage::delete(&self.root, entries.iter().map(Arc::as_ref).filter(|entry| entry.at < before), now)
    }

    /// Copy the recording to `destination`: as WAV, unless that asks for FLAC.
    pub fn export_audio(&self, entry: &Entry, destination: &Path) -> Result<(), ExportError> {
        manage::export_audio(&self.root, entry, destination)
    }

    /// Write the entries with `query` in them as a spreadsheet, and return how many those are.
    pub fn export_csv(&self, query: &str, destination: &Path) -> io::Result<usize> {
        let entries = self.matching(query);
        manage::export_csv(&entries, destination)?;
        Ok(entries.len())
    }
}

#[derive(Debug)]
pub enum ExportError {
    /// The log names a file outside the history folder.
    NotOurs,
    Io(io::Error),
}

#[cfg(test)]
pub(crate) mod testing {
    use std::fs;
    use std::path::{Path, PathBuf};

    use serde_json::{Value, json};

    /// A session's folder with a log of `events`.
    pub fn session(root: &Path, name: &str, events: &[Value]) -> PathBuf {
        let folder = root.join(name);
        fs::create_dir_all(folder.join("audio")).unwrap();
        fs::create_dir_all(folder.join("transcripts")).unwrap();
        let lines: Vec<String> = events.iter().map(|event| format!("{event}\r\n")).collect();
        fs::write(folder.join("session.jsonl"), lines.concat()).unwrap();
        folder
    }

    pub fn dictation(index: i64, at: &str, text: &str) -> Value {
        json!({
            "event": "transcription", "index": index, "requested_at": at, "audio_seconds": 2.5,
            "audio_path": format!("audio/{index:04}.flac"), "text": text,
            "transcript_path": format!("transcripts/{index:04}.txt"), "is_empty": text.is_empty(),
            "error": null, "typed_text": text.to_uppercase(),
        })
    }
}
