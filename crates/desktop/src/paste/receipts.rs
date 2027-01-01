//! When a promised text has been read, so the old clipboard can come back.
//!
//! What counts as a read, and the three waits, follow Handy's `paste_tx`
//! (https://github.com/cjpais/Handy, MIT, Copyright (c) 2025 CJ Pais).

use std::time::{Duration, Instant};

/// Some apps read the clipboard several times for one paste (Chromium probes, then reads), so the
/// old clipboard comes back this long after the last read.
const QUIET: Duration = Duration::from_millis(200);
/// The longest a dictation may sit on the clipboard when nothing reads it.
const LONGEST: Duration = Duration::from_secs(8);
/// Windows asks for promised text once. When another program, such as a clipboard manager, read it
/// before the paste keys, the target's own read goes unseen, and all that is left is a fixed wait.
const UNSEEN_READ: Duration = Duration::from_secs(1);

/// What has happened to one promised paste.
#[derive(Clone, Debug)]
pub(crate) struct Receipts {
    pub(crate) published_at: Instant,
    pub(crate) sent_at: Option<Instant>,
    pub(crate) read_at: Vec<Instant>,
    /// Another program put something on the clipboard: that is newer than what was saved.
    pub(crate) ownership_lost: bool,
}

impl Receipts {
    pub(crate) fn new(published_at: Instant) -> Self {
        Self { published_at, sent_at: None, read_at: Vec::new(), ownership_lost: false }
    }

    /// A read before the paste keys is some other program reacting to the change itself.
    fn read_by_target_at(&self) -> Option<Instant> {
        let sent = self.sent_at?;
        self.read_at.iter().rev().copied().find(|&at| at >= sent)
    }

    /// When to stop waiting, going by what has happened so far.
    pub(crate) fn over_at(&self) -> Instant {
        if self.ownership_lost {
            return self.published_at;
        }
        let longest = self.published_at + LONGEST;
        match (self.read_by_target_at(), self.sent_at) {
            (Some(read), _) => longest.min(read + QUIET),
            (None, Some(sent)) if !self.read_at.is_empty() => longest.min(sent + UNSEEN_READ),
            _ => longest,
        }
    }

    pub(crate) fn why_over(&self, cancelled: bool) -> String {
        if self.ownership_lost {
            return "another program took the clipboard".into();
        }
        if let (Some(read), Some(sent)) = (self.read_by_target_at(), self.sent_at) {
            return format!("read {} ms after the paste keys", (read - sent).as_millis());
        }
        if cancelled {
            return "the next paste started before any read".into();
        }
        if self.read_at.is_empty() {
            return "nothing read the clipboard in time".into();
        }
        "another program read the text before the paste keys, so the fixed wait was used".into()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn over_after(sent: Option<u64>, reads: &[u64], lost: bool) -> u128 {
        let start = Instant::now();
        let at = |ms: u64| start + Duration::from_millis(ms);
        let receipts = Receipts {
            published_at: start,
            sent_at: sent.map(at),
            read_at: reads.iter().map(|&ms| at(ms)).collect(),
            ownership_lost: lost,
        };
        (receipts.over_at() - start).as_millis()
    }

    #[test]
    fn the_wait_ends_once_the_target_has_gone_quiet() {
        assert_eq!(over_after(Some(20), &[30], false), 230);
        assert_eq!(over_after(Some(20), &[30, 180, 950], false), 1150);
        assert_eq!(over_after(Some(20), &[20], false), 220);
    }

    #[test]
    fn a_read_before_the_keys_is_another_program_and_leaves_a_fixed_wait() {
        assert_eq!(over_after(Some(20), &[5], false), 1020);
        assert_eq!(over_after(Some(20), &[5, 400], false), 600);
    }

    #[test]
    fn nothing_waits_longer_than_eight_seconds_and_a_newer_copy_ends_it_at_once() {
        assert_eq!(over_after(Some(20), &[], false), 8000);
        assert_eq!(over_after(None, &[5], false), 8000);
        assert_eq!(over_after(Some(20), &[7950], false), 8000);
        assert_eq!(over_after(Some(20), &[30], true), 0);
    }
}
