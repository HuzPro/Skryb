//! Tells when an input hook has to be put in afresh, because Windows no longer calls it.

use std::time::{Duration, Instant};

const FIRST_RETRY: Duration = Duration::from_secs(1);
const LONGEST_RETRY: Duration = Duration::from_secs(60);

/// Windows' own state of each key that is down or was pressed since the last look.
pub(crate) type Notes = Vec<(u8, u16)>;

const PRESSED_SINCE_LAST_LOOK: u16 = 1;

/// Compares what a hook heard with what Windows itself noted down.
///
/// Windows drops a hook that answered too slowly, and skips every hook behind one it won't call, and
/// tells nobody. Silence alone doesn't show it: nobody may be typing, or another program may keep the
/// keys to itself. But Windows notes a key only after every hook has let it through, so a key it
/// noted and the hook never heard was missed.
#[derive(Debug)]
pub(crate) struct HookWatch {
    pub(crate) heard: bool,
    pub(crate) fresh_hook_wanted: bool,
    last: Option<Notes>,
    retry_at: Option<Instant>,
    retry_wait: Duration,
}

impl HookWatch {
    pub(crate) fn new() -> Self {
        Self { heard: false, fresh_hook_wanted: false, last: None, retry_at: None, retry_wait: FIRST_RETRY }
    }

    /// Why the hook should be put in afresh now; asked once a second.
    ///
    /// `holding` says the hook believes a key is down, and only a wanted fresh hook waits for that:
    /// one that hears nothing won't hear the key come up either. `noted` gives nothing while Windows
    /// won't say.
    pub(crate) fn look(
        &mut self,
        holding: bool,
        now: Instant,
        noted: impl FnOnce() -> Option<Notes>,
    ) -> Option<&'static str> {
        if self.heard {
            // Windows' notes still hold what the hook did hear, so the next look only clears them.
            *self = Self { fresh_hook_wanted: self.fresh_hook_wanted, ..Self::new() };
            return None;
        }
        let before = std::mem::replace(&mut self.last, noted());
        let (Some(before), Some(last)) = (before, &self.last) else {
            return None;
        };
        let missed = last
            .iter()
            .any(|(key, state)| state & PRESSED_SINCE_LAST_LOOK != 0 || !before.iter().any(|(known, _)| known == key));
        let quiet = last.is_empty() && !holding;
        let reason = if missed {
            self.may_try_again(now).then_some("after missed input")
        } else {
            (self.fresh_hook_wanted && quiet).then_some("after a lock or sleep")
        };
        if reason.is_some() {
            self.fresh_hook_wanted = false;
        }
        reason
    }

    pub(crate) fn may_try_again(&mut self, now: Instant) -> bool {
        if self.retry_at.is_some_and(|at| now < at) {
            return false;
        }
        self.retry_at = Some(now + self.retry_wait);
        self.retry_wait = (2 * self.retry_wait).min(LONGEST_RETRY);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const M: u8 = 0x4D;
    const CTRL: u8 = 0xA2;
    const DOWN: u16 = 0x8000;
    const PRESSED: u16 = 1;

    struct Bench {
        watch: HookWatch,
        now: Instant,
        /// Nothing behind the lock screen.
        notes: Option<Notes>,
    }

    impl Bench {
        fn new() -> Self {
            Self { watch: HookWatch::new(), now: Instant::now(), notes: Some(vec![]) }
        }
        fn look(&mut self, holding: bool) -> Option<&'static str> {
            let reason = self.watch.look(holding, self.now, || self.notes.clone());
            self.now += Duration::from_secs(1);
            reason
        }
        /// The seconds in which the hook was to be put in afresh.
        fn looks(&mut self, seconds: usize, holding: bool) -> Vec<usize> {
            (0..seconds).filter(|_| self.look(holding).is_some()).collect()
        }
    }

    #[test]
    fn a_key_that_windows_noted_and_the_hook_never_heard_asks_for_a_fresh_hook() {
        let mut bench = Bench::new();
        bench.look(false);
        bench.notes = Some(vec![(M, PRESSED)]);
        assert_eq!(bench.look(false), Some("after missed input"));
    }

    #[test]
    fn an_afternoon_without_a_key_or_with_keys_that_were_heard_asks_for_nothing() {
        assert!(Bench::new().looks(4 * 3600, false).is_empty());
        let mut bench = Bench::new();
        for second in 0..5000 {
            bench.watch.heard = second % 3 != 0;
            bench.notes = Some(if bench.watch.heard { vec![(M, PRESSED)] } else { vec![] });
            assert_eq!(bench.look(false), None);
        }
    }

    #[test]
    fn keys_the_hook_did_hear_are_still_noted_at_the_next_look_and_do_not_count() {
        let mut bench = Bench::new();
        bench.watch.heard = true;
        bench.notes = Some(vec![(M, PRESSED), (CTRL, DOWN | PRESSED)]);
        assert!(bench.looks(2, true).is_empty());
    }

    #[test]
    fn a_key_held_in_silence_is_not_a_missed_one_but_one_that_went_down_is() {
        let mut bench = Bench::new();
        bench.notes = Some(vec![(CTRL, DOWN)]);
        assert!(bench.looks(60, false).is_empty());

        let mut bench = Bench::new();
        bench.looks(3, false);
        bench.notes = Some(vec![(CTRL, DOWN)]);
        assert_eq!(bench.look(false), Some("after missed input"));
    }

    #[test]
    fn a_pin_typed_on_the_lock_screen_is_not_a_missed_key() {
        let mut bench = Bench::new();
        bench.looks(2, false);
        bench.notes = None;
        bench.looks(30, false);
        bench.notes = Some((0x30..0x3A).map(|digit| (digit, PRESSED)).collect());
        assert_eq!(bench.look(false), None);
    }

    #[test]
    fn while_it_does_not_help_it_tries_less_and_less_often_but_once_a_minute() {
        let mut bench = Bench::new();
        bench.notes = Some(vec![(M, PRESSED)]);
        assert_eq!(bench.looks(300, false), [1, 2, 4, 8, 16, 32, 64, 124, 184, 244]);
        bench.watch.heard = true;
        assert_eq!(bench.looks(3, false), [2]);
    }

    #[test]
    fn after_an_unlock_a_fresh_hook_goes_in_once_in_the_first_quiet_second() {
        let mut bench = Bench::new();
        bench.watch.fresh_hook_wanted = true;
        bench.notes = Some(vec![(CTRL, DOWN)]);
        assert!(bench.looks(5, false).is_empty());
        bench.notes = Some(vec![]);
        assert_eq!(bench.look(false), Some("after a lock or sleep"));
        assert!(bench.looks(100, false).is_empty());
    }

    #[test]
    fn a_fresh_hook_waits_for_a_held_shortcut_unless_a_key_was_missed() {
        let mut bench = Bench::new();
        bench.watch.fresh_hook_wanted = true;
        assert!(bench.looks(30, true).is_empty());
        assert_eq!(bench.looks(2, false), [0]);

        let mut bench = Bench::new();
        bench.notes = Some(vec![(M, DOWN | PRESSED)]);
        assert_eq!(bench.looks(2, true), [1]);
    }
}
