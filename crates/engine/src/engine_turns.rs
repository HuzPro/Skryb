//! Scheduling turns on a speech model shared between dictation and meetings.
//!
//! One decode runs at a time, and any waiting dictation preempts waiting meeting clips. Meeting turns expose an
//! `AtomicI32` waiting count that native engines poll to stop between passes.

use std::sync::atomic::{AtomicI32, Ordering};
use std::sync::{Condvar, Mutex, PoisonError};

#[derive(Default)]
struct State {
    busy: bool,
    closed: bool,
}

/// Arbitrates access to a shared engine so dictations always go ahead of meeting clips.
#[derive(Default)]
pub struct EngineTurns {
    state: Mutex<State>,
    changed: Condvar,
    dictations_waiting: AtomicI32,
}

/// Active exclusive turn; releases the engine on drop.
pub struct TurnGuard<'a> {
    turns: &'a EngineTurns,
}

/// Active meeting turn carrying a pointer/reference to the live waiting-dictations counter.
pub struct MeetingTurnGuard<'a> {
    turns: &'a EngineTurns,
}

impl EngineTurns {
    pub fn new() -> Self {
        Self::default()
    }

    /// Marks the scheduler closed so no further turns are granted. Returns `true` if idle now.
    pub fn close(&self) -> bool {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        state.closed = true;
        self.changed.notify_all();
        !state.busy
    }

    /// Acquires a high-priority turn for dictation. Returns `None` once closed.
    pub fn dictation(&self) -> Option<TurnGuard<'_>> {
        self.dictations_waiting.fetch_add(1, Ordering::AcqRel);
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        while state.busy && !state.closed {
            state = self.changed.wait(state).unwrap_or_else(PoisonError::into_inner);
        }
        self.dictations_waiting.fetch_sub(1, Ordering::AcqRel);
        if state.closed {
            self.changed.notify_all();
            return None;
        }
        state.busy = true;
        Some(TurnGuard { turns: self })
    }

    /// Acquires a lower-priority turn for a meeting clip once idle and no dictation is waiting.
    /// Returns `None` once closed.
    pub fn meeting(&self) -> Option<MeetingTurnGuard<'_>> {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        while !state.closed && (state.busy || self.dictations_waiting.load(Ordering::Acquire) > 0) {
            state = self.changed.wait(state).unwrap_or_else(PoisonError::into_inner);
        }
        if state.closed {
            return None;
        }
        state.busy = true;
        Some(MeetingTurnGuard { turns: self })
    }

    /// Live count of waiting dictations, suitable for passing to native engine stop flags.
    pub fn dictations_waiting(&self) -> &AtomicI32 {
        &self.dictations_waiting
    }

    fn release(&self) {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        state.busy = false;
        self.changed.notify_all();
    }
}

impl Drop for TurnGuard<'_> {
    fn drop(&mut self) {
        self.turns.release();
    }
}

impl MeetingTurnGuard<'_> {
    /// Atomic counter that turns nonzero as soon as a dictation starts waiting.
    pub fn dictations_waiting(&self) -> &AtomicI32 {
        &self.turns.dictations_waiting
    }
}

impl Drop for MeetingTurnGuard<'_> {
    fn drop(&mut self) {
        self.turns.release();
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Barrier};
    use std::time::Duration;

    use super::*;

    #[test]
    fn dictation_preempts_queued_meetings_and_signals_active_meeting() {
        let turns = Arc::new(EngineTurns::new());
        let order = Arc::new(Mutex::new(Vec::<&'static str>::new()));
        let meeting_started = Arc::new(Barrier::new(2));

        let t1 = Arc::clone(&turns);
        let b1 = Arc::clone(&meeting_started);
        let o1 = Arc::clone(&order);
        let active_meeting = std::thread::spawn(move || {
            let guard = t1.meeting().unwrap();
            b1.wait();
            // Wait until the dictation thread is waiting and flips the stop flag.
            while guard.dictations_waiting().load(Ordering::Acquire) == 0 {
                std::thread::yield_now();
            }
            o1.lock().unwrap().push("meeting1");
        });

        meeting_started.wait();

        let t2 = Arc::clone(&turns);
        let o2 = Arc::clone(&order);
        let queued_meeting = std::thread::spawn(move || {
            let _guard = t2.meeting().unwrap();
            o2.lock().unwrap().push("meeting2");
        });

        // Give queued_meeting a moment to enter wait, then enqueue dictation.
        std::thread::sleep(Duration::from_millis(15));
        let t3 = Arc::clone(&turns);
        let o3 = Arc::clone(&order);
        let dictation = std::thread::spawn(move || {
            let _guard = t3.dictation().unwrap();
            o3.lock().unwrap().push("dictation");
        });

        active_meeting.join().unwrap();
        dictation.join().unwrap();
        queued_meeting.join().unwrap();

        assert_eq!(*order.lock().unwrap(), ["meeting1", "dictation", "meeting2"]);
    }

    #[test]
    fn close_reports_idle_state_and_refuses_new_turns() {
        let turns = EngineTurns::new();
        {
            let _guard = turns.dictation().unwrap();
            assert!(!turns.close());
        }
        assert!(turns.close());
        assert!(turns.dictation().is_none());
        assert!(turns.meeting().is_none());
    }
}
