//! What the app is doing right now.

use std::fmt;
use std::sync::{Arc, Condvar, Mutex, PoisonError};

use crate::events::{Bus, Event};
use crate::names::named;
use crate::unpoisoned;

named! {
    pub enum AppState {
        Loading = "loading",
        Idle = "idle",
        Recording = "recording",
        Transcribing = "transcribing",
        Error = "error",
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InvalidTransition {
    pub from: AppState,
    pub to: AppState,
}

/// A recording may begin before the first model is there. Until it is, or has failed to load, a recording that ends
/// goes back to `Loading`, not `Idle`.
pub struct StateMachine {
    bus: Arc<Bus>,
    now: Mutex<Now>,
    loaded: Condvar,
}

struct Now {
    state: AppState,
    is_loading: bool,
}

impl fmt::Display for InvalidTransition {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Invalid transition: {} -> {}", self.from.name(), self.to.name())
    }
}

impl std::error::Error for InvalidTransition {}

impl AppState {
    fn may_become(self, new: Self) -> bool {
        use AppState::{Error, Idle, Loading, Recording, Transcribing};
        match self {
            Loading => matches!(new, Idle | Recording | Error),
            Idle => matches!(new, Recording | Error),
            Recording => matches!(new, Transcribing | Idle | Error),
            Transcribing => matches!(new, Recording | Idle | Error),
            Error => new == Idle,
        }
    }
}

impl StateMachine {
    pub fn new(bus: Arc<Bus>, state: AppState) -> Self {
        let now = Now { state, is_loading: state == AppState::Loading };
        Self { bus, now: Mutex::new(now), loaded: Condvar::new() }
    }

    pub fn state(&self) -> AppState {
        unpoisoned(&self.now).state
    }

    /// Whether the first model is still on its way, whatever else is going on.
    pub fn is_loading(&self) -> bool {
        unpoisoned(&self.now).is_loading
    }

    pub fn wait_until_loaded(&self) {
        let now = unpoisoned(&self.now);
        drop(self.loaded.wait_while(now, |now| now.is_loading).unwrap_or_else(PoisonError::into_inner));
    }

    /// The first model is there, or isn't coming. A recording under way goes on.
    pub fn end_loading(&self, failed: bool) {
        {
            let mut now = unpoisoned(&self.now);
            self.finish_loading(&mut now);
            if now.state != AppState::Loading {
                return;
            }
            now.state = AppState::Idle;
        }
        if failed {
            self.bus.publish(&Event::StateChanged { old: AppState::Loading, new: AppState::Error });
            self.bus.publish(&Event::StateChanged { old: AppState::Error, new: AppState::Idle });
        } else {
            self.bus.publish(&Event::StateChanged { old: AppState::Loading, new: AppState::Idle });
        }
    }

    pub fn transition_to(&self, new: AppState) -> Result<(), InvalidTransition> {
        let (old, new) = {
            let mut now = unpoisoned(&self.now);
            let old = now.state;
            if !old.may_become(new) {
                return Err(InvalidTransition { from: old, to: new });
            }
            if old == AppState::Loading && new != AppState::Recording {
                self.finish_loading(&mut now);
            }
            let new = if new == AppState::Idle && now.is_loading { AppState::Loading } else { new };
            now.state = new;
            (old, new)
        };
        self.bus.publish(&Event::StateChanged { old, new });
        Ok(())
    }

    fn finish_loading(&self, now: &mut Now) {
        now.is_loading = false;
        self.loaded.notify_all();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use AppState::{Error, Idle, Loading, Recording, Transcribing};

    type Changes = Arc<Mutex<Vec<(AppState, AppState)>>>;

    fn machine(state: AppState) -> (StateMachine, Changes) {
        let bus = Arc::new(Bus::default());
        let changes = Arc::new(Mutex::new(Vec::new()));
        let seen = Arc::clone(&changes);
        bus.subscribe(move |event| {
            if let Event::StateChanged { old, new } = event {
                unpoisoned(&seen).push((*old, *new));
            }
        });
        (StateMachine::new(bus, state), changes)
    }

    #[test]
    fn a_dictation_goes_through_its_states_and_a_step_that_makes_no_sense_is_refused() {
        let (machine, changes) = machine(Idle);
        for state in [Recording, Transcribing, Recording, Transcribing, Idle, Error, Idle] {
            machine.transition_to(state).unwrap();
        }
        assert_eq!(unpoisoned(&changes).len(), 7);
        let refused = machine.transition_to(Transcribing).unwrap_err();
        assert_eq!(refused.to_string(), "Invalid transition: idle -> transcribing");
        assert_eq!(machine.state(), Idle);
    }

    #[test]
    fn a_recording_that_ends_before_the_first_model_is_there_goes_back_to_loading() {
        let (machine, changes) = machine(Loading);
        machine.transition_to(Recording).unwrap();
        assert!(machine.is_loading());
        machine.transition_to(Idle).unwrap();
        assert_eq!(machine.state(), Loading);
        machine.transition_to(Recording).unwrap();
        machine.end_loading(false);
        assert_eq!(machine.state(), Recording);
        machine.transition_to(Idle).unwrap();
        assert_eq!(unpoisoned(&changes).last(), Some(&(Recording, Idle)));
    }

    #[test]
    fn a_first_model_that_fails_is_told_as_an_error_and_leaves_the_app_ready() {
        let (machine, changes) = machine(Loading);
        std::thread::scope(|scope| {
            scope.spawn(|| machine.wait_until_loaded());
            machine.end_loading(true);
        });
        assert_eq!(*unpoisoned(&changes), [(Loading, Error), (Error, Idle)]);
        assert_eq!(machine.state(), Idle);
    }
}
