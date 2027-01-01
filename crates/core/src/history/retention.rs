//! Deleting what is older than somebody wants to keep, now and then while Skryb is open.

use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::time::Duration;

use super::History;
use crate::config::Config;
use crate::events::{Bus, Event};
use crate::settings::retention_days;
use crate::state::AppState;
use crate::unpoisoned;

const EVERY: Duration = Duration::from_secs(6 * 60 * 60);

/// Runs on a thread of its own, which is only there while there is an age to keep to.
pub struct Pruner {
    history: Arc<History>,
    config: Arc<Config>,
    now: Mutex<Now>,
    changed: Condvar,
}

#[derive(Default)]
struct Now {
    is_running: bool,
    is_asked: bool,
}

impl Pruner {
    /// One that starts once the first model is there and nobody dictates.
    pub fn start_when_ready(history: Arc<History>, config: Arc<Config>, bus: &Bus) -> Arc<Self> {
        let pruner = Arc::new(Self { history, config, now: Mutex::default(), changed: Condvar::new() });
        let (waiting, first) = (Arc::clone(&pruner), std::sync::Once::new());
        bus.subscribe(move |event| {
            if let Event::StateChanged { new: AppState::Idle, .. } = event {
                first.call_once(|| waiting.prune_now());
            }
        });
        pruner
    }

    /// Prune in the background now, and every six hours from here. For when the days to keep have changed, too.
    pub fn prune_now(self: &Arc<Self>) {
        let mut now = unpoisoned(&self.now);
        now.is_asked = true;
        if now.is_running {
            self.changed.notify_all();
        } else if self.days() > 0 {
            let pruner = Arc::clone(self);
            let run = std::thread::Builder::new().name("history-prune".into()).spawn(move || pruner.run());
            now.is_running = run.is_ok();
        }
    }

    fn days(&self) -> i64 {
        self.config.read(retention_days)
    }

    fn run(&self) {
        loop {
            unpoisoned(&self.now).is_asked = false;
            let days = self.days();
            let pruned = self.history.prune(days);
            if pruned > 0 {
                log::info!("Pruned {pruned} history entries older than {days} days.");
            }
            let now = unpoisoned(&self.now);
            let waited = self.changed.wait_timeout_while(now, EVERY, |now| !now.is_asked);
            let (mut now, _) = waited.unwrap_or_else(PoisonError::into_inner);
            if self.days() <= 0 {
                now.is_running = false;
                return;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::testing::{dictation, session};
    use super::*;
    use crate::files::testing::Scratch;

    #[test]
    fn old_dictations_go_once_the_app_is_ready_and_again_when_the_days_to_keep_change() {
        let root = Scratch::new();
        session(&root, "20200101T000000Z-0123abcd", &[dictation(1, "2020-01-01T00:00:00Z", "old")]);
        let config = Arc::new(Config::load(root.join("config.json"), "1").unwrap());
        let history = Arc::new(History::new(root.to_path_buf(), root.join("index.json")));
        let bus = Bus::default();
        let pruner = Pruner::start_when_ready(Arc::clone(&history), Arc::clone(&config), &bus);
        let ready = Event::StateChanged { old: AppState::Loading, new: AppState::Idle };
        bus.publish(&ready);
        assert!(!unpoisoned(&pruner.now).is_running);
        config.set("history.retention_days", 30);
        bus.publish(&ready);
        assert_eq!(history.entries().len(), 1);
        pruner.prune_now();
        for _ in 0..500 {
            if history.entries().is_empty() {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(history.entries().is_empty());
        config.set("history.retention_days", 0);
        pruner.prune_now();
        for _ in 0..500 {
            if !unpoisoned(&pruner.now).is_running {
                return;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        panic!("it still runs with nothing to do");
    }
}
