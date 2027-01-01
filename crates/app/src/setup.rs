//! The first start: the window sets Skryb up, and until that is done no model loads and no shortcut works.

use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::time::{Duration, Instant};

use skryb_core::Core;
use skryb_core::models::Model;

use crate::app::App;
use crate::{in_background, say, unpoisoned};

const NOT_FINISHED: &str =
    "Skryb needs a model before it can work, so it's closing. Open it again to finish setting up.";
/// What the icon says meanwhile.
pub const NOT_SET_UP: &str = "Not set up yet";
const LOOK: Duration = Duration::from_millis(250);
/// For a window to show its first page.
const LONGEST_START: Duration = Duration::from_secs(10);

pub struct Setup {
    is_open: Mutex<bool>,
    ended: Condvar,
}

impl Setup {
    pub fn new(is_open: bool) -> Self {
        Self { is_open: Mutex::new(is_open), ended: Condvar::new() }
    }

    pub fn is_open(&self) -> bool {
        *unpoisoned(&self.is_open)
    }

    pub fn wait_until_done(&self) {
        let is_open = unpoisoned(&self.is_open);
        drop(self.ended.wait_while(is_open, |is_open| *is_open).unwrap_or_else(PoisonError::into_inner));
    }

    fn end(&self) {
        *unpoisoned(&self.is_open) = false;
        self.ended.notify_all();
    }
}

/// Whether the model in the settings is on this PC.
pub fn has_its_model(core: &Core) -> bool {
    Model::find(&core.settings().model_size).is_some_and(|model| model.is_installed(&core.paths.models()))
}

impl App {
    /// Show setup, and quit if somebody closes it before Skryb can work.
    pub fn set_up(self: &Arc<Self>) {
        let app = Arc::clone(self);
        in_background("setup", move || {
            let opened = app.open_window("setup");
            if opened.is_ok() {
                app.wait_for_the_end_of_setup();
            }
            if !app.setup.is_open() || app.is_quitting() {
                return;
            }
            if has_its_model(&app.core) {
                app.end_first_run();
                return app.setup_done();
            }
            say(&opened.map_or_else(|why| why, |()| NOT_FINISHED.to_owned()));
            app.quit();
        });
    }

    /// Until setup is done, its window is closed or Skryb quits.
    fn wait_for_the_end_of_setup(&self) {
        let goes_on = || self.setup.is_open() && !self.is_quitting();
        let latest = Instant::now() + LONGEST_START;
        while goes_on() && self.pages() == 0 && Instant::now() < latest {
            std::thread::sleep(LOOK);
        }
        // A window left by a Skryb that crashed takes the page over, and the new one ends at once.
        let is_ours = self.has_window();
        while goes_on() && if is_ours { self.has_window() } else { self.pages() > 0 } {
            std::thread::sleep(LOOK);
        }
    }

    /// What was chosen is saved. The model loads from here on, on the thread that waits for this.
    pub fn setup_done(&self) {
        self.setup.end();
        self.publish_api_address();
        if let Some(icon) = self.icon() {
            icon.refresh();
        }
        self.shortcuts_changed();
        log::info!("Setup is done.");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn whoever_waits_for_setup_goes_on_once_it_is_done() {
        Setup::new(false).wait_until_done();
        let setup = Arc::new(Setup::new(true));
        let waiting = Arc::clone(&setup);
        let waiter = std::thread::spawn(move || waiting.wait_until_done());
        std::thread::sleep(Duration::from_millis(50));
        assert!(!waiter.is_finished() && setup.is_open());
        setup.end();
        waiter.join().unwrap();
        assert!(!setup.is_open());
    }
}
