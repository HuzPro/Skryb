//! Newer releases for a copy that was installed.

use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use serde_json::Value;
use skryb_core::downloads::words_for;
use skryb_core::events::Event;
use skryb_download::{Wanted, Web, fetch};
use skryb_place::Place;
use skryb_update::{Options, RELEASES_URL, Source, Updater, did_not_come_up};

use crate::app::App;
use crate::{VERSION, in_background};

/// A release and the few files it names.
const LONGEST_ANSWER: usize = 1 << 20;
const NOT_A_RELEASE: &str = "The server didn't send what Skryb asked for. Try again later.";

struct Releases {
    web: Web,
    url: &'static str,
}

impl Source for Releases {
    fn latest(&self) -> Result<Value, String> {
        let answer = self.web.read(self.url, LONGEST_ANSWER).map_err(|error| error.to_string())?;
        serde_json::from_slice(&answer).map_err(|error| {
            log::warn!("What {} sent isn't a release: {error}", self.url);
            NOT_A_RELEASE.to_owned()
        })
    }

    fn download(
        &self,
        url: &str,
        target: &Path,
        size: u64,
        on_progress: &(dyn Fn(u64) + Sync),
        cancelled: &AtomicBool,
    ) -> Result<(), String> {
        let wanted = Wanted { url, target, size };
        fetch(&self.web, &wanted, on_progress, &|| cancelled.load(Ordering::Acquire))
            .map_err(|failure| words_for(&failure))
    }
}

/// Have `app` update itself if it can. [`start`] begins to look.
pub fn attach_if_installed(app: &Arc<App>) {
    if !Place::here().is_installed() {
        return;
    }
    match Web::new("skryb") {
        Ok(web) => attach(app, Arc::new(Releases { web, url: RELEASES_URL })),
        Err(error) => log::error!("Skryb can't look for updates: {error}"),
    }
}

pub fn attach(app: &Arc<App>, source: Arc<dyn Source>) {
    let config = Arc::clone(&app.core.config);
    let dictations = Arc::clone(&app.dictations.shared);
    let meetings = Arc::clone(&app.meetings);
    let (closing, quitting, telling, offering) =
        (Arc::downgrade(app), Arc::downgrade(app), Arc::downgrade(app), Arc::downgrade(app));
    let updater = Updater::new(
        Options {
            running_version: VERSION.to_owned(),
            updates_dir: app.core.paths.updates(),
            source,
            enabled: Box::new(move || config.read(|data| data.is_not_off("updates.check_automatically"))),
            is_busy: Box::new(move || dictations.is_dictating() || meetings.live().is_some()),
            close_window: Box::new(move || {
                if let Some(app) = closing.upgrade() {
                    app.hand_over_window();
                }
            }),
            quit: Box::new(move || {
                if let Some(app) = quitting.upgrade() {
                    app.quit();
                }
            }),
            on_change: Box::new(move |_| {
                if let Some(app) = telling.upgrade() {
                    app.publish_app();
                }
            }),
            offer: Box::new(move |version| {
                if let Some(app) = offering.upgrade() {
                    app.core.bus.publish(&Event::UpdateReady { version: version.to_owned() });
                }
            }),
            start_installer: None,
        },
        Box::new(|| Place::here().version().map(did_not_come_up).unwrap_or_default()),
    );
    app.attach_updater(updater);
}

/// Look for releases from here on, and open the window the last version handed over.
///
/// Setup comes first: an update closes the window, and closing that one before it is done quits Skryb.
pub fn start(app: &Arc<App>) {
    if app.updater().is_none() {
        return;
    }
    let app = Arc::clone(app);
    in_background("updates", move || {
        app.setup.wait_until_done();
        let Some(updater) = app.updater() else { return };
        updater.start();
        // The window would read what is left of the last update, and `start` clears that away.
        if updater.window_to_restore() {
            app.restore_page("settings");
        }
    });
}
