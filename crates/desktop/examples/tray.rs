//! Shows the icon in every state, four seconds each, with a menu to try. "Quit" ends it.

mod support;

use std::time::{Duration, Instant};

use skryb_core::state::AppState;
use skryb_desktop::system::become_dpi_aware;
use skryb_desktop::tray::{Choice, MenuContent, Tray, TrayEvent};

fn main() {
    support::print_log();
    become_dpi_aware();
    let menu = || {
        let two = |one: &str, other: &str| [one, other].map(|name| (name.to_owned(), name.to_owned())).to_vec();
        MenuContent {
            state: "Ready".into(),
            microphones: Some(Choice {
                offered: two("Desk Microphone", "Headset"),
                chosen: "Old one".into(),
                ..Default::default()
            }),
            choices: vec![Choice {
                title: "Language".into(),
                offered: two("English", "Arabic"),
                chosen: "Arabic".into(),
            }],
            ..Default::default()
        }
    };
    let (events, received) = std::sync::mpsc::channel();
    let tray = Tray::new(AppState::Loading, "Loading the model…", menu, move |event| drop(events.send(event)))
        .expect("tray window");
    let handle = tray.handle();
    handle.set_visible(true);
    std::thread::spawn(move || {
        let states = [
            (AppState::Loading, "Loading the model…"),
            (AppState::Idle, "Ready"),
            (AppState::Recording, "Recording…"),
            (AppState::Transcribing, "Transcribing…"),
            (AppState::Error, "Something went wrong"),
        ];
        for (state, label) in states.into_iter().cycle() {
            handle.set_state(state, label);
            let started = Instant::now();
            handle.set_elapsed((state == AppState::Recording).then(|| Box::new(move || started.elapsed()) as _));
            if state == AppState::Error {
                handle.notify("Skryb", "This is what a notification looks like.");
            }
            while let Some(left) = Duration::from_secs(4).checked_sub(started.elapsed()) {
                let Ok(event) = received.recv_timeout(left) else { break };
                println!("{event:?}");
                if event == TrayEvent::Quit {
                    return handle.stop();
                }
            }
        }
    });
    tray.run();
}
