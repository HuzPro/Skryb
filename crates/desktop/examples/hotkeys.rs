//! Prints what the shortcuts do for half a minute: Ctrl+Alt+M dictates, Mouse 4 and F9 are held to
//! dictate, Ctrl+Alt+V pastes the last one, Esc cancels. `hotkeys capture` records keys instead.

mod support;

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::channel;
use std::time::{Duration, Instant};

use skryb_core::bindings::{Action, Binding};
use skryb_desktop::hotkeys::{HotkeyEvent, Hotkeys, Listening, copilot_key_acts_as_right_ctrl};

fn main() {
    support::print_log();
    println!("Copilot key acts as Right Ctrl: {}", copilot_key_acts_as_right_ctrl());
    let listening = Listening {
        bindings: vec![
            Binding::new("ctrl+alt+m", "toggle", Action::Dictate),
            Binding::new("mouse4", "hold", Action::Dictate),
            Binding::new("f9", "hold", Action::Dictate),
            Binding::new("ctrl+alt+v", "press", Action::PasteLast),
        ],
        wired: vec![Action::Dictate, Action::PasteLast],
        double_tap_locks_hold: true,
    };
    let recording = Arc::new(AtomicBool::new(false));
    let (events, received) = channel();
    let hotkeys = Hotkeys::start(listening, Arc::clone(&recording), events, None).expect("hooks");
    if std::env::args().any(|argument| argument == "capture") {
        hotkeys.start_capture().expect("capture");
    }
    let end = Instant::now() + Duration::from_secs(30);
    while let Ok(event) = received.recv_timeout(end.saturating_duration_since(Instant::now())) {
        match event {
            HotkeyEvent::Pressed(Action::Dictate) => _ = recording.fetch_xor(true, Ordering::AcqRel),
            HotkeyEvent::Released(_) | HotkeyEvent::Cancel => recording.store(false, Ordering::Release),
            _ => {}
        }
        println!("{event:?}, recording: {}", recording.load(Ordering::Acquire));
    }
}
