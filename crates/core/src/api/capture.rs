//! Recording a shortcut from the keys pressed, while Skryb's own shortcuts are paused.

use std::sync::{Arc, Mutex};

use serde_json::{Value, json};

use crate::bindings::{is_modifier, key_codes, shown};
use crate::host::{Host, KeyMove};
use crate::unpoisoned;

const ESCAPE: &str = "esc";
const COPILOT_KEY: [&str; 3] = ["cmd", "shift", "f23"];
const RIGHT_CTRL: &str = "ctrl_r";

/// Every key is swallowed while it runs, so it only does between the window's on and off, or until Esc.
///
/// The window ends the recording at the first key that isn't Ctrl, Alt, Shift or Win. Nothing says that a shortcut
/// made of only those is complete, so letting go of one ends it here. One let go on its own was a slip.
///
/// Swallowing the Copilot key also stops Windows from turning it into the right Ctrl. Where it is set to do that, the
/// key is recorded as the right Ctrl that the shortcut will see.
pub(super) struct Capture {
    host: Arc<dyn Host>,
    shared: Arc<Shared>,
}

struct Shared {
    now: Mutex<Now>,
    tell: Box<dyn Fn(&Value) + Send + Sync>,
}

#[derive(Default)]
struct Now {
    is_active: bool,
    keys: Vec<String>,
    last: String,
    copilot_is_right_ctrl: bool,
}

impl Capture {
    pub fn new(host: Arc<dyn Host>, tell: impl Fn(&Value) + Send + Sync + 'static) -> Self {
        Self { host, shared: Arc::new(Shared { now: Mutex::default(), tell: Box::new(tell) }) }
    }

    pub fn start(&self) -> Result<(), String> {
        // Asked for each recording, as Windows' setting can change.
        let copilot_is_right_ctrl = self.host.copilot_acts_as_right_ctrl();
        {
            let mut now = unpoisoned(&self.shared.now);
            if now.is_active {
                return Ok(());
            }
            *now = Now { is_active: true, copilot_is_right_ctrl, ..Now::default() };
        }
        let (shared, host) = (Arc::clone(&self.shared), Arc::clone(&self.host));
        let keys = move |key: KeyMove| {
            let is_over = match key {
                KeyMove::Down(name) => shared.pressed(name),
                KeyMove::Up(name) => shared.let_go(name),
            };
            if is_over {
                // The hook has to answer Windows at once, and can't stop itself.
                let host = Arc::clone(&host);
                std::thread::spawn(move || host.stop_capture());
            }
        };
        self.host.start_capture(Box::new(keys)).inspect_err(|_| {
            self.shared.end();
        })
    }

    pub fn stop(&self) {
        if self.shared.end() {
            self.host.stop_capture();
        }
    }
}

impl Shared {
    fn end(&self) -> bool {
        std::mem::take(&mut unpoisoned(&self.now).is_active)
    }

    /// Returns whether the recording is over.
    fn pressed(&self, name: &str) -> bool {
        if name == ESCAPE {
            let is_over = self.end();
            if is_over {
                (self.tell)(&json!({"error": "Recording the shortcut was cancelled.", "cancelled": true}));
            }
            return is_over;
        }
        let combo = {
            let mut now = unpoisoned(&self.now);
            // A held key repeats, and F23 does so under what is the right Ctrl by then.
            if !now.is_active || now.last == name {
                return false;
            }
            name.clone_into(&mut now.last);
            now.keys.push(name.to_owned());
            if now.copilot_is_right_ctrl && now.keys.ends_with(&COPILOT_KEY.map(str::to_owned)) {
                let before = now.keys.len() - COPILOT_KEY.len();
                now.keys.truncate(before);
                now.keys.push(RIGHT_CTRL.to_owned());
            }
            now.keys.join("+")
        };
        (self.tell)(&json!({"keys": combo, "display": shown(&combo)}));
        false
    }

    /// Returns whether the recording is over.
    fn let_go(&self, name: &str) -> bool {
        let combo = {
            let mut now = unpoisoned(&self.now);
            let combo = now.keys.join("+");
            let is_modifiers = key_codes(&combo).is_ok_and(|codes| codes.into_iter().all(is_modifier));
            if !now.is_active || !is_modifiers || !now.keys.iter().any(|key| key == name) {
                return false;
            }
            if now.keys.len() == 1 {
                now.keys.clear();
                now.last.clear();
                return false;
            }
            now.is_active = false;
            combo
        };
        (self.tell)(&json!({"keys": combo, "display": shown(&combo), "done": true}));
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::TestHost;

    struct Recording {
        host: Arc<TestHost>,
        capture: Capture,
        told: Arc<Mutex<Vec<Value>>>,
    }

    fn recording(copilot_is_right_ctrl: bool) -> Recording {
        let host = Arc::new(TestHost { copilot_is_right_ctrl, ..TestHost::default() });
        let told = Arc::new(Mutex::new(Vec::new()));
        let telling = Arc::clone(&told);
        let capture = Capture::new(host.clone(), move |event| unpoisoned(&telling).push(event.clone()));
        capture.start().unwrap();
        Recording { host, capture, told }
    }

    impl Recording {
        fn down(&self, keys: &[&str]) {
            keys.iter().for_each(|key| self.host.key(KeyMove::Down(key)));
        }

        fn last(&self) -> Value {
            unpoisoned(&self.told).last().cloned().unwrap_or_default()
        }

        fn wait_for_the_end(&self) {
            for _ in 0..500 {
                if self.host.calls().iter().any(|call| call == "stop capture") {
                    return;
                }
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
            panic!("the keys are still taken");
        }
    }

    #[test]
    fn each_new_key_is_told_with_those_before_it_and_a_held_one_only_once() {
        let recording = recording(false);
        recording.down(&["ctrl", "ctrl", "shift", "m", "m"]);
        assert_eq!(unpoisoned(&recording.told).len(), 3);
        assert_eq!(recording.last(), json!({"keys": "ctrl+shift+m", "display": "Ctrl + Shift + M"}));
        recording.host.key(KeyMove::Up("ctrl"));
        assert_eq!(unpoisoned(&recording.told).len(), 3);
        recording.capture.stop();
        recording.capture.stop();
        assert_eq!(recording.host.calls(), ["start capture", "stop capture"]);
        recording.down(&["x"]);
        assert_eq!(unpoisoned(&recording.told).len(), 3);
    }

    #[test]
    fn escape_cancels_and_gives_the_keyboard_back() {
        let recording = recording(false);
        recording.down(&["ctrl", "esc", "esc"]);
        assert_eq!(recording.last(), json!({"error": "Recording the shortcut was cancelled.", "cancelled": true}));
        assert_eq!(unpoisoned(&recording.told).len(), 2);
        recording.wait_for_the_end();
    }

    #[test]
    fn letting_go_ends_a_shortcut_of_modifiers_alone_but_one_let_go_on_its_own_was_a_slip() {
        let recording = recording(false);
        recording.down(&["shift"]);
        recording.host.key(KeyMove::Up("shift"));
        recording.down(&["ctrl", "cmd"]);
        recording.host.key(KeyMove::Up("ctrl"));
        assert_eq!(recording.last(), json!({"keys": "ctrl+cmd", "display": "Ctrl + Win", "done": true}));
        recording.wait_for_the_end();
    }

    #[test]
    fn the_copilot_key_is_recorded_as_the_right_ctrl_where_windows_makes_it_that() {
        let keys = ["cmd", "shift", "f23", "f23"];
        let swapped = recording(true);
        swapped.down(&keys);
        assert_eq!(swapped.last()["keys"], "ctrl_r");
        swapped.down(&["m"]);
        assert_eq!(swapped.last()["display"], "Right Ctrl + M");
        let plain = recording(false);
        plain.down(&keys);
        assert_eq!(plain.last()["keys"], "cmd+shift+f23");
    }

    #[test]
    fn a_keyboard_that_cannot_be_taken_can_be_tried_again() {
        let host = Arc::new(TestHost { refuses_capture: true, ..TestHost::default() });
        let capture = Capture::new(host, |_| ());
        assert_eq!(capture.start(), Err("no hook".to_owned()));
        assert_eq!(capture.start(), Err("no hook".to_owned()));
    }
}
