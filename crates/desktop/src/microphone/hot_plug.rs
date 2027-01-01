//! Notices microphones plugged in while the app runs.
//!
//! Windows tells every top-level window when any device comes or goes, often several times for one
//! plug, so the notice waits for the dust to settle.

use std::collections::HashSet;
use std::ffi::c_void;
use std::sync::{Mutex, PoisonError};

use log::info;
use windows::Win32::Foundation::FILETIME;
use windows::Win32::System::Threading::{
    CloseThreadpoolTimer, CreateThreadpoolTimer, PTP_CALLBACK_INSTANCE, PTP_TIMER, SetThreadpoolTimer,
    WaitForThreadpoolTimerCallbacks,
};
use windows::core::Result;

use super::devices::{InputDevice, connected, microphone_in_use};

/// One second, in the 100 ns steps Windows counts in; negative for "from now".
const SETTLE: i64 = -10_000_000;

/// A microphone was plugged in.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PluggedIn {
    /// Its name in full.
    pub label: String,
    /// Whether the next recording picks it.
    pub will_be_used: bool,
}

/// The settings a new microphone is held against.
#[derive(Clone, Debug, Default)]
pub struct Choice {
    pub preferred: Vec<String>,
    pub chosen: String,
}

struct Watch {
    known: Mutex<Vec<InputDevice>>,
    is_busy: Box<dyn Fn() -> bool + Send + Sync>,
    choice: Box<dyn Fn() -> Choice + Send + Sync>,
    on_plugged: Box<dyn Fn(PluggedIn) + Send + Sync>,
}

impl Watch {
    fn look_again(&self) {
        let now = connected();
        let mut known = self.known.lock().unwrap_or_else(PoisonError::into_inner);
        let before = std::mem::replace(&mut *known, now.clone());
        drop(known);
        if (self.is_busy)() {
            return;
        }
        for plugged in plugged_in(&before, &now, &(self.choice)()) {
            info!("Microphone plugged in: {:?} (next recording: {}).", plugged.label, plugged.will_be_used);
            (self.on_plugged)(plugged);
        }
    }
}

/// Looks for new microphones a second after the last word of a device that came or went.
pub struct HotPlug {
    timer: PTP_TIMER,
    watch: Box<Watch>,
}

// SAFETY: the timer may be set and closed from any thread, and `Watch` is Sync.
unsafe impl Send for HotPlug {}
unsafe impl Sync for HotPlug {}

impl HotPlug {
    /// The callbacks run on a thread of Windows' pool. While `is_busy`, a new microphone is noted
    /// and nothing is said.
    pub fn new(
        is_busy: impl Fn() -> bool + Send + Sync + 'static,
        choice: impl Fn() -> Choice + Send + Sync + 'static,
        on_plugged: impl Fn(PluggedIn) + Send + Sync + 'static,
    ) -> Result<Self> {
        let watch = Box::new(Watch {
            known: Mutex::new(connected()),
            is_busy: Box::new(is_busy),
            choice: Box::new(choice),
            on_plugged: Box::new(on_plugged),
        });
        let context = (&raw const *watch).cast_mut().cast();
        // SAFETY: the box stays where it is until the timer is closed in `drop`.
        let timer = unsafe { CreateThreadpoolTimer(Some(settled), Some(context), None) }?;
        Ok(Self { timer, watch })
    }

    /// Some device came or went.
    pub fn devices_changed(&self) {
        let due = FILETIME { dwLowDateTime: SETTLE as u32, dwHighDateTime: (SETTLE >> 32) as u32 };
        // SAFETY: the timer is open until `drop`; setting it again moves it.
        unsafe { SetThreadpoolTimer(self.timer, Some(&due), 0, None) };
    }
}

impl Drop for HotPlug {
    fn drop(&mut self) {
        // SAFETY: no callback runs once the wait is over, so the watch may go after this.
        unsafe {
            SetThreadpoolTimer(self.timer, None, 0, None);
            WaitForThreadpoolTimerCallbacks(self.timer, true);
            CloseThreadpoolTimer(self.timer);
        }
        let _ = &self.watch;
    }
}

unsafe extern "system" fn settled(_: PTP_CALLBACK_INSTANCE, context: *mut c_void, _: PTP_TIMER) {
    // SAFETY: `context` is the watch that `HotPlug::new` boxed.
    unsafe { &*context.cast::<Watch>() }.look_again();
}

/// The microphones that are new in `after` and worth a word, each once, in order.
fn plugged_in(before: &[InputDevice], after: &[InputDevice], choice: &Choice) -> Vec<PluggedIn> {
    let mut seen: HashSet<&str> = before.iter().map(|device| device.name.as_str()).collect();
    let was = microphone_in_use(&choice.preferred, &choice.chosen, before);
    let now = microphone_in_use(&choice.preferred, &choice.chosen, after);
    after
        .iter()
        .filter(|device| !device.name.trim().is_empty() && seen.insert(&device.name))
        .filter_map(|device| {
            let will_be_used = device.name == now && now != was;
            let is_expected = device.name == choice.chosen
                || choice.preferred.iter().any(|wish| *wish == device.name || *wish == device.label);
            (will_be_used || !is_expected).then(|| PluggedIn { label: device.label.clone(), will_be_used })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    const NORDA: (&str, &str) = ("Microphone (Norda PD300X Microp", "Microphone (Norda PD300X Microphone)");
    const BUILT_IN: (&str, &str) = ("Microphone Array (Realtek(R) Au", "Microphone Array (Realtek(R) Audio)");
    const JABRA: (&str, &str) = ("Headset (Jabra Evolve 20 MS Ste", "Headset (Jabra Evolve 20 MS Stereo)");

    fn devices(names: &[(&str, &str)]) -> Vec<InputDevice> {
        names
            .iter()
            .map(|&(name, label)| InputDevice { name: name.into(), label: label.into(), endpoint: String::new() })
            .collect()
    }

    fn told(before: &[(&str, &str)], after: &[(&str, &str)], preferred: &[&str], chosen: &str) -> Vec<(String, bool)> {
        let choice = Choice { preferred: preferred.iter().map(|&name| name.into()).collect(), chosen: chosen.into() };
        plugged_in(&devices(before), &devices(after), &choice)
            .into_iter()
            .map(|plugged| (plugged.label, plugged.will_be_used))
            .collect()
    }

    #[test]
    fn a_preferred_microphone_that_outranks_the_current_one_is_announced_as_the_next_to_use() {
        let after = [BUILT_IN, NORDA];
        assert_eq!(told(&[BUILT_IN], &after, &[NORDA.1, BUILT_IN.1], ""), [(NORDA.1.to_owned(), true)]);
        assert_eq!(told(&[BUILT_IN], &after, &[BUILT_IN.1, NORDA.1], ""), []);
    }

    #[test]
    fn one_that_nobody_asked_for_is_offered_once_each_in_order() {
        let german = ("Mikrofon (Gerät für Café ✓)", "Mikrofon (Gerät für Café ✓)");
        let after = [BUILT_IN, JABRA, ("  ", "  "), german, JABRA];
        assert_eq!(
            told(&[BUILT_IN], &after, &[BUILT_IN.1], ""),
            [(JABRA.1.to_owned(), false), (german.1.to_owned(), false)]
        );
    }

    #[test]
    fn the_chosen_microphone_coming_back_says_it_will_be_used() {
        assert_eq!(told(&[BUILT_IN], &[BUILT_IN, NORDA], &[], NORDA.0), [(NORDA.1.to_owned(), true)]);
    }

    #[test]
    fn unplugging_and_other_devices_say_nothing() {
        assert_eq!(told(&[BUILT_IN, NORDA], &[BUILT_IN], &[], NORDA.0), []);
        assert_eq!(told(&[BUILT_IN], &[BUILT_IN], &[], ""), []);
    }

    #[test]
    fn one_new_microphone_among_thousands_is_found() {
        let names: Vec<String> = (0..3000).map(|index| format!("Mic {index}")).collect();
        let before: Vec<_> = names.iter().map(|name| (name.as_str(), "")).collect();
        let mut after = before.clone();
        after[1200] = ("USB Mic ✓", "USB Mic ✓");
        assert_eq!(told(&before, &after, &[], ""), [("USB Mic ✓".to_owned(), false)]);
    }
}
