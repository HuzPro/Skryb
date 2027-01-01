//! Raw keyboard fallback (`WM_INPUT` + `RIDEV_INPUTSINK`), hook deduplication, Copilot Right Ctrl
//! translation, and post-pause repeat suppression.

use std::collections::{HashMap, VecDeque};
use std::time::{Duration, Instant};

use log::warn;
use windows::Win32::Foundation::{HWND, LPARAM};
use windows::Win32::System::SystemInformation::GetTickCount;
use windows::Win32::UI::Input::{
    GetRawInputData, HRAWINPUT, RAWINPUT, RAWINPUTDEVICE, RAWINPUTHEADER, RID_INPUT, RIDEV_INPUTSINK,
    RegisterRawInputDevices,
};
use windows::Win32::UI::WindowsAndMessaging::{
    CreateWindowExW, DestroyWindow, HWND_MESSAGE, MSG, PM_NOREMOVE, PM_REMOVE, PeekMessageW, WINDOW_EX_STYLE,
    WINDOW_STYLE, WM_INPUT,
};
use windows::core::{PCWSTR, w};

use super::keys::{
    VK_LCONTROL, VK_LMENU, VK_LSHIFT, VK_LWIN, VK_RCONTROL, VK_RMENU, VK_RSHIFT, Vk, VkSet, is_mouse_button,
};
use crate::keyboard::INPUT_TAG;

/// Codes no key on a keyboard produces: 0, VK_PACKET (0xE7), and 0xFF.
pub(crate) const NOT_KEYS: [u32; 3] = [0, 0xE7, 0xFF];
/// Until then Windows still waits for the hook (lowest Windows timeout is 300 ms).
pub(crate) const LATE_MS: u32 = 250;
const MINUTE_MS: u32 = 60_000;
const HOUR_MS: u32 = 60 * MINUTE_MS;
const TOLD_ONCE_CAP: usize = 1000;
const VK_SHIFT: u16 = 0x10;
const VK_CONTROL: u16 = 0x11;
const VK_MENU: u16 = 0x12;
const VK_F23: Vk = 0x86;
const RI_KEY_BREAK: u16 = 0x01;
const RI_KEY_E0: u16 = 0x02;
/// Windows' longest keyboard repeat delay is 2 s; anything repeating inside 2.5 s is still held.
pub(crate) const PAUSED_REPEAT_WINDOW: Duration = Duration::from_millis(2500);

/// A key decoded from raw input: virtual key, down/up, and Windows tick timestamp.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RawStroke {
    pub vk: Vk,
    pub is_down: bool,
    pub time_ms: u32,
}

/// Decodes a `RAWKEYBOARD` record to a side-resolved virtual key and down/up flag.
/// Handles Left/Right Shift/Ctrl/Alt, AltGr (`Ctrl` + scan `0x38` + `E0`), extended arrows, and Japanese IME keys.
pub(crate) fn decode_raw_key(vkey: u16, make_code: u16, flags: u16, extra_info: u32) -> Option<(Vk, bool)> {
    if extra_info as usize == INPUT_TAG {
        return None;
    }
    let extended = (flags & RI_KEY_E0) != 0;
    let vk: u16 = match vkey {
        VK_SHIFT => match (make_code, extended) {
            (0x2A, false) => u16::from(VK_LSHIFT),
            (0x36, false) => u16::from(VK_RSHIFT),
            _ => return None,
        },
        VK_CONTROL => match (make_code, extended) {
            (0x1D, false) => u16::from(VK_LCONTROL),
            (0x1D, true) => u16::from(VK_RCONTROL),
            // AltGr sends synthetic Left Ctrl with Right Alt's scan code (0x38) and E0.
            (0x38, true) => u16::from(VK_LCONTROL),
            _ => return None,
        },
        VK_MENU => match (make_code, extended) {
            (0x38, false) => u16::from(VK_LMENU),
            (0x38, true) => u16::from(VK_RMENU),
            _ => return None,
        },
        other => other,
    };
    if NOT_KEYS.contains(&u32::from(vk)) {
        return None;
    }
    let vk = Vk::try_from(vk).ok()?;
    let is_down = (flags & RI_KEY_BREAK) == 0;
    Some((vk, is_down))
}

/// Elapsed duration since `event_time_ms` on the 32-bit wrapping `GetTickCount` clock.
pub(crate) fn ms_since(now_tick: u32, event_time_ms: u32) -> Duration {
    let ms = now_tick.wrapping_sub(event_time_ms);
    if ms < HOUR_MS { Duration::from_millis(u64::from(ms)) } else { Duration::ZERO }
}

pub(crate) fn tick_now() -> u32 {
    // SAFETY: plain monotonic tick count query.
    unsafe { GetTickCount() }
}

/// Registers a message-only window for `WM_INPUT` (`RIDEV_INPUTSINK`) keyboard fallback on the hook thread.
pub(crate) struct Win32RawKeyboard {
    window: Option<HWND>,
}

impl Win32RawKeyboard {
    pub(crate) fn listen() -> Self {
        // SAFETY: message-only STATIC window owned by the hook thread, destroyed on Drop.
        let window = unsafe {
            CreateWindowExW(
                WINDOW_EX_STYLE(0),
                w!("STATIC"),
                PCWSTR::null(),
                WINDOW_STYLE(0),
                0,
                0,
                0,
                0,
                Some(HWND_MESSAGE),
                None,
                None,
                None,
            )
        }
        .ok();
        let Some(hwnd) = window else {
            warn!("Could not create raw-input message window; raw keyboard fallback unavailable.");
            return Self { window: None };
        };
        let device = RAWINPUTDEVICE { usUsagePage: 1, usUsage: 6, dwFlags: RIDEV_INPUTSINK, hwndTarget: hwnd };
        // SAFETY: `device` is valid for the call and `hwnd` belongs to this thread.
        if let Err(err) = unsafe { RegisterRawInputDevices(&[device], size_of::<RAWINPUTDEVICE>() as u32) } {
            warn!("No raw input, so a key can be missed while Skryb is held up: {err}");
        }
        Self { window: Some(hwnd) }
    }

    /// Removes and returns the next queued `WM_INPUT` message whose timestamp is `<= up_to_time_ms`.
    pub(crate) fn next_until(&self, up_to_time_ms: u32) -> Option<MSG> {
        let mut msg = MSG::default();
        // SAFETY: peeking this thread's own queue.
        let has_one = unsafe { PeekMessageW(&mut msg, None, WM_INPUT, WM_INPUT, PM_NOREMOVE) }.as_bool();
        if !has_one {
            return None;
        }
        if up_to_time_ms.wrapping_sub(msg.time) >= (1u32 << 31) {
            return None;
        }
        unsafe { PeekMessageW(&mut msg, None, WM_INPUT, WM_INPUT, PM_REMOVE) }.as_bool().then_some(msg)
    }

    /// Reads and decodes a keyboard `WM_INPUT` message.
    pub(crate) fn read(&self, msg: &MSG) -> Option<RawStroke> {
        let mut raw = RAWINPUT::default();
        let mut size = size_of::<RAWINPUT>() as u32;
        let handle = HRAWINPUT(std::ptr::with_exposed_provenance_mut(msg.lParam.0 as usize));
        // SAFETY: `raw` has size `size_of::<RAWINPUT>()`.
        let got = unsafe {
            GetRawInputData(
                handle,
                RID_INPUT,
                Some((&raw mut raw).cast()),
                &mut size,
                size_of::<RAWINPUTHEADER>() as u32,
            )
        };
        if got == u32::MAX
            || (got as usize) < size_of::<RAWINPUTHEADER>()
            || raw.header.dwType != windows::Win32::UI::Input::RIM_TYPEKEYBOARD.0
        {
            return None;
        }
        // SAFETY: keyboard device registered with usUsagePage=1, usUsage=6.
        let kb = unsafe { raw.data.keyboard };
        let (vk, is_down) = decode_raw_key(kb.VKey, kb.MakeCode, kb.Flags, kb.ExtraInformation)?;
        Some(RawStroke { vk, is_down, time_ms: msg.time })
    }
}

impl Drop for Win32RawKeyboard {
    fn drop(&mut self) {
        if let Some(hwnd) = self.window.take() {
            // SAFETY: created on this thread by `listen()`.
            let _ = unsafe { DestroyWindow(hwnd) };
        }
    }
}

/// Deduplicates events reported by both `WH_KEYBOARD_LL` and `WM_INPUT`, and filters repeats of keys
/// that were already down before the hook installed.
#[derive(Default)]
pub(crate) struct HookDedup {
    told_once: VecDeque<(u32, Vk, bool)>,
    down_before: VkSet,
}

impl HookDedup {
    pub(crate) fn set_initial_down(&mut self, down: VkSet) {
        self.down_before = down;
    }

    pub(crate) fn note_hook_down_state(&mut self, vk: Vk, windows_has_it_down: bool) {
        if windows_has_it_down {
            self.down_before.insert(vk);
        } else {
            self.down_before.remove(vk);
        }
    }

    pub(crate) fn prune(&mut self, now_tick: u32, is_still_down: impl Fn(Vk) -> bool) {
        for vk in self.down_before.iter() {
            if !is_still_down(vk) {
                self.down_before.remove(vk);
            }
        }
        self.told_once.retain(|&(time_ms, _, _)| now_tick.wrapping_sub(time_ms) < MINUTE_MS);
    }

    /// Returns true if this event should be handed to the shortcut matcher.
    pub(crate) fn counts(&mut self, vk: Vk, is_down: bool, time_ms: u32, by_hook: bool, currently_down: VkSet) -> bool {
        if !is_down {
            self.down_before.remove(vk);
        }
        let key = left_one(vk);
        let opposite = (time_ms, key, !by_hook);
        let told_before = if let Some(pos) = self.told_once.iter().position(|item| *item == opposite) {
            self.told_once.remove(pos);
            true
        } else {
            false
        };
        let counts = !told_before || (!is_down && currently_down.contains(vk));
        if counts {
            if self.told_once.len() == TOLD_ONCE_CAP {
                self.told_once.pop_front();
            }
            self.told_once.push_back((time_ms, key, by_hook));
        }
        let only_repeats = is_down && self.down_before.contains(vk) && !currently_down.contains(vk);
        counts && !only_repeats
    }
}

fn left_one(vk: Vk) -> Vk {
    match vk {
        VK_RSHIFT => VK_LSHIFT,
        VK_RCONTROL => VK_LCONTROL,
        VK_RMENU => VK_LMENU,
        other => other,
    }
}

/// Keeps Right Ctrl held across Copilot key F23 auto-repeats and translates fast Copilot chords
/// immediately when Windows maps the Copilot key to Right Ctrl.
pub(crate) struct CopilotRightCtrl {
    acts_as_right_ctrl: Box<dyn Fn() -> bool + Send>,
    down: VkSet,
    saw_swap_start: bool,
    holding_rctrl: bool,
}

impl CopilotRightCtrl {
    pub(crate) fn new(acts_as_right_ctrl: Box<dyn Fn() -> bool + Send>) -> Self {
        Self { acts_as_right_ctrl, down: VkSet::default(), saw_swap_start: false, holding_rctrl: false }
    }

    pub(crate) fn reset(&mut self) {
        self.down = VkSet::default();
        self.saw_swap_start = false;
        self.holding_rctrl = false;
    }

    /// Returns `Some(effective_vk)` to forward to shortcut matching, or `None` to ignore an F23 repeat.
    pub(crate) fn translate(&mut self, is_down: bool, vk: Vk) -> Option<Vk> {
        if is_down {
            self.down.insert(vk);
        } else {
            self.down.remove(vk);
        }
        if vk == VK_RCONTROL {
            if is_down && self.saw_swap_start {
                self.holding_rctrl = true;
                self.saw_swap_start = false;
            } else if !is_down {
                self.holding_rctrl = false;
                self.saw_swap_start = false;
            }
            return Some(vk);
        }
        if vk == VK_F23 && is_down {
            if self.down.contains(VK_LWIN) && self.down.contains(VK_LSHIFT) {
                self.saw_swap_start = true;
                if (self.acts_as_right_ctrl)() {
                    self.holding_rctrl = true;
                    self.saw_swap_start = false;
                    return Some(VK_RCONTROL);
                }
                return Some(vk);
            }
            if self.holding_rctrl {
                return None;
            }
            return Some(vk);
        }
        if is_down && vk != VK_LWIN && vk != VK_LSHIFT {
            self.saw_swap_start = false;
        }
        Some(vk)
    }
}

/// Tracks keys pressed while paused (or during capture / elevated window) so held auto-repeats
/// after resuming are swallowed and never fire shortcuts until released or 2.5 s quiet.
#[derive(Default)]
pub(crate) struct PausedRepeatGuard {
    pressed_while_paused: HashMap<Vk, Instant>,
}

impl PausedRepeatGuard {
    /// Returns `Some(swallow)` when this event is handled by the pause/repeat guard, or `None` to
    /// proceed with normal shortcut matching.
    pub(crate) fn check(&mut self, paused: bool, is_down: bool, vk: Vk, went_down_at: Instant) -> Option<bool> {
        // A mouse button never repeats. Nobody may have heard it come up, as the mouse is listened to only when needed.
        let held_on = !is_mouse_button(vk)
            && self
                .pressed_while_paused
                .get(&vk)
                .is_some_and(|&last| went_down_at.saturating_duration_since(last) < PAUSED_REPEAT_WINDOW);
        if is_down && (paused || held_on) {
            self.pressed_while_paused.insert(vk, went_down_at);
            return Some(held_on);
        }
        self.pressed_while_paused.remove(&vk);
        None
    }
}

#[allow(dead_code)]
fn _lparam_check(_lp: LPARAM) {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn raw_keyboard_decodes_altgr_extended_arrows_japanese_and_modifiers() {
        // Left/Right Shift, Ctrl, Alt
        assert_eq!(decode_raw_key(0x10, 0x2A, 0, 0), Some((VK_LSHIFT, true)));
        assert_eq!(decode_raw_key(0x10, 0x36, RI_KEY_BREAK, 0), Some((VK_RSHIFT, false)));
        assert_eq!(decode_raw_key(0x11, 0x1D, 0, 0), Some((VK_LCONTROL, true)));
        assert_eq!(decode_raw_key(0x11, 0x1D, RI_KEY_E0, 0), Some((VK_RCONTROL, true)));
        assert_eq!(decode_raw_key(0x12, 0x38, 0, 0), Some((VK_LMENU, true)));
        assert_eq!(decode_raw_key(0x12, 0x38, RI_KEY_E0, 0), Some((VK_RMENU, true)));
        // AltGr sends Ctrl with scan code 0x38 + E0 -> VK_LCONTROL.
        assert_eq!(decode_raw_key(0x11, 0x38, RI_KEY_E0, 0), Some((VK_LCONTROL, true)));
        // Ambiguous modifier without scan code is ignored.
        assert_eq!(decode_raw_key(0x10, 0x00, 0, 0), None);
        // Extended arrow (Left = 0x25 with E0) and Japanese IME Kanji (0x19) / Kana (0x15) pass through.
        assert_eq!(decode_raw_key(0x25, 0x4B, RI_KEY_E0, 0), Some((0x25, true)));
        assert_eq!(decode_raw_key(0x19, 0x29, 0, 0), Some((0x19, true)));
        // Skryb's own injected input and NOT_KEYS are filtered.
        assert_eq!(decode_raw_key(b'V' as u16, 0x2F, 0, INPUT_TAG as u32), None);
        assert_eq!(decode_raw_key(0xFF, 0x00, 0, 0), None);
    }

    #[test]
    fn hook_and_raw_input_dedup_keeps_first_event_and_always_delivers_release() {
        let mut dedup = HookDedup::default();
        let mut down = VkSet::default();

        // Hook delivers RCtrl down at t=1000; raw input repeats same timestamp -> deduplicated.
        assert!(dedup.counts(VK_RCONTROL, true, 1000, true, down));
        down.insert(VK_RCONTROL);
        assert!(!dedup.counts(VK_LCONTROL, true, 1000, false, down));

        // Missed hook key: raw input delivers M down at t=1050; late hook at t=1050 is ignored.
        assert!(dedup.counts(b'M', true, 1050, false, down));
        down.insert(b'M');
        assert!(!dedup.counts(b'M', true, 1050, true, down));

        // Release always counts if key is currently tracked as down.
        assert!(dedup.counts(b'M', false, 1100, true, down));
    }

    #[test]
    fn pressed_while_paused_suppresses_repeats_for_2500ms() {
        let mut guard = PausedRepeatGuard::default();
        let t0 = Instant::now();
        // Pressed while paused -> passes through (swallow = false).
        assert_eq!(guard.check(true, true, b'M', t0), Some(false));
        // Unpaused 500ms later while still repeating -> swallowed (true).
        assert_eq!(guard.check(false, true, b'M', t0 + Duration::from_millis(500)), Some(true));
        // After 2.5s quiet, normal press proceeds (None).
        assert_eq!(guard.check(false, true, b'M', t0 + Duration::from_millis(3100)), None);
        // Key-up clears immediately.
        assert_eq!(guard.check(true, true, b'X', t0), Some(false));
        assert_eq!(guard.check(false, false, b'X', t0 + Duration::from_millis(100)), None);
        assert_eq!(guard.check(false, true, b'X', t0 + Duration::from_millis(200)), None);
    }

    #[test]
    fn copilot_right_ctrl_handles_fast_chord_and_f23_repeat_delay() {
        let mut copilot = CopilotRightCtrl::new(Box::new(|| true));
        // Fast chord: Win+Shift+F23 translates F23 -> RCtrl immediately.
        assert_eq!(copilot.translate(true, VK_LWIN), Some(VK_LWIN));
        assert_eq!(copilot.translate(true, VK_LSHIFT), Some(VK_LSHIFT));
        assert_eq!(copilot.translate(true, VK_F23), Some(VK_RCONTROL));
        // Windows releases Win+Shift+F23 and holds RCtrl; subsequent F23 auto-repeats are dropped (None).
        assert_eq!(copilot.translate(false, VK_LWIN), Some(VK_LWIN));
        assert_eq!(copilot.translate(false, VK_LSHIFT), Some(VK_LSHIFT));
        assert_eq!(copilot.translate(false, VK_F23), Some(VK_F23));
        assert_eq!(copilot.translate(true, VK_RCONTROL), Some(VK_RCONTROL));
        assert_eq!(copilot.translate(true, VK_F23), None);
        assert_eq!(copilot.translate(true, VK_F23), None);
        // Releasing RCtrl restores normal F23 handling.
        assert_eq!(copilot.translate(false, VK_RCONTROL), Some(VK_RCONTROL));
        assert_eq!(copilot.translate(true, VK_F23), Some(VK_F23));
    }
}
