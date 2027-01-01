//! Keyboard layout translation and shared mouse-click detection for edit capture.

use std::sync::atomic::{AtomicU64, Ordering};

use windows::Win32::UI::Input::KeyboardAndMouse::{
    GetKeyState, GetKeyboardLayout, MAPVK_VK_TO_VSC, MapVirtualKeyExW, ToUnicodeEx,
};
use windows::Win32::UI::WindowsAndMessaging::{GetForegroundWindow, GetWindowThreadProcessId};

use crate::foreground::click_count;

const VK_SHIFT: usize = 0x10;
const VK_CONTROL: usize = 0x11;
const VK_MENU: usize = 0x12;
const VK_CAPITAL: usize = 0x14;
const KEY_DOWN_FLAG: u8 = 0x80;
const TOGGLED_ON: u8 = 0x01;
/// Ask `ToUnicodeEx` what a key would type without consuming dead keys or modifying kernel state.
const LEAVE_KERNEL_KEY_STATE_ALONE: u32 = 0x04;

static CLICKS_SEEN_BY_CAPTURE: AtomicU64 = AtomicU64::new(0);

pub fn caps_lock_enabled() -> bool {
    // SAFETY: plain query.
    unsafe { GetKeyState(VK_CAPITAL as i32) & 1 != 0 }
}

/// The character this key would type on the focused window's keyboard layout, using the recorded
/// modifier snapshot rather than live keyboard state.
pub fn key_character(vk: u32, shift: bool, ctrl: bool, alt: bool, caps_lock: bool) -> String {
    let mut state = [0u8; 256];
    if caps_lock {
        state[VK_CAPITAL] = TOGGLED_ON;
    }
    if shift {
        state[VK_SHIFT] = KEY_DOWN_FLAG;
    }
    if ctrl {
        state[VK_CONTROL] = KEY_DOWN_FLAG;
    }
    if alt {
        state[VK_MENU] = KEY_DOWN_FLAG;
    }
    let mut buffer = [0u16; 8];
    // SAFETY: all buffers are valid for the call.
    let written = unsafe {
        let thread_id = GetWindowThreadProcessId(GetForegroundWindow(), None);
        let layout = GetKeyboardLayout(thread_id);
        let scan = MapVirtualKeyExW(vk, MAPVK_VK_TO_VSC, Some(layout));
        ToUnicodeEx(vk, scan, &state, &mut buffer, LEAVE_KERNEL_KEY_STATE_ALONE, Some(layout))
    };
    match usize::try_from(written) {
        Ok(n @ 1..) if buffer[0] >= 0x20 => String::from_utf16_lossy(&buffer[..n.min(buffer.len())]),
        _ => String::new(),
    }
}

/// Whether any mouse button went down since the previous call, sharing [`click_count`] with `PasteMemory`.
pub fn clicked_since_last_check() -> bool {
    let count = click_count();
    let previous = CLICKS_SEEN_BY_CAPTURE.swap(count, Ordering::AcqRel);
    count != previous
}
