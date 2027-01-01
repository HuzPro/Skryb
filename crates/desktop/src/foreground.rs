//! What has the focus, and what a key would type there.

use std::sync::{Mutex, PoisonError};

use windows::Win32::Foundation::CloseHandle;
use windows::Win32::System::Threading::{
    OpenProcess, PROCESS_NAME_WIN32, PROCESS_QUERY_LIMITED_INFORMATION, QueryFullProcessImageNameW,
};
use windows::Win32::UI::Input::KeyboardAndMouse::{
    GetAsyncKeyState, GetKeyState, GetKeyboardLayout, MAPVK_VK_TO_VSC, MapVirtualKeyExW, ToUnicodeEx,
};
use windows::Win32::UI::WindowsAndMessaging::{GetForegroundWindow, GetWindowThreadProcessId};
use windows::core::PWSTR;

use crate::hotkeys::keys::Vk;

const VK_SHIFT: usize = 0x10;
const VK_CAPITAL: usize = 0x14;
/// Asks what a key would type without using up a pending accent or changing the kernel's own
/// keyboard state, which would corrupt the character the user is in the middle of typing.
const LEAVE_KEY_STATE_ALONE: u32 = 0x04;

/// The window with the focus, or 0.
pub fn foreground_window() -> isize {
    // SAFETY: a plain question.
    unsafe { GetForegroundWindow() }.0.expose_provenance() as isize
}

/// The program with the focus, such as `"notepad.exe"`; empty when Windows won't say.
pub fn foreground_process() -> String {
    let mut process = 0;
    // SAFETY: `process` is valid for the call, and a window that is gone only leaves it 0.
    unsafe { GetWindowThreadProcessId(GetForegroundWindow(), Some(&mut process)) };
    if process == 0 {
        return String::new();
    }
    process_name(process).unwrap_or_default()
}

fn process_name(process: u32) -> Option<String> {
    let mut path = [0u16; 1024];
    let mut length = path.len() as u32;
    // SAFETY: `length` is the size of `path`, and the handle is closed right after.
    unsafe {
        let handle = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, false, process).ok()?;
        let path = PWSTR(path.as_mut_ptr());
        let queried = QueryFullProcessImageNameW(handle, PROCESS_NAME_WIN32, path, &mut length);
        let _ = CloseHandle(handle);
        queried.ok()?;
    }
    let path = String::from_utf16_lossy(&path[..length as usize]);
    path.rsplit(['\\', '/']).next().map(str::to_lowercase)
}

pub(crate) fn caps_lock_is_on() -> bool {
    // SAFETY: a plain question.
    unsafe { GetKeyState(VK_CAPITAL as i32) & 1 != 0 }
}

/// The character a key would type in the window in front, or nothing: a dead key waiting for its
/// letter, a key the layout does not know, or a control code.
pub(crate) fn key_character(vk: Vk, shift: bool) -> String {
    let mut state = [0u8; 256];
    state[VK_CAPITAL] = u8::from(caps_lock_is_on());
    state[VK_SHIFT] = if shift { 0x80 } else { 0 };
    let mut typed = [0u16; 8];
    // SAFETY: every buffer is valid for the call.
    let written = unsafe {
        let layout = GetKeyboardLayout(GetWindowThreadProcessId(GetForegroundWindow(), None));
        let vk = u32::from(vk);
        let scan = MapVirtualKeyExW(vk, MAPVK_VK_TO_VSC, Some(layout));
        ToUnicodeEx(vk, scan, &state, &mut typed, LEAVE_KEY_STATE_ALONE, Some(layout))
    };
    match usize::try_from(written) {
        Ok(written @ 1..) if typed[0] >= 0x20 => String::from_utf16_lossy(&typed[..written.min(typed.len())]),
        _ => String::new(),
    }
}

/// How many looks have found a mouse button pressed, ever.
///
/// The only reader of the "pressed since the last call" bits of the buttons: reading one clears it,
/// so everybody keeps the count they last saw and compares.
pub(crate) fn click_count() -> u64 {
    static CLICKS: Mutex<u64> = Mutex::new(0);
    let mut clicks = CLICKS.lock().unwrap_or_else(PoisonError::into_inner);
    // SAFETY: plain questions. Left, right and middle, each one asked every time.
    let pressed = [1, 2, 4].map(|button| unsafe { GetAsyncKeyState(button) } & 1 != 0);
    *clicks += u64::from(pressed.contains(&true));
    *clicks
}
