//! Identifies the focused Windows window and process for edit capture.

use windows::Win32::Foundation::{CloseHandle, HWND};
use windows::Win32::System::Threading::{
    OpenProcess, PROCESS_NAME_WIN32, PROCESS_QUERY_LIMITED_INFORMATION, QueryFullProcessImageNameW,
};
use windows::Win32::UI::WindowsAndMessaging::{GetForegroundWindow, GetWindowTextW, GetWindowThreadProcessId};
use windows::core::PWSTR;

use crate::win::from_wide;

/// Which window owned the keyboard, and which program drew it.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ForegroundWindow {
    pub hwnd: isize,
    pub pid: u32,
    pub process: String,
    pub title: String,
}

impl ForegroundWindow {
    /// An unreadable or elevated window: `hwnd == 0` causes edit capture to go quiet.
    pub fn unknown() -> Self {
        Self::default()
    }
}

/// The focused window's handle, without resolving its process (single Win32 call).
pub fn foreground_hwnd() -> isize {
    // SAFETY: plain query.
    unsafe { GetForegroundWindow() }.0.expose_provenance() as isize
}

/// Describes the window with the keyboard focus, or `ForegroundWindow::unknown()`.
pub fn foreground_window() -> ForegroundWindow {
    // SAFETY: plain queries with valid buffers.
    let hwnd = unsafe { GetForegroundWindow() };
    if hwnd.is_invalid() {
        return ForegroundWindow::unknown();
    }
    let mut pid = 0u32;
    unsafe { GetWindowThreadProcessId(hwnd, Some(&mut pid)) };
    if pid == 0 {
        return ForegroundWindow::unknown();
    }
    let Some(process) = process_name(pid) else {
        return ForegroundWindow::unknown();
    };
    ForegroundWindow { hwnd: hwnd.0.expose_provenance() as isize, pid, process, title: window_title(hwnd) }
}

fn process_name(pid: u32) -> Option<String> {
    let mut buffer = [0u16; 1024];
    let mut len = buffer.len() as u32;
    // SAFETY: `len` matches `buffer`, and the handle is closed immediately.
    let queried = unsafe {
        let handle = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, false, pid).ok()?;
        let res = QueryFullProcessImageNameW(handle, PROCESS_NAME_WIN32, PWSTR(buffer.as_mut_ptr()), &mut len);
        let _ = CloseHandle(handle);
        res
    };
    queried.ok()?;
    let full = String::from_utf16_lossy(&buffer[..len as usize]);
    let base = full.rsplit(['\\', '/']).next()?.to_lowercase();
    (!base.is_empty()).then_some(base)
}

fn window_title(hwnd: HWND) -> String {
    let mut buffer = [0u16; 512];
    // SAFETY: `buffer` is valid for `buffer.len()` UTF-16 code units.
    let len = unsafe { GetWindowTextW(hwnd, &mut buffer) };
    if len <= 0 { String::new() } else { from_wide(&buffer[..(len as usize).min(buffer.len())]) }
}
