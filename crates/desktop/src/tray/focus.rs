//! Hands the focus back to the app the user was in before the tray menu took it.

use windows::Win32::Foundation::HWND;
use windows::Win32::Graphics::Dwm::{DWMWA_CLOAKED, DwmGetWindowAttribute};
use windows::Win32::UI::WindowsAndMessaging::{
    GW_HWNDNEXT, GW_OWNER, GWL_EXSTYLE, GetClassNameW, GetTopWindow, GetWindow, GetWindowLongW, IsIconic,
    IsWindowVisible, SetForegroundWindow, WS_EX_TOOLWINDOW,
};

use crate::win::from_wide;

/// A click in the notification area activates the taskbar itself, so the app the user was in is the
/// first real window below it.
const TASKBAR: [&str; 4] =
    ["Shell_TrayWnd", "Shell_SecondaryTrayWnd", "NotifyIconOverflowWindow", "TopLevelWindowForOverflowXamlIsland"];
const MOST_WINDOWS: usize = 1000;

/// The window that was given the focus, if there is one to give it to.
pub(super) fn hand_back(previous: HWND) -> Option<HWND> {
    let target = window_to_return_to(previous)?;
    // SAFETY: a window that is gone only makes the call fail.
    let _ = unsafe { SetForegroundWindow(target) };
    Some(target)
}

fn window_to_return_to(previous: HWND) -> Option<HWND> {
    if !previous.is_invalid() && !is_taskbar(previous) {
        return Some(previous);
    }
    // SAFETY: plain questions.
    let first = unsafe { GetTopWindow(None) }.ok();
    // SAFETY: as above.
    std::iter::successors(first, |&window| unsafe { GetWindow(window, GW_HWNDNEXT) }.ok())
        .take(MOST_WINDOWS)
        .find(|&window| is_app_window(window))
}

/// A window Alt+Tab would offer: shown, not minimised, unowned, no tool window, and not hidden by the
/// compositor as a suspended store app or one on another desktop is.
fn is_app_window(window: HWND) -> bool {
    let mut cloaked = 0u32;
    // SAFETY: plain questions; `cloaked` is the four bytes asked for.
    unsafe {
        IsWindowVisible(window).as_bool()
            && !IsIconic(window).as_bool()
            && GetWindow(window, GW_OWNER).is_err()
            && GetWindowLongW(window, GWL_EXSTYLE) as u32 & WS_EX_TOOLWINDOW.0 == 0
            && !is_taskbar(window)
            && !(DwmGetWindowAttribute(window, DWMWA_CLOAKED, (&raw mut cloaked).cast(), 4).is_ok() && cloaked != 0)
    }
}

fn is_taskbar(window: HWND) -> bool {
    let mut name = [0u16; 256];
    // SAFETY: the buffer knows its own length.
    unsafe { GetClassNameW(window, &mut name) };
    TASKBAR.contains(&&*from_wide(&name))
}
