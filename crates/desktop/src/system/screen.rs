//! Drawing at each screen's own resolution where Windows scales it, 150% on most laptops.

use log::info;
use windows::Win32::Foundation::POINT;
use windows::Win32::Graphics::Gdi::{HMONITOR, MONITOR_DEFAULTTOPRIMARY, MonitorFromPoint};
use windows::Win32::UI::HiDpi::{
    DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2, GetDpiForMonitor, MDT_EFFECTIVE_DPI, SetProcessDpiAwarenessContext,
};

const BASE_DPI: f64 = 96.0;

/// Tells Windows that Skryb scales its own windows on every screen; call before the first window.
///
/// Otherwise Windows draws the tray menu, the pill and the notice at 100% and stretches them, which
/// blurs them. It takes this only once per program, and a manifest that says so comes first.
pub fn become_dpi_aware() {
    // SAFETY: a plain call.
    if let Err(error) = unsafe { SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2) } {
        info!("Windows stretches Skryb's windows itself: {error}");
    }
}

pub fn primary_monitor_scale() -> f64 {
    // SAFETY: a plain question.
    monitor_scale(unsafe { MonitorFromPoint(POINT::default(), MONITOR_DEFAULTTOPRIMARY) })
}

/// Screen pixels per pixel of the design on `monitor`: 1.5 at 150%.
pub fn monitor_scale(monitor: HMONITOR) -> f64 {
    let (mut across, mut down) = (0, 0);
    // SAFETY: both are valid for the call.
    match unsafe { GetDpiForMonitor(monitor, MDT_EFFECTIVE_DPI, &mut across, &mut down) } {
        Ok(()) if across > 0 => f64::from(across) / BASE_DPI,
        _ => 1.0,
    }
}
