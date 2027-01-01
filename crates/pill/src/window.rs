//! A layered window that shows pictures with their own transparency. It takes clicks but never
//! the focus, so the caret stays in the app the text is going to, and clicks on its clear
//! pixels land on whatever is underneath.
//!
//! Only this file knows the screen's pixels; the rest works in the design's.

use std::cell::RefCell;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use windows::Win32::Foundation::{COLORREF, HINSTANCE, HWND, LPARAM, LRESULT, POINT, RECT, SIZE, WPARAM};
use windows::Win32::Graphics::Gdi::{
    AC_SRC_ALPHA, AC_SRC_OVER, BI_RGB, BITMAPINFO, BITMAPINFOHEADER, BLENDFUNCTION, BitBlt, CreateCompatibleDC,
    CreateDIBSection, DIB_RGB_COLORS, DeleteDC, DeleteObject, GetDC, GetMonitorInfoW, HBITMAP, HDC, HGDIOBJ,
    MONITOR_DEFAULTTONEAREST, MONITORINFO, MonitorFromWindow, ReleaseDC, SRCCOPY, SelectObject,
};
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::System::Threading::GetCurrentThreadId;
use windows::Win32::UI::Controls::WM_MOUSELEAVE;
use windows::Win32::UI::HiDpi::{GetDpiForMonitor, MDT_EFFECTIVE_DPI};
use windows::Win32::UI::Input::KeyboardAndMouse::{
    GetAsyncKeyState, TME_LEAVE, TRACKMOUSEEVENT, TrackMouseEvent, VK_LBUTTON, VK_RBUTTON,
};
use windows::Win32::UI::WindowsAndMessaging::{
    CreateWindowExW, DefWindowProcW, DestroyWindow, GWLP_USERDATA, GetCursorPos, GetForegroundWindow, GetSystemMetrics,
    GetWindowLongPtrW, HWND_TOPMOST, IDC_HAND, LoadCursorW, MA_NOACTIVATE, PostThreadMessageW, RegisterClassW,
    SM_SWAPBUTTON, SW_HIDE, SW_SHOWNOACTIVATE, SWP_NOACTIVATE, SWP_NOSIZE, SWP_NOZORDER, SetCursor,
    SetWindowDisplayAffinity, SetWindowLongPtrW, SetWindowPos, ShowWindow, ULW_ALPHA, UpdateLayeredWindow,
    WDA_EXCLUDEFROMCAPTURE, WDA_NONE, WM_APP, WM_CLOSE, WM_DISPLAYCHANGE, WM_DPICHANGED, WM_LBUTTONDOWN, WM_LBUTTONUP,
    WM_MOUSEACTIVATE, WM_MOUSEMOVE, WM_SETCURSOR, WNDCLASSW, WS_EX_LAYERED, WS_EX_NOACTIVATE, WS_EX_TOOLWINDOW,
    WS_EX_TOPMOST, WS_POPUP,
};
use windows::core::{PCWSTR, w};

use crate::glass::{Backdrop, Frost};
use crate::shape::{Origin, WorkArea, scaled_size};
use crate::surface::Surface;

const CLASS_NAME: PCWSTR = w!("SkrybRecordingOverlay");
/// Posted to the overlay's thread when something is waiting for it.
pub const WM_WAKE: u32 = WM_APP + 1;
/// How often what is behind glass is copied while the window sits still.
const BACKDROP_INTERVAL: Duration = Duration::from_millis(250);

/// What the mouse and the screens did, noted by the window procedure for the overlay's loop.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WindowEvent {
    /// In the window's own screen pixels.
    ButtonDown(i32, i32),
    ButtonUp(i32, i32),
    PointerMoved,
    ScreensChanged,
}

thread_local! {
    static EVENTS: RefCell<Vec<(isize, WindowEvent)>> = const { RefCell::new(Vec::new()) };
}

/// Everything noted since the last call, with the handle of the window it happened to.
pub fn take_events() -> Vec<(isize, WindowEvent)> {
    EVENTS.take()
}

fn note(window: HWND, event: WindowEvent) {
    EVENTS.with_borrow_mut(|events| events.push((window.0 as isize, event)));
}

extern "system" fn window_procedure(window: HWND, message: u32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
    match message {
        WM_MOUSEACTIVATE => return LRESULT(MA_NOACTIVATE as isize),
        // Already placed and drawn for the screen it is moving to.
        WM_DPICHANGED => return LRESULT(0),
        // Whoever closes Skryb asks every window. This one goes when the app does.
        WM_CLOSE => return LRESULT(0),
        WM_DISPLAYCHANGE => note(window, WindowEvent::ScreensChanged),
        // SAFETY: plain calls about this window and a cursor Windows owns.
        WM_SETCURSOR => unsafe {
            if GetWindowLongPtrW(window, GWLP_USERDATA) != 0 {
                if let Ok(hand) = LoadCursorW(None, IDC_HAND) {
                    SetCursor(Some(hand));
                }
                return LRESULT(1);
            }
        },
        WM_MOUSEMOVE => {
            let mut tracking = TRACKMOUSEEVENT {
                cbSize: size_of::<TRACKMOUSEEVENT>() as u32,
                dwFlags: TME_LEAVE,
                hwndTrack: window,
                dwHoverTime: 0,
            };
            // SAFETY: the structure outlives the call. Without the leave message the next frame
            // or check still sees that the pointer has gone.
            let _ = unsafe { TrackMouseEvent(&mut tracking) };
            note(window, WindowEvent::PointerMoved);
        }
        WM_MOUSELEAVE => note(window, WindowEvent::PointerMoved),
        WM_LBUTTONDOWN | WM_LBUTTONUP => {
            let (x, y) = client_point(lparam);
            note(
                window,
                if message == WM_LBUTTONDOWN { WindowEvent::ButtonDown(x, y) } else { WindowEvent::ButtonUp(x, y) },
            );
            return LRESULT(0);
        }
        _ => {}
    }
    // SAFETY: the message as Windows gave it.
    unsafe { DefWindowProcW(window, message, wparam, lparam) }
}

/// Signed halves: left of or above the window's corner they are negative.
fn client_point(lparam: LPARAM) -> (i32, i32) {
    let half = |bits: isize| i32::from(bits as u16 as i16);
    (half(lparam.0), half(lparam.0 >> 16))
}

pub struct Window {
    handle: Option<HWND>,
    /// At 100%.
    size: (i32, i32),
    scale: f64,
    /// In screen pixels, like everything Windows is told.
    origin: Origin,
    picture: Option<Picture>,
    is_refused: bool,
    frost: Option<Frost>,
    follower: Option<Follower>,
}

impl Window {
    /// The window itself comes with the first use.
    pub fn new(width: i32, height: i32) -> Window {
        Window {
            handle: None,
            size: (width, height),
            scale: 1.0,
            origin: (0, 0),
            picture: None,
            is_refused: false,
            frost: None,
            follower: None,
        }
    }

    pub fn is(&self, handle: isize) -> bool {
        self.handle.is_some_and(|own| own.0 as isize == handle)
    }

    /// A point in the window's screen pixels as one of the design's.
    pub fn in_design(&self, x: i32, y: i32) -> (i32, i32) {
        in_design((x, y), self.scale)
    }

    fn screen_size(&self) -> (i32, i32) {
        let (width, height) = scaled_size(self.size.0, self.size.1, self.scale);
        (width as i32, height as i32)
    }

    fn handle(&mut self) -> Option<HWND> {
        if self.handle.is_none() {
            self.handle = create(self.screen_size())
                .inspect_err(|error| log::error!("Making the overlay's window failed: {error}"))
                .ok();
        }
        self.handle
    }

    fn follow(&mut self) {
        let Some(frost) = self.frost.clone().filter(|_| self.follower.is_none()) else {
            return;
        };
        self.follower = Follower::start(frost, self.origin)
            .inspect_err(|error| log::warn!("Nothing can follow what is behind the glass: {error}"))
            .ok();
    }
}

impl Surface for Window {
    fn scale(&self) -> f64 {
        self.scale
    }

    fn work_area(&mut self) -> Option<WorkArea> {
        let (work, scale) = foreground_screen()?;
        if scale != self.scale {
            // What it still shows was drawn for the last screen's scaling.
            self.hide();
            self.scale = scale;
        }
        let (left, top) = in_design((work.left, work.top), scale);
        let (right, bottom) = in_design((work.right, work.bottom), scale);
        Some([left, top, right, bottom])
    }

    fn get_ready(&mut self) {
        self.work_area();
        self.handle();
    }

    fn resize(&mut self, width: i32, height: i32) {
        if (width, height) != self.size {
            self.hide();
            self.size = (width, height);
        }
    }

    fn show_at(&mut self, origin: Origin) {
        let Some(handle) = self.handle() else {
            return;
        };
        let size = self.screen_size();
        if self.picture.is_none() {
            self.picture = Picture::new(size)
                .inspect_err(|error| log::error!("Making the overlay's picture failed: {error}"))
                .ok();
        }
        self.origin = on_screen(origin, self.scale);
        let (x, y) = self.origin;
        // SAFETY: plain calls about a window of this thread.
        unsafe {
            if let Err(error) = SetWindowPos(handle, Some(HWND_TOPMOST), x, y, size.0, size.1, SWP_NOACTIVATE) {
                log::warn!("Placing the overlay's window failed: {error}");
            }
            let _ = ShowWindow(handle, SW_SHOWNOACTIVATE);
        }
        if let Some(follower) = &self.follower {
            follower.moved_to(self.origin);
        }
        self.follow();
    }

    fn move_to(&mut self, origin: Origin) {
        let origin = on_screen(origin, self.scale);
        let Some(handle) = self.handle.filter(|_| origin != self.origin) else {
            return;
        };
        self.origin = origin;
        let flags = SWP_NOACTIVATE | SWP_NOSIZE | SWP_NOZORDER;
        // SAFETY: a plain call about a window of this thread.
        if let Err(error) = unsafe { SetWindowPos(handle, None, origin.0, origin.1, 0, 0, flags) } {
            log::warn!("Moving the overlay's window failed: {error}");
        }
        if let Some(follower) = &self.follower {
            follower.moved_to(origin);
        }
    }

    fn push(&mut self, pixels: &[u8]) -> bool {
        let (Some(handle), Some(picture)) = (self.handle, &mut self.picture) else {
            return true;
        };
        match picture.show(handle, pixels) {
            Ok(()) => self.is_refused = false,
            Err(error) => {
                if !self.is_refused {
                    log::warn!("Windows refused a picture of the overlay: {error}");
                }
                self.is_refused = true;
            }
        }
        !self.is_refused
    }

    fn hide(&mut self) {
        if let Some(handle) = self.handle {
            // SAFETY: a plain call about a window of this thread.
            let _ = unsafe { ShowWindow(handle, SW_HIDE) };
        }
        self.follower = None;
        self.picture = None;
    }

    fn cursor(&self) -> Option<(i32, i32)> {
        let mut point = POINT::default();
        // SAFETY: the point outlives the call.
        unsafe { GetCursorPos(&mut point) }.ok()?;
        Some(self.in_design(point.x - self.origin.0, point.y - self.origin.1))
    }

    fn set_hand_cursor(&mut self, hand: bool) {
        if let Some(handle) = self.handle {
            // SAFETY: only the window procedure reads the value, as a yes or no.
            unsafe { SetWindowLongPtrW(handle, GWLP_USERDATA, hand.into()) };
        }
    }

    fn is_button_held(&self) -> bool {
        // SAFETY: plain questions. The key state is of the physical buttons, and with those
        // swapped the primary one is on the right.
        unsafe {
            let is_swapped = GetSystemMetrics(SM_SWAPBUTTON) != 0;
            let button = if is_swapped { VK_RBUTTON } else { VK_LBUTTON };
            GetAsyncKeyState(button.0.into()) < 0
        }
    }

    /// Windows' own blur fills the whole rectangle of a layered window, so glass draws a copy of
    /// the screen instead. The window keeps itself out of that copy, and with it out of screen
    /// recordings. Windows before 10 2004 can't, and its glass is solid.
    fn follow_backdrop(&mut self, frost: Option<Frost>) -> bool {
        self.follower = None;
        self.frost = None;
        // A window that was never glass has nothing to switch off.
        let Some(handle) = (if frost.is_some() { self.handle() } else { self.handle }) else {
            return false;
        };
        let affinity = if frost.is_some() { WDA_EXCLUDEFROMCAPTURE } else { WDA_NONE };
        // SAFETY: a plain call about a window of this thread.
        if unsafe { SetWindowDisplayAffinity(handle, affinity) }.is_err() || frost.is_none() {
            return false;
        }
        self.frost = frost;
        if self.picture.is_some() {
            self.follow();
        }
        true
    }

    fn backdrop(&self) -> Option<Arc<Backdrop>> {
        self.follower.as_ref()?.state().behind.clone()
    }
}

impl Drop for Window {
    fn drop(&mut self) {
        self.hide();
        if let Some(handle) = self.handle.take() {
            // SAFETY: the window is this thread's and nothing uses it after this.
            let _ = unsafe { DestroyWindow(handle) };
        }
    }
}

fn on_screen((x, y): Origin, scale: f64) -> Origin {
    let scaled = |value: i32| (f64::from(value) * scale).round_ties_even() as i32;
    (scaled(x), scaled(y))
}

fn in_design((x, y): Origin, scale: f64) -> Origin {
    let scaled = |value: i32| (f64::from(value) / scale).round_ties_even() as i32;
    (scaled(x), scaled(y))
}

/// The work area and the scaling of the screen the app in front is on.
fn foreground_screen() -> Option<(RECT, f64)> {
    let mut info = MONITORINFO { cbSize: size_of::<MONITORINFO>() as u32, ..Default::default() };
    // SAFETY: the structures outlive the calls that fill them.
    unsafe {
        let monitor = MonitorFromWindow(GetForegroundWindow(), MONITOR_DEFAULTTONEAREST);
        if !GetMonitorInfoW(monitor, &mut info).as_bool() {
            log::warn!("Windows didn't say how large the screen is.");
            return None;
        }
        let (mut across, mut down) = (0, 0);
        let dpi = GetDpiForMonitor(monitor, MDT_EFFECTIVE_DPI, &mut across, &mut down);
        let scale = if dpi.is_ok() && across > 0 { f64::from(across) / 96.0 } else { 1.0 };
        Some((info.rcWork, scale))
    }
}

fn create((width, height): (i32, i32)) -> windows::core::Result<HWND> {
    // SAFETY: the class and its name live as long as the process, and the window procedure
    // keeps nothing of what it is given.
    unsafe {
        let instance = HINSTANCE::from(GetModuleHandleW(None)?);
        let class = WNDCLASSW {
            lpfnWndProc: Some(window_procedure),
            hInstance: instance,
            lpszClassName: CLASS_NAME,
            ..Default::default()
        };
        // Refused for every window but the first, which is fine: the class is there then.
        RegisterClassW(&class);
        CreateWindowExW(
            WS_EX_LAYERED | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW | WS_EX_TOPMOST,
            CLASS_NAME,
            None,
            WS_POPUP,
            0,
            0,
            width,
            height,
            None,
            None,
            Some(instance),
            None,
        )
    }
}

/// The bitmap a window is painted from.
struct Picture {
    screen: HDC,
    memory: HDC,
    bitmap: HBITMAP,
    previous: HGDIOBJ,
    bits: *mut u8,
    size: (i32, i32),
}

impl Picture {
    fn new(size: (i32, i32)) -> windows::core::Result<Picture> {
        let info = BITMAPINFO {
            bmiHeader: BITMAPINFOHEADER {
                biSize: size_of::<BITMAPINFOHEADER>() as u32,
                biWidth: size.0,
                // Negative for rows from the top down.
                biHeight: -size.1,
                biPlanes: 1,
                biBitCount: 32,
                biCompression: BI_RGB.0,
                ..Default::default()
            },
            ..Default::default()
        };
        let mut bits = std::ptr::null_mut();
        // SAFETY: every handle made here is let go of in `drop`, or right here on failure.
        unsafe {
            let screen = GetDC(None);
            let memory = CreateCompatibleDC(Some(screen));
            match CreateDIBSection(Some(screen), &info, DIB_RGB_COLORS, &mut bits, None, 0) {
                Ok(bitmap) => Ok(Picture {
                    screen,
                    memory,
                    bitmap,
                    previous: SelectObject(memory, bitmap.into()),
                    bits: bits.cast(),
                    size,
                }),
                Err(error) => {
                    let _ = DeleteDC(memory);
                    ReleaseDC(None, screen);
                    Err(error)
                }
            }
        }
    }

    fn bytes(&mut self) -> &mut [u8] {
        let length = self.size.0 as usize * self.size.1 as usize * 4;
        // SAFETY: Windows made the bitmap this long, and it lives until `drop`.
        unsafe { std::slice::from_raw_parts_mut(self.bits, length) }
    }

    fn show(&mut self, window: HWND, pixels: &[u8]) -> windows::core::Result<()> {
        let bytes = self.bytes();
        let length = pixels.len().min(bytes.len());
        bytes[..length].copy_from_slice(&pixels[..length]);
        let size = SIZE { cx: self.size.0, cy: self.size.1 };
        let blend = BLENDFUNCTION {
            BlendOp: AC_SRC_OVER as u8,
            BlendFlags: 0,
            SourceConstantAlpha: 255,
            AlphaFormat: AC_SRC_ALPHA as u8,
        };
        // SAFETY: the structures outlive the call, and the handles are this picture's own.
        unsafe {
            UpdateLayeredWindow(
                window,
                Some(self.screen),
                None,
                Some(&size),
                Some(self.memory),
                Some(&POINT::default()),
                COLORREF(0),
                Some(&blend),
                ULW_ALPHA,
            )
        }
    }

    /// What is on the screen from `origin` on, as BGRA.
    fn copy_screen(&mut self, origin: Origin) -> windows::core::Result<&[u8]> {
        // SAFETY: both handles are this picture's own.
        unsafe {
            BitBlt(self.memory, 0, 0, self.size.0, self.size.1, Some(self.screen), origin.0, origin.1, SRCCOPY)?;
        }
        Ok(self.bytes())
    }
}

impl Drop for Picture {
    fn drop(&mut self) {
        // SAFETY: the handles are this picture's own, and nothing uses them after this.
        unsafe {
            SelectObject(self.memory, self.previous);
            let _ = DeleteObject(self.bitmap.into());
            let _ = DeleteDC(self.memory);
            ReleaseDC(None, self.screen);
        }
    }
}

struct FollowState {
    origin: Origin,
    has_moved: bool,
    is_over: bool,
    behind: Option<Arc<Backdrop>>,
}

/// A thread that copies the screen behind a window a few times a second, and at once when it
/// moves, until this is dropped. A copy can take a whole refresh, too long for a frame.
struct Follower(Arc<(Mutex<FollowState>, Condvar)>);

impl Follower {
    fn start(frost: Frost, origin: Origin) -> std::io::Result<Follower> {
        let shared = Arc::new((
            Mutex::new(FollowState { origin, has_moved: false, is_over: false, behind: None }),
            Condvar::new(),
        ));
        let follower = Follower(shared.clone());
        // SAFETY: a plain question.
        let told = unsafe { GetCurrentThreadId() };
        std::thread::Builder::new().name("glass-backdrop".to_owned()).spawn(move || {
            if let Err(error) = follow(&frost, &shared, told) {
                log::warn!("Copying what is behind the glass failed: {error}");
            }
        })?;
        Ok(follower)
    }

    fn state(&self) -> MutexGuard<'_, FollowState> {
        locked(&self.0.0)
    }

    fn moved_to(&self, origin: Origin) {
        let mut state = self.state();
        state.has_moved |= state.origin != origin;
        state.origin = origin;
        self.0.1.notify_one();
    }
}

impl Drop for Follower {
    fn drop(&mut self) {
        self.state().is_over = true;
        self.0.1.notify_one();
    }
}

fn locked(state: &Mutex<FollowState>) -> MutexGuard<'_, FollowState> {
    state.lock().unwrap_or_else(PoisonError::into_inner)
}

fn follow(frost: &Frost, shared: &(Mutex<FollowState>, Condvar), told: u32) -> windows::core::Result<()> {
    use windows::Win32::UI::HiDpi::{DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2, SetThreadDpiAwarenessContext};
    // SAFETY: a plain call about this thread, so the screen's pixels are the real ones.
    unsafe { SetThreadDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2) };
    let (width, height) = frost.size();
    let mut picture = Picture::new((width as i32, height as i32))?;
    let (state, woken) = shared;
    loop {
        let origin = {
            let mut state = locked(state);
            if state.is_over {
                return Ok(());
            }
            state.has_moved = false;
            state.origin
        };
        let behind = Arc::new(frost.over(picture.copy_screen(origin)?));
        let mut now = locked(state);
        if now.is_over {
            return Ok(());
        }
        now.behind = Some(behind);
        // SAFETY: a plain message. It is lost only when that thread has ended.
        let _ = unsafe { PostThreadMessageW(told, WM_WAKE, WPARAM(0), LPARAM(0)) };
        drop(woken.wait_timeout_while(now, BACKDROP_INTERVAL, |state| !state.has_moved && !state.is_over));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clicks_left_of_or_above_the_windows_corner_are_negative() {
        let packed = |x: i16, y: i16| LPARAM((u32::from(x as u16) | u32::from(y as u16) << 16) as isize);

        assert_eq!(client_point(packed(-5, 40)), (-5, 40));
        assert_eq!(client_point(packed(30, 12)), (30, 12));
        assert_eq!(client_point(packed(-3000, -1)), (-3000, -1));
    }

    #[test]
    fn at_150_percent_the_window_moves_in_screen_pixels_and_clicks_come_back_in_the_designs() {
        assert_eq!(on_screen((100, 200), 1.5), (150, 300));
        assert_eq!(in_design((30, 60), 1.5), (20, 40));
        assert_eq!(in_design((-2880, 0), 1.5), (-1920, 0));
        assert_eq!(in_design((2880, 1752), 1.5), (1920, 1168));
    }

    #[test]
    fn a_screen_has_a_work_area_and_a_scaling() {
        let (work, scale) = foreground_screen().unwrap();

        assert!(work.right > work.left && work.bottom > work.top);
        assert!((0.5..=8.0).contains(&scale));
    }
}
