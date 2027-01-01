//! The hidden window behind the icon.

use std::cell::RefCell;
use std::rc::Rc;
use std::sync::mpsc::{Receiver, Sender, channel};
use std::time::{Duration, Instant};

use log::{info, warn};
use skryb_core::events::SessionChange;
use skryb_core::state::AppState;
use windows::Win32::Foundation::{HWND, LPARAM, LRESULT, POINT, WPARAM};
use windows::Win32::System::Power::RegisterSuspendResumeNotification;
use windows::Win32::System::RemoteDesktop::{NOTIFY_FOR_THIS_SESSION, WTSRegisterSessionNotification};
use windows::Win32::UI::Shell::{
    NIF_ICON, NIF_INFO, NIF_MESSAGE, NIF_TIP, NIIF_INFO, NIM_ADD, NIM_DELETE, NIM_MODIFY, NOTIFY_ICON_DATA_FLAGS,
    NOTIFYICONDATAW, Shell_NotifyIconW,
};
use windows::Win32::UI::WindowsAndMessaging::{
    AppendMenuW, CreatePopupMenu, CreateWindowExW, DBT_DEVNODES_CHANGED, DEVICE_NOTIFY_WINDOW_HANDLE, DefWindowProcW,
    DestroyMenu, DestroyWindow, DispatchMessageW, GetCursorPos, GetForegroundWindow, GetMessageW, HMENU, KillTimer,
    MF_CHECKED, MF_GRAYED, MF_POPUP, MF_SEPARATOR, MF_STRING, MSG, PBT_APMRESUMEAUTOMATIC, PBT_APMSUSPEND,
    PostMessageW, PostQuitMessage, RegisterClassW, RegisterWindowMessageW, SetForegroundWindow, SetTimer,
    TPM_RETURNCMD, TPM_RIGHTBUTTON, TrackPopupMenu, TranslateMessage, WINDOW_STYLE, WM_APP, WM_CLOSE, WM_CONTEXTMENU,
    WM_DEVICECHANGE, WM_ENDSESSION, WM_LBUTTONDBLCLK, WM_LBUTTONDOWN, WM_LBUTTONUP, WM_POWERBROADCAST, WM_RBUTTONUP,
    WM_TIMER, WM_USER, WM_WTSSESSION_CHANGE, WNDCLASSW, WS_EX_TOOLWINDOW, WTS_SESSION_LOCK, WTS_SESSION_UNLOCK,
};
use windows::core::{HSTRING, PCWSTR, w};

use super::icons::{self, FRAME_MS, Icon};
use super::menu::{Item, MenuContent, items};
use super::{TrayEvent, focus};
use crate::win::{fill, this_module};

const WM_TRAY: u32 = WM_USER + 1;
const WM_COMMANDS: u32 = WM_APP;

const TIMER_FRAME: usize = 1;
const TIMER_ELAPSED: usize = 2;
const TIMER_FOCUS: usize = 3;
const ELAPSED_MS: u32 = 1000;
const FOCUS_LOOK_MS: u32 = 10;
const FOCUS_COMES_BACK_WITHIN: Duration = Duration::from_millis(300);
const MEETING_NOTE: &str = "  ·  Recording a meeting";

/// How long the recording has gone on.
pub type Elapsed = Box<dyn Fn() -> Duration + Send>;

enum Command {
    Visible(bool),
    State(AppState, String),
    MeetingRecording(bool),
    Elapsed(Option<Elapsed>),
    Notify(String, String),
    Call(Box<dyn FnOnce() + Send>),
    Stop,
}

/// Changes the icon from any thread.
#[derive(Clone)]
pub struct TrayHandle {
    /// The address of the window, which other threads only post to.
    window: usize,
    commands: Sender<Command>,
}

impl TrayHandle {
    pub fn set_visible(&self, visible: bool) {
        self.send(Command::Visible(visible));
    }

    pub fn set_state(&self, state: AppState, label: &str) {
        self.send(Command::State(state, label.into()));
    }

    /// Shows or clears the meeting recording badge and tooltip suffix.
    pub fn set_meeting_recording(&self, recording: bool) {
        self.send(Command::MeetingRecording(recording));
    }

    /// Shows a recording's length in the tooltip, second by second, until this is taken away.
    pub fn set_elapsed(&self, elapsed: Option<Elapsed>) {
        self.send(Command::Elapsed(elapsed));
    }

    /// A Windows notification.
    pub fn notify(&self, title: &str, message: &str) {
        self.send(Command::Notify(title.into(), message.into()));
    }

    /// Runs `work` on the icon's thread, which also shows that it is not stuck.
    pub fn call(&self, work: impl FnOnce() + Send + 'static) {
        self.send(Command::Call(Box::new(work)));
    }

    /// Makes [`Tray::run`] return.
    pub fn stop(&self) {
        self.send(Command::Stop);
    }

    fn send(&self, command: Command) {
        if self.commands.send(command).is_ok() {
            let window = HWND(std::ptr::with_exposed_provenance_mut(self.window));
            // SAFETY: a window that is gone only makes the call fail.
            let _ = unsafe { PostMessageW(Some(window), WM_COMMANDS, WPARAM(0), LPARAM(0)) };
        }
    }
}

/// The icon, hidden until [`TrayHandle::set_visible`]. Belongs to the thread that made it.
///
/// Its window is a real, if never shown, one: only those hear that Explorer has restarted and
/// dropped every icon, that a device was plugged in and that the PC sleeps.
pub struct Tray {
    handle: TrayHandle,
    window: HWND,
}

thread_local!(static ICON: RefCell<Option<TrayIcon>> = const { RefCell::new(None) });

impl Tray {
    /// `menu` is asked each time the menu opens. Events arrive on this thread, so whatever takes long
    /// has to go elsewhere.
    pub fn new(
        state: AppState,
        label: &str,
        menu: impl Fn() -> MenuContent + 'static,
        on_event: impl Fn(TrayEvent) + 'static,
    ) -> Result<Self, String> {
        let window = tray_window().map_err(|error| format!("CreateWindowExW failed for the tray window. {error}"))?;
        ask_for_session_changes(window);
        let (commands, received) = channel();
        // SAFETY: the name is a constant.
        let taskbar_created = unsafe { RegisterWindowMessageW(w!("TaskbarCreated")) };
        let mut icon = TrayIcon {
            window,
            commands: received,
            taskbar_created,
            data: NOTIFYICONDATAW {
                cbSize: size_of::<NOTIFYICONDATAW>() as u32,
                hWnd: window,
                uID: 1,
                uCallbackMessage: WM_TRAY,
                ..Default::default()
            },
            is_shown: false,
            state,
            meeting_recording: false,
            title: String::new(),
            frames: Vec::new(),
            frame: 0,
            elapsed: None,
            is_second_click: false,
            waiting_for_focus: None,
            menu: Rc::new(menu),
            on_event: Rc::new(on_event),
        };
        icon.set_state(state, label);
        ICON.set(Some(icon));
        let handle = TrayHandle { window: window.0.expose_provenance(), commands };
        Ok(Self { handle, window })
    }

    pub fn handle(&self) -> TrayHandle {
        self.handle.clone()
    }

    /// Passes this thread's window messages on, any other window's included, until
    /// [`TrayHandle::stop`].
    pub fn run(&self) {
        let mut message = MSG::default();
        // SAFETY: `message` is valid for each call.
        unsafe {
            while GetMessageW(&mut message, None, 0, 0).0 > 0 {
                let _ = TranslateMessage(&message);
                DispatchMessageW(&message);
            }
        }
    }
}

impl Drop for Tray {
    fn drop(&mut self) {
        if let Some(mut icon) = ICON.take() {
            icon.hide();
        }
        // SAFETY: made by this thread.
        let _ = unsafe { DestroyWindow(self.window) };
    }
}

fn tray_window() -> windows::core::Result<HWND> {
    let name = w!("SkrybTray");
    let class = WNDCLASSW {
        lpfnWndProc: Some(on_message),
        hInstance: this_module(),
        lpszClassName: name,
        ..Default::default()
    };
    // SAFETY: a second registration fails and changes nothing.
    unsafe {
        RegisterClassW(&class);
        CreateWindowExW(
            WS_EX_TOOLWINDOW,
            name,
            w!("Skryb"),
            WINDOW_STYLE(0),
            0,
            0,
            0,
            0,
            None,
            None,
            Some(this_module()),
            None,
        )
    }
}

fn ask_for_session_changes(window: HWND) {
    // SAFETY: both end with the window.
    unsafe {
        if WTSRegisterSessionNotification(window, NOTIFY_FOR_THIS_SESSION).is_err() {
            warn!("Windows won't tell Skryb when the PC is locked.");
        }
        // Every window hears of an ordinary sleep; a PC with Modern Standby only tells those that ask.
        if RegisterSuspendResumeNotification(window.into(), DEVICE_NOTIFY_WINDOW_HANDLE).is_err() {
            warn!("Windows won't tell Skryb when the PC sleeps.");
        }
    }
}

struct TrayIcon {
    window: HWND,
    commands: Receiver<Command>,
    taskbar_created: u32,
    data: NOTIFYICONDATAW,
    is_shown: bool,
    state: AppState,
    meeting_recording: bool,
    title: String,
    frames: Vec<Icon>,
    frame: usize,
    elapsed: Option<Elapsed>,
    is_second_click: bool,
    /// The window paste-last waits for, and until when.
    waiting_for_focus: Option<(Option<HWND>, Instant)>,
    menu: Rc<dyn Fn() -> MenuContent>,
    on_event: Rc<dyn Fn(TrayEvent)>,
}

impl TrayIcon {
    fn obey(&mut self, command: Command) {
        match command {
            Command::Visible(true) => self.show(),
            Command::Visible(false) => self.hide(),
            Command::State(state, label) => self.set_state(state, &label),
            Command::MeetingRecording(recording) => self.set_meeting_recording(recording),
            Command::Elapsed(elapsed) => self.set_elapsed(elapsed),
            Command::Notify(title, message) => self.notify(&title, &message),
            Command::Call(work) => work(),
            // SAFETY: a plain call.
            Command::Stop => unsafe { PostQuitMessage(0) },
        }
    }

    fn show(&mut self) {
        if !self.is_shown {
            self.data.uFlags = NIF_MESSAGE | NIF_ICON | NIF_TIP;
            // SAFETY: `data` says how large it is, here and below.
            let _ = unsafe { Shell_NotifyIconW(NIM_ADD, &self.data) };
            self.is_shown = true;
        }
    }

    fn hide(&mut self) {
        if self.is_shown {
            // SAFETY: as above.
            let _ = unsafe { Shell_NotifyIconW(NIM_DELETE, &self.data) };
            self.is_shown = false;
        }
    }

    fn change(&mut self, what: NOTIFY_ICON_DATA_FLAGS) {
        if self.is_shown {
            self.data.uFlags = what;
            // SAFETY: as above.
            let _ = unsafe { Shell_NotifyIconW(NIM_MODIFY, &self.data) };
        }
    }

    fn set_state(&mut self, state: AppState, label: &str) {
        self.state = state;
        self.apply_icon(state);
        self.title = format!("Skryb - {label}");
        self.set_tooltip(&self.shown_title());
    }

    fn set_meeting_recording(&mut self, recording: bool) {
        self.meeting_recording = recording;
        self.apply_icon(self.state);
        if self.elapsed.is_none() {
            self.set_tooltip(&self.shown_title());
        }
    }

    fn apply_icon(&mut self, state: AppState) {
        let before = std::mem::replace(&mut self.frames, icons::load_for(state, self.meeting_recording));
        self.show_frame(0);
        // Windows still showed the old icon until now.
        drop(before);
        if self.frames.len() > 1 {
            self.start_timer(TIMER_FRAME, FRAME_MS);
        } else {
            self.stop_timer(TIMER_FRAME);
        }
    }

    fn shown_title(&self) -> String {
        format_tooltip(&self.title, self.meeting_recording)
    }

    fn show_frame(&mut self, frame: usize) {
        self.frame = frame;
        if let Some(icon) = self.frames.get(frame) {
            self.data.hIcon = icon.handle();
            self.change(NIF_ICON);
        }
    }

    fn set_tooltip(&mut self, text: &str) {
        fill(&mut self.data.szTip, text);
        self.change(NIF_TIP);
    }

    fn notify(&mut self, title: &str, message: &str) {
        fill(&mut self.data.szInfoTitle, title);
        fill(&mut self.data.szInfo, message);
        self.data.dwInfoFlags = NIIF_INFO;
        self.change(NIF_INFO);
    }

    fn set_elapsed(&mut self, elapsed: Option<Elapsed>) {
        self.elapsed = elapsed;
        if self.elapsed.is_some() {
            self.start_timer(TIMER_ELAPSED, ELAPSED_MS);
            self.show_elapsed();
        } else {
            self.stop_timer(TIMER_ELAPSED);
            self.set_tooltip(&self.shown_title());
        }
    }

    fn show_elapsed(&mut self) {
        if let Some(elapsed) = &self.elapsed {
            let text = format!("Skryb - Recording {}", clock(elapsed()));
            self.set_tooltip(&text);
        }
    }

    fn start_timer(&self, timer: usize, milliseconds: u32) {
        // SAFETY: a timer of this thread's own window, here and below.
        unsafe { SetTimer(Some(self.window), timer, milliseconds, None) };
    }

    fn stop_timer(&self, timer: usize) {
        // SAFETY: as above.
        let _ = unsafe { KillTimer(Some(self.window), timer) };
    }

    fn timer_rang(&mut self, timer: usize) -> Option<TrayEvent> {
        match timer {
            TIMER_FRAME if !self.frames.is_empty() => self.show_frame((self.frame + 1) % self.frames.len()),
            TIMER_ELAPSED => self.show_elapsed(),
            TIMER_FOCUS => return self.look_for_focus(),
            _ => {}
        }
        None
    }

    /// Opens Skryb at once; a double click lets go twice, and its second time does nothing.
    fn clicked(&mut self, mouse: u32) -> Option<TrayEvent> {
        match mouse {
            WM_LBUTTONDOWN | WM_LBUTTONDBLCLK => self.is_second_click = mouse == WM_LBUTTONDBLCLK,
            WM_LBUTTONUP if !std::mem::take(&mut self.is_second_click) => return Some(TrayEvent::Open),
            _ => {}
        }
        None
    }

    /// Pastes even when the focus does not come back in time: with no text field in front, that leaves
    /// the text on the clipboard and says so.
    fn paste_once_focused(&mut self, target: Option<HWND>) -> Option<TrayEvent> {
        self.waiting_for_focus = Some((target, Instant::now() + FOCUS_COMES_BACK_WITHIN));
        self.start_timer(TIMER_FOCUS, FOCUS_LOOK_MS);
        self.look_for_focus()
    }

    fn look_for_focus(&mut self) -> Option<TrayEvent> {
        let (target, until) = self.waiting_for_focus?;
        // SAFETY: a plain question.
        let is_back = target.is_some_and(|target| unsafe { GetForegroundWindow() } == target);
        if !is_back && target.is_some() && Instant::now() < until {
            return None;
        }
        if !is_back {
            info!("Could not hand the focus back before paste-last.");
        }
        self.waiting_for_focus = None;
        self.stop_timer(TIMER_FOCUS);
        Some(TrayEvent::PasteLast)
    }
}

/// `M:SS`, or `H:MM:SS` from an hour on, rounded down.
fn clock(duration: Duration) -> String {
    let seconds = duration.as_secs();
    let (hours, minutes, seconds) = (seconds / 3600, seconds / 60 % 60, seconds % 60);
    if hours > 0 { format!("{hours}:{minutes:02}:{seconds:02}") } else { format!("{minutes}:{seconds:02}") }
}

fn format_tooltip(title: &str, meeting_recording: bool) -> String {
    if meeting_recording { format!("{title}{MEETING_NOTE}") } else { title.to_owned() }
}

fn with_icon<T>(work: impl FnOnce(&mut TrayIcon) -> T) -> Option<T> {
    ICON.with(|icon| Some(work(icon.try_borrow_mut().ok()?.as_mut()?)))
}

/// Tells the app with the icon free again: what it does may come back here.
fn tell(event: TrayEvent) {
    if let Some(on_event) = with_icon(|icon| Rc::clone(&icon.on_event)) {
        on_event(event);
    }
}

unsafe extern "system" fn on_message(window: HWND, message: u32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
    match message {
        WM_TRAY => match lparam.0 as u32 & 0xFFFF {
            WM_RBUTTONUP | WM_CONTEXTMENU => open_menu(window),
            mouse => {
                if let Some(event) = with_icon(|icon| icon.clicked(mouse)).flatten() {
                    tell(event);
                }
            }
        },
        WM_COMMANDS => {
            while let Some(command) = with_icon(|icon| icon.commands.try_recv().ok()).flatten() {
                match command {
                    // With the icon free, like every callback.
                    Command::Call(work) => work(),
                    command => {
                        with_icon(|icon| icon.obey(command));
                    }
                }
            }
        }
        WM_TIMER => {
            if let Some(event) = with_icon(|icon| icon.timer_rang(wparam.0)).flatten() {
                tell(event);
            }
        }
        WM_CLOSE => tell(TrayEvent::Quit),
        WM_ENDSESSION if wparam.0 != 0 => tell(TrayEvent::SessionEnds),
        _ => {
            if with_icon(|icon| message == icon.taskbar_created && std::mem::take(&mut icon.is_shown)) == Some(true) {
                with_icon(TrayIcon::show);
            }
            if let Some(event) = news(message, wparam.0 as u32) {
                tell(event);
            }
            // SAFETY: passes on exactly what came in.
            return unsafe { DefWindowProcW(window, message, wparam, lparam) };
        }
    }
    LRESULT(0)
}

fn news(message: u32, what: u32) -> Option<TrayEvent> {
    let change = match (message, what) {
        (WM_DEVICECHANGE, DBT_DEVNODES_CHANGED) => return Some(TrayEvent::DevicesChanged),
        (WM_WTSSESSION_CHANGE, WTS_SESSION_LOCK) => SessionChange::Locked,
        (WM_WTSSESSION_CHANGE, WTS_SESSION_UNLOCK) => SessionChange::Unlocked,
        (WM_POWERBROADCAST, PBT_APMSUSPEND) => SessionChange::Asleep,
        // At every wake, before Windows knows whether somebody is there.
        (WM_POWERBROADCAST, PBT_APMRESUMEAUTOMATIC) => SessionChange::Awake,
        _ => return None,
    };
    info!("The PC is {change:?}.");
    Some(TrayEvent::SessionChanged(change))
}

/// Everything goes on while the menu is open: Windows runs its own message loop inside.
fn open_menu(window: HWND) {
    let Some(content) = with_icon(|icon| Rc::clone(&icon.menu)) else {
        return;
    };
    let mut events = Vec::new();
    // SAFETY: the menu, its submenus included, is given up after it closes.
    let (picked, previous) = unsafe {
        let Ok(menu) = CreatePopupMenu() else { return };
        for item in items(content()) {
            append(menu, item, &mut events);
        }
        let mut at = POINT::default();
        let _ = GetCursorPos(&mut at);
        let previous = GetForegroundWindow();
        // Without the focus the menu would stay open when the user clicks elsewhere.
        let _ = SetForegroundWindow(window);
        let picked = TrackPopupMenu(menu, TPM_RIGHTBUTTON | TPM_RETURNCMD, at.x, at.y, None, window, None);
        let _ = DestroyMenu(menu);
        (picked.0, previous)
    };
    let picked = usize::try_from(picked).ok().and_then(|id| id.checked_sub(1));
    let Some(event) = picked.filter(|&at| at < events.len()).map(|at| events.swap_remove(at)) else {
        return;
    };
    let event = if event == TrayEvent::PasteLast {
        let target = focus::hand_back(previous);
        with_icon(|icon| icon.paste_once_focused(target)).flatten()
    } else {
        Some(event)
    };
    if let Some(event) = event {
        tell(event);
    }
}

/// Each entry's number is its place in `events`, counted from one.
unsafe fn append(menu: HMENU, item: Item, events: &mut Vec<TrayEvent>) {
    let mut number = |event| {
        events.push(event);
        events.len()
    };
    // SAFETY: the caller owns `menu`; the texts outlive each call.
    unsafe {
        let _ = match item {
            Item::Greyed(label) => AppendMenuW(menu, MF_STRING | MF_GRAYED, 0, &HSTRING::from(label)),
            Item::Separator => AppendMenuW(menu, MF_SEPARATOR, 0, PCWSTR::null()),
            Item::Action(label, event) => AppendMenuW(menu, MF_STRING, number(event), &HSTRING::from(label)),
            Item::Choices(title, entries) => {
                let Ok(submenu) = CreatePopupMenu() else { return };
                for entry in entries {
                    let ticked = if entry.is_chosen { MF_STRING | MF_CHECKED } else { MF_STRING };
                    let _ = AppendMenuW(submenu, ticked, number(entry.event), &HSTRING::from(entry.label));
                }
                AppendMenuW(menu, MF_POPUP, submenu.0.expose_provenance(), &HSTRING::from(title))
            }
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_length_reads_as_minutes_and_seconds_and_never_claims_more_than_has_passed() {
        for (milliseconds, shown) in [
            (0, "0:00"),
            (9_999, "0:09"),
            (61_000, "1:01"),
            (3_599_999, "59:59"),
            (3_600_000, "1:00:00"),
            (90_061_000, "25:01:01"),
        ] {
            assert_eq!(clock(Duration::from_millis(milliseconds)), shown);
        }
    }

    #[test]
    fn windows_news_is_told_apart() {
        let session = |change| Some(TrayEvent::SessionChanged(change));
        assert_eq!(news(0x219, 7), Some(TrayEvent::DevicesChanged));
        assert_eq!(news(0x219, 0x8000), None);
        assert_eq!(news(0x2B1, 7), session(SessionChange::Locked));
        assert_eq!(news(0x2B1, 8), session(SessionChange::Unlocked));
        assert_eq!(news(0x218, 4), session(SessionChange::Asleep));
        assert_eq!(news(0x218, 0x12), session(SessionChange::Awake));
        assert_eq!(news(0x218, 0x0A), None);
    }

    #[test]
    fn meeting_tooltip_appends_recording_note_only_while_meeting_active() {
        assert_eq!(format_tooltip("Skryb - Ready", false), "Skryb - Ready");
        assert_eq!(format_tooltip("Skryb - Ready", true), "Skryb - Ready  ·  Recording a meeting");
    }
}
