//! The overlay's own thread: takes the app's word for what happens and keeps the pill and the
//! notice going. It sleeps whenever neither of them moves.

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex, PoisonError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use windows::Win32::Foundation::{LPARAM, WPARAM};
use windows::Win32::Graphics::Dwm::DwmFlush;
use windows::Win32::System::Threading::{
    GetCurrentThread, GetCurrentThreadId, INFINITE, SetThreadPriority, THREAD_PRIORITY_ABOVE_NORMAL,
};
use windows::Win32::UI::HiDpi::{DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2, SetThreadDpiAwarenessContext};
use windows::Win32::UI::WindowsAndMessaging::{
    DispatchMessageW, MSG, MWMO_INPUTAVAILABLE, MsgWaitForMultipleObjectsEx, PM_NOREMOVE, PM_REMOVE, PeekMessageW,
    PostThreadMessageW, QS_ALLINPUT,
};

use crate::font_file::windows_font;
use crate::look::{Look, WindowsLook};
use crate::notice::{Notice, NoticeCard, PillPlace};
use crate::paint::Painter;
use crate::pill::{Pill, PillEvent};
use crate::shape::{Button, CANVAS_HEIGHT, CANVAS_WIDTH, Mode, PillPosition};
use crate::skin::PillSkin;
use crate::surface::Surface;
use crate::window::{WM_WAKE, Window, WindowEvent, take_events};

/// Paces the frames where the desktop has no refresh to wait for.
const UNSYNCED_FRAME: Duration = Duration::from_millis(8);

/// Something the user did to the pill, told on the overlay's thread.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum OverlayEvent {
    /// The mouse went down on the pill; it is no click in the app the text goes to.
    Pressed,
    /// Fired once per pill animation frame so callers can keep click-count tracking fresh.
    Tick,
    /// The pill came up for a new recording.
    Shown {
        /// Screen pixels to each of the design's.
        scale: f64,
        prepare_ms: f64,
        /// It hadn't been up at this scale before.
        is_first: bool,
    },
    Cancel,
    PauseToggle,
    Finish,
    /// Where the pill was left, to save and to start the next overlay with.
    PositionChanged(PillPosition),
}

/// What Settings says about the pill. It counts from the next recording or notice.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PillPreferences {
    pub is_wanted: bool,
    pub look: Look,
}

pub struct OverlayOptions {
    pub preferences: PillPreferences,
    pub position: PillPosition,
    /// Must be quick: the pill stands still meanwhile.
    pub on_event: Box<dyn Fn(OverlayEvent) + Send>,
}

enum Command {
    GetReady,
    Recording,
    Transcribing,
    Pasted { more_to_come: bool },
    Leave,
    Paused(bool),
    MicrophoneSilent(Option<Arc<str>>),
    CapWarning(f64),
    ModelLoading(bool),
    Preferences(PillPreferences),
    Position(PillPosition),
    Notice(Box<Notice>),
    HideNotice,
    HoldNotices(bool),
    Quit,
}

struct Shared {
    /// The microphone's loudness, as the bits of an `f32`.
    level: AtomicU32,
    is_pill_up: AtomicBool,
    is_model_loading: AtomicBool,
}

impl Shared {
    fn new() -> Arc<Shared> {
        let no = || AtomicBool::new(false);
        Arc::new(Shared { level: AtomicU32::new(0), is_pill_up: no(), is_model_loading: no() })
    }
}

/// The pill and the notice. Every call only leaves word for the overlay's thread, from any
/// thread. Dropping it takes both off the screen.
pub struct Overlay {
    commands: Sender<Command>,
    shared: Arc<Shared>,
    thread_id: u32,
    thread: Mutex<Option<JoinHandle<()>>>,
}

impl Overlay {
    pub fn start(options: OverlayOptions) -> std::io::Result<Overlay> {
        let (commands, inbox) = channel();
        let shared = Shared::new();
        let (ready, started) = channel();
        let of_thread = shared.clone();
        let thread = std::thread::Builder::new().name("overlay".to_owned()).spawn(move || {
            let _ = ready.send(prepare_thread());
            Loop::new(options, inbox, of_thread).run();
        })?;
        let thread_id = started.recv().map_err(std::io::Error::other)?;
        Ok(Overlay { commands, shared, thread_id, thread: Mutex::new(Some(thread)) })
    }

    /// One that never shows anything, for tests: they run on a PC that somebody is using.
    pub fn unseen() -> Overlay {
        Overlay { commands: channel().0, shared: Shared::new(), thread_id: 0, thread: Mutex::new(None) }
    }

    fn send(&self, command: Command) {
        if self.commands.send(command).is_ok() {
            // SAFETY: a plain message; the thread made its queue before this overlay existed.
            let _ = unsafe { PostThreadMessageW(self.thread_id, WM_WAKE, WPARAM(0), LPARAM(0)) };
        }
    }

    /// Prepare what the first pill would otherwise keep somebody waiting for. It shows nothing.
    pub fn get_ready(&self) {
        self.send(Command::GetReady);
    }

    /// A recording started: the pill grows in, or out of what it was showing.
    pub fn recording_started(&self) {
        self.send(Command::Recording);
    }

    /// How loud the microphone is right now, as the RMS of full scale. The bars follow the
    /// newest one there is.
    pub fn level(&self, rms: f32) {
        self.shared.level.store(rms.to_bits(), Ordering::Relaxed);
    }

    pub fn paused(&self, paused: bool) {
        self.send(Command::Paused(paused));
    }

    /// The recording is stopping, or its text is being written. Telling both changes nothing.
    pub fn transcribing(&self) {
        self.send(Command::Transcribing);
    }

    /// Whether a text has to wait for the first model, which the pill then says.
    pub fn model_loading(&self, loading: bool) {
        self.shared.is_model_loading.store(loading, Ordering::Relaxed);
        self.send(Command::ModelLoading(loading));
    }

    pub fn is_model_loading(&self) -> bool {
        self.shared.is_model_loading.load(Ordering::Relaxed)
    }

    /// The text landed. The pill leaves unless another one is still to come.
    pub fn pasted(&self, more_to_come: bool) {
        self.send(Command::Pasted { more_to_come });
    }

    /// The dictation ended, however it did: cancelled, empty, failed or done.
    pub fn leave(&self) {
        self.send(Command::Leave);
    }

    /// The microphone gives no sound; `name` is its short one.
    pub fn microphone_silent(&self, name: &str) {
        self.send(Command::MicrophoneSilent(Some(name.into())));
    }

    pub fn microphone_back(&self) {
        self.send(Command::MicrophoneSilent(None));
    }

    /// This much recording time is left before the limit; the pill counts it down.
    pub fn cap_warning(&self, remaining_seconds: f64) {
        self.send(Command::CapWarning(remaining_seconds));
    }

    pub fn set_preferences(&self, preferences: PillPreferences) {
        self.send(Command::Preferences(preferences));
    }

    pub fn set_position(&self, position: PillPosition) {
        self.send(Command::Position(position));
    }

    /// Whether the pill is up, recording or transcribing. One that is leaving isn't.
    pub fn is_pill_up(&self) -> bool {
        self.shared.is_pill_up.load(Ordering::Relaxed)
    }

    /// Put `notice` up in place of the one showing.
    pub fn show_notice(&self, notice: Notice) {
        self.send(Command::Notice(Box::new(notice)));
    }

    pub fn hide_notice(&self) {
        self.send(Command::HideNotice);
    }

    /// Keep new notices back while the PC is locked; then the most pressing one comes up.
    pub fn hold_notices(&self, held_back: bool) {
        self.send(Command::HoldNotices(held_back));
    }
}

impl Drop for Overlay {
    fn drop(&mut self) {
        self.send(Command::Quit);
        let thread = self.thread.get_mut().unwrap_or_else(PoisonError::into_inner).take();
        if let Some(thread) = thread
            // The last hold on the overlay can go in one of its own callbacks.
            && thread.thread().id() != std::thread::current().id()
            && thread.join().is_err()
        {
            log::error!("The overlay's thread ended in a panic.");
        }
    }
}

fn prepare_thread() -> u32 {
    let mut message = MSG::default();
    // SAFETY: plain calls about this thread. Peeking makes its message queue.
    unsafe {
        SetThreadDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
        // A transcription can keep every core busy, and a late frame shows.
        let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL);
        let _ = PeekMessageW(&mut message, None, 0, 0, PM_NOREMOVE);
        GetCurrentThreadId()
    }
}

struct Loop {
    inbox: Receiver<Command>,
    shared: Arc<Shared>,
    on_event: Box<dyn Fn(OverlayEvent) + Send>,
    preferences: PillPreferences,
    pill: Pill<Window>,
    notice: NoticeCard<Window>,
    painter: Option<Painter>,
    was_up: bool,
    /// Every scale the pill has been up at.
    scales: Vec<f64>,
    started: Instant,
    last_frame: f64,
    /// Frames in a row that came sooner than any display refreshes.
    rushed: u32,
}

impl Loop {
    fn new(options: OverlayOptions, inbox: Receiver<Command>, shared: Arc<Shared>) -> Loop {
        Loop {
            inbox,
            shared,
            on_event: options.on_event,
            preferences: options.preferences,
            pill: Pill::new(Window::new(CANVAS_WIDTH, CANVAS_HEIGHT), options.position),
            notice: NoticeCard::new(Window::new(1, 1)),
            painter: None,
            was_up: false,
            scales: Vec::new(),
            started: Instant::now(),
            last_frame: 0.0,
            rushed: 0,
        }
    }

    fn run(mut self) {
        loop {
            dispatch_messages();
            for (window, event) in take_events() {
                self.happened(window, event);
            }
            while let Ok(command) = self.inbox.try_recv() {
                if matches!(command, Command::Quit) {
                    self.notice.hide();
                    return;
                }
                self.obey(command);
            }
            self.pill_changed();
            self.pill.look_behind();
            self.notice.look_behind();
            self.next_frame();
        }
    }

    fn now(&self) -> f64 {
        self.started.elapsed().as_secs_f64()
    }

    fn level(&self) -> f64 {
        f32::from_bits(self.shared.level.load(Ordering::Relaxed)).into()
    }

    fn pill_place(&self) -> PillPlace {
        PillPlace { is_up: self.pill.mode() != Mode::Closed, position: self.pill.position() }
    }

    /// Draw what is due with the next refresh of the display, or sleep until something is.
    fn next_frame(&mut self) {
        if self.pill.is_moving() || self.notice.is_moving() {
            // SAFETY: a plain call that waits for the refresh.
            let is_synced = unsafe { DwmFlush() }.is_ok();
            // With the display off it can come back at once every time.
            self.rushed = if self.now() - self.last_frame < 0.001 { self.rushed + 1 } else { 0 };
            if !is_synced || self.rushed > 2 {
                wait(Some(UNSYNCED_FRAME));
            }
            let (now, level) = (self.now(), self.level());
            self.last_frame = now;
            if self.pill.is_moving() {
                (self.on_event)(OverlayEvent::Tick);
                self.pill.tick(now, level, self.painter.get_or_insert_with(painter));
                self.tell_events();
                self.pill_changed();
            }
        } else {
            self.rest_painter();
            let due = self.notice.next_tick();
            wait(due.map(|due| Duration::from_secs_f64((due - self.now()).max(0.0))));
        }
        let now = self.now();
        if self.notice.next_tick().is_some_and(|due| now >= due) {
            let place = self.pill_place();
            self.notice.tick(now, place, self.painter.get_or_insert_with(painter));
        }
    }

    /// With nothing on screen, only the glyphs drawn so far are worth keeping.
    fn rest_painter(&mut self) {
        if !self.pill.is_visible()
            && !self.notice.is_visible()
            && let Some(painter) = &mut self.painter
        {
            painter.forget();
        }
    }

    fn pill_changed(&mut self) {
        let is_up = self.pill.mode() != Mode::Closed;
        if is_up != self.was_up {
            self.was_up = is_up;
            self.shared.is_pill_up.store(is_up, Ordering::Relaxed);
            self.notice.touch();
        }
    }

    fn tell_events(&mut self) {
        for event in std::mem::take(&mut self.pill.events) {
            (self.on_event)(match event {
                PillEvent::Pressed => OverlayEvent::Pressed,
                PillEvent::Clicked(Button::Cancel) => OverlayEvent::Cancel,
                PillEvent::Clicked(Button::Pause) => OverlayEvent::PauseToggle,
                PillEvent::Clicked(Button::Finish) => OverlayEvent::Finish,
                PillEvent::Moved(position) => OverlayEvent::PositionChanged(position),
            });
        }
    }

    fn happened(&mut self, window: isize, event: WindowEvent) {
        let now = self.now();
        if self.pill.surface.is(window) {
            match event {
                WindowEvent::ButtonDown(x, y) => {
                    let (x, y) = self.pill.surface.in_design(x, y);
                    self.pill.mouse_down(x, y);
                }
                WindowEvent::ButtonUp(x, y) => {
                    let (x, y) = self.pill.surface.in_design(x, y);
                    self.pill.mouse_up(x, y, now);
                }
                WindowEvent::PointerMoved => self.pill.touch(),
                WindowEvent::ScreensChanged => {
                    self.pill.screens_changed(skin_of(self.preferences));
                }
            }
            self.tell_events();
        } else if self.notice.surface.is(window) {
            match event {
                WindowEvent::ButtonDown(x, y) => {
                    let (x, y) = self.notice.surface.in_design(x, y);
                    self.notice.mouse_down(x, y);
                }
                WindowEvent::ButtonUp(x, y) => {
                    let (x, y) = self.notice.surface.in_design(x, y);
                    self.notice.mouse_up(x, y);
                }
                WindowEvent::PointerMoved => self.notice.touch(),
                WindowEvent::ScreensChanged => {}
            }
        }
    }

    fn obey(&mut self, command: Command) {
        let (now, level) = (self.now(), self.level());
        let place = self.pill_place();
        let skin = skin_of(self.preferences);
        match command {
            Command::GetReady => self.pill.get_ready(skin, self.painter.get_or_insert_with(painter)),
            Command::Recording => {
                let started = Instant::now();
                self.pill.show(now, self.preferences.is_wanted, skin);
                if !place.is_up && self.pill.mode() != Mode::Closed {
                    let prepare_ms = started.elapsed().as_secs_f64() * 1000.0;
                    let scale = self.pill.surface.scale();
                    let is_first = !self.scales.contains(&scale);
                    if is_first {
                        self.scales.push(scale);
                    }
                    (self.on_event)(OverlayEvent::Shown { scale, prepare_ms, is_first });
                }
            }
            Command::Transcribing => self.pill.start_transcribing(now, level),
            Command::Pasted { more_to_come } => self.pill.finish_on_paste(now, more_to_come),
            Command::Leave => self.pill.hide(now),
            Command::Paused(paused) => self.pill.set_paused(paused, now, level),
            Command::MicrophoneSilent(name) => self.pill.set_silent_microphone(name, now, level),
            Command::CapWarning(seconds) => self.pill.set_countdown(seconds, now, level),
            Command::ModelLoading(loading) => self.pill.set_model_loading(loading),
            Command::Preferences(preferences) => self.preferences = preferences,
            Command::Position(position) => {
                self.pill.set_position(position);
                self.notice.touch();
            }
            Command::Notice(notice) => {
                let painter = self.painter.get_or_insert_with(painter);
                self.notice.show(*notice, now, place, skin, painter);
            }
            Command::HideNotice => self.notice.hide(),
            Command::HoldNotices(held_back) => {
                let painter = self.painter.get_or_insert_with(painter);
                self.notice.hold_back(held_back, now, place, skin, painter);
            }
            Command::Quit => {}
        }
        self.tell_events();
    }
}

fn painter() -> Painter {
    Painter::new(windows_font())
}

fn skin_of(preferences: PillPreferences) -> impl FnOnce() -> PillSkin {
    move || preferences.look.skin(&WindowsLook::now())
}

fn dispatch_messages() {
    let mut message = MSG::default();
    // SAFETY: the message outlives both calls.
    unsafe {
        while PeekMessageW(&mut message, None, 0, 0, PM_REMOVE).as_bool() {
            DispatchMessageW(&message);
        }
    }
}

/// Sleep until a message arrives or `most` has passed.
fn wait(most: Option<Duration>) {
    let most = most.map_or(INFINITE, |most| (most.as_secs_f64() * 1000.0).ceil().min(f64::from(INFINITE - 1)) as u32);
    // SAFETY: a plain wait on no handles.
    unsafe { MsgWaitForMultipleObjectsEx(None, most, QS_ALLINPUT, MWMO_INPUTAVAILABLE) };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn any_thread_can_talk_to_the_overlay() {
        fn is_shared<T: Send + Sync>() {}
        is_shared::<Overlay>();
    }
}
