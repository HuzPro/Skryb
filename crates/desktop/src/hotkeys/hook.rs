//! The one thread that listens to the keyboard and, when a shortcut needs it, the mouse.

use std::cell::{Cell, RefCell};
use std::collections::{HashMap, VecDeque};
use std::ptr;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use log::{debug, error, info};
use skryb_core::bindings::{Action, Binding};
use skryb_core::events::SessionChange;
use windows::Win32::Foundation::{LPARAM, LRESULT, POINT, WPARAM};
use windows::Win32::System::Threading::{
    GetCurrentThread, GetCurrentThreadId, SetThreadPriority, THREAD_PRIORITY_HIGHEST,
};
use windows::Win32::UI::Input::KeyboardAndMouse::GetAsyncKeyState;
use windows::Win32::UI::WindowsAndMessaging::{
    CallNextHookEx, DispatchMessageW, GetCursorPos, GetForegroundWindow, GetMessageW, HC_ACTION, HHOOK, HOOKPROC,
    KBDLLHOOKSTRUCT, KillTimer, MSG, MSLLHOOKSTRUCT, PM_NOREMOVE, PeekMessageW, PostThreadMessageW, SetTimer,
    SetWindowsHookExW, TranslateMessage, UnhookWindowsHookEx, WH_KEYBOARD_LL, WH_MOUSE_LL, WM_APP, WM_INPUT,
    WM_KEYDOWN, WM_KEYUP, WM_MBUTTONDOWN, WM_MBUTTONUP, WM_SYSKEYDOWN, WM_SYSKEYUP, WM_TIMER, WM_XBUTTONDOWN,
    WM_XBUTTONUP,
};

use super::copilot::copilot_key_acts_as_right_ctrl;
use super::hook_watch::{HookWatch, Notes};
use super::keys::{VK_MBUTTON, VK_XBUTTON1, VK_XBUTTON2, Vk, VkSet, is_mouse_button, name_for_vk};
use super::matcher::{Answer, HotkeyEvent, Oddity, Shortcuts, vks};
use super::raw_keyboard::{
    CopilotRightCtrl, HookDedup, LATE_MS, NOT_KEYS, PausedRepeatGuard, RawStroke, Win32RawKeyboard, ms_since, tick_now,
};
use crate::keyboard::{INPUT_TAG, is_down, send_menu_mask, window_in_front_refuses_keys};
use crate::win::this_module;

const WM_COMMANDS: u32 = WM_APP;
const LOOK_EVERY_MS: u32 = 1000;
/// From here on the timing data says that Windows asked late.
const WORTH_NOTING: Duration = Duration::from_millis(50);

/// Over the whole run of the app.
static TIMES_PUT_BACK: AtomicU32 = AtomicU32::new(0);

/// Which shortcuts to listen for.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Listening {
    pub bindings: Vec<Binding>,
    /// The actions that do something; a shortcut for any other reaches the app in front untouched.
    pub wired: Vec<Action>,
    /// The setting `hotkey.double_tap_locks_hold`.
    pub double_tap_locks_hold: bool,
}

/// A key the app in front got to see.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KeySeen {
    pub is_down: bool,
    pub vk: u32,
    /// `KBDLLHOOKSTRUCT.flags`.
    pub flags: u32,
    /// [`INPUT_TAG`] for what Skryb sent itself.
    pub extra: usize,
}

/// Runs inside the keyboard hook, so it must return at once.
pub type OnKeySeen = Box<dyn FnMut(KeySeen) + Send>;

enum Command {
    Listen(Listening, Sender<Result<(), String>>),
    Serve(Arc<AtomicBool>, OnKeySeen),
    Pause(bool),
    Session(SessionChange),
    Capture(bool, Sender<Result<(), String>>),
    Quit,
}

/// The global shortcuts. Dropping it takes the hooks out.
pub struct Hotkeys {
    thread_id: u32,
    commands: Sender<Command>,
    last_late_bits: Arc<AtomicU64>,
    thread: Option<JoinHandle<()>>,
}

impl Hotkeys {
    /// Esc cancels, and is kept from the app in front, only while `recording` is set.
    pub fn start(
        listening: Listening,
        recording: Arc<AtomicBool>,
        events: Sender<HotkeyEvent>,
        on_key_seen: Option<OnKeySeen>,
    ) -> Result<Self, String> {
        let (commands, received) = mpsc::channel();
        let (ready, started) = mpsc::channel();
        let last_late_bits = Arc::new(AtomicU64::new(0.0_f64.to_bits()));
        let late_for_thread = Arc::clone(&last_late_bits);
        let thread = std::thread::Builder::new()
            .name("hotkeys".into())
            .spawn(move || run(listening, recording, events, late_for_thread, on_key_seen, &received, &ready))
            .map_err(|why| why.to_string())?;
        let thread_id = started.recv().map_err(|_| "The shortcut thread ended at once.".to_owned())??;
        Ok(Self { thread_id, commands, last_late_bits, thread: Some(thread) })
    }

    /// For shortcuts that were started before the rest of the app was there: takes the place of the `recording` and
    /// `on_key_seen` they were started with. A shortcut that is held down right now stays held.
    pub fn serve(&self, recording: Arc<AtomicBool>, on_key_seen: OnKeySeen) {
        self.send(Command::Serve(recording, on_key_seen));
    }

    /// Returns and resets how late Windows delivered the most recent shortcut event, in seconds.
    pub fn take_last_late_seconds(&self) -> f64 {
        f64::from_bits(self.last_late_bits.swap(0.0_f64.to_bits(), Ordering::AcqRel))
    }

    /// Changes the shortcuts without a moment in which none is heard. When Windows refuses the mouse
    /// hook a new one needs, the old shortcuts stay.
    pub fn listen(&self, listening: Listening) -> Result<(), String> {
        self.ask(|answer| Command::Listen(listening, answer))
    }

    /// While paused every key reaches the app in front.
    pub fn set_paused(&self, paused: bool) {
        self.send(Command::Pause(paused));
    }

    /// No key is heard behind the lock screen or asleep, and Windows may drop the hooks meanwhile.
    pub fn session_changed(&self, change: SessionChange) {
        self.send(Command::Session(change));
    }

    /// Keeps every key and mouse buttons 3 to 5 from everything else and sends
    /// [`HotkeyEvent::Captured`] instead, until as many [`Hotkeys::stop_capture`]s.
    pub fn start_capture(&self) -> Result<(), String> {
        self.ask(|answer| Command::Capture(true, answer))
    }

    pub fn stop_capture(&self) {
        // Taking hooks out cannot fail in a way anyone could act on.
        let _ = self.ask(|answer| Command::Capture(false, answer));
    }

    fn ask(&self, command: impl FnOnce(Sender<Result<(), String>>) -> Command) -> Result<(), String> {
        let (answer, answered) = mpsc::channel();
        self.send(command(answer));
        answered.recv().unwrap_or_else(|_| Err("Shortcuts have stopped. Try restarting Skryb.".into()))
    }

    fn send(&self, command: Command) {
        if self.commands.send(command).is_ok() {
            // SAFETY: the thread made its message queue before it reported its id.
            let _ = unsafe { PostThreadMessageW(self.thread_id, WM_COMMANDS, WPARAM(0), LPARAM(0)) };
        }
    }
}

impl Drop for Hotkeys {
    fn drop(&mut self) {
        self.send(Command::Quit);
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

#[derive(Clone, Copy)]
struct Asked {
    id: u64,
    is_down: bool,
    key: KBDLLHOOKSTRUCT,
}

thread_local! {
    static LISTENER: RefCell<Option<Listener>> = const { RefCell::new(None) };
    /// Apart from [`LISTENER`]: Windows can call the hook again while an observer runs.
    static ON_KEY_SEEN: RefCell<Option<OnKeySeen>> = const { RefCell::new(None) };
    static RAW_KEYBOARD: RefCell<Option<Win32RawKeyboard>> = const { RefCell::new(None) };
    static ASKED: RefCell<VecDeque<Asked>> = const { RefCell::new(VecDeque::new()) };
    static SWALLOWED_RESULTS: RefCell<HashMap<u64, bool>> = RefCell::new(HashMap::new());
    static NEXT_ASKED_ID: Cell<u64> = const { Cell::new(1) };
}

fn run(
    listening: Listening,
    recording: Arc<AtomicBool>,
    events: Sender<HotkeyEvent>,
    last_late_bits: Arc<AtomicU64>,
    on_key_seen: Option<OnKeySeen>,
    commands: &Receiver<Command>,
    ready: &Sender<Result<u32, String>>,
) {
    // SAFETY: raises only this hook thread so Windows does not time out the low-level hook under load.
    let _ = unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST) };

    let mut message = MSG::default();
    // SAFETY: a peek makes the message queue that commands are posted to.
    let _ = unsafe { PeekMessageW(&mut message, None, 0, 0, PM_NOREMOVE) };
    let mut listener = Listener::new(recording, events, last_late_bits, Box::new(copilot_key_acts_as_right_ctrl));
    if let Err(why) = listener.listen(listening) {
        let _ = ready.send(Err(why));
        return;
    }
    RAW_KEYBOARD.set(Some(Win32RawKeyboard::listen()));
    LISTENER.set(Some(listener));
    ON_KEY_SEEN.set(on_key_seen);
    // SAFETY: plain calls; the timer belongs to this thread and goes with it.
    let id = unsafe {
        SetTimer(None, 0, LOOK_EVERY_MS, None);
        GetCurrentThreadId()
    };
    let _ = ready.send(Ok(id));

    // SAFETY: `message` is valid for the call.
    while unsafe { GetMessageW(&mut message, None, 0, 0) }.0 > 0 {
        match message.message {
            WM_TIMER => {
                with_listener(|listener| listener.timer_rang(message.wParam.0));
            }
            WM_COMMANDS => {
                for command in commands.try_iter() {
                    match command {
                        Command::Quit => {
                            clear_thread_state();
                            return;
                        }
                        Command::Serve(recording, on_key_seen) => serve(recording, on_key_seen),
                        other => {
                            with_listener(|listener| listener.obey(other));
                        }
                    }
                }
            }
            WM_INPUT => {
                handle_raw_input_msg(&message);
                // SAFETY: lets Windows clean up the raw-input message.
                unsafe {
                    let _ = TranslateMessage(&message);
                    DispatchMessageW(&message);
                }
            }
            _ => {
                // SAFETY: standard dispatch for messages targeted at the raw-input window.
                unsafe {
                    let _ = TranslateMessage(&message);
                    DispatchMessageW(&message);
                }
            }
        }
    }
    clear_thread_state();
}

fn serve(recording: Arc<AtomicBool>, on_key_seen: OnKeySeen) {
    with_listener(|listener| listener.recording = recording);
    ON_KEY_SEEN.set(Some(on_key_seen));
}

fn clear_thread_state() {
    LISTENER.take();
    RAW_KEYBOARD.take();
    ON_KEY_SEEN.take();
    ASKED.with(|asked| asked.borrow_mut().clear());
    SWALLOWED_RESULTS.with(|results| results.borrow_mut().clear());
}

fn with_listener<T>(work: impl FnOnce(&mut Listener) -> T) -> Option<T> {
    LISTENER.with(|listener| Some(work(listener.try_borrow_mut().ok()?.as_mut()?)))
}

#[derive(Clone, Copy, PartialEq)]
enum Device {
    Keyboard,
    Mouse,
}

impl Device {
    fn name(self) -> &'static str {
        match self {
            Self::Keyboard => "keyboard",
            Self::Mouse => "mouse",
        }
    }
}

/// One low-level hook in Windows, taken out when dropped.
struct Hook {
    device: Device,
    handle: HHOOK,
    watch: HookWatch,
    pointer: POINT,
}

impl Hook {
    fn new(device: Device) -> Result<Self, String> {
        Ok(Self { device, handle: put_in(device)?, watch: HookWatch::new(), pointer: POINT::default() })
    }

    fn noted(device: Device, pointer: &mut POINT) -> Option<Notes> {
        match device {
            Device::Keyboard => keys_noted(),
            Device::Mouse => pointer_noted(pointer),
        }
    }

    /// The new one goes in first, so no key falls between the two.
    fn put_back(&mut self, reason: &'static str) -> Result<Oddity, String> {
        let fresh = put_in(self.device)?;
        let old = std::mem::replace(&mut self.handle, fresh);
        // SAFETY: the handle came from SetWindowsHookExW and is given up here.
        let dropped = unsafe { UnhookWindowsHookEx(old) }.is_err();
        let elevated = window_in_front_refuses_keys();
        let yes = |is: bool| if is { "yes" } else { "no" };
        info!(
            "Put the {} hook back {reason} ({} so far). Dropped by Windows: {}. Administrator window in front: {}.",
            self.device.name(),
            TIMES_PUT_BACK.fetch_add(1, Ordering::Relaxed) + 1,
            yes(dropped),
            yes(elevated),
        );
        Ok(Oddity::HookPutBack {
            device: self.device.name(),
            reason,
            dropped_by_windows: dropped,
            elevated_window: elevated,
        })
    }
}

impl Drop for Hook {
    fn drop(&mut self) {
        // SAFETY: as in `put_back`.
        let _ = unsafe { UnhookWindowsHookEx(self.handle) };
    }
}

fn put_in(device: Device) -> Result<HHOOK, String> {
    let (kind, procedure): (_, HOOKPROC) = match device {
        Device::Keyboard => (WH_KEYBOARD_LL, Some(on_key)),
        Device::Mouse => (WH_MOUSE_LL, Some(on_mouse)),
    };
    // SAFETY: the procedure is a plain function that lives as long as the program.
    unsafe { SetWindowsHookExW(kind, procedure, Some(this_module()), 0) }.map_err(|_| {
        format!(
            "Windows didn't let Skryb listen to the {}, so shortcuts won't work. Try restarting Skryb.",
            device.name()
        )
    })
}

/// No window has the focus while the lock screen or a Windows prompt is up. Over an administrator
/// window every key reads as up, just as the hook hears none of them.
fn keys_noted() -> Option<Notes> {
    // SAFETY: plain questions. The codes below 8 are mouse buttons.
    unsafe {
        if GetForegroundWindow().is_invalid() {
            return None;
        }
        let state = |vk: u8| (vk, GetAsyncKeyState(i32::from(vk)) as u16);
        Some((0x08..0xFF).map(state).filter(|(_, state)| *state != 0).collect())
    }
}

fn current_down_keys() -> VkSet {
    let mut down = VkSet::default();
    for vk in 0x08..0xFFu8 {
        if is_down(vk) {
            down.insert(vk);
        }
    }
    down
}

/// A pointer that moved counts as one press of key 0, which no keyboard has. Windows' notes on the
/// buttons are left alone: reading them clears them, and whoever counts clicks needs them.
fn pointer_noted(pointer: &mut POINT) -> Option<Notes> {
    let mut now = POINT::default();
    // SAFETY: `now` is valid for the call.
    unsafe { GetCursorPos(&mut now) }.ok()?;
    let moved = std::mem::replace(pointer, now) != now;
    Some(if moved { vec![(0, 1)] } else { vec![] })
}

struct Listener {
    shortcuts: Shortcuts,
    recording: Arc<AtomicBool>,
    events: Sender<HotkeyEvent>,
    last_late_bits: Arc<AtomicU64>,
    keyboard: Option<Hook>,
    mouse: Option<Hook>,
    shortcuts_use_mouse: bool,
    paused: bool,
    captures: usize,
    /// The keys the shortcuts were told are down.
    down: VkSet,
    /// When a hold that was only tapped stops, and the timer that will say so.
    stop_timer: Option<(Instant, usize)>,
    dedup: HookDedup,
    copilot: CopilotRightCtrl,
    paused_repeats: PausedRepeatGuard,
}

impl Listener {
    fn new(
        recording: Arc<AtomicBool>,
        events: Sender<HotkeyEvent>,
        last_late_bits: Arc<AtomicU64>,
        copilot_acts_as_right_ctrl: Box<dyn Fn() -> bool + Send>,
    ) -> Self {
        Self {
            shortcuts: Shortcuts::default(),
            recording,
            events,
            last_late_bits,
            keyboard: None,
            mouse: None,
            shortcuts_use_mouse: false,
            paused: false,
            captures: 0,
            down: VkSet::default(),
            stop_timer: None,
            dedup: HookDedup::default(),
            copilot: CopilotRightCtrl::new(copilot_acts_as_right_ctrl),
            paused_repeats: PausedRepeatGuard::default(),
        }
    }

    fn obey(&mut self, command: Command) {
        match command {
            Command::Listen(listening, answer) => {
                let _ = answer.send(self.listen(listening));
            }
            Command::Pause(paused) => {
                self.paused = paused;
                if paused {
                    self.shortcuts.forget_swallowed();
                    self.copilot.reset();
                }
            }
            Command::Session(SessionChange::Locked | SessionChange::Asleep) => {
                self.copilot.reset();
                self.let_go_of_keys(|_| true);
            }
            Command::Session(SessionChange::Unlocked | SessionChange::Awake) => {
                for hook in self.keyboard.iter_mut().chain(&mut self.mouse) {
                    hook.watch.fresh_hook_wanted = true;
                }
            }
            Command::Capture(true, answer) => {
                self.copilot.reset();
                self.let_go_of_keys(|_| true);
                self.captures += 1;
                let hooked = self.hook_what_is_needed();
                if hooked.is_err() {
                    self.captures -= 1;
                }
                let _ = answer.send(hooked);
            }
            Command::Capture(false, answer) => {
                self.captures = self.captures.saturating_sub(1);
                if self.captures == 0 {
                    self.down = VkSet::default();
                }
                let _ = answer.send(self.hook_what_is_needed());
            }
            Command::Serve(..) | Command::Quit => {} // not about the keys
        }
    }

    fn listen(&mut self, listening: Listening) -> Result<(), String> {
        let (used_mouse, begins) = (self.shortcuts_use_mouse, self.keyboard.is_none());
        self.shortcuts_use_mouse =
            listening.bindings.iter().filter_map(vks).any(|keys| keys.into_iter().any(is_mouse_button));
        if let Err(why) = self.hook_what_is_needed() {
            self.shortcuts_use_mouse = used_mouse;
            return Err(why);
        }
        self.shortcuts = Shortcuts::new(&listening.bindings, &listening.wired, listening.double_tap_locks_hold);
        if begins {
            self.begin_with(current_down_keys());
        }
        self.set_stop_timer();
        Ok(())
    }

    /// Whoever opens Skryb may have Ctrl and Alt down already, and the last key comes once it listens.
    fn begin_with(&mut self, down: VkSet) {
        for vk in down.iter().filter(|&vk| self.shortcuts.begin_with(vk)) {
            self.down.insert(vk);
        }
    }

    /// The mouse hook also runs for every cursor move, so it is in only while something needs it.
    fn hook_what_is_needed(&mut self) -> Result<(), String> {
        if self.keyboard.is_none() {
            self.dedup.set_initial_down(current_down_keys());
            self.keyboard = Some(Hook::new(Device::Keyboard)?);
        }
        if !self.shortcuts_use_mouse && self.captures == 0 {
            self.mouse = None;
        } else if self.mouse.is_none() {
            self.mouse = Some(Hook::new(Device::Mouse)?);
        }
        Ok(())
    }

    fn note(&self, oddity: Oddity) {
        let _ = self.events.send(HotkeyEvent::Odd(oddity));
    }

    fn hand_over(&mut self, is_down: bool, vk: Vk) -> Answer {
        self.hand_over_at(is_down, vk, Instant::now(), Duration::ZERO)
    }

    fn hand_over_at(&mut self, is_down: bool, vk: Vk, now: Instant, late_by: Duration) -> Answer {
        if is_down {
            self.down.insert(vk);
        } else {
            self.down.remove(vk);
        }
        let went_down_at = now.checked_sub(late_by).unwrap_or(now);
        if self.captures > 0 {
            // Remember keys pressed during capture so held repeats after capture ends do not fire a shortcut.
            let _ = self.paused_repeats.check(true, is_down, vk, went_down_at);
            if let Some(name) = name_for_vk(vk) {
                let _ = self.events.send(HotkeyEvent::Captured { name, is_down });
            }
            return Answer { swallow: true, mask_menus: false };
        }
        if let Some(swallow) = self.paused_repeats.check(self.paused, is_down, vk, went_down_at) {
            return Answer { swallow, mask_menus: false };
        }
        let Some(effective_vk) = self.copilot.translate(is_down, vk) else {
            self.note(Oddity::CopilotRepeatIgnored);
            return Answer::default();
        };
        let events = &self.events;
        let last_late_bits = &self.last_late_bits;
        let recording = self.recording.load(Ordering::Acquire);
        let mut answer = self.shortcuts.key_at(is_down, effective_vk, now, late_by, recording, |event| {
            if matches!(event, HotkeyEvent::Pressed(_) | HotkeyEvent::Released(_)) {
                last_late_bits.store(late_by.as_secs_f64().to_bits(), Ordering::Release);
            }
            let _ = events.send(event);
        });
        if effective_vk != vk {
            // Never swallow F23 when translated to Right Ctrl: Windows must see F23 to inject its release.
            self.shortcuts.forget_swallowed_key(effective_vk);
            answer = Answer::default();
        }
        self.set_stop_timer();
        answer
    }

    fn process_hook_key(
        &mut self,
        is_down_now: bool,
        vk: Vk,
        time_ms: u32,
        now_tick: u32,
        now: Instant,
        windows_has_it_down: bool,
    ) -> Answer {
        let late_by = ms_since(now_tick, time_ms);
        if late_by >= WORTH_NOTING {
            self.note(Oddity::LateHook { late_by_ms: late_by.as_millis() as u32 });
        }
        if is_down_now && late_by < Duration::from_millis(u64::from(LATE_MS)) {
            self.dedup.note_hook_down_state(vk, windows_has_it_down);
        }
        let counts = self.dedup.counts(vk, is_down_now, time_ms, true, self.down);
        let mut answer = if counts { self.hand_over_at(is_down_now, vk, now, late_by) } else { Answer::default() };
        // The focused app received the press if the hook answered late; pass the release so the key cannot stick.
        if windows_has_it_down && !is_down_now {
            answer.swallow = false;
        }
        answer
    }

    fn process_raw_stroke(
        &mut self,
        stroke: RawStroke,
        now_tick: u32,
        now: Instant,
        no_hook_in_flight: bool,
    ) -> Option<Answer> {
        if NOT_KEYS.contains(&u32::from(stroke.vk))
            || !self.dedup.counts(stroke.vk, stroke.is_down, stroke.time_ms, false, self.down)
        {
            return None;
        }
        let late_by = ms_since(now_tick, stroke.time_ms);
        self.note(Oddity::HeardWithoutHook { late_by_ms: late_by.as_millis() as u32 });
        let answer = self.hand_over_at(stroke.is_down, stroke.vk, now, late_by);
        let no_longer_asked = late_by < Duration::from_millis(u64::from(LATE_MS)) && no_hook_in_flight;
        if no_longer_asked
            && let Some(hook) = self.keyboard.as_mut()
            && hook.watch.may_try_again(now)
        {
            match hook.put_back("after missed input") {
                Ok(oddity) => self.note(oddity),
                Err(why) => error!("Putting the keyboard hook back failed; the old one stays. {why}"),
            }
        }
        Some(answer)
    }

    fn let_go_of_keys(&mut self, came_up: impl Fn(Vk) -> bool) {
        for vk in self.down.iter().filter(|&vk| came_up(vk)) {
            self.hand_over(false, vk);
        }
    }

    fn timer_rang(&mut self, timer: usize) {
        if self.stop_timer.take_if(|(_, waiting)| *waiting == timer).is_none() {
            return self.look();
        }
        // SAFETY: a timer of this thread.
        let _ = unsafe { KillTimer(None, timer) };
        let events = &self.events;
        self.shortcuts.expire(Instant::now(), |event| {
            let _ = events.send(event);
        });
        self.set_stop_timer();
    }

    /// Set from inside the hook: the message loop doesn't turn for a key.
    fn set_stop_timer(&mut self) {
        let deadline = self.shortcuts.deadline();
        if self.stop_timer.map(|(at, _)| at) == deadline {
            return;
        }
        if let Some((_, timer)) = self.stop_timer.take() {
            // SAFETY: a timer of this thread.
            let _ = unsafe { KillTimer(None, timer) };
        }
        self.stop_timer = deadline.map(|at| {
            let wait = at.saturating_duration_since(Instant::now());
            // SAFETY: as above.
            let timer = unsafe { SetTimer(None, 0, wait.as_millis() as u32 + 1, None) };
            (at, timer)
        });
    }

    fn look(&mut self) {
        let mut put_back = false;
        let (now, down) = (Instant::now(), self.down);
        for hook in self.keyboard.iter_mut().chain(&mut self.mouse) {
            let holding = down.iter().any(|vk| is_mouse_button(vk) == (hook.device == Device::Mouse));
            let (device, pointer) = (hook.device, &mut hook.pointer);
            let reason = hook.watch.look(holding, now, || Hook::noted(device, pointer));
            let Some(reason) = reason else { continue };
            match hook.put_back(reason) {
                Ok(oddity) => {
                    put_back = true;
                    let _ = self.events.send(HotkeyEvent::Odd(oddity));
                }
                Err(why) => error!("Putting the {} hook back failed; the old one stays. {why}", device.name()),
            }
        }
        if put_back {
            self.let_go_of_keys(|vk| !is_down(vk));
        }
        self.dedup.prune(tick_now(), is_down);
    }
}

unsafe extern "system" fn on_key(code: i32, message: WPARAM, data: LPARAM) -> LRESULT {
    with_listener(|listener| {
        if let Some(hook) = &mut listener.keyboard {
            hook.watch.heard = true;
        }
    });
    // SAFETY: for this hook `data` points to a KBDLLHOOKSTRUCT, or to nothing.
    let key = unsafe { ptr::with_exposed_provenance::<KBDLLHOOKSTRUCT>(data.0 as usize).as_ref() };
    if code == HC_ACTION as i32
        && let Some(key) = key
        && let message @ (WM_KEYDOWN | WM_SYSKEYDOWN | WM_KEYUP | WM_SYSKEYUP) = message.0 as u32
        && dispatch_hook_key(matches!(message, WM_KEYDOWN | WM_SYSKEYDOWN), *key)
    {
        return LRESULT(1);
    }
    // SAFETY: passes on exactly what came in.
    unsafe { CallNextHookEx(None, code, message, data) }
}

fn dispatch_hook_key(is_down_now: bool, key: KBDLLHOOKSTRUCT) -> bool {
    // What Skryb presses itself, to paste, is never a shortcut, but observers (edit capture) still see it.
    if NOT_KEYS.contains(&key.vkCode) || key.dwExtraInfo == INPUT_TAG {
        notify_observers(is_down_now, &key);
        return false;
    }
    let my_id = NEXT_ASKED_ID.with(|cell| {
        let id = cell.get();
        cell.set(id.wrapping_add(1));
        id
    });
    ASKED.with(|asked| asked.borrow_mut().push_back(Asked { id: my_id, is_down: is_down_now, key }));

    loop {
        let first = ASKED.with(|asked| {
            let queue = asked.borrow();
            if !queue.iter().any(|item| item.id == my_id) {
                return None;
            }
            queue.front().copied()
        });
        let Some(first) = first else {
            break;
        };
        let earlier_raw = RAW_KEYBOARD.with(|raw| raw.borrow().as_ref().and_then(|kb| kb.next_until(first.key.time)));
        if let Some(raw_msg) = earlier_raw {
            handle_raw_input_msg(&raw_msg);
            // SAFETY: Microsoft requires dispatching read WM_INPUT messages so Windows clears them.
            unsafe {
                DispatchMessageW(&raw_msg);
            }
            continue;
        }
        let popped = ASKED.with(|asked| {
            let mut queue = asked.borrow_mut();
            if queue.front().is_some_and(|item| item.id == first.id) { queue.pop_front() } else { None }
        });
        if let Some(item) = popped {
            let swallowed = handle_then_observe(item.is_down, &item.key);
            SWALLOWED_RESULTS.with(|results| {
                results.borrow_mut().insert(item.id, swallowed);
            });
        }
    }

    SWALLOWED_RESULTS.with(|results| results.borrow_mut().remove(&my_id).unwrap_or(false))
}

fn handle_then_observe(is_down_now: bool, key: &KBDLLHOOKSTRUCT) -> bool {
    let vk = Vk::try_from(key.vkCode).unwrap_or(0);
    let windows_has_it_down = is_down(vk);
    let now_tick = tick_now();
    let now = Instant::now();
    let answer = with_listener(|listener| {
        listener.process_hook_key(is_down_now, vk, key.time, now_tick, now, windows_has_it_down)
    });
    let suppress = settle(answer);
    // A swallowed key never reached the app in front, so watchers of what was typed must not see it.
    if !suppress {
        notify_observers(is_down_now, key);
    }
    suppress
}

fn handle_raw_input_msg(message: &MSG) {
    let stroke = RAW_KEYBOARD.with(|raw| raw.borrow().as_ref().and_then(|kb| kb.read(message)));
    let Some(stroke) = stroke else {
        return;
    };
    let no_hook_in_flight = ASKED.with(|asked| asked.borrow().is_empty());
    let now_tick = tick_now();
    let now = Instant::now();
    let answer = with_listener(|listener| listener.process_raw_stroke(stroke, now_tick, now, no_hook_in_flight));
    if let Some(answer) = answer.flatten() {
        let _ = settle(Some(answer));
    }
}

fn notify_observers(is_down_now: bool, key: &KBDLLHOOKSTRUCT) {
    let seen = KeySeen { is_down: is_down_now, vk: key.vkCode, flags: key.flags.0, extra: key.dwExtraInfo };
    ON_KEY_SEEN.with(|observer| {
        if let Ok(mut observer) = observer.try_borrow_mut()
            && let Some(observer) = observer.as_mut()
        {
            observer(seen);
        }
    });
}

unsafe extern "system" fn on_mouse(code: i32, message: WPARAM, data: LPARAM) -> LRESULT {
    let button = match message.0 as u32 {
        WM_MBUTTONDOWN => Some((true, false)),
        WM_MBUTTONUP => Some((false, false)),
        WM_XBUTTONDOWN => Some((true, true)),
        WM_XBUTTONUP => Some((false, true)),
        _ => None,
    };
    let answer = with_listener(|listener| {
        if let Some(hook) = &mut listener.mouse {
            hook.watch.heard = true;
        }
        let (is_down, on_the_side) = button.filter(|_| code == HC_ACTION as i32)?;
        // SAFETY: for this hook `data` points to an MSLLHOOKSTRUCT, or to nothing.
        let mouse = unsafe { ptr::with_exposed_provenance::<MSLLHOOKSTRUCT>(data.0 as usize).as_ref() }?;
        let vk = match (on_the_side, mouse.mouseData >> 16) {
            (false, _) => VK_MBUTTON,
            (true, 1) => VK_XBUTTON1,
            (true, _) => VK_XBUTTON2,
        };
        Some(listener.hand_over(is_down, vk))
    });
    if settle(answer.flatten()) {
        return LRESULT(1);
    }
    // SAFETY: passes on exactly what came in.
    unsafe { CallNextHookEx(None, code, message, data) }
}

/// Runs with the listener free again: Windows calls the hook for the keys sent here.
fn settle(answer: Option<Answer>) -> bool {
    let answer = answer.unwrap_or_default();
    if answer.mask_menus
        && let Err(why) = send_menu_mask()
    {
        // An elevated window in front refuses injected keys.
        debug!("The menu mask key was refused. {why}");
    }
    answer.swallow
}

#[cfg(test)]
mod tests {
    use super::super::keys::{VK_ESCAPE, VK_LCONTROL, VK_LMENU, VK_LSHIFT, VK_LWIN, VK_RCONTROL};
    use super::*;

    const F13: Vk = 0x7C;
    const F23: Vk = 0x86;
    const QUOTE: Vk = 0xDE;

    fn test_listener(bindings: &[Binding], copilot_as_rctrl: bool) -> (Listener, Receiver<HotkeyEvent>) {
        let (tx, rx) = mpsc::channel();
        let mut listener = Listener::new(
            Arc::new(AtomicBool::new(false)),
            tx,
            Arc::new(AtomicU64::new(0.0_f64.to_bits())),
            Box::new(move || copilot_as_rctrl),
        );
        listener.shortcuts = Shortcuts::new(bindings, &[Action::Dictate], false);
        (listener, rx)
    }

    /// The next event that asks for something.
    fn heard(events: &Receiver<HotkeyEvent>) -> Option<HotkeyEvent> {
        events.try_iter().find(|event| !matches!(event, HotkeyEvent::Odd(_)))
    }

    #[test]
    fn late_and_repeated_keys_are_told_for_the_timing_data() {
        let (mut listener, rx) = test_listener(&[Binding::new("f13", "toggle", Action::Dictate)], true);
        let now = Instant::now();
        listener.process_hook_key(true, b'A', 1000, 1049, now, false);
        assert_eq!(rx.try_recv().ok(), None);
        listener.process_hook_key(false, b'A', 1100, 1150, now, false);
        assert_eq!(rx.try_recv().ok(), Some(HotkeyEvent::Odd(Oddity::LateHook { late_by_ms: 50 })));
        listener.process_raw_stroke(RawStroke { vk: b'B', is_down: true, time_ms: 2000 }, 2003, now, false);
        assert_eq!(rx.try_recv().ok(), Some(HotkeyEvent::Odd(Oddity::HeardWithoutHook { late_by_ms: 3 })));
        // Windows sends the Copilot key as these three, and repeats the last while it is held.
        for vk in [VK_LWIN, VK_LSHIFT, F23] {
            listener.process_hook_key(true, vk, 3000, 3000, now, false);
        }
        listener.process_hook_key(false, VK_LSHIFT, 3010, 3010, now, false);
        listener.process_hook_key(false, VK_LWIN, 3010, 3010, now, false);
        assert_eq!(rx.try_recv().ok(), None);
        listener.process_hook_key(true, F23, 3500, 3500, now, false);
        assert_eq!(rx.try_recv().ok(), Some(HotkeyEvent::Odd(Oddity::CopilotRepeatIgnored)));
    }

    /// A listener that comes while `down` are down already.
    fn listener_amid(keys: &str, down: &[Vk]) -> (Listener, Receiver<HotkeyEvent>) {
        let (mut listener, rx) = test_listener(&[Binding::new(keys, "toggle", Action::Dictate)], false);
        let mut already = VkSet::default();
        down.iter().for_each(|&vk| already.insert(vk));
        listener.dedup.set_initial_down(already);
        listener.begin_with(already);
        (listener, rx)
    }

    #[test]
    fn a_tap_counts_though_ctrl_and_alt_went_down_while_skryb_was_still_starting() {
        let now = Instant::now();
        let (mut listener, rx) = listener_amid("ctrl+alt+m", &[VK_LCONTROL, VK_LMENU]);
        // Alt repeats under the finger.
        listener.process_hook_key(true, VK_LMENU, 1000, 1000, now, true);
        assert!(listener.process_hook_key(true, b'M', 1010, 1010, now, false).swallow);
        assert_eq!(heard(&rx), Some(HotkeyEvent::Pressed(Action::Dictate)));

        let (mut listener, rx) = listener_amid("ctrl+alt+m", &[VK_LCONTROL, VK_LMENU]);
        listener.process_hook_key(false, VK_LMENU, 1000, 1000, now, true);
        assert!(!listener.process_hook_key(true, b'M', 1010, 1010, now, false).swallow);
        assert_eq!(heard(&rx), None, "Alt had come up again");
    }

    #[test]
    fn a_shortcut_of_modifiers_alone_that_was_down_before_begins_nothing() {
        let (mut listener, rx) = listener_amid("ctrl+cmd", &[VK_LCONTROL, VK_LWIN]);
        listener.process_hook_key(true, VK_LWIN, 1000, 1000, Instant::now(), true);
        listener.process_hook_key(true, VK_LCONTROL, 1030, 1030, Instant::now(), true);
        assert_eq!(heard(&rx), None);
    }

    #[test]
    fn shortcuts_that_started_before_the_app_serve_it_without_letting_go_of_what_is_held() {
        let (listener, rx) = test_listener(&[Binding::new("f13", "hold", Action::Dictate)], false);
        LISTENER.set(Some(listener));
        let press = |is_down, vk: Vk, time| {
            handle_then_observe(is_down, &KBDLLHOOKSTRUCT { vkCode: vk.into(), time, ..Default::default() })
        };
        let now = tick_now();
        press(true, F13, now);
        assert_eq!(heard(&rx), Some(HotkeyEvent::Pressed(Action::Dictate)));

        let recording = Arc::new(AtomicBool::new(false));
        let (see, seen) = mpsc::channel();
        serve(Arc::clone(&recording), Box::new(move |key| see.send(key.vk).unwrap()));
        press(true, b'A', now);
        assert_eq!(seen.try_recv(), Ok(u32::from(b'A')));
        recording.store(true, Ordering::Release);
        assert!(press(true, VK_ESCAPE, now));
        assert_eq!(heard(&rx), Some(HotkeyEvent::Cancel));
        press(false, F13, now.wrapping_add(1000));
        with_listener(|listener| {
            let (tell, later) = (listener.events.clone(), Instant::now() + Duration::from_secs(1));
            listener.shortcuts.expire(later, |event| tell.send(event).unwrap());
        });
        assert_eq!(heard(&rx), Some(HotkeyEvent::Released(Action::Dictate)));
        clear_thread_state();
    }

    #[test]
    fn late_key_up_unstuck_never_swallows_release_when_windows_has_key_down() {
        let (mut listener, rx) = test_listener(&[Binding::new("ctrl+alt+m", "toggle", Action::Dictate)], false);
        let now = Instant::now();
        assert!(!listener.process_hook_key(true, VK_LCONTROL, 1000, 1000, now, false).swallow);
        assert!(!listener.process_hook_key(true, VK_LMENU, 1010, 1010, now, false).swallow);
        // Press answered 400ms late: Windows already forwarded M down to the focused app.
        let _ = listener.process_hook_key(true, b'M', 1020, 1420, now, true);
        assert_eq!(heard(&rx), Some(HotkeyEvent::Pressed(Action::Dictate)));
        // Key-up arrives while Windows still has M down -> must NOT swallow release.
        assert!(!listener.process_hook_key(false, b'M', 1450, 1450, now, true).swallow);
    }

    #[test]
    fn pause_suppresses_held_repeats_and_clears_released_modifiers() {
        let (mut listener, rx) = test_listener(
            &[Binding::new("f13", "toggle", Action::Dictate), Binding::new("ctrl+alt+m", "toggle", Action::Dictate)],
            false,
        );
        let t0 = Instant::now();
        // Press Ctrl+Alt before pause, then release them while paused.
        listener.hand_over_at(true, VK_LCONTROL, t0, Duration::ZERO);
        listener.hand_over_at(true, VK_LMENU, t0, Duration::ZERO);
        listener.obey(Command::Pause(true));
        listener.hand_over_at(false, VK_LCONTROL, t0, Duration::ZERO);
        listener.hand_over_at(false, VK_LMENU, t0, Duration::ZERO);

        // Press F13 while paused and keep holding past resume.
        assert!(!listener.hand_over_at(true, F13, t0, Duration::ZERO).swallow);
        assert!(listener.hand_over_at(true, F13, t0 + Duration::from_millis(50), Duration::ZERO).swallow);
        listener.obey(Command::Pause(false));
        assert!(listener.hand_over_at(true, F13, t0 + Duration::from_millis(200), Duration::ZERO).swallow);
        assert!(!listener.hand_over_at(false, F13, t0 + Duration::from_millis(250), Duration::ZERO).swallow);
        // Pressing M alone must not trigger ctrl+alt+m because modifiers were cleared during pause.
        assert!(!listener.hand_over_at(true, b'M', t0 + Duration::from_millis(300), Duration::ZERO).swallow);
        assert_eq!(heard(&rx), None);
        // Fresh F13 press after release fires normally.
        assert!(listener.hand_over_at(true, F13, t0 + Duration::from_millis(350), Duration::ZERO).swallow);
        assert_eq!(heard(&rx), Some(HotkeyEvent::Pressed(Action::Dictate)));
    }

    #[test]
    fn a_mouse_button_works_right_after_it_was_recorded_as_the_shortcut() {
        let (mut listener, rx) = test_listener(&[Binding::new("mouse_middle", "toggle", Action::Dictate)], false);
        let now = Instant::now();
        listener.captures = 1;
        assert!(listener.hand_over_at(true, VK_MBUTTON, now, Duration::ZERO).swallow);
        // The window has what it needs, and nobody listens to the mouse while the button comes up.
        listener.captures = 0;
        assert!(matches!(heard(&rx), Some(HotkeyEvent::Captured { is_down: true, .. })));
        assert!(listener.hand_over_at(true, VK_MBUTTON, now + Duration::from_secs(1), Duration::ZERO).swallow);
        assert_eq!(heard(&rx), Some(HotkeyEvent::Pressed(Action::Dictate)));
    }

    #[test]
    fn copilot_fast_chord_and_raw_fallback_dedup_in_listener() {
        let (mut listener, rx) = test_listener(&[Binding::new("ctrl_r+quote", "toggle", Action::Dictate)], true);
        let now = Instant::now();
        // Fast chord: Win + Shift + F23 (translated to RCtrl, NOT swallowed) + Quote (swallowed + menu mask).
        assert!(!listener.hand_over_at(true, VK_LWIN, now, Duration::ZERO).swallow);
        assert!(!listener.hand_over_at(true, VK_LSHIFT, now, Duration::ZERO).swallow);
        assert!(!listener.hand_over_at(true, F23, now, Duration::ZERO).swallow);
        let quote_ans = listener.hand_over_at(true, QUOTE, now, Duration::ZERO);
        assert!(quote_ans.swallow && quote_ans.mask_menus);
        // F23 auto-repeats while RCtrl is held are ignored without breaking the chord.
        assert!(!listener.hand_over_at(true, F23, now, Duration::ZERO).swallow);
        assert!(listener.hand_over_at(false, QUOTE, now, Duration::ZERO).swallow);
        assert!(!listener.hand_over_at(false, VK_RCONTROL, now, Duration::ZERO).swallow);
        assert_eq!(heard(&rx), Some(HotkeyEvent::Pressed(Action::Dictate)));

        // Raw fallback delivers RCtrl + Quote when hook was skipped, and duplicate late hook is ignored.
        let rctrl_raw = RawStroke { vk: VK_RCONTROL, is_down: true, time_ms: 5000 };
        let quote_raw = RawStroke { vk: QUOTE, is_down: true, time_ms: 5020 };
        assert!(listener.process_raw_stroke(rctrl_raw, 5050, now, false).is_some());
        assert!(listener.process_raw_stroke(quote_raw, 5050, now, false).is_some());
        assert_eq!(heard(&rx), Some(HotkeyEvent::Pressed(Action::Dictate)));
        // Duplicate hook event with same timestamp is deduplicated.
        assert!(!listener.process_hook_key(true, QUOTE, 5020, 5060, now, true).swallow);
        assert_eq!(heard(&rx), None);
    }
}
