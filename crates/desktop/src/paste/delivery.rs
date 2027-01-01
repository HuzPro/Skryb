//! The thread that delivers dictations.

use std::cell::RefCell;
use std::sync::Arc;
use std::sync::mpsc::{Receiver, Sender, TryRecvError, channel};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use skryb_core::settings::PasteMethod;

use super::clipboard::{self, Promise};
use super::courier::{Courier, DeliveryEvent, DeliverySettings, Desk, Dictation, Saved};
use super::memory::PasteMemory;
use super::receipts::Receipts;
use crate::win::{Event, dispatch_messages, wait_with_messages};
use crate::{caret, foreground, keyboard};

/// The box a dictation is pasted into again has this long to say whether it is one for passwords. An app that is well
/// answers in about ten milliseconds, and the shortcut is usually still held for longer than this.
const LONGEST_LOOK: Duration = Duration::from_millis(250);

pub(crate) enum Command {
    Deliver(Dictation, Sender<()>),
    TypeOn { text: String, secret: bool },
    PasteLast(Option<String>),
    CopyLast,
    UndoLast,
    RestoreRaw,
    Finish(Sender<()>),
}

/// A dictation that was given to the delivery.
#[must_use]
pub struct Delivered(Receiver<()>);

impl Delivered {
    /// Waits until its turn is over. False when it never had one, because Skryb quits.
    pub fn wait(self) -> bool {
        self.0.recv().is_ok()
    }
}

/// Puts dictations into the window in front, one after another, and remembers the last one.
///
/// Everything happens on a thread of its own; what came of it arrives through the callback, on that
/// thread. Dropping this gives the old clipboard back first.
pub struct Delivery {
    commands: Option<Sender<Command>>,
    wake: Arc<Event>,
    thread: Option<JoinHandle<()>>,
}

impl Delivery {
    pub fn start(
        memory: Arc<PasteMemory>,
        settings: impl Fn() -> DeliverySettings + Send + 'static,
        on_event: impl Fn(DeliveryEvent) + Send + 'static,
    ) -> Result<Self, String> {
        Self::start_on(Windows::default, Windows::wait_for, memory, settings, on_event)
    }

    /// One whose texts get into no window and onto no clipboard, for tests: they run on a PC that somebody is using.
    pub fn to_nowhere(
        memory: Arc<PasteMemory>,
        settings: impl Fn() -> DeliverySettings + Send + 'static,
        on_event: impl Fn(DeliveryEvent) + Send + 'static,
    ) -> Result<Self, String> {
        let wait_for = |_: &Nowhere, wake: &Event, until: Option<Instant>| {
            wait_with_messages(Some(wake.handle()), until.map(|until| until.saturating_duration_since(Instant::now())));
        };
        Self::start_on(|| Nowhere, wait_for, memory, settings, on_event)
    }

    fn start_on<D: Desk>(
        desk: impl FnOnce() -> D + Send + 'static,
        wait_for: impl Fn(&D, &Event, Option<Instant>) + Send + 'static,
        memory: Arc<PasteMemory>,
        settings: impl Fn() -> DeliverySettings + Send + 'static,
        on_event: impl Fn(DeliveryEvent) + Send + 'static,
    ) -> Result<Self, String> {
        let wake = Arc::new(Event::new().map_err(|why| why.to_string())?);
        let (commands, received) = channel();
        let woken = Arc::clone(&wake);
        let thread = std::thread::Builder::new()
            .name("delivery".into())
            .spawn(move || run(Courier::new(desk(), &memory, settings, on_event), &received, &woken, wait_for))
            .map_err(|why| why.to_string())?;
        Ok(Self { commands: Some(commands), wake, thread: Some(thread) })
    }

    pub fn deliver(&self, dictation: Dictation) -> Delivered {
        let (done, is_done) = channel();
        self.send(Command::Deliver(dictation, done));
        Delivered(is_done)
    }

    /// Types a piece of a dictation that is still going on.
    pub fn type_on(&self, text: String, secret: bool) {
        self.send(Command::TypeOn { text, secret });
    }

    /// Delivers the last dictation again.
    pub fn paste_last(&self) {
        self.send(Command::PasteLast(None));
    }

    /// Delivers an older dictation; the last one stays the last.
    pub fn paste_again(&self, text: String) {
        self.send(Command::PasteLast(Some(text)));
    }

    pub fn copy_last(&self) {
        self.send(Command::CopyLast);
    }

    /// Erases the last paste if the caret has not moved since.
    pub fn undo_last(&self) {
        self.send(Command::UndoLast);
    }

    /// Replaces the last paste with what the engine heard.
    pub fn restore_raw(&self) {
        self.send(Command::RestoreRaw);
    }

    /// Gives the old clipboard back and delivers nothing more, as Skryb quits.
    pub fn finish(&self) {
        let (done, is_done) = channel();
        self.send(Command::Finish(done));
        let _ = is_done.recv();
    }

    fn send(&self, command: Command) {
        if let Some(commands) = &self.commands {
            let _ = commands.send(command);
            self.wake.set();
        }
    }
}

impl Drop for Delivery {
    fn drop(&mut self) {
        self.commands = None;
        self.wake.set();
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

pub(crate) fn run<D: Desk>(
    mut courier: Courier<'_, D>,
    commands: &Receiver<Command>,
    wake: &Event,
    wait_for: impl Fn(&D, &Event, Option<Instant>),
) {
    loop {
        let msg = commands.try_recv();
        match msg {
            Ok(Command::Finish(done)) => {
                let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| courier.finish()));
                let _ = done.send(());
                return;
            }
            Err(TryRecvError::Disconnected) => {
                let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| courier.finish()));
                return;
            }
            other => {
                let done = if let Ok(Command::Deliver(_, done)) = &other { Some(done.clone()) } else { None };
                if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| match other {
                    Ok(Command::Deliver(dictation, _)) => courier.deliver(dictation),
                    Ok(Command::TypeOn { text, secret }) => courier.type_on(&text, secret),
                    Ok(Command::PasteLast(text)) => courier.paste_last(text),
                    Ok(Command::CopyLast) => courier.copy_last(),
                    Ok(Command::UndoLast) => courier.undo_last(),
                    Ok(Command::RestoreRaw) => courier.restore_raw(),
                    Err(TryRecvError::Empty) => {
                        courier.tick();
                        wait_for(&courier.desk, wake, courier.next_tick());
                    }
                    Ok(Command::Finish(_)) | Err(TryRecvError::Disconnected) => unreachable!(),
                }))
                .is_err()
                {
                    log::error!("Delivery worker recovered from an unexpected panic.");
                    courier.recover_from_panic();
                }
                if let Some(done) = done {
                    let _ = done.send(());
                }
            }
        }
    }
}

struct Nowhere;

impl Desk for Nowhere {
    fn now(&self) -> Instant {
        Instant::now()
    }
    fn wait(&mut self, _: Duration) {}
    fn process(&self) -> String {
        "nowhere.exe".into()
    }
    fn refuses_keys(&self) -> bool {
        false
    }
    fn text_field_focused(&self, _: bool) -> bool {
        true
    }
    fn may_be_in_password_box(&mut self) -> bool {
        false
    }
    fn caps_lock(&self) -> bool {
        false
    }
    fn modifier_is_down(&self) -> bool {
        false
    }
    fn send_paste(&mut self, _: PasteMethod, _: &str) -> Result<(), String> {
        Ok(())
    }
    fn send_backspaces(&mut self, _: usize) -> Result<(), String> {
        Ok(())
    }
    fn clipboard_in_use(&self) -> bool {
        false
    }
    fn clipboard_changes(&self) -> u32 {
        0
    }
    fn save_clipboard(&mut self) -> Result<Saved, String> {
        Ok(Saved::new())
    }
    fn copy(&mut self, _: &str, _: bool) -> Result<(), String> {
        Ok(())
    }
    fn restore_clipboard(&mut self, _: &Saved, _: u32) {}
    fn promise(&mut self, _: &str, _: &Saved) -> Result<(), String> {
        Ok(())
    }
    fn receipts(&self) -> Option<Receipts> {
        None
    }
    fn owns_clipboard(&self) -> bool {
        false
    }
    fn end_promise(&mut self) {}
}

#[derive(Default)]
struct Windows {
    promise: RefCell<Option<Promise>>,
}

impl Windows {
    /// A promised text can be read at any time, and each read moves the moment the wait ends.
    fn wait_for(&self, wake: &Event, until: Option<Instant>) {
        const LOOK_FOR_READS: Duration = Duration::from_millis(25);
        let left = until.map(|until| until.saturating_duration_since(Instant::now()));
        let promised = self.promise.borrow().is_some();
        wait_with_messages(
            Some(wake.handle()),
            left.map(|left| if promised { left.min(LOOK_FOR_READS) } else { left }),
        );
    }
}

impl Desk for Windows {
    fn now(&self) -> Instant {
        Instant::now()
    }
    fn wait(&mut self, duration: Duration) {
        wait_with_messages(None, Some(duration));
    }
    fn process(&self) -> String {
        foreground::foreground_process()
    }
    fn refuses_keys(&self) -> bool {
        keyboard::window_in_front_refuses_keys()
    }
    fn text_field_focused(&self, in_skryb: bool) -> bool {
        caret::text_field_focused(in_skryb)
    }
    fn may_be_in_password_box(&mut self) -> bool {
        clipboard::elsewhere(LONGEST_LOOK, caret::may_be_password_box).unwrap_or(true)
    }
    fn caps_lock(&self) -> bool {
        // A thread's idea of the toggled keys is brought up to date as it takes its messages.
        dispatch_messages();
        foreground::caps_lock_is_on()
    }
    fn modifier_is_down(&self) -> bool {
        keyboard::any_modifier_down()
    }
    fn send_paste(&mut self, method: PasteMethod, text: &str) -> Result<(), String> {
        keyboard::send_paste(method, text)
    }
    fn send_backspaces(&mut self, count: usize) -> Result<(), String> {
        keyboard::send_backspaces(count)
    }
    fn clipboard_in_use(&self) -> bool {
        clipboard::is_in_use()
    }
    fn clipboard_changes(&self) -> u32 {
        clipboard::changes()
    }
    fn save_clipboard(&mut self) -> Result<Saved, String> {
        clipboard::save()
    }
    fn copy(&mut self, text: &str, keep_out_of_history: bool) -> Result<(), String> {
        clipboard::write(text, keep_out_of_history)
    }
    fn restore_clipboard(&mut self, saved: &Saved, ours: u32) {
        clipboard::restore(saved, ours);
    }
    fn promise(&mut self, text: &str, saved: &Saved) -> Result<(), String> {
        self.promise.replace(Some(Promise::make(text, saved)?));
        Ok(())
    }
    fn receipts(&self) -> Option<Receipts> {
        self.promise.borrow().as_ref()?.receipts()
    }
    fn owns_clipboard(&self) -> bool {
        self.promise.borrow().as_ref().is_some_and(Promise::owns_clipboard)
    }
    fn end_promise(&mut self) {
        self.promise.take();
    }
}
