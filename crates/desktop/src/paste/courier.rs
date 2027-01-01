//! Brings a dictation to the window in front: what goes out, in which order, after which waits.

use std::time::{Duration, Instant};

use log::{debug, error, info, warn};
use skryb_core::settings::{OutputMode, PasteMethod};

use super::memory::PasteMemory;
use super::method::paste_rule_for;
use super::receipts::Receipts;

/// The programs of Skryb's own windows.
const SKRYB: [&str; 2] = ["skryb.exe", "skryb-ui.exe"];

/// Lets the programs that watch the clipboard notice the change.
const CLIPBOARD_SETTLES: Duration = Duration::from_millis(15);
/// A clipboard tool reads each change as it comes, and an app that can't open the clipboard when the
/// keys arrive pastes nothing. So the keys wait for it, about half a second in all.
const CLIPBOARD_IN_USE_LOOK: Duration = Duration::from_millis(5);
const CLIPBOARD_IN_USE_LOOKS: usize = 100;

/// The shortcut that ended the dictation is usually still held when the text is ready, and Ctrl+V
/// would arrive as Ctrl+Shift+Alt+V. Fingers take about 0.2 s to leave the keys, which nobody should wait for: whatever
/// is still down after this is let go of along with the paste.
const MODIFIER_LOOK: Duration = Duration::from_millis(10);
const MODIFIER_LOOKS: usize = 2;

/// The target reads the clipboard when its own message loop gets to the paste keys, and Windows
/// can't say when that was; 50 ms and then 250 ms were seen losing that race. Much longer has a
/// price too: someone who pastes their own copy straight after a dictation gets the dictation.
const PASTE_IS_READ_WITHIN: Duration = Duration::from_millis(500);

const RECEIPT_LOOK: Duration = Duration::from_millis(5);

/// How dictations go out; asked at each one, so a changed setting takes effect at once.
#[derive(Clone, Debug, PartialEq)]
pub struct DeliverySettings {
    pub mode: OutputMode,
    /// The setting `output.paste_method_overrides`.
    pub paste_methods: Vec<(String, PasteMethod)>,
    /// Give the old clipboard back once the app has read the text, not after a fixed wait.
    pub reliable_paste: bool,
    pub keep_out_of_history: bool,
}

/// A dictation as it left the text pipeline.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Dictation {
    pub text: String,
    /// What the engine heard, before any clean-up.
    pub raw: String,
    /// It goes into a password box, so nothing keeps it.
    pub secret: bool,
}

/// Why a dictation wasn't pasted. The text is on the clipboard after every one but the last.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Failure {
    NoTextField,
    AdminWindow,
    PasteFailed,
    ClipboardBusy,
}

impl Failure {
    pub fn name(self) -> &'static str {
        match self {
            Self::NoTextField => "no_text_field",
            Self::AdminWindow => "admin_window",
            Self::PasteFailed => "paste_failed",
            Self::ClipboardBusy => "clipboard_busy",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DeliveryEvent {
    /// This is about to be pasted. Never told of what goes into a password box.
    Pasting(String),
    /// Something is about to be pasted into a password box.
    PastingSecretly,
    /// The keys that paste have just gone out.
    Pasted,
    NotPasted {
        failure: Failure,
        text: String,
        /// The program in front, or empty when Windows won't say.
        process: String,
    },
    /// Copying the last dictation failed; the message says why.
    ClipboardFailed(String),
    /// The last dictation was asked for before anything was dictated.
    NoLastDictation,
    /// Undo was asked for after the caret moved or nothing was pasted.
    UndoUnavailable,
}

/// What was on the clipboard, by format.
pub(crate) type Saved = Vec<(u32, Vec<u8>)>;

/// Windows, as far as delivering text needs it.
pub(crate) trait Desk {
    fn now(&self) -> Instant;
    fn wait(&mut self, duration: Duration);

    fn process(&self) -> String;
    fn refuses_keys(&self) -> bool;
    fn text_field_focused(&self, in_skryb: bool) -> bool;
    /// Whether the box with the caret hides its letters. No answer counts as yes.
    fn may_be_in_password_box(&mut self) -> bool;
    fn caps_lock(&self) -> bool;

    fn modifier_is_down(&self) -> bool;
    fn send_paste(&mut self, method: PasteMethod, text: &str) -> Result<(), String>;
    fn send_backspaces(&mut self, count: usize) -> Result<(), String>;

    fn clipboard_in_use(&self) -> bool;
    /// Counts every change of the clipboard.
    fn clipboard_changes(&self) -> u32;
    fn save_clipboard(&mut self) -> Result<Saved, String>;
    fn copy(&mut self, text: &str, keep_out_of_history: bool) -> Result<(), String>;
    /// Puts `saved` back unless the clipboard changed since it stood at `ours`.
    fn restore_clipboard(&mut self, saved: &Saved, ours: u32);

    /// Puts a promise of `text` on the clipboard: Windows collects it when an app reads it. If Windows
    /// refuses the promise, `saved` is put back.
    fn promise(&mut self, text: &str, saved: &Saved) -> Result<(), String>;
    fn receipts(&self) -> Option<Receipts>;
    fn owns_clipboard(&self) -> bool;
    /// A promise nobody has read is handed over first.
    fn end_promise(&mut self);
}

/// Why `put_out` did not finish: clipboard access failed vs. the paste keys were refused.
enum PutOutError {
    Clipboard(String),
    Keys(String),
}

impl PutOutError {
    fn message(&self) -> &str {
        match self {
            Self::Clipboard(why) | Self::Keys(why) => why,
        }
    }
}

/// The clipboard that is still to come back.
enum Restore {
    At { due: Instant, saved: Saved, ours: u32 },
    OnceRead { saved: Saved, sent_at: Option<Instant> },
}

pub(crate) struct Courier<'a, D> {
    pub(crate) desk: D,
    memory: &'a PasteMemory,
    settings: Box<dyn Fn() -> DeliverySettings + 'a>,
    tell: Box<dyn Fn(DeliveryEvent) + 'a>,
    restore: Option<Restore>,
    last: Dictation,
    into_password_box: bool,
}

impl<'a, D: Desk> Courier<'a, D> {
    pub(crate) fn new(
        desk: D,
        memory: &'a PasteMemory,
        settings: impl Fn() -> DeliverySettings + 'a,
        tell: impl Fn(DeliveryEvent) + 'a,
    ) -> Self {
        Self {
            desk,
            memory,
            settings: Box::new(settings),
            tell: Box::new(tell),
            restore: None,
            last: Dictation::default(),
            into_password_box: false,
        }
    }

    pub(crate) fn deliver(&mut self, dictation: Dictation) {
        self.into_password_box = dictation.secret;
        let text = dictation.text.clone();
        if !dictation.secret && !text.trim().is_empty() {
            let raw = match dictation.raw.trim() {
                "" => text.trim().to_owned(),
                raw => raw.to_owned(),
            };
            self.last = Dictation { raw, ..dictation };
        }
        self.send(&text);
    }

    /// Types a piece of a dictation that is still going on. It is no dictation to repeat, and every piece goes where the
    /// first one went.
    pub(crate) fn type_on(&mut self, text: &str, secret: bool) {
        self.into_password_box = secret;
        if let Err(err) = self.put_out(text, &(self.settings)()) {
            warn!("The paste failed ({}).", err.message());
            self.memory.take_last_paste();
            if let PutOutError::Clipboard(why) = err {
                (self.tell)(DeliveryEvent::ClipboardFailed(why));
            }
        }
    }

    /// Delivers the last dictation again, or the older `text`.
    pub(crate) fn paste_last(&mut self, text: Option<String>) {
        let text = text.filter(|text| !text.is_empty()).unwrap_or_else(|| self.last.text.clone());
        if text.is_empty() {
            return (self.tell)(DeliveryEvent::NoLastDictation);
        }
        self.send_again(&text);
    }

    /// Trimmed: the spaces that fitted it to the caret belong to that paste.
    pub(crate) fn copy_last(&mut self) {
        let text = self.last.text.trim().to_owned();
        if text.is_empty() {
            return (self.tell)(DeliveryEvent::NoLastDictation);
        }
        let settings = (self.settings)();
        if let Err(why) = self.copy(&text, &settings) {
            (self.tell)(DeliveryEvent::ClipboardFailed(why));
        }
    }

    /// Erases the last paste if the caret has not moved since.
    pub(crate) fn undo_last(&mut self) {
        if self.last.text.is_empty() {
            return (self.tell)(DeliveryEvent::NoLastDictation);
        }
        let pasted = if self.can_erase() { self.memory.take_last_paste() } else { None };
        match pasted {
            Some(pasted) => self.erase(&pasted),
            None => (self.tell)(DeliveryEvent::UndoUnavailable),
        }
    }

    /// Replaces the last paste with what the engine heard, or pastes that if the caret moved.
    pub(crate) fn restore_raw(&mut self) {
        let raw = self.last.raw.clone();
        if raw.is_empty() {
            return (self.tell)(DeliveryEvent::NoLastDictation);
        }
        if self.can_erase()
            && let Some(pasted) = self.memory.last_paste()
        {
            let replacement = spaced_like(&raw, &pasted);
            if replacement == pasted {
                return;
            }
            if let Some(pasted) = self.memory.take_last_paste() {
                self.erase(&pasted);
                return self.send_again(&replacement);
            }
        }
        self.send_again(&raw);
    }

    /// When [`Courier::tick`] is due.
    pub(crate) fn next_tick(&self) -> Option<Instant> {
        match self.restore.as_ref()? {
            Restore::At { due, .. } => Some(*due),
            Restore::OnceRead { sent_at, .. } => Some(self.receipts(*sent_at)?.over_at()),
        }
    }

    /// Gives the old clipboard back once the text has been read.
    pub(crate) fn tick(&mut self) {
        if self.next_tick().is_some_and(|due| due <= self.desk.now()) {
            self.settle(false);
        }
    }

    /// Gives the old clipboard back now, as before leaving.
    pub(crate) fn finish(&mut self) {
        self.finish_the_paste_before();
    }

    /// Cleans up partial paste/clipboard state after a caught worker panic so later dictations start fresh.
    pub(crate) fn recover_from_panic(&mut self) {
        self.into_password_box = false;
        self.memory.take_last_paste();
        if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.finish())).is_err() {
            self.restore = None;
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.desk.end_promise()));
        }
    }

    fn can_erase(&self) -> bool {
        (self.settings)().mode != OutputMode::ClipboardOnly
    }

    fn erase(&mut self, pasted: &str) {
        self.wait_for_modifiers();
        let count = pasted.replace("\r\n", "\n").chars().count();
        if let Err(why) = self.desk.send_backspaces(count) {
            warn!("Taking the last paste back failed ({why}).");
        }
    }

    /// Sends what was dictated for another box, so nobody has looked yet what this one is.
    fn send_again(&mut self, text: &str) {
        self.into_password_box = self.desk.may_be_in_password_box();
        self.send(text);
    }

    /// Pastes only into a text field, and never loses a dictation it couldn't paste.
    ///
    /// Without a text field the text goes to the clipboard and nothing is typed, so a menu, the
    /// desktop or a game never receives a stray paste. It goes there too when Windows would keep the
    /// paste from the window in front, and when the paste itself fails.
    ///
    /// A paste is not read back afterwards: some chat boxes read as empty whatever they hold, so a
    /// check there reported pastes that had landed as lost.
    fn send(&mut self, text: &str) {
        let settings = (self.settings)();
        if settings.mode != OutputMode::ClipboardOnly {
            if self.desk.refuses_keys() {
                return self.copy_and_report(text, Failure::AdminWindow, &settings);
            }
            if !self.text_can_go_in_front(&settings) {
                return self.copy_and_report(text, Failure::NoTextField, &settings);
            }
        }
        if let Err(err) = self.put_out(text, &settings) {
            warn!("The paste failed ({}).", err.message());
            // Noted before the keys went out; undo would delete that many of the person's own letters.
            self.memory.take_last_paste();
            self.copy_and_report(text, Failure::PasteFailed, &settings);
        }
    }

    fn put_out(&mut self, text: &str, settings: &DeliverySettings) -> Result<(), PutOutError> {
        let cased = if self.desk.caps_lock() { &text.to_uppercase() } else { text };
        match settings.mode {
            OutputMode::ClipboardOnly => self.copy(cased, settings).map_err(PutOutError::Clipboard),
            OutputMode::PasteAndClipboard => self.paste(cased, settings),
            OutputMode::DirectPaste => self.paste_and_give_clipboard_back(cased, settings),
        }
    }

    fn text_can_go_in_front(&self, settings: &DeliverySettings) -> bool {
        let process = self.desk.process();
        if SKRYB.contains(&&*process) {
            return self.desk.text_field_focused(true);
        }
        // Someone who has said how to paste into an app has also said that text can go there.
        paste_rule_for(&process, &settings.paste_methods).is_some() || self.desk.text_field_focused(false)
    }

    fn copy_and_report(&mut self, text: &str, failure: Failure, settings: &DeliverySettings) {
        let failure = match self.copy(text, settings) {
            Ok(()) => failure,
            Err(why) => {
                error!("The text could not be put on the clipboard ({why}).");
                Failure::ClipboardBusy
            }
        };
        info!("Not pasted: {}.", failure.name());
        (self.tell)(DeliveryEvent::NotPasted { failure, text: text.to_owned(), process: self.desk.process() });
    }

    fn copy(&mut self, text: &str, settings: &DeliverySettings) -> Result<(), String> {
        let keep_out = self.into_password_box || settings.keep_out_of_history;
        self.desk.copy(text, keep_out)
    }

    fn paste_and_give_clipboard_back(&mut self, text: &str, settings: &DeliverySettings) -> Result<(), PutOutError> {
        self.finish_the_paste_before();
        // Typed text never passes through the clipboard, so no read would ever come.
        if settings.reliable_paste && self.method(settings) != PasteMethod::Type && self.promise(text) {
            self.remember(text);
            let sent_at = self.press_paste_keys(text, settings).map_err(PutOutError::Keys)?;
            if let Some(Restore::OnceRead { sent_at: noted, .. }) = &mut self.restore {
                *noted = Some(sent_at);
            }
            return Ok(());
        }
        let saved = self.save_clipboard();
        self.paste(text, settings)?;
        let ours = self.desk.clipboard_changes();
        self.restore = Some(Restore::At { due: self.desk.now() + PASTE_IS_READ_WITHIN, saved, ours });
        Ok(())
    }

    fn paste(&mut self, text: &str, settings: &DeliverySettings) -> Result<(), PutOutError> {
        self.remember(text);
        self.copy(text, settings).map_err(PutOutError::Clipboard)?;
        self.press_paste_keys(text, settings).map(drop).map_err(PutOutError::Keys)
    }

    fn remember(&self, text: &str) {
        if self.into_password_box {
            self.memory.forget(); // what was pasted before is no longer what stands before the caret
            return (self.tell)(DeliveryEvent::PastingSecretly);
        }
        self.memory.remember(text);
        (self.tell)(DeliveryEvent::Pasting(text.to_owned()));
    }

    fn press_paste_keys(&mut self, text: &str, settings: &DeliverySettings) -> Result<Instant, String> {
        self.desk.wait(CLIPBOARD_SETTLES);
        for _ in 0..CLIPBOARD_IN_USE_LOOKS {
            if !self.desk.clipboard_in_use() {
                break;
            }
            self.desk.wait(CLIPBOARD_IN_USE_LOOK);
        }
        let method = self.method(settings);
        self.wait_for_modifiers();
        self.desk.send_paste(method, text)?;
        let sent_at = self.desk.now();
        (self.tell)(DeliveryEvent::Pasted);
        Ok(sent_at)
    }

    fn method(&self, settings: &DeliverySettings) -> PasteMethod {
        paste_rule_for(&self.desk.process(), &settings.paste_methods).unwrap_or(PasteMethod::CtrlV)
    }

    fn wait_for_modifiers(&mut self) {
        for _ in 0..MODIFIER_LOOKS {
            if !self.desk.modifier_is_down() {
                return;
            }
            self.desk.wait(MODIFIER_LOOK);
        }
        debug!("Modifier keys still held; letting go of them to paste.");
    }

    /// A clipboard that can't be saved doesn't stop the paste: holding the text back would lose the
    /// words and still not bring the old clipboard back.
    fn save_clipboard(&mut self) -> Saved {
        self.desk.save_clipboard().unwrap_or_else(|why| {
            warn!("Clipboard save failed ({why}); pasting without it.");
            Saved::new()
        })
    }

    fn promise(&mut self, text: &str) -> bool {
        let saved = self.save_clipboard();
        if let Err(why) = self.desk.promise(text, &saved) {
            warn!("Reliable paste could not start ({why}); pasting the usual way.");
            return false;
        }
        self.restore = Some(Restore::OnceRead { saved, sent_at: None });
        true
    }

    fn receipts(&self, sent_at: Option<Instant>) -> Option<Receipts> {
        self.desk.receipts().map(|receipts| Receipts { sent_at, ..receipts })
    }

    /// A paste close behind another would take the text away before a slow app has read it, and would
    /// save that dictation as if it were the user's own clipboard.
    fn finish_the_paste_before(&mut self) {
        while let Some(restore) = &self.restore {
            let now = self.desk.now();
            let (given, step) = match restore {
                Restore::At { due, .. } => (*due, PASTE_IS_READ_WITHIN),
                // A read in the meantime ends the wait sooner.
                Restore::OnceRead { sent_at: Some(sent), .. } => {
                    let longest = *sent + PASTE_IS_READ_WITHIN;
                    (self.next_tick().map_or(longest, |over| over.min(longest)), RECEIPT_LOOK)
                }
                Restore::OnceRead { sent_at: None, .. } => (now, RECEIPT_LOOK),
            };
            if given <= now {
                return self.settle(true);
            }
            self.desk.wait((given - now).min(step));
        }
    }

    fn settle(&mut self, for_the_next_paste: bool) {
        match self.restore.take() {
            None => {}
            Some(Restore::At { saved, ours, .. }) => {
                self.desk.restore_clipboard(&saved, ours);
            }
            Some(Restore::OnceRead { saved, sent_at }) => {
                let Some(receipts) = self.receipts(sent_at) else {
                    return;
                };
                let why = receipts.why_over(for_the_next_paste);
                // Before asking who owns the clipboard: a copy made while the restore waits for it
                // to be free is newer.
                let ours = self.desk.clipboard_changes();
                if receipts.ownership_lost || !self.desk.owns_clipboard() {
                    info!("reliable paste: {why}; the clipboard holds something newer and is left alone");
                } else {
                    self.desk.restore_clipboard(&saved, ours);
                    info!("reliable paste: {why}; clipboard restored");
                }
                self.desk.end_promise();
            }
        }
    }
}

/// `raw` with the space around it that `pasted` had to fit it to the caret.
fn spaced_like(raw: &str, pasted: &str) -> String {
    let space = |wanted: bool| if wanted { " " } else { "" };
    let before = space(pasted.starts_with(' ') && !raw.starts_with(' '));
    let after = space(pasted.ends_with(' ') && !raw.ends_with(' '));
    format!("{before}{raw}{after}")
}

#[cfg(test)]
#[path = "courier_tests.rs"]
mod tests;
