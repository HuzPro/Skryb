//! The clipboard itself: saved, written, promised and put back.

use std::cell::RefCell;
use std::os::windows::io::AsRawHandle;
use std::sync::OnceLock;
use std::thread;
use std::time::{Duration, Instant};

use log::{info, warn};
use windows::Win32::Foundation::{
    ERROR_SUCCESS, GlobalFree, HANDLE, HGLOBAL, HWND, LPARAM, LRESULT, SetLastError, WPARAM,
};
use windows::Win32::System::DataExchange::{
    CloseClipboard, EmptyClipboard, EnumClipboardFormats, GetClipboardData, GetClipboardOwner,
    GetClipboardSequenceNumber, GetOpenClipboardWindow, OpenClipboard, RegisterClipboardFormatW, SetClipboardData,
};
use windows::Win32::System::Memory::{GMEM_MOVEABLE, GlobalAlloc, GlobalLock, GlobalSize, GlobalUnlock};
use windows::Win32::UI::WindowsAndMessaging::{
    CreateWindowExW, DefWindowProcW, DestroyWindow, HWND_MESSAGE, RegisterClassW, SMTO_ABORTIFHUNG,
    SendMessageTimeoutW, WINDOW_EX_STYLE, WINDOW_STYLE, WM_DESTROYCLIPBOARD, WM_NULL, WM_RENDERALLFORMATS,
    WM_RENDERFORMAT, WNDCLASSW,
};
use windows::core::{PCWSTR, w};

use super::courier::Saved;
use super::receipts::Receipts;
use crate::win::{this_module, wait_with_messages, wide};

const CF_DIB: u32 = 8;
const CF_UNICODETEXT: u32 = 13;
const CF_DIBV5: u32 = 17;
/// Most programs let go of the clipboard within a millisecond or two, but a clipboard manager, a
/// remote desktop or a virtual machine can hold it for a few hundred.
const OPEN_ATTEMPTS: usize = 100;
const OPEN_RETRY: Duration = Duration::from_millis(5);
/// Nobody waits longer than this for a paste.
const LONGEST_WAIT: Duration = Duration::from_secs(10);
/// As long as Windows itself gives a program before it calls it frozen.
const ANSWER_LIMIT_MS: u32 = 5000;

/// Formats that Windows and clipboard managers read as "do not keep this": no Win+V history, no
/// cloud clipboard, no monitors.
const HISTORY_OPT_OUT: [(PCWSTR, u32); 3] = [
    (w!("ExcludeClipboardContentFromMonitorProcessing"), 1),
    (w!("CanIncludeInClipboardHistory"), 0),
    (w!("CanUploadToCloudClipboard"), 0),
];

const BUSY: &str = "Another app is using the clipboard, so Skryb couldn't put your text there. Try again in a moment.";
const NOT_ANSWERING: &str = "The app you copied from last isn't responding, so Skryb couldn't use the clipboard. Give it a moment or close it, then try again.";

/// Everything on the clipboard that is safe to copy.
///
/// The program that copied last may only have promised its data, and reading that from a frozen one
/// never returns.
pub(super) fn save() -> Result<Saved, String> {
    elsewhere(LONGEST_WAIT, || {
        if !owner_answers() {
            warn!("The app that copied last is frozen, so what it copied can't be kept.");
            return Ok(Saved::new());
        }
        let Some(_open) = Open::by(None) else {
            warn!("Could not open clipboard for save.");
            return Ok(Saved::new());
        };
        let available: Vec<u32> = formats().collect();
        Ok(formats_to_save(&available).into_iter().filter_map(|format| Some((format, read(format)?))).collect())
    })?
}

/// Emptying the clipboard waits five seconds for the program that copied last when that is frozen.
pub(super) fn write(text: &str, keep_out_of_history: bool) -> Result<(), String> {
    let text = wide(text);
    elsewhere(LONGEST_WAIT, move || {
        let _open = Open::by(None).ok_or(BUSY)?;
        empty();
        if keep_out_of_history {
            opt_out_of_history();
        }
        put(CF_UNICODETEXT, bytes_of(&text))
    })?
}

pub(super) fn restore(saved: &Saved, ours: u32) {
    if saved.is_empty() {
        return;
    }
    let Some(_open) = Open::by(None) else {
        warn!("Could not open clipboard for restore.");
        return;
    };
    // Asked while the clipboard is open, so nobody can copy between the answer and the restore.
    if changes() == ours {
        put_back(saved);
    } else {
        info!("Something was copied after the paste, so the clipboard is left alone.");
    }
}

pub(super) fn changes() -> u32 {
    // SAFETY: a plain question.
    unsafe { GetClipboardSequenceNumber() }
}

pub(super) fn is_in_use() -> bool {
    // SAFETY: a plain question.
    unsafe { GetOpenClipboardWindow() }.is_ok_and(|window| !window.is_invalid())
}

fn put_back(saved: &Saved) {
    empty();
    for (format, data) in saved {
        if let Err(why) = put(*format, data) {
            warn!("Clipboard format {format} did not come back ({why}).");
        }
    }
}

/// Runs `work` on a thread of its own, so a program it waits for can't hold a dictation back for good.
/// That thread then stays behind and ends once the program answers or closes.
///
/// Messages go through meanwhile: the clipboard may be promised by this very thread.
pub(super) fn elsewhere<T: Send + 'static>(
    longest: Duration,
    work: impl FnOnce() -> T + Send + 'static,
) -> Result<T, String> {
    let thread = thread::Builder::new().name("clipboard".into()).spawn(work).map_err(|why| why.to_string())?;
    if !wait_with_messages(Some(HANDLE(thread.as_raw_handle())), Some(longest)) {
        return Err(NOT_ANSWERING.into());
    }
    thread.join().map_err(|_| "the clipboard thread ended early".into())
}

fn owner_answers() -> bool {
    // SAFETY: an empty message; a window that is gone makes the call fail.
    unsafe {
        GetClipboardOwner().ok().filter(|owner| !owner.is_invalid()).is_none_or(|owner| {
            SendMessageTimeoutW(owner, WM_NULL, WPARAM(0), LPARAM(0), SMTO_ABORTIFHUNG, ANSWER_LIMIT_MS, None).0 != 0
        })
    }
}

/// The clipboard, open until this is dropped.
struct Open;

impl Open {
    /// `window` owns the clipboard if the caller empties it; without one nobody does.
    fn by(window: Option<HWND>) -> Option<Self> {
        for attempt in 1..=OPEN_ATTEMPTS {
            // SAFETY: closed when the value returned here is dropped.
            if unsafe { OpenClipboard(window) }.is_ok() {
                return Some(Self);
            }
            if attempt < OPEN_ATTEMPTS {
                wait_with_messages(None, Some(OPEN_RETRY));
            }
        }
        None
    }
}

impl Drop for Open {
    fn drop(&mut self) {
        // SAFETY: this thread opened it.
        let _ = unsafe { CloseClipboard() };
    }
}

fn empty() {
    // SAFETY: only called with the clipboard open.
    let _ = unsafe { EmptyClipboard() };
}

fn formats() -> impl Iterator<Item = u32> {
    // SAFETY: only called with the clipboard open.
    let after = |format| unsafe { EnumClipboardFormats(format) };
    std::iter::successors(Some(after(0)), move |&format| Some(after(format))).take_while(|&format| format != 0)
}

fn formats_to_save(available: &[u32]) -> Vec<u32> {
    let skip_synthesized_dib = available.contains(&CF_DIBV5);
    available
        .iter()
        .copied()
        .filter(|&format| !(skip_synthesized_dib && format == CF_DIB) && is_plain_memory(format))
        .collect()
}

/// The formats Windows documents as plain memory. Any other may hand over a bitmap, a palette or a
/// metafile, and asking the size of those can return garbage that crashes the reader.
fn is_plain_memory(format: u32) -> bool {
    matches!(format, 1 | 4..=8 | 10..=13 | 15..=17 | 0xC000..)
}

fn read(format: u32) -> Option<Vec<u8>> {
    // SAFETY: the clipboard is open and the format is plain memory, `size` bytes of it.
    unsafe {
        let memory = HGLOBAL(GetClipboardData(format).ok()?.0);
        let size = GlobalSize(memory);
        let from = GlobalLock(memory);
        if from.is_null() {
            warn!("GlobalLock returned NULL for format {format}, skipping.");
            return None;
        }
        let bytes = std::slice::from_raw_parts(from.cast::<u8>(), size).to_vec();
        let _ = GlobalUnlock(memory);
        Some(bytes)
    }
}

fn put(format: u32, bytes: &[u8]) -> Result<(), String> {
    // SAFETY: the clipboard is open; the memory is as large as `bytes` and Windows owns it once it
    // has taken it.
    unsafe {
        let memory = GlobalAlloc(GMEM_MOVEABLE, bytes.len()).map_err(|why| why.to_string())?;
        let to = GlobalLock(memory);
        if to.is_null() {
            let _ = GlobalFree(Some(memory));
            return Err("GlobalLock returned NULL; cannot write to clipboard".into());
        }
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), to.cast::<u8>(), bytes.len());
        let _ = GlobalUnlock(memory);
        SetClipboardData(format, Some(HANDLE(memory.0))).map(drop).map_err(|why| {
            let _ = GlobalFree(Some(memory));
            why.to_string()
        })
    }
}

/// A marker that can't be set is skipped: the text matters more than the marker.
fn opt_out_of_history() {
    for (name, value) in HISTORY_OPT_OUT {
        // SAFETY: the name is a constant.
        let format = unsafe { RegisterClipboardFormatW(name) };
        if format == 0 || put(format, &value.to_le_bytes()).is_err() {
            warn!("Could not mark the clipboard to stay out of history.");
        }
    }
}

fn bytes_of(units: &[u16]) -> &[u8] {
    // SAFETY: any two bytes are a valid u16 and the length matches.
    unsafe { std::slice::from_raw_parts(units.as_ptr().cast(), size_of_val(units)) }
}

/// The text on the clipboard as a promise.
///
/// Windows asks the owner's window for promised text when a program reads it, and that is the
/// receipt an ordinary paste lacks. The window belongs to the thread that makes the promise, which
/// has to let its messages through while it waits.
///
/// "Is the clipboard still ours" is asked of its owner, not of its count of changes: every copy by
/// another program changes the owner, while handing over promised text may or may not move the count.
pub(super) struct Promise {
    window: HWND,
}

struct Promised {
    text: Vec<u16>,
    receipts: Receipts,
}

thread_local!(static PROMISED: RefCell<Option<Promised>> = const { RefCell::new(None) });

impl Promise {
    pub(super) fn make(text: &str, saved: &Saved) -> Result<Self, String> {
        let promise = Self { window: message_window()? };
        let open = Open::by(Some(promise.window)).ok_or(BUSY)?;
        // Emptying it makes this window the owner.
        empty();
        // Always, whatever the setting: a clipboard manager that honours the markers does not read
        // the promise, and a read by anything but the target is a false receipt.
        opt_out_of_history();
        // Success returns the empty handle that was given, which reads as an error with nothing wrong.
        // SAFETY: the clipboard is open and owned by a window of this thread.
        let refused = unsafe {
            SetLastError(ERROR_SUCCESS);
            SetClipboardData(CF_UNICODETEXT, None).is_err_and(|error| error.code().is_err())
        };
        if refused {
            put_back(saved);
            drop(open);
            return Err("Windows refused the promised text.".into());
        }
        drop(open);
        PROMISED.set(Some(Promised { text: wide(text), receipts: Receipts::new(Instant::now()) }));
        Ok(promise)
    }

    pub(super) fn receipts(&self) -> Option<Receipts> {
        PROMISED.with_borrow(|promised| promised.as_ref().map(|promised| promised.receipts.clone()))
    }

    pub(super) fn owns_clipboard(&self) -> bool {
        // SAFETY: a plain question.
        unsafe { GetClipboardOwner() }.is_ok_and(|owner| owner == self.window)
    }
}

impl Drop for Promise {
    fn drop(&mut self) {
        // A promise nobody read is handed over inside this call.
        // SAFETY: the window belongs to this thread.
        let _ = unsafe { DestroyWindow(self.window) };
        PROMISED.take();
    }
}

fn message_window() -> Result<HWND, String> {
    static CLASS: OnceLock<()> = OnceLock::new();
    let name = w!("SkrybPaste");
    CLASS.get_or_init(|| {
        let class = WNDCLASSW {
            lpfnWndProc: Some(on_message),
            hInstance: this_module(),
            lpszClassName: name,
            ..Default::default()
        };
        // SAFETY: the class is complete; without it, making the window fails and says so.
        unsafe { RegisterClassW(&class) };
    });
    // SAFETY: a message-only window: never shown, there to own the clipboard.
    unsafe {
        CreateWindowExW(
            WINDOW_EX_STYLE(0),
            name,
            name,
            WINDOW_STYLE(0),
            0,
            0,
            0,
            0,
            Some(HWND_MESSAGE),
            None,
            Some(this_module()),
            None,
        )
    }
    .map_err(|why| format!("CreateWindowExW failed for the paste window. {why}"))
}

unsafe extern "system" fn on_message(window: HWND, message: u32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
    match message {
        // Windows has the clipboard open on the reader's behalf here.
        WM_RENDERFORMAT => PROMISED.with_borrow_mut(|promised| {
            if let Some(promised) = promised {
                promised.receipts.read_at.push(Instant::now());
                if wparam.0 as u32 == CF_UNICODETEXT {
                    hand_over(&promised.text);
                }
            }
        }),
        // Sent as the window goes with the promise unread: nobody is reading, so it is no receipt,
        // and this time the clipboard is not open.
        WM_RENDERALLFORMATS => {
            let text = PROMISED
                .with_borrow_mut(|promised| promised.as_mut().map(|promised| std::mem::take(&mut promised.text)));
            if let Some(text) = text
                && let Some(_open) = Open::by(Some(window))
                // SAFETY: a plain question.
                && unsafe { GetClipboardOwner() }.is_ok_and(|owner| owner == window)
            {
                hand_over(&text);
            }
        }
        WM_DESTROYCLIPBOARD => PROMISED.with_borrow_mut(|promised| {
            if let Some(promised) = promised {
                promised.receipts.ownership_lost = true;
            }
        }),
        // SAFETY: passes on exactly what came in.
        _ => return unsafe { DefWindowProcW(window, message, wparam, lparam) },
    }
    LRESULT(0)
}

fn hand_over(text: &[u16]) {
    if let Err(why) = put(CF_UNICODETEXT, bytes_of(text)) {
        warn!("reliable paste: handing the text over failed ({why})");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats_to_save_skips_synthesized_dib_next_to_dibv5_and_non_hglobal_formats() {
        // CF_BITMAP (2) is non-HGLOBAL; CF_DIB (8) is synthesized from CF_DIBV5 (17).
        assert_eq!(formats_to_save(&[2, 8, 17, 0xC010]), vec![17, 0xC010]);
        // Without CF_DIBV5, CF_DIB is kept.
        assert_eq!(formats_to_save(&[2, 8]), vec![8]);
        // Standard allowlist check.
        assert_eq!(formats_to_save(&[1, 3, 9, 13, 14, 15, 0x0200, 0xC000]), vec![1, 13, 15, 0xC000]);
    }

    #[test]
    fn a_program_that_never_answers_holds_nobody_up_for_longer_than_it_may() {
        let (answer, answered) = std::sync::mpsc::channel::<bool>();
        let asked_at = Instant::now();
        assert!(elsewhere(Duration::from_millis(20), move || answered.recv()).is_err());
        assert!(asked_at.elapsed() < Duration::from_secs(5));
        drop(answer);
        assert_eq!(elsewhere(LONGEST_WAIT, || 7), Ok(7));
    }
}
