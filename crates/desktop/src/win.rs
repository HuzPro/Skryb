//! Small Windows helpers every module shares.

use std::sync::OnceLock;
use std::time::{Duration, Instant};

use windows::Win32::Foundation::{CloseHandle, HANDLE, HINSTANCE, WAIT_OBJECT_0};
use windows::Win32::System::Com::{COINIT_MULTITHREADED, CoInitializeEx};
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::System::Registry::{HKEY, REG_VALUE_TYPE, RRF_RT_REG_DWORD, RRF_RT_REG_SZ, RegGetValueW};
use windows::Win32::System::Threading::{
    CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, CreateEventW, CreateWaitableTimerExW, INFINITE, ResetEvent, SetEvent,
    SetWaitableTimer, TIMER_ALL_ACCESS, WaitForSingleObject,
};
use windows::Win32::UI::WindowsAndMessaging::{
    DispatchMessageW, MSG, MWMO_INPUTAVAILABLE, MsgWaitForMultipleObjectsEx, PM_REMOVE, PeekMessageW, QS_ALLINPUT,
};
use windows::core::{PCWSTR, Result};

/// UTF-16 with the terminator Windows expects.
pub(crate) fn wide(text: &str) -> Vec<u16> {
    text.encode_utf16().chain([0]).collect()
}

/// The text before the first terminator.
pub(crate) fn from_wide(units: &[u16]) -> String {
    let end = units.iter().position(|&unit| unit == 0).unwrap_or(units.len());
    String::from_utf16_lossy(&units[..end])
}

/// Copies `text` into a fixed, terminated Windows buffer, never splitting a surrogate pair.
pub(crate) fn fill(buffer: &mut [u16], text: &str) {
    let mut at = 0;
    for character in text.chars() {
        if at + character.len_utf16() >= buffer.len() {
            break;
        }
        at += character.encode_utf16(&mut buffer[at..]).len();
    }
    buffer[at..].fill(0);
}

pub(crate) fn this_module() -> HINSTANCE {
    // SAFETY: asks for the running program's own handle.
    unsafe { GetModuleHandleW(None) }.map(Into::into).unwrap_or_default()
}

/// Joins this thread to the multithreaded COM apartment; harmless when it already belongs to one.
pub(crate) fn join_com() {
    thread_local!(static JOINED: OnceLock<()> = const { OnceLock::new() });
    JOINED.with(|joined| {
        joined.get_or_init(|| {
            // SAFETY: a refusal means the thread is in an apartment already, which serves as well.
            let _ = unsafe { CoInitializeEx(None, COINIT_MULTITHREADED) };
        });
    });
}

pub(crate) fn registry_text(root: HKEY, path: &str, name: &str) -> Option<String> {
    let (path, name) = (wide(path), wide(name));
    let mut buffer = [0u16; 512];
    let mut size = size_of_val(&buffer) as u32;
    // SAFETY: the buffer and its size in bytes match.
    unsafe {
        RegGetValueW(
            root,
            PCWSTR(path.as_ptr()),
            PCWSTR(name.as_ptr()),
            RRF_RT_REG_SZ,
            None,
            Some(buffer.as_mut_ptr().cast()),
            Some(&mut size),
        )
    }
    .ok()
    .ok()?;
    Some(from_wide(&buffer))
}

pub(crate) fn registry_number(root: HKEY, path: &str, name: &str) -> Option<u32> {
    let (path, name) = (wide(path), wide(name));
    let mut value = 0u32;
    let mut size = 4u32;
    let mut kind = REG_VALUE_TYPE(0);
    // SAFETY: a DWORD fits the four bytes given.
    unsafe {
        RegGetValueW(
            root,
            PCWSTR(path.as_ptr()),
            PCWSTR(name.as_ptr()),
            RRF_RT_REG_DWORD,
            Some(&mut kind),
            Some((&raw mut value).cast()),
            Some(&mut size),
        )
    }
    .ok()
    .ok()?;
    Some(value)
}

/// Waits for `signal`, or for `limit` to pass, and lets this thread's window messages through
/// meanwhile. Whether the signal came.
pub(crate) fn wait_with_messages(signal: Option<HANDLE>, limit: Option<Duration>) -> bool {
    let timer = limit.map(Timer::after);
    let expired = timer.as_ref().and_then(|timer| timer.0);
    let handles: Vec<HANDLE> = signal.into_iter().chain(expired).collect();
    // Without the precise timer the rougher one built into the wait has to do.
    let give_up_at = limit.filter(|_| expired.is_none()).map(|limit| Instant::now() + limit);
    loop {
        let left = give_up_at.map_or(INFINITE, |at| {
            at.saturating_duration_since(Instant::now()).as_millis().min(u128::from(INFINITE - 1)) as u32
        });
        // SAFETY: the handles stay open for the whole call.
        let woke = unsafe { MsgWaitForMultipleObjectsEx(Some(&handles), left, QS_ALLINPUT, MWMO_INPUTAVAILABLE) };
        match woke.0.checked_sub(WAIT_OBJECT_0.0).map(|index| index as usize) {
            Some(index) if index < handles.len() => return signal.is_some() && index == 0,
            Some(index) if index == handles.len() => dispatch_messages(),
            _ => return false,
        }
    }
}

pub(crate) fn dispatch_messages() {
    let mut message = MSG::default();
    // SAFETY: `message` is valid for each call.
    unsafe {
        while PeekMessageW(&mut message, None, 0, 0, PM_REMOVE).as_bool() {
            DispatchMessageW(&message);
        }
    }
}

/// A timer that is right to the millisecond; the ordinary ones round up to the next 16.
struct Timer(Option<HANDLE>);

impl Timer {
    fn after(duration: Duration) -> Self {
        let due = -(duration.as_nanos().div_ceil(100).min(i64::MAX as u128) as i64);
        // SAFETY: `due` is valid for the call, and the handle is closed on drop.
        let handle =
            unsafe { CreateWaitableTimerExW(None, None, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS.0) };
        let handle = handle.ok().filter(|&handle| {
            // SAFETY: as above.
            unsafe { SetWaitableTimer(handle, &due, 0, None, None, false) }.is_ok()
        });
        Self(handle)
    }
}

impl Drop for Timer {
    fn drop(&mut self) {
        if let Some(handle) = self.0 {
            // SAFETY: closed once, here.
            let _ = unsafe { CloseHandle(handle) };
        }
    }
}

/// An auto-reset event: one successful wait consumes the signal.
pub(crate) struct Event(HANDLE);

// SAFETY: kernel handles may be used from any thread.
unsafe impl Send for Event {}
unsafe impl Sync for Event {}

impl Event {
    pub(crate) fn new() -> Result<Self> {
        Self::named(None)
    }

    pub(crate) fn named(name: Option<&str>) -> Result<Self> {
        let name = name.map(wide);
        let name = name.as_ref().map_or(PCWSTR::null(), |name| PCWSTR(name.as_ptr()));
        // SAFETY: `name` outlives the call.
        unsafe { CreateEventW(None, false, false, name) }.map(Self)
    }

    pub(crate) fn handle(&self) -> HANDLE {
        self.0
    }

    pub(crate) fn set(&self) {
        // SAFETY: the handle is open for as long as `self` lives.
        let _ = unsafe { SetEvent(self.0) };
    }

    pub(crate) fn reset(&self) {
        // SAFETY: as above.
        let _ = unsafe { ResetEvent(self.0) };
    }

    /// Whether the signal came; `None` waits for as long as it takes.
    pub(crate) fn wait(&self, limit: Option<Duration>) -> bool {
        let milliseconds = limit.map_or(INFINITE, |limit| limit.as_millis().min(u128::from(INFINITE - 1)) as u32);
        // SAFETY: as above.
        unsafe { WaitForSingleObject(self.0, milliseconds) == WAIT_OBJECT_0 }
    }
}

impl Drop for Event {
    fn drop(&mut self) {
        // SAFETY: closed once, here.
        let _ = unsafe { CloseHandle(self.0) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn text_too_long_for_a_buffer_is_cut_without_splitting_an_emoji() {
        let mut buffer = [7u16; 6];
        fill(&mut buffer, "abcd🎙️");
        assert_eq!(from_wide(&buffer), "abcd");
        assert_eq!(buffer[4..], [0, 0]);
        fill(&mut buffer, "abc🎙️");
        assert_eq!(from_wide(&buffer), "abc🎙");
        fill(&mut buffer, "");
        assert_eq!(buffer, [0; 6]);
    }

    #[test]
    fn a_wait_ends_at_its_signal_or_close_after_its_limit() {
        let event = Event::new().expect("event");
        let started = Instant::now();
        assert!(!wait_with_messages(Some(event.handle()), Some(Duration::from_millis(15))));
        let waited = started.elapsed();
        assert!(waited >= Duration::from_millis(15), "{waited:?}");
        event.set();
        assert!(wait_with_messages(Some(event.handle()), None));
        assert!(!wait_with_messages(None, Some(Duration::ZERO)));
    }
}
