//! Keeps Windows from slowing Skryb down or putting the PC to sleep.

use std::sync::{Mutex, PoisonError};

use log::warn;
use windows::Win32::Foundation::{CloseHandle, HANDLE};
use windows::Win32::System::Power::{
    PowerClearRequest, PowerCreateRequest, PowerRequestDisplayRequired, PowerRequestSystemRequired, PowerSetRequest,
};
use windows::Win32::System::SystemServices::POWER_REQUEST_CONTEXT_VERSION;
use windows::Win32::System::Threading::{
    GetCurrentProcess, POWER_REQUEST_CONTEXT_SIMPLE_STRING, PROCESS_POWER_THROTTLING_CURRENT_VERSION,
    PROCESS_POWER_THROTTLING_EXECUTION_SPEED, PROCESS_POWER_THROTTLING_STATE, ProcessPowerThrottling, REASON_CONTEXT,
    REASON_CONTEXT_0, SetProcessInformation,
};
use windows::core::PWSTR;

use crate::win::wide;

/// Dictation always lands in another app, so Windows counts Skryb as background work: on battery that
/// means the efficiency cores at a low clock. Claiming control of the throttling and leaving it off
/// keeps full speed.
pub fn stay_at_full_speed() -> windows::core::Result<()> {
    let wanted = PROCESS_POWER_THROTTLING_STATE {
        Version: PROCESS_POWER_THROTTLING_CURRENT_VERSION,
        ControlMask: PROCESS_POWER_THROTTLING_EXECUTION_SPEED,
        StateMask: 0,
    };
    // SAFETY: the size given is that of `wanted`.
    unsafe {
        SetProcessInformation(
            GetCurrentProcess(),
            ProcessPowerThrottling,
            (&raw const wanted).cast(),
            size_of_val(&wanted) as u32,
        )
    }
}

/// A reason to keep the PC awake (and optionally its screen on), held or not, from any thread.
///
/// Windows counts only the mouse and keyboard as someone being there, so it would lock the screen in
/// the middle of a long dictation or sleep during a meeting. `powercfg /requests` lists what is held.
pub struct StayAwake {
    reason: String,
    keep_display: bool,
    state: Mutex<State>,
}

#[derive(Default)]
struct State {
    request: Option<Request>,
    is_held: bool,
}

struct Request(HANDLE);

// SAFETY: kernel handles may be used from any thread.
unsafe impl Send for Request {}

impl StayAwake {
    /// Keeps both the system awake and the display on (`reason` is shown by Windows).
    pub fn new(reason: &str) -> Self {
        Self { reason: reason.into(), keep_display: true, state: Mutex::default() }
    }

    /// Keeps only the system awake (`PowerRequestSystemRequired` without `PowerRequestDisplayRequired`),
    /// allowing the screen to turn off during a meeting while audio recording continues.
    pub fn system_only(reason: &str) -> Self {
        Self { reason: reason.into(), keep_display: false, state: Mutex::default() }
    }

    /// True when this guard also holds `PowerRequestDisplayRequired`.
    pub fn keeps_display_on(&self) -> bool {
        self.keep_display
    }

    pub fn hold(&self, wanted: bool) {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        if wanted == state.is_held {
            return;
        }
        state.is_held = wanted;
        if state.request.is_none() {
            state.request = Request::new(&self.reason);
        }
        let is_done = state.request.as_ref().is_some_and(|request| request.hold(wanted, self.keep_display));
        if !is_done {
            warn!("Windows refused to {} awake.", if wanted { "stay" } else { "stop staying" });
        }
    }
}

impl Request {
    fn new(reason: &str) -> Option<Self> {
        let mut reason = wide(reason);
        let context = REASON_CONTEXT {
            Version: POWER_REQUEST_CONTEXT_VERSION,
            Flags: POWER_REQUEST_CONTEXT_SIMPLE_STRING,
            Reason: REASON_CONTEXT_0 { SimpleReasonString: PWSTR(reason.as_mut_ptr()) },
        };
        // SAFETY: Windows copies the text during the call.
        unsafe { PowerCreateRequest(&context) }.ok().map(Self)
    }

    fn hold(&self, wanted: bool, keep_display: bool) -> bool {
        let kinds: &[_] = if keep_display {
            &[PowerRequestSystemRequired, PowerRequestDisplayRequired]
        } else {
            &[PowerRequestSystemRequired]
        };
        // SAFETY: the request is open for as long as `self` lives.
        kinds.iter().fold(true, |all, &kind| unsafe {
            all & if wanted { PowerSetRequest(self.0, kind) } else { PowerClearRequest(self.0, kind) }.is_ok()
        })
    }
}

impl Drop for Request {
    fn drop(&mut self) {
        // SAFETY: closed once, here; Windows then forgets the reason.
        let _ = unsafe { CloseHandle(self.0) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn system_only_stays_awake_without_display_request() {
        let meeting = StayAwake::system_only("Skryb test meeting power request.");
        assert!(!meeting.keeps_display_on());
        meeting.hold(true);
        meeting.hold(true);
        meeting.hold(false);

        let dictation = StayAwake::new("Skryb test dictation power request.");
        assert!(dictation.keeps_display_on());
        dictation.hold(true);
        dictation.hold(false);
    }
}
