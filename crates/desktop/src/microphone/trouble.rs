//! What keeps a microphone from being heard, as Windows sees it, and the words for it.

use std::fmt;

use log::warn;
use windows::Win32::Media::Audio::Endpoints::IAudioEndpointVolume;
use windows::Win32::Media::Audio::{AUDCLNT_E_DEVICE_IN_USE, AUDCLNT_E_UNSUPPORTED_FORMAT};
use windows::Win32::System::Com::CLSCTX_ALL;
use windows::Win32::System::Registry::{HKEY_CURRENT_USER, HKEY_LOCAL_MACHINE};
use windows::core::Result;

use super::devices::{endpoint_of, enumerator, has_none, open_endpoint};
use crate::win::registry_text;

pub const BLOCKED_BY_WINDOWS: &str = "Windows is blocking the microphone for Skryb.";
/// Pages of Windows' settings.
pub const PRIVACY_PAGE: &str = "privacy-microphone";
pub const SOUND_PAGE: &str = "sound";

const PRIVACY_SWITCHES: &str =
    r"Software\Microsoft\Windows\CurrentVersion\CapabilityAccessManager\ConsentStore\microphone";

/// A microphone that can't be used; `message` is what the user is told.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MicrophoneError {
    pub message: &'static str,
    /// The page of Windows' settings that helps, if one does.
    pub settings: Option<&'static str>,
}

impl MicrophoneError {
    pub(crate) const fn new(message: &'static str) -> Self {
        Self { message, settings: None }
    }
}

impl fmt::Display for MicrophoneError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.message)
    }
}

impl std::error::Error for MicrophoneError {}

/// What to tell the user about a microphone that wouldn't open; Windows' own words go to the log.
pub(crate) fn microphone_error(error: &windows::core::Error) -> MicrophoneError {
    warn!("A microphone would not open: {error}");
    explain(error, is_blocked_by_windows(), has_none())
}

fn explain(error: &windows::core::Error, blocked: bool, none: bool) -> MicrophoneError {
    if blocked {
        return MicrophoneError { message: BLOCKED_BY_WINDOWS, settings: Some(PRIVACY_PAGE) };
    }
    if none {
        return MicrophoneError::new("No microphone found.");
    }
    match error.code() {
        AUDCLNT_E_DEVICE_IN_USE => MicrophoneError::new("Another app is using the microphone."),
        AUDCLNT_E_UNSUPPORTED_FORMAT => MicrophoneError {
            message: "Skryb can't use this microphone's format. Set it to 48000 Hz in Windows.",
            settings: Some(SOUND_PAGE),
        },
        _ => MicrophoneError::new("Couldn't open the microphone."),
    }
}

/// Whether Windows' privacy settings keep the microphone from Skryb; Windows never asks for a desktop app.
// From handy-recorder (https://github.com/handy-computer/handy-recorder, MIT,
// Copyright (c) 2026 handy-computer; see NOTICE).
pub fn is_blocked_by_windows() -> bool {
    let for_desktop_apps = format!(r"{PRIVACY_SWITCHES}\NonPackaged");
    [
        (HKEY_LOCAL_MACHINE, PRIVACY_SWITCHES),
        (HKEY_CURRENT_USER, PRIVACY_SWITCHES),
        (HKEY_CURRENT_USER, &for_desktop_apps),
    ]
    .into_iter()
    .any(|(root, path)| registry_text(root, path, "Value").as_deref() == Some("Deny"))
}

/// Whether Windows has the microphone called `name` on mute; false when it won't say.
pub fn is_muted_in_windows(name: &str) -> bool {
    #[cfg(feature = "stand-in")]
    if super::stream::stand_in_is_muted() {
        return true;
    }
    let Some(endpoint) = endpoint_of(name) else {
        return false;
    };
    read_mute(&endpoint).unwrap_or_else(|error| {
        warn!("Asking Windows whether {name:?} is muted failed: {error}");
        false
    })
}

fn read_mute(endpoint: &str) -> Result<bool> {
    // SAFETY: plain COM calls on objects made here.
    unsafe {
        let device = open_endpoint(&enumerator()?, Some(endpoint))?;
        let volume: IAudioEndpointVolume = device.Activate(CLSCTX_ALL, None)?;
        Ok(volume.GetMute()?.as_bool())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows::Win32::Foundation::E_ACCESSDENIED;
    use windows::core::Error;

    #[test]
    fn what_windows_answers_is_put_in_plain_words() {
        for (code, words, settings) in [
            (AUDCLNT_E_DEVICE_IN_USE, "Another app is using the microphone.", None),
            (
                AUDCLNT_E_UNSUPPORTED_FORMAT,
                "Skryb can't use this microphone's format. Set it to 48000 Hz in Windows.",
                Some("sound"),
            ),
            (E_ACCESSDENIED, "Couldn't open the microphone.", None),
        ] {
            let told = explain(&Error::from(code), false, false);
            assert_eq!((told.message, told.settings), (words, settings));
        }
    }

    #[test]
    fn being_blocked_is_the_reason_whatever_the_driver_says_then_having_none() {
        let error = Error::from(AUDCLNT_E_DEVICE_IN_USE);
        let told = explain(&error, true, true);
        assert_eq!(told.message, "Windows is blocking the microphone for Skryb.");
        assert_eq!(told.settings, Some("privacy-microphone"));
        assert_eq!(explain(&error, false, true).message, "No microphone found.");
    }
}
