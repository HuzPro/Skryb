//! Whether Windows makes the Copilot key act as Right Ctrl.
//!
//! The keyboard sends the Copilot key as Win+Shift+F23. With this setting on, Windows releases those
//! three at once and holds Right Ctrl instead, so a shortcut hook sees Right Ctrl while the key is
//! down. The shortcut recorder blocks the key, which stops Windows swapping it, so it has to ask.

use windows::Win32::System::Registry::HKEY_CURRENT_USER;

use crate::win::registry_text;

/// Settings > Personalization > Text input > Customize Copilot key on keyboard. Microsoft documents
/// "Search" and "App"; this choice was read on a Dell XPS 13 running Windows 11 build 26300.
const KEY_PATH: &str = r"Software\Microsoft\Windows\Shell\BrandedKey";

pub fn copilot_key_acts_as_right_ctrl() -> bool {
    registry_text(HKEY_CURRENT_USER, KEY_PATH, "BrandedKeyChoiceType").as_deref() == Some("RightControl")
}
