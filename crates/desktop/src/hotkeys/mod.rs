//! Global shortcuts, through low-level keyboard and mouse hooks.

mod copilot;
mod hook;
mod hook_watch;
pub mod keys;
mod matcher;
mod raw_keyboard;

pub use copilot::copilot_key_acts_as_right_ctrl;
pub use hook::{Hotkeys, KeySeen, Listening, OnKeySeen};
pub(crate) use matcher::vks;
pub use matcher::{HotkeyEvent, Oddity};
