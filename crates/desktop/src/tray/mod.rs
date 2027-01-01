//! The icon in the notification area and its menu.

pub mod app_icon;
mod focus;
mod icons;
mod menu;
mod place;
mod window;

use skryb_core::events::SessionChange;

pub use app_icon::{ICO_SIZES, app_icon_bytes, repaint_app_icon};
pub use menu::{Choice, MenuContent};
pub use place::keep_shown;
pub use window::{Elapsed, Tray, TrayHandle};

/// What the user did with the icon, or what Windows told its window.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TrayEvent {
    /// The icon was clicked, or "Settings" picked.
    Open,
    History,
    /// Comes once the app the user was in has the focus again.
    PasteLast,
    CopyLast,
    Update,
    ToggleMeeting,
    Meetings,
    /// The name of the microphone picked, empty for the Windows default.
    Microphone(String),
    /// Something picked in one of [`MenuContent::choices`].
    Chosen {
        title: String,
        value: String,
    },
    Quit,
    /// Windows shuts down, or an installer wants the app's files. Windows may end the app as soon as this returns.
    SessionEnds,
    /// Some device was plugged in or out.
    DevicesChanged,
    SessionChanged(SessionChange),
}
