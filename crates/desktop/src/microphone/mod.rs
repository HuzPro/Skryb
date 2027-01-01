//! Recording the microphone, choosing it, and saying what is wrong with it.

mod capture;
pub mod devices;
mod hot_plug;
mod known;
mod meter;
pub mod resample;
#[cfg_attr(feature = "stand-in", path = "stand_in.rs")]
mod stream;
mod trouble;
mod watchdog;

pub(crate) use capture::float_mono;
pub use capture::{BLOCK_SAMPLES, Listener, Microphone, OnTrouble, Opened};
pub use hot_plug::{Choice, HotPlug, PluggedIn};
pub use meter::{LevelMeter, on_scale};
pub use trouble::{
    BLOCKED_BY_WINDOWS, MicrophoneError, PRIVACY_PAGE, SOUND_PAGE, is_blocked_by_windows, is_muted_in_windows,
};
pub use watchdog::Trouble;
