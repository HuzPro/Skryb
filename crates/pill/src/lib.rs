//! The small pill on screen while dictating, and the notice card that comes up where it was.
//!
//! [`Overlay`] runs both on a thread of their own. The modules below it are the drawing: a
//! [`shape::Frame`] or a [`card::CardLayout`] in, the pixels of its window out.

pub mod card;
mod draw;
mod font_file;
pub mod glass;
mod look;
mod motion;
mod notice;
mod overlay;
pub mod paint;
mod pill;
pub mod shape;
pub mod skin;
mod surface;
#[cfg(test)]
mod tests;
mod window;

pub use font_file::windows_font;
pub use look::{Appearance, Look};
pub use notice::Notice;
pub use overlay::{Overlay, OverlayEvent, OverlayOptions, PillPreferences};
pub use shape::PillPosition;
