//! What the pill and the notice ask of the window they are drawn in. All in the design's
//! pixels, except the pictures.

use std::sync::Arc;

use crate::glass::{Backdrop, Frost};
use crate::shape::{Origin, WorkArea};

pub trait Surface {
    /// Screen pixels to each of the design's, on the screen it last came up on.
    fn scale(&self) -> f64;
    /// The work area of the screen of the app in front, whose scaling the window takes on.
    fn work_area(&mut self) -> Option<WorkArea>;
    /// Make what `show_at` needs, for the screen of the app in front.
    fn get_ready(&mut self) {}
    /// Counts from the next `show_at`; a window showing is hidden first.
    fn resize(&mut self, width: i32, height: i32);
    fn show_at(&mut self, origin: Origin);
    fn move_to(&mut self, origin: Origin);
    /// Whether Windows took the picture; it can refuse one while a screen changes.
    fn push(&mut self, pixels: &[u8]) -> bool;
    fn hide(&mut self);
    /// The pointer, against the window's corner.
    fn cursor(&self) -> Option<(i32, i32)>;
    fn set_hand_cursor(&mut self, hand: bool);
    /// Whether the primary mouse button is held, wherever the pointer is.
    fn is_button_held(&self) -> bool;
    /// Keep a frosted copy of what is behind the window while it shows; false when Windows can't.
    fn follow_backdrop(&mut self, frost: Option<Frost>) -> bool;
    fn backdrop(&self) -> Option<Arc<Backdrop>>;
}
