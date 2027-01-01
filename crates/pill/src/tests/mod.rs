//! The pill and the notice against a pretend window and a clock the tests move.

use std::sync::Arc;

use crate::glass::{Backdrop, Frost};
use crate::paint::Painter;
use crate::shape::{Origin, WorkArea};
use crate::surface::Surface;

mod drawing;
mod motion;
mod notice;
mod pill;
mod shape;
mod skin;

const FRAME: f64 = 1.0 / 60.0;

fn painter() -> Painter {
    Painter::new(crate::windows_font())
}

/// Records what is asked of Windows; never shows anything.
struct FakeSurface {
    scale: f64,
    /// Of the screen in front; the window draws at it once it comes up there.
    screen_scale: f64,
    work: WorkArea,
    size: (i32, i32),
    origin: Origin,
    shown_at: Vec<Origin>,
    moved_to: Vec<Origin>,
    pictures: Vec<Vec<u8>>,
    hidden: usize,
    cursor: Option<(i32, i32)>,
    hand_cursor: bool,
    button_held: bool,
    can_follow: bool,
    followed: Vec<Option<(usize, usize)>>,
    behind: Option<Arc<Backdrop>>,
    /// How many of the next pictures Windows won't take.
    refuses: usize,
}

impl FakeSurface {
    fn new(size: (i32, i32), work: WorkArea) -> Self {
        FakeSurface {
            scale: 1.0,
            screen_scale: 1.0,
            work,
            size,
            origin: (0, 0),
            shown_at: Vec::new(),
            moved_to: Vec::new(),
            pictures: Vec::new(),
            hidden: 0,
            cursor: None,
            hand_cursor: false,
            button_held: false,
            can_follow: false,
            followed: Vec::new(),
            behind: None,
            refuses: 0,
        }
    }

    /// Blue, green, red and alpha of the newest picture at a point of the design.
    fn pixel(&self, x: i32, y: i32) -> [u8; 4] {
        let across = |value: i32| (f64::from(value) * self.scale) as usize;
        let width = (f64::from(self.size.0) * self.scale).round_ties_even() as usize;
        let at = (across(y) * width + across(x)) * 4;
        self.pictures[self.pictures.len() - 1][at..at + 4].try_into().unwrap()
    }

    /// The straight red, green and blue there.
    fn colour(&self, x: i32, y: i32) -> [u8; 3] {
        let [blue, green, red, alpha] = self.pixel(x, y).map(u32::from);
        [red, green, blue].map(|channel| ((channel * 255 + alpha / 2) / alpha) as u8)
    }
}

impl Surface for FakeSurface {
    fn scale(&self) -> f64 {
        self.scale
    }

    fn work_area(&mut self) -> Option<WorkArea> {
        self.scale = self.screen_scale;
        Some(self.work)
    }

    fn resize(&mut self, width: i32, height: i32) {
        self.size = (width, height);
    }

    fn show_at(&mut self, origin: Origin) {
        self.shown_at.push(origin);
        self.origin = origin;
    }

    fn move_to(&mut self, origin: Origin) {
        // The pointer stays put on the screen, so against the window it moves back.
        if let Some(cursor) = &mut self.cursor {
            cursor.0 -= origin.0 - self.origin.0;
            cursor.1 -= origin.1 - self.origin.1;
        }
        self.moved_to.push(origin);
        self.origin = origin;
    }

    fn push(&mut self, pixels: &[u8]) -> bool {
        let side = |side: i32| (f64::from(side) * self.scale).round_ties_even() as usize;
        assert_eq!(pixels.len(), side(self.size.0) * side(self.size.1) * 4);
        if self.refuses > 0 {
            self.refuses -= 1;
            return false;
        }
        self.pictures.push(pixels.to_vec());
        true
    }

    fn hide(&mut self) {
        self.hidden += 1;
    }

    fn cursor(&self) -> Option<(i32, i32)> {
        self.cursor
    }

    fn set_hand_cursor(&mut self, hand: bool) {
        self.hand_cursor = hand;
    }

    fn is_button_held(&self) -> bool {
        self.button_held
    }

    fn follow_backdrop(&mut self, frost: Option<Frost>) -> bool {
        self.followed.push(frost.as_ref().map(Frost::size));
        frost.is_some() && self.can_follow
    }

    fn backdrop(&self) -> Option<Arc<Backdrop>> {
        self.behind.clone()
    }
}

fn is_near(value: f64, wanted: f64, by: f64) -> bool {
    (value - wanted).abs() <= by
}

fn is_near_colour(value: [u8; 3], wanted: [u8; 3]) -> bool {
    value.iter().zip(wanted).all(|(a, b)| a.abs_diff(b) <= 2)
}
