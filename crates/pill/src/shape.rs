//! Where everything on the pill goes, and where the pill goes on the screen. All in the
//! design's pixels; a scaled screen has more of its own to each.

use std::sync::Arc;

use crate::motion::Levels;

pub const CANVAS_WIDTH: i32 = 248;
pub const CANVAS_HEIGHT: i32 = 72;
/// Room below the pill for the overshoot of its spring; it grows upwards from there.
const BOTTOM_INSET: f64 = 10.0;

pub const PILL_SIZE: (f64, f64) = (220.0, 48.0);
pub const COLLAPSED_SIZE: (f64, f64) = (44.0, 10.0);
pub const PADDING: f64 = 8.0;
pub const BUTTON_GAP: f64 = 6.0;
/// Buttons are small targets, so they answer a little past their edge.
pub const BUTTON_SLACK: f64 = 2.0;

const BOTTOM_MARGIN: i32 = 26;
/// Forgives the last bit of a division before it is floored back to a whole pixel.
const PIXEL_SLACK: f64 = 1e-6;

/// Left, top, right, bottom.
pub type Edges = [f64; 4];
pub type WorkArea = [i32; 4];
pub type Origin = (i32, i32);

/// Where the pill sits, as how far along its travel it is across and down the work area.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PillPosition {
    pub across: f64,
    pub down: f64,
}

/// Centred, and as low as it goes.
impl Default for PillPosition {
    fn default() -> Self {
        PillPosition { across: 0.5, down: 1.0 }
    }
}

impl PillPosition {
    /// Where a window at `origin` sits in `work`; off the edge is the edge.
    pub fn of(origin: Origin, work: WorkArea) -> PillPosition {
        let share = |offset: i32, travel: i32, middle: f64| {
            if travel <= 0 { middle } else { (f64::from(offset) / f64::from(travel)).clamp(0.0, 1.0) }
        };
        let (across, down) = travel(work);
        let usual = PillPosition::default();
        PillPosition {
            across: share(origin.0 - work[0], across, usual.across),
            down: share(origin.1 - work[1], down, usual.down),
        }
    }

    /// The window's top left corner inside `work`.
    pub fn origin(self, work: WorkArea) -> Origin {
        let along = |share: f64, travel: i32| (share.clamp(0.0, 1.0) * f64::from(travel) + PIXEL_SLACK).floor() as i32;
        let (across, down) = travel(work);
        (work[0] + along(self.across, across), work[1] + along(self.down, down))
    }
}

fn travel([left, top, right, bottom]: WorkArea) -> (i32, i32) {
    ((right - left - CANVAS_WIDTH).max(0), (bottom - top - CANVAS_HEIGHT - BOTTOM_MARGIN).max(0))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Recording,
    Transcribing,
    Closed,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Button {
    Cancel,
    Pause,
    Finish,
}

impl Button {
    pub const ALL: [Button; 3] = [Button::Cancel, Button::Pause, Button::Finish];
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Label {
    Transcribing,
    /// The text waits for the first model.
    LoadingModel,
}

impl Label {
    pub fn words(self) -> &'static str {
        match self {
            Label::Transcribing => "Transcribing",
            Label::LoadingModel => "Loading the model",
        }
    }
}

/// One picture of the pill.
#[derive(Clone, Debug, PartialEq)]
pub struct Frame {
    pub width: f64,
    pub height: f64,
    pub opacity: f64,
    /// How much of the buttons and of the label to draw, 0 to 1.
    pub controls: f64,
    pub label: f64,
    pub words: Label,
    /// No bars at all without them.
    pub levels: Option<Levels>,
    pub scroll: f64,
    pub paused: bool,
    /// Where the band is across the pill, 0 to 1.
    pub shimmer: Option<f64>,
    pub hovered: Option<Button>,
    /// Named in the warning colour in place of the bars while it gives no sound.
    pub silent_microphone: Option<Arc<str>>,
    /// Whole seconds before the recording limit, beside the bars.
    pub countdown: Option<u32>,
}

impl Frame {
    /// The recording pill at rest, without bars.
    pub fn recording() -> Frame {
        Frame {
            width: PILL_SIZE.0,
            height: PILL_SIZE.1,
            opacity: 1.0,
            controls: 1.0,
            label: 0.0,
            words: Label::Transcribing,
            levels: None,
            scroll: 0.0,
            paused: false,
            shimmer: None,
            hovered: None,
            silent_microphone: None,
            countdown: None,
        }
    }

    /// The transcribing pill at rest, without its band.
    pub fn transcribing(words: Label) -> Frame {
        Frame { controls: 0.0, label: 1.0, words, ..Frame::recording() }
    }

    fn is_full_size(&self) -> bool {
        (self.width - PILL_SIZE.0).abs() < 0.05 && (self.height - PILL_SIZE.1).abs() < 0.05 && self.opacity > 0.999
    }

    /// Only its bars still change.
    pub fn is_settled_recording(&self) -> bool {
        self.is_full_size() && self.controls > 0.999 && self.label < 0.001 && self.silent_microphone.is_none()
    }

    /// Only its band still moves.
    pub fn is_settled_label(&self) -> bool {
        self.is_full_size() && self.controls < 0.001 && self.label > 0.999
    }

    /// The button at `x`, `y`, once the buttons are all but there.
    pub fn button_at(&self, x: f64, y: f64) -> Option<Button> {
        if self.controls < 0.9 {
            return None;
        }
        let circles = Circles::of(self);
        Button::ALL.into_iter().find(|&button| circles.of_button(button).holds(x, y))
    }
}

pub fn pill_box(width: f64, height: f64) -> Edges {
    let left = (f64::from(CANVAS_WIDTH) - width) / 2.0;
    let bottom = f64::from(CANVAS_HEIGHT) - BOTTOM_INSET;
    [left, bottom - height, left + width, bottom]
}

/// Whole seconds left, rounded up so the last one reads 0:01.
pub fn whole_seconds_left(seconds: f64) -> u32 {
    if seconds.is_finite() { seconds.ceil().max(0.0) as u32 } else { 0 }
}

pub fn countdown_text(seconds: u32) -> String {
    format!("{}:{:02}", seconds / 60, seconds % 60)
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Circle {
    pub x: f64,
    pub y: f64,
    pub radius: f64,
}

impl Circle {
    pub fn holds(&self, x: f64, y: f64) -> bool {
        (x - self.x).hypot(y - self.y) <= self.radius + BUTTON_SLACK
    }

    pub fn edges(&self) -> Edges {
        [self.x - self.radius, self.y - self.radius, self.x + self.radius, self.y + self.radius]
    }
}

/// The three buttons of one frame.
#[derive(Clone, Copy, Debug)]
pub struct Circles {
    pub cancel: Circle,
    pub pause: Circle,
    pub finish: Circle,
}

impl Circles {
    pub fn of(frame: &Frame) -> Circles {
        let [left, top, right, bottom] = pill_box(frame.width, frame.height);
        let radius = ((frame.height - 2.0 * PADDING) / 2.0).max(0.0);
        let y = (top + bottom) / 2.0;
        let finish = right - PADDING - radius;
        let at = |x| Circle { x, y, radius };
        Circles {
            cancel: at(left + PADDING + radius),
            pause: at(finish - 2.0 * radius - BUTTON_GAP),
            finish: at(finish),
        }
    }

    pub fn of_button(&self, button: Button) -> Circle {
        match button {
            Button::Cancel => self.cancel,
            Button::Pause => self.pause,
            Button::Finish => self.finish,
        }
    }
}

/// A size in the design's pixels as whole pixels of a screen with `scale` to each.
pub fn scaled_size(width: i32, height: i32, scale: f64) -> (usize, usize) {
    let scaled = |side: i32| (f64::from(side) * scale).round_ties_even() as usize;
    (scaled(width), scaled(height))
}
