//! Where everything on the notice card goes.

use crate::draw::text::Font;
use crate::shape::{BUTTON_GAP, Circle, PADDING, PILL_SIZE};

pub const CARD_HEIGHT: f64 = PILL_SIZE.1;
pub const LINE_HEIGHT: f64 = 16.0;
pub const DOT: f64 = 7.0;
pub const DOT_GAP: f64 = 8.0;
const MAX_TEXT_WIDTH: usize = 360;
const TEXT_INSET: f64 = 18.0;
const TEXT_GAP: f64 = 14.0;
const BUTTON_PADDING: f64 = 14.0;
/// A clear pixel all round, so the border is never cut off; glass leaves room for its shadow.
const MARGIN: i32 = 1;
const GLASS_MARGIN: i32 = 6;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CardTarget {
    Button(usize),
    Close,
}

/// All in the window's own pixels at 100%.
#[derive(Clone, Debug, PartialEq)]
pub struct CardLayout {
    pub width: i32,
    pub height: i32,
    pub margin: i32,
    pub lines: Vec<String>,
    pub labels: Vec<String>,
    pub warning: bool,
    pub text_left: f64,
    /// Left, top, right, bottom.
    pub buttons: Vec<[f64; 4]>,
    pub close: Circle,
}

impl CardLayout {
    /// One line is exactly as tall as the pill; a long message wraps instead of widening.
    /// `font` is three times the size the text is shown at.
    pub fn new(font: &mut Font, message: &str, labels: Vec<String>, warning: bool, glass: bool) -> Self {
        let margin = if glass { GLASS_MARGIN } else { MARGIN };
        let lines = wrapped(font, message, MAX_TEXT_WIDTH);
        let height = (CARD_HEIGHT + (lines.len() - 1) as f64 * LINE_HEIGHT).ceil() as i32;
        let middle = f64::from(margin) + f64::from(height) / 2.0;
        let radius = (CARD_HEIGHT - 2.0 * PADDING) / 2.0;
        let mut x = f64::from(margin) + TEXT_INSET;
        if warning {
            x += DOT + DOT_GAP;
        }
        let text_left = x;
        let widest = lines.iter().map(|line| font.width(line) / 3.0).fold(0.0, f64::max);
        x += widest + TEXT_GAP;
        let mut buttons = Vec::with_capacity(labels.len());
        for label in &labels {
            let width = font.width(label) / 3.0 + 2.0 * BUTTON_PADDING;
            buttons.push([x, middle - radius, x + width, middle + radius]);
            x += width + BUTTON_GAP;
        }
        let close = Circle { x: x + radius, y: middle, radius };
        x += 2.0 * radius + PADDING;
        CardLayout {
            width: x.ceil() as i32 + margin,
            height: height + 2 * margin,
            margin,
            lines,
            labels,
            warning,
            text_left,
            buttons,
            close,
        }
    }

    pub fn target_at(&self, x: f64, y: f64) -> Option<CardTarget> {
        let inside =
            |[left, top, right, bottom]: &[f64; 4]| (*left..=*right).contains(&x) && (*top..=*bottom).contains(&y);
        self.buttons
            .iter()
            .position(inside)
            .map(CardTarget::Button)
            .or_else(|| self.close.holds(x, y).then_some(CardTarget::Close))
    }
}

/// `text` cut short with an ellipsis until it fits `width`.
pub fn fitted(font: &mut Font, text: &str, width: usize) -> String {
    let limit = (width * 3) as f64;
    if font.width(text) <= limit {
        return text.to_owned();
    }
    let mut text = text.to_owned();
    while !text.is_empty() && font.width(&format!("{text}…")) > limit {
        text.pop();
    }
    text.truncate(text.trim_end().len());
    text.push('…');
    text
}

fn wrapped(font: &mut Font, text: &str, width: usize) -> Vec<String> {
    let mut lines = Vec::new();
    let mut line = String::new();
    for word in text.split_whitespace() {
        if line.is_empty() {
            line.push_str(word);
            continue;
        }
        let candidate = format!("{line} {word}");
        if font.width(&candidate) / 3.0 > width as f64 {
            lines.push(std::mem::replace(&mut line, word.to_owned()));
        } else {
            line = candidate;
        }
    }
    lines.push(line);
    // No letter is under a pixel wide, so a line never needs more letters than pixels.
    lines
        .into_iter()
        .map(|line| {
            let start: String = line.chars().take(width).collect();
            fitted(font, &start, width)
        })
        .collect()
}
