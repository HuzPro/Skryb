//! Turns a frame of the pill, or a notice card, into the pixels of its window: premultiplied
//! BGRA, drawn three times as large and shrunk to the screen's scaling.

use std::sync::Arc;

use skrifa::FontRef;

use crate::card::{self, CARD_HEIGHT, CardLayout, CardTarget, DOT, DOT_GAP, LINE_HEIGHT};
use crate::draw::layer::{Bounds, Layer, Rgba};
use crate::draw::resample::{Resampler, SourceBox, whole};
use crate::draw::shapes::{self, Outline, ellipse, rounded_rectangle};
use crate::draw::text::{Anchor, Font};
use crate::glass::{self, Backdrop, BodyPlace, Frost};
use crate::motion::SLICES;
use crate::shape::{
    Button, CANVAS_HEIGHT, CANVAS_WIDTH, Circle, Circles, Edges, Frame, Label, PADDING, PILL_SIZE, countdown_text,
    pill_box, scaled_size,
};
use crate::skin::{PillSkin, Rgb};

const SUPERSAMPLE: i32 = 3;
const TIMES: f64 = SUPERSAMPLE as f64;
const CANVAS: (i32, i32) = (CANVAS_WIDTH * SUPERSAMPLE, CANVAS_HEIGHT * SUPERSAMPLE);

const LABEL_SIZE: i32 = 12;
const SMALL_SIZE: i32 = 11;
const GLYPH_WIDTH: i32 = 7;

const WAVE_MARGIN: f64 = 12.0;
const BAR_COUNT: usize = 11;
const BAR_WIDTH: f64 = 3.0;
const BAR_GAP: f64 = 4.0;
const BAR_MIN_HEIGHT: f64 = 3.0;
const COUNTDOWN_GAP: f64 = 6.0;
const COUNTDOWN_BAR_COUNT: usize = 7;

const SILENCE_TEXT: &str = "No sound from";
const SILENCE_LINE_OFFSET: f64 = 7.0;
const TEXT_MARGIN: f64 = 6.0;

const SHIMMER_WIDTH: f64 = 130.0;
const SHIMMER_STRENGTH: f64 = 0.6;

const KEPT_STILLS: usize = 4;

/// The pill at rest is drawn once and kept; then only its bars or its band are drawn.
pub struct Painter {
    label_font: Font,
    small_font: Font,
    layer: Layer<Rgba>,
    part: Layer<Rgba>,
    resampler: Resampler,
    glass_body: Option<(BodyPlace, PillSkin, Layer<Rgba>)>,
    coverage: Option<(BodyPlace, (usize, usize), Vec<f32>)>,
    stills: Vec<(StillKey, StillPill)>,
    labels: Vec<(Label, f64, PillSkin, Vec<u8>)>,
    silence: Option<SilenceNotice>,
    bars: Vec<u8>,
}

#[derive(Clone, Copy, PartialEq)]
struct StillKey {
    hovered: Option<Button>,
    paused: bool,
    countdown: Option<u32>,
    scale: f64,
    skin: PillSkin,
}

struct StillPill {
    pixels: Vec<u8>,
    /// The body under the bars and a margin around them, three times as large.
    behind_bars: Layer<Rgba>,
    /// Where that sits, in the design's pixels.
    corner: (i32, i32),
    source: SourceBox,
    screen: Bounds,
}

struct SilenceNotice {
    microphone: Arc<str>,
    width: usize,
    lines: [String; 2],
}

impl Painter {
    /// Without a font it draws everything but the words.
    pub fn new(font: Option<FontRef<'static>>) -> Painter {
        Painter {
            label_font: Font::new(font.clone(), LABEL_SIZE * SUPERSAMPLE),
            small_font: Font::new(font, SMALL_SIZE * SUPERSAMPLE),
            layer: Layer::new(0, 0),
            part: Layer::new(0, 0),
            resampler: Resampler::default(),
            glass_body: None,
            coverage: None,
            stills: Vec::new(),
            labels: Vec::new(),
            silence: None,
            bars: Vec::new(),
        }
    }

    /// Let go of every picture kept for the next frame.
    pub fn forget(&mut self) {
        self.layer = Layer::new(0, 0);
        self.part = Layer::new(0, 0);
        self.resampler = Resampler::default();
        self.glass_body = None;
        self.coverage = None;
        self.stills = Vec::new();
        self.labels = Vec::new();
        self.bars = Vec::new();
    }

    /// `frame` as the pill's window shows it, over `behind` where it is glass.
    pub fn pill(&mut self, frame: &Frame, scale: f64, skin: &PillSkin, behind: Option<&Backdrop>, out: &mut Vec<u8>) {
        if frame.is_settled_label() {
            self.settled_label(frame.words, scale, skin, out);
        } else if frame.is_settled_recording() {
            self.settled_recording(frame, scale, skin, out);
        } else {
            self.whole_pill(frame, scale, skin, out);
        }
        let size = scaled_size(CANVAS_WIDTH, CANVAS_HEIGHT, scale);
        if let Some(behind) = behind.filter(|behind| behind.size == size) {
            let place = BodyPlace::new(CANVAS, body_edges(frame), body_radius(frame.height, skin));
            glass::glaze(out, behind, self.coverage_of(place, size), frame.opacity);
        }
        if let Some(position) = frame.shimmer.filter(|_| frame.label > 0.0) {
            shimmer(out, size.0, frame, position, skin);
        }
    }

    /// Every part of `frame` drawn afresh.
    pub fn whole_pill(&mut self, frame: &Frame, scale: f64, skin: &PillSkin, out: &mut Vec<u8>) {
        self.layer.reset(CANVAS.0, CANVAS.1);
        if frame.opacity > 0.004 && frame.width > 1.0 && frame.height > 1.0 {
            self.draw_pill(frame, skin);
        }
        let size = scaled_size(CANVAS_WIDTH, CANVAS_HEIGHT, scale);
        self.resampler.window_pixels(&self.layer, whole(&self.layer), size, out);
    }

    fn settled_label(&mut self, words: Label, scale: f64, skin: &PillSkin, out: &mut Vec<u8>) {
        let kept = |label: &&(Label, f64, PillSkin, Vec<u8>)| (label.0, label.1, &label.2) == (words, scale, skin);
        if let Some(label) = self.labels.iter().find(kept) {
            out.clone_from(&label.3);
            return;
        }
        self.whole_pill(&Frame::transcribing(words), scale, skin, out);
        self.labels.push((words, scale, *skin, out.clone()));
    }

    fn settled_recording(&mut self, frame: &Frame, scale: f64, skin: &PillSkin, out: &mut Vec<u8>) {
        let key =
            StillKey { hovered: frame.hovered, paused: frame.paused, countdown: frame.countdown, scale, skin: *skin };
        let index = match self.stills.iter().position(|(kept, _)| *kept == key) {
            Some(index) => index,
            None => {
                if self.stills.len() == KEPT_STILLS {
                    self.stills.remove(0);
                }
                let still = self.still_pill(key);
                self.stills.push((key, still));
                self.stills.len() - 1
            }
        };

        let still = &self.stills[index].1;
        out.clone_from(&still.pixels);
        let corner = still.corner;
        self.part.reset(still.behind_bars.width(), still.behind_bars.height());
        if let Some(row) = BarRow::of(frame, countdown_width(&mut self.label_font, frame.countdown)) {
            row.draw(&mut self.part, frame, corner, skin.wave);
        }
        self.layer.copy_from(&still.behind_bars);
        self.layer.composite(&self.part);
        let screen = still.screen;
        let (width, height) = ((screen.right - screen.left) as usize, (screen.bottom - screen.top) as usize);
        self.resampler.window_pixels(&self.layer, still.source, (width, height), &mut self.bars);
        let row_bytes = scaled_size(CANVAS_WIDTH, CANVAS_HEIGHT, scale).0 * 4;
        for (y, bars) in self.bars.chunks_exact(width * 4).enumerate() {
            let start = (screen.top as usize + y) * row_bytes + screen.left as usize * 4;
            out[start..start + width * 4].copy_from_slice(bars);
        }
    }

    fn still_pill(&mut self, key: StillKey) -> StillPill {
        let frame = Frame { hovered: key.hovered, paused: key.paused, countdown: key.countdown, ..Frame::recording() };
        let mut pixels = Vec::new();
        self.whole_pill(&frame, key.scale, &key.skin, &mut pixels);

        // Shrinking blends in up to 3 screen pixels around each one, so what the bars change,
        // and what that needs to be drawn from, each reach a little further out.
        let reach = (4.0 / key.scale).ceil() as i32 + 1;
        let circles = Circles::of(&frame);
        let (left, right) = (circles.cancel.x + circles.cancel.radius, circles.pause.x - circles.pause.radius);
        let half = tallest_bar(&frame) / 2.0;
        let middle = circles.cancel.y;
        let (x0, x1) = (left.floor() as i32 - reach, right.ceil() as i32 + reach);
        let (y0, y1) = ((middle - half).floor() as i32 - reach, (middle + half).ceil() as i32 + reach);
        let screen = Bounds {
            left: (f64::from(x0) * key.scale).floor() as i32,
            top: (f64::from(y0) * key.scale).floor() as i32,
            right: (f64::from(x1) * key.scale).ceil() as i32,
            bottom: (f64::from(y1) * key.scale).ceil() as i32,
        };
        let corner = (x0 - reach, y0 - reach);
        let behind_bars = self.layer.crop(Bounds {
            left: corner.0 * SUPERSAMPLE,
            top: corner.1 * SUPERSAMPLE,
            right: (x1 + reach) * SUPERSAMPLE,
            bottom: (y1 + reach) * SUPERSAMPLE,
        });
        let size = scaled_size(CANVAS_WIDTH, CANVAS_HEIGHT, key.scale);
        let across = f64::from(CANVAS.0) / size.0 as f64;
        let down = f64::from(CANVAS.1) / size.1 as f64;
        let from = |edge: i32, per_pixel: f64, corner: i32| {
            (f64::from(edge) * per_pixel - f64::from(corner * SUPERSAMPLE)) as f32
        };
        StillPill {
            pixels,
            behind_bars,
            corner,
            source: [
                from(screen.left, across, corner.0),
                from(screen.top, down, corner.1),
                from(screen.right, across, corner.0),
                from(screen.bottom, down, corner.1),
            ],
            screen,
        }
    }

    fn draw_pill(&mut self, frame: &Frame, skin: &PillSkin) {
        let edges = body_edges(frame);
        self.draw_body(CANVAS, edges, body_radius(frame.height, skin), skin);
        // The shapes replace the pixels under them, so each fading part is drawn on its own
        // layer and blended in. The label waits for the buttons to be mostly gone.
        let label = frame.label * (1.0 - 2.0 * frame.controls).max(0.0);
        if label > 0.0 {
            self.part.reset(CANVAS.0, CANVAS.1);
            let [left, top, right, bottom] = edges;
            self.label_font.draw(
                &mut self.part,
                frame.words.words(),
                (left + right) / 2.0,
                (top + bottom) / 2.0,
                Anchor::Middle,
                solid(skin.label),
            );
            self.part.fade(label);
            self.layer.composite(&self.part);
        }
        if frame.controls > 0.0 {
            self.part.reset(CANVAS.0, CANVAS.1);
            self.draw_controls(frame, skin);
            self.part.fade(frame.controls);
            self.layer.composite(&self.part);
        }
        self.layer.fade(frame.opacity);
    }

    /// The bare body, alone on `self.layer`.
    fn draw_body(&mut self, size: (i32, i32), edges: Edges, radius: f64, skin: &PillSkin) {
        if skin.glass {
            let place = BodyPlace::new(size, edges, radius);
            let body = match self.glass_body.take() {
                Some(kept) if kept.0 == place && kept.1 == *skin => kept.2,
                _ => glass::draw_body(place, SUPERSAMPLE, skin),
            };
            self.layer.copy_from(&body);
            self.glass_body = Some((place, *skin, body));
            return;
        }
        self.layer.reset(size.0, size.1);
        let [red, green, blue] = skin.fill;
        // A clear border would cut a ring out of the fill.
        let outline = (skin.border[3] != 0)
            .then_some(Outline { ink: skin.border, width: SUPERSAMPLE * if skin.contrast { 2 } else { 1 } });
        rounded_rectangle(&mut self.layer, edges, radius, [red, green, blue, skin.fill_alpha], outline);
    }

    fn draw_controls(&mut self, frame: &Frame, skin: &PillSkin) {
        let circles = Circles::of(frame);
        for button in Button::ALL {
            let circle = circles.of_button(button);
            draw_button(&mut self.part, button, circle, frame.hovered == Some(button), frame.paused, skin);
        }
        if let Some(microphone) = &frame.silent_microphone {
            self.draw_silence(&circles, microphone, skin.warning);
            return;
        }
        let countdown = countdown_width(&mut self.label_font, frame.countdown);
        if let Some(seconds) = frame.countdown {
            self.label_font.draw(
                &mut self.part,
                &countdown_text(seconds),
                wave_start(&circles) * TIMES,
                circles.cancel.y * TIMES,
                Anchor::Left,
                solid(skin.warning),
            );
        }
        if let Some(row) = BarRow::of(frame, countdown) {
            row.draw(&mut self.part, frame, (0, 0), skin.wave);
        }
    }

    fn draw_silence(&mut self, circles: &Circles, microphone: &Arc<str>, colour: Rgb) {
        let start = circles.cancel.x + circles.cancel.radius + TEXT_MARGIN;
        let end = circles.pause.x - circles.pause.radius - TEXT_MARGIN;
        let width = (end - start).max(0.0) as usize;
        let fits = |notice: &SilenceNotice| notice.width == width && notice.microphone == *microphone;
        let notice = match self.silence.take() {
            Some(notice) if fits(&notice) => notice,
            _ => SilenceNotice {
                microphone: microphone.clone(),
                width,
                lines: [SILENCE_TEXT, microphone].map(|line| card::fitted(&mut self.small_font, line, width)),
            },
        };
        let offsets = [-SILENCE_LINE_OFFSET, SILENCE_LINE_OFFSET];
        for (line, offset) in notice.lines.iter().zip(offsets) {
            self.small_font.draw(
                &mut self.part,
                line,
                (start + end) / 2.0 * TIMES,
                (circles.cancel.y + offset) * TIMES,
                Anchor::Middle,
                solid(colour),
            );
        }
        self.silence = Some(notice);
    }

    fn coverage_of(&mut self, place: BodyPlace, size: (usize, usize)) -> &[f32] {
        let coverage = match self.coverage.take() {
            Some(kept) if (kept.0, kept.1) == (place, size) => kept.2,
            _ => glass::coverage(place, size),
        };
        &self.coverage.insert((place, size, coverage)).2
    }

    pub fn card_layout(&mut self, message: &str, labels: Vec<String>, warning: bool, glass: bool) -> CardLayout {
        CardLayout::new(&mut self.label_font, message, labels, warning, glass)
    }

    /// The notice card with the part under the pointer lit, without what is behind it.
    pub fn card(
        &mut self,
        layout: &CardLayout,
        hovered: Option<CardTarget>,
        scale: f64,
        skin: &PillSkin,
        out: &mut Vec<u8>,
    ) {
        let size = (layout.width * SUPERSAMPLE, layout.height * SUPERSAMPLE);
        self.draw_body(size, card_edges(layout), body_radius(CARD_HEIGHT, skin), skin);
        let middle = f64::from(layout.height) / 2.0;
        if layout.warning {
            let left = layout.text_left - DOT_GAP - DOT;
            let dot = [left, middle - DOT / 2.0, left + DOT, middle + DOT / 2.0];
            ellipse(&mut self.layer, dot.map(|edge| edge * TIMES), solid(skin.warning), None);
        }
        let first = middle - (layout.lines.len() - 1) as f64 * LINE_HEIGHT / 2.0;
        for (index, line) in layout.lines.iter().enumerate() {
            self.label_font.draw(
                &mut self.layer,
                line,
                layout.text_left * TIMES,
                (first + index as f64 * LINE_HEIGHT) * TIMES,
                Anchor::Left,
                solid(skin.label),
            );
        }
        for (index, (edges, label)) in layout.buttons.iter().zip(&layout.labels).enumerate() {
            let lit = hovered == Some(CardTarget::Button(index));
            let (fill, text) = match (index, lit) {
                (0, false) => (skin.finish, skin.finish_glyph),
                (0, true) => (skin.finish_hover, skin.finish_glyph),
                (_, false) => (skin.button, skin.label),
                (_, true) => (skin.button_hover, skin.label),
            };
            let edges = edges.map(|edge| edge * TIMES);
            let [left, top, right, bottom] = edges;
            rounded_rectangle(
                &mut self.layer,
                edges,
                (bottom - top) / 2.0 * skin.roundness,
                solid(fill),
                button_outline(skin, lit),
            );
            self.label_font.draw(
                &mut self.layer,
                label,
                (left + right) / 2.0,
                (top + bottom) / 2.0,
                Anchor::Middle,
                solid(text),
            );
        }
        draw_button(&mut self.layer, Button::Cancel, layout.close, hovered == Some(CardTarget::Close), false, skin);
        let size = scaled_size(layout.width, layout.height, scale);
        self.resampler.window_pixels(&self.layer, whole(&self.layer), size, out);
    }

    /// Put a rendered card over what is behind it.
    pub fn glaze_card(
        &mut self,
        pixels: &mut [u8],
        behind: &Backdrop,
        layout: &CardLayout,
        scale: f64,
        skin: &PillSkin,
    ) {
        let size = scaled_size(layout.width, layout.height, scale);
        if behind.size != size {
            return;
        }
        let place = BodyPlace::new(
            (layout.width * SUPERSAMPLE, layout.height * SUPERSAMPLE),
            card_edges(layout),
            body_radius(CARD_HEIGHT, skin),
        );
        glass::glaze(pixels, behind, self.coverage_of(place, size), 1.0);
    }
}

/// What is behind the pill's window is frosted for the pill at rest.
pub fn pill_frost(scale: f64, skin: &PillSkin) -> Frost {
    let (width, height) = PILL_SIZE;
    Frost::new(
        scaled_size(CANVAS_WIDTH, CANVAS_HEIGHT, scale),
        pill_box(width, height),
        height / 2.0 * skin.roundness,
        scale,
    )
}

pub fn card_frost(layout: &CardLayout, scale: f64, skin: &PillSkin) -> Frost {
    Frost::new(
        scaled_size(layout.width, layout.height, scale),
        card_edges(layout).map(|edge| edge / TIMES),
        CARD_HEIGHT / 2.0 * skin.roundness,
        scale,
    )
}

fn solid([red, green, blue]: Rgb) -> Rgba {
    [red, green, blue, 255]
}

fn body_edges(frame: &Frame) -> Edges {
    pill_box(frame.width, frame.height).map(|edge| edge * TIMES)
}

fn body_radius(height: f64, skin: &PillSkin) -> f64 {
    height * TIMES / 2.0 * skin.roundness
}

fn card_edges(layout: &CardLayout) -> Edges {
    let margin = layout.margin;
    [margin, margin, layout.width - margin, layout.height - margin].map(|edge| f64::from(edge * SUPERSAMPLE))
}

/// Only contrast skins have a border round their buttons, and there it is what lights up.
fn button_outline(skin: &PillSkin, lit: bool) -> Option<Outline<Rgba>> {
    skin.contrast.then_some(Outline { ink: skin.border, width: SUPERSAMPLE * if lit { 2 } else { 1 } })
}

fn draw_button(layer: &mut Layer<Rgba>, button: Button, circle: Circle, lit: bool, paused: bool, skin: &PillSkin) {
    let (fill, glyph, share) = match (button, lit) {
        (Button::Finish, false) => (skin.finish, skin.finish_glyph, 0.5),
        (Button::Finish, true) => (skin.finish_hover, skin.finish_glyph, 0.5),
        (_, false) => (skin.button, skin.glyph, 0.42),
        (_, true) => (skin.button_hover, skin.glyph, 0.42),
    };
    ellipse(layer, circle.edges().map(|edge| edge * TIMES), solid(fill), button_outline(skin, lit));
    let ink = solid(glyph);
    let size = circle.radius * share;
    let at = |dx: f64, dy: f64| ((circle.x + dx) * TIMES, (circle.y + dy) * TIMES);
    match button {
        Button::Cancel => {
            shapes::lines(layer, &[at(-size, -size), at(size, size)], ink, GLYPH_WIDTH);
            shapes::lines(layer, &[at(-size, size), at(size, -size)], ink, GLYPH_WIDTH);
        }
        Button::Finish => {
            let tick = [at(-size, 0.05 * size), at(-0.3 * size, 0.7 * size), at(size, -0.65 * size)];
            shapes::curved_lines(layer, &tick, ink, GLYPH_WIDTH);
        }
        Button::Pause if paused => {
            let triangle = [at(-0.55 * size, -size), at(-0.55 * size, size), at(size, 0.0)];
            shapes::polygon(layer, &triangle, ink);
        }
        Button::Pause => {
            for dx in [-0.45 * size, 0.45 * size] {
                let (left, top) = at(dx - 0.18 * size, -0.85 * size);
                let (right, bottom) = at(dx + 0.18 * size, 0.85 * size);
                rounded_rectangle(layer, [left, top, right, bottom], 0.18 * size * TIMES, ink, None);
            }
        }
    }
}

fn tallest_bar(frame: &Frame) -> f64 {
    (frame.height - 2.0 * (PADDING + 6.0)).max(BAR_MIN_HEIGHT)
}

fn wave_start(circles: &Circles) -> f64 {
    circles.cancel.x + circles.cancel.radius + WAVE_MARGIN
}

/// How far the countdown pushes the bars over; nothing without one.
fn countdown_width(font: &mut Font, countdown: Option<u32>) -> Option<f64> {
    countdown.map(|seconds| font.width(&countdown_text(seconds)) / TIMES + COUNTDOWN_GAP)
}

/// Where the bars go. The newest enters past the right end and slides into the last slot as it
/// fills; the others keep sliding left and fade out past the first.
struct BarRow {
    first: f64,
    last: f64,
    middle: f64,
    count: usize,
}

const SLOT: f64 = BAR_WIDTH + BAR_GAP;

impl BarRow {
    fn of(frame: &Frame, countdown: Option<f64>) -> Option<BarRow> {
        let circles = Circles::of(frame);
        let start = wave_start(&circles) + countdown.unwrap_or(0.0);
        let end = circles.pause.x - circles.pause.radius - WAVE_MARGIN;
        let count = if countdown.is_some() { COUNTDOWN_BAR_COUNT } else { BAR_COUNT };
        let gaps = (count - 1) as f64;
        let span = count as f64 * BAR_WIDTH + gaps * BAR_GAP;
        if end - start < span {
            return None;
        }
        let first = (start + end - span) / 2.0;
        Some(BarRow { first, last: first + gaps * SLOT, middle: circles.cancel.y, count })
    }

    /// Onto a layer whose top left is at `corner`, in the design's pixels.
    fn draw(&self, layer: &mut Layer<Rgba>, frame: &Frame, corner: (i32, i32), colour: Rgb) {
        let Some(levels) = &frame.levels else {
            return;
        };
        let (corner_x, corner_y) = (f64::from(corner.0), f64::from(corner.1));
        let (first, last) = (self.first - corner_x, self.last - corner_x);
        let middle = self.middle - corner_y;
        let tallest = tallest_bar(frame);
        let strength = if frame.paused { 115.0 } else { 255.0 };
        let shown = (self.count + 2).min(SLICES);
        for (back, level) in levels.iter().rev().take(shown).enumerate() {
            let left = last - (back as f64 - 1.0 + frame.scroll) * SLOT;
            let fade = if left > last {
                1.0 - (left - last) / SLOT
            } else if left < first {
                1.0 - (first - left) / SLOT
            } else {
                1.0
            };
            if fade <= 0.0 {
                continue;
            }
            let level = if frame.paused { 0.0 } else { *level };
            let height = BAR_MIN_HEIGHT + (tallest - BAR_MIN_HEIGHT) * level;
            let top = middle - height / 2.0;
            let [red, green, blue] = colour;
            rounded_rectangle(
                layer,
                [left, top, left + BAR_WIDTH, top + height].map(|edge| edge * TIMES),
                BAR_WIDTH * TIMES / 2.0,
                [red, green, blue, f64::round_ties_even(strength * fade) as u8],
                None,
            );
        }
    }
}

/// A soft band at `position` across the pill. On a dark pill it only lifts the fill and on a
/// light one it only darkens it, so the words read the same throughout.
fn shimmer(pixels: &mut [u8], width: usize, frame: &Frame, position: f64, skin: &PillSkin) {
    let [left, _, right, _] = pill_box(frame.width, frame.height);
    let half = SHIMMER_WIDTH / 2.0;
    let centre = (left - half + (right - left + SHIMMER_WIDTH) * position) as f32;
    let scale = (width as f64 / f64::from(CANVAS_WIDTH)) as f32;
    let strength = (SHIMMER_STRENGTH * frame.label) as f32;
    let weights: Vec<f32> = (0..width)
        .map(|x| {
            let distance = ((x as f32 + 0.5) / scale - centre).abs() / half as f32;
            ((distance.clamp(0.0, 1.0) * std::f32::consts::PI).cos() * 0.5 + 0.5) * strength
        })
        .collect();
    let visible = |weight: &f32| *weight > 0.002;
    let (Some(first), Some(last)) = (weights.iter().position(visible), weights.iter().rposition(visible)) else {
        return;
    };
    let [red, green, blue] = skin.shimmer;
    let colour = [blue, green, red].map(f32::from);
    for row in pixels.chunks_exact_mut(width * 4) {
        let row = &mut row[first * 4..(last + 1) * 4];
        for (pixel, weight) in row.chunks_exact_mut(4).zip(&weights[first..=last]) {
            if pixel[3] == 0 {
                continue;
            }
            let alpha = f32::from(pixel[3]) / 255.0;
            for channel in 0..3 {
                let own = f32::from(pixel[channel]);
                let lit = own + (colour[channel] * alpha - own) * weight;
                let lit = if skin.light { own.min(lit) } else { own.max(lit) };
                pixel[channel] = lit.round_ties_even() as u8;
            }
        }
    }
}
