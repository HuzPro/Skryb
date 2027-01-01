//! One message with up to three buttons and a close cross, where the pill was. While the pill
//! is up it tucks behind it, a little faint, and pointing at it brings it out in full.

use std::sync::Arc;

use crate::card::{CardLayout, CardTarget};
use crate::glass::Backdrop;
use crate::motion::{SMOOTH, Spring};
use crate::paint::{Painter, card_frost};
use crate::pill::same;
use crate::shape::{CANVAS_WIDTH, PILL_SIZE, PillPosition, WorkArea, pill_box};
use crate::skin::PillSkin;
use crate::surface::Surface;

/// The least time between two frames, short of the 16 ms they are meant to be apart, so a
/// refresh of the display that comes a little early still counts.
const FRAME_SECONDS: f64 = 0.013;
const LONGEST_FRAME_SECONDS: f64 = 0.05;
const SHOW_SECONDS: f64 = 10.0;
const TUCKED_SECONDS: f64 = 4.0;
const AFTER_HOVER_SECONDS: f64 = 3.0;
const RAISED_LINGER_SECONDS: f64 = 1.2;
/// How often a notice that is pointed at checks it still is, should Windows not say so.
const POINTER_CHECK_SECONDS: f64 = 0.25;
/// How much of a tucked notice shows past the pill's edge. Only that strip is drawn.
const TUCKED_SHOWING: f64 = 0.25;
const TUCKED_OPACITY: f64 = 0.7;
const MAX_BUTTONS: usize = 3;
const GAP_FROM_PILL: i32 = 8;
const GONE: f64 = 0.01;

type Action = Box<dyn FnOnce() + Send>;

/// A message to put up. Its actions run on the overlay's own thread, so they hand anything that
/// takes a while to another.
pub struct Notice {
    message: String,
    buttons: Vec<(String, Action)>,
    is_warning: bool,
    extra_seconds: f64,
    on_gone: Option<Action>,
}

impl Notice {
    pub fn new(message: impl Into<String>) -> Notice {
        Notice { message: message.into(), buttons: Vec::new(), is_warning: false, extra_seconds: 0.0, on_gone: None }
    }

    /// Something went wrong: a dot in the warning colour, and it outranks an offer that waits.
    pub fn warning(mut self) -> Notice {
        self.is_warning = true;
        self
    }

    /// Another button; the first is coloured like the pill's finish button, and three fit.
    pub fn button(mut self, label: impl Into<String>, action: impl FnOnce() + Send + 'static) -> Notice {
        if self.buttons.len() < MAX_BUTTONS {
            self.buttons.push((label.into(), Box::new(action)));
        }
        self
    }

    /// Stay this much longer than the usual ten seconds.
    pub fn extra_seconds(mut self, seconds: f64) -> Notice {
        self.extra_seconds = seconds;
        self
    }

    /// Runs once the notice is away, however that went, and before a clicked button's action.
    pub fn on_gone(mut self, action: impl FnOnce() + Send + 'static) -> Notice {
        self.on_gone = Some(Box::new(action));
        self
    }
}

/// What the notice needs to know of the pill.
#[derive(Clone, Copy, Debug)]
pub struct PillPlace {
    pub is_up: bool,
    pub position: PillPosition,
}

struct Shown {
    layout: CardLayout,
    actions: Vec<Action>,
    on_gone: Option<Action>,
    skin: PillSkin,
    work: WorkArea,
    x: i32,
    y: Spring,
    top: i32,
    opacity: Spring,
    fade_at: f64,
    raised_until: f64,
    is_fading: bool,
    was_tucked: bool,
    /// At rest behind the pill, so only the strip past its edge is drawn.
    is_behind: bool,
    is_pointed_at: bool,
    hovered: Option<CardTarget>,
    pressed: Option<CardTarget>,
    clicked: Option<CardTarget>,
    pictures: Vec<(Option<CardTarget>, Vec<u8>)>,
    pushed: Option<Pushed>,
    last_tick: f64,
    is_due: bool,
}

struct Pushed {
    hovered: Option<CardTarget>,
    level: u8,
    hidden: Option<(i32, i32)>,
    behind: Option<Arc<Backdrop>>,
}

/// Where the one notice there can be is shown.
pub struct NoticeCard<S> {
    pub surface: S,
    shown: Option<Shown>,
    is_held_back: bool,
    waiting: Option<Notice>,
    pixels: Vec<u8>,
}

impl<S: Surface> NoticeCard<S> {
    pub fn new(surface: S) -> Self {
        NoticeCard { surface, shown: None, is_held_back: false, waiting: None, pixels: Vec::new() }
    }

    #[cfg(test)]
    pub fn opacity(&self) -> f64 {
        self.shown.as_ref().map_or(0.0, |shown| shown.opacity.value)
    }

    #[cfg(test)]
    pub fn layout(&self) -> &CardLayout {
        &self.shown.as_ref().expect("a notice is up").layout
    }

    pub fn is_visible(&self) -> bool {
        self.shown.is_some()
    }

    /// Put `notice` up in place of the one showing. While the PC is locked one waits for the
    /// unlock, a warning rather than an offer.
    pub fn show(
        &mut self,
        notice: Notice,
        now: f64,
        pill: PillPlace,
        skin: impl FnOnce() -> PillSkin,
        painter: &mut Painter,
    ) {
        if self.is_held_back {
            if notice.is_warning || self.waiting.is_none() {
                self.waiting = Some(notice);
            }
            return;
        }
        self.hide();
        let Some(work) = self.surface.work_area() else {
            if let Some(on_gone) = notice.on_gone {
                on_gone();
            }
            return;
        };
        let mut skin = skin();
        let (labels, actions) = notice.buttons.into_iter().unzip();
        let layout = painter.card_layout(&notice.message, labels, notice.is_warning, skin.glass);
        self.surface.resize(layout.width, layout.height);
        let frost = skin.glass.then(|| card_frost(&layout, self.surface.scale(), &skin));
        if !self.surface.follow_backdrop(frost) {
            skin = skin.without_glass();
        }
        let tucked = pill.is_up;
        let (x, top) = place(&layout, work, pill.position, tucked, false);
        let mut opacity = Spring::new(0.0, SMOOTH);
        opacity.target = resting_opacity(tucked);
        self.surface.show_at((x, top));
        self.shown = Some(Shown {
            layout,
            actions,
            on_gone: notice.on_gone,
            skin,
            work,
            x,
            y: Spring::new(top.into(), SMOOTH),
            top,
            opacity,
            fade_at: if tucked { f64::INFINITY } else { now + SHOW_SECONDS + notice.extra_seconds },
            raised_until: 0.0,
            is_fading: false,
            was_tucked: tucked,
            is_behind: tucked,
            is_pointed_at: false,
            hovered: None,
            pressed: None,
            clicked: None,
            pictures: Vec::new(),
            pushed: None,
            last_tick: now,
            is_due: true,
        });
        self.draw(pill.position, painter);
    }

    /// Until this is called with false, new notices wait; then the one kept comes up.
    pub fn hold_back(
        &mut self,
        held_back: bool,
        now: f64,
        pill: PillPlace,
        skin: impl FnOnce() -> PillSkin,
        painter: &mut Painter,
    ) {
        self.is_held_back = held_back;
        if let Some(waiting) = self.waiting.take() {
            self.show(waiting, now, pill, skin, painter);
        }
    }

    /// Put the notice away at once.
    pub fn hide(&mut self) {
        self.take_away();
    }

    fn take_away(&mut self) -> Option<Shown> {
        let mut shown = self.shown.take()?;
        self.surface.hide();
        self.pixels = Vec::new();
        if let Some(on_gone) = shown.on_gone.take() {
            on_gone();
        }
        Some(shown)
    }

    pub fn mouse_down(&mut self, x: i32, y: i32) {
        if let Some(shown) = &mut self.shown {
            shown.pressed = shown.layout.target_at(x.into(), y.into());
        }
    }

    pub fn mouse_up(&mut self, x: i32, y: i32) {
        if let Some(shown) = &mut self.shown {
            let target = shown.layout.target_at(x.into(), y.into());
            if shown.pressed.take() == target && target.is_some() {
                shown.clicked = target;
                shown.is_due = true;
            }
        }
    }

    /// Draw again if what is behind its glass has changed.
    pub fn look_behind(&mut self) {
        if let Some(shown) = self.shown.as_mut().filter(|shown| shown.skin.glass) {
            let behind = shown.pushed.as_ref().and_then(|pushed| pushed.behind.as_ref());
            shown.is_due |= !same(behind, self.surface.backdrop().as_ref());
        }
    }

    /// The pointer or the pill may have moved.
    pub fn touch(&mut self) {
        if let Some(shown) = &mut self.shown {
            shown.is_due = true;
        }
    }

    /// Whether it moves with the refreshes of the display.
    pub fn is_moving(&self) -> bool {
        self.shown.as_ref().is_some_and(|shown| {
            shown.is_due || !shown.y.is_at_rest() || !shown.opacity.is_at_rest() || shown.is_fading
        })
    }

    /// When the next `tick` is due; none until something happens to it.
    pub fn next_tick(&self) -> Option<f64> {
        let shown = self.shown.as_ref()?;
        if self.is_moving() {
            return Some(shown.last_tick + FRAME_SECONDS);
        }
        if shown.is_pointed_at {
            return Some(shown.last_tick + POINTER_CHECK_SECONDS);
        }
        let sinks_at = (shown.was_tucked && !shown.is_behind).then_some(shown.raised_until);
        let next = sinks_at.map_or(shown.fade_at, |at| at.min(shown.fade_at));
        next.is_finite().then_some(next)
    }

    pub fn tick(&mut self, now: f64, pill: PillPlace, painter: &mut Painter) {
        let Some(shown) = &mut self.shown else {
            return;
        };
        let seconds = (now - shown.last_tick).clamp(0.0, LONGEST_FRAME_SECONDS);
        shown.last_tick = now;
        shown.is_due = false;
        if let Some(clicked) = shown.clicked.take() {
            let gone = self.take_away();
            if let (Some(gone), CardTarget::Button(index)) = (gone, clicked)
                && let Some(action) = gone.actions.into_iter().nth(index)
            {
                action();
            }
            return;
        }
        shown.follow(now, pill, &mut self.surface);
        for spring in [&mut shown.y, &mut shown.opacity] {
            if shown.skin.still {
                spring.finish();
            } else {
                spring.step(seconds);
            }
        }
        if shown.is_fading && shown.opacity.value < GONE {
            self.take_away();
            return;
        }
        let top = shown.y.value.round_ties_even() as i32;
        if top != shown.top {
            shown.top = top;
            self.surface.move_to((shown.x, top));
        }
        self.draw(pill.position, painter);
    }

    fn draw(&mut self, pill: PillPosition, painter: &mut Painter) {
        let Some(shown) = &mut self.shown else {
            return;
        };
        let level = (shown.opacity.value * 255.0).round_ties_even().clamp(0.0, 255.0) as u8;
        let hidden = shown.hidden_rows(pill);
        let hovered = shown.hovered;
        let behind = self.surface.backdrop().filter(|_| shown.skin.glass);
        let is_shown = shown.pushed.as_ref().is_some_and(|pushed| {
            (pushed.hovered, pushed.level, pushed.hidden) == (hovered, level, hidden)
                && same(pushed.behind.as_ref(), behind.as_ref())
        });
        if is_shown {
            return;
        }
        let scale = self.surface.scale();
        let layout = &shown.layout;
        let picture = match shown.pictures.iter().position(|kept| kept.0 == hovered) {
            Some(index) => &shown.pictures[index].1,
            None => {
                let mut picture = Vec::new();
                painter.card(layout, hovered, scale, &shown.skin, &mut picture);
                shown.pictures.push((hovered, picture));
                &shown.pictures[shown.pictures.len() - 1].1
            }
        };
        let pixels = &mut self.pixels;
        pixels.clone_from(picture);
        if let Some(behind) = &behind {
            painter.glaze_card(pixels, behind, layout, scale, &shown.skin);
        }
        if level < 255 {
            for value in pixels.iter_mut() {
                *value = (u16::from(*value) * u16::from(level) / 255) as u8;
            }
        }
        if let Some((from, to)) = hidden {
            let (width, height) = crate::shape::scaled_size(layout.width, layout.height, scale);
            let per_row = height as f64 / f64::from(layout.height);
            let start = |row: i32| (f64::from(row) * per_row).round_ties_even() as usize * width * 4;
            let end = start(to).min(pixels.len());
            if start(from) < end {
                pixels[start(from)..end].fill(0);
            }
        }
        // One that Windows refuses is drawn again with the next tick.
        let is_taken = self.surface.push(pixels);
        shown.is_due |= !is_taken;
        shown.pushed = is_taken.then_some(Pushed { hovered, level, hidden, behind });
    }
}

impl Shown {
    fn follow(&mut self, now: f64, pill: PillPlace, surface: &mut impl Surface) {
        let tucked = pill.is_up;
        if tucked && !self.was_tucked {
            self.fade_at = self.fade_at.min(now + TUCKED_SECONDS);
        } else if !tucked && self.fade_at == f64::INFINITY {
            self.fade_at = now + SHOW_SECONDS;
        }
        self.was_tucked = tucked;
        let pointer = self.pointer(pill.position, surface.cursor());
        let hovered = pointer.flatten();
        if hovered != self.hovered {
            self.hovered = hovered;
            surface.set_hand_cursor(hovered.is_some());
        }
        // The moment it leaves counts as pointing too, as the last look may be a while ago.
        if pointer.is_some() || self.is_pointed_at {
            self.raised_until = now + RAISED_LINGER_SECONDS;
            self.fade_at = self.fade_at.max(now + AFTER_HOVER_SECONDS);
            self.is_fading = false;
        }
        self.is_pointed_at = pointer.is_some();
        let raised = tucked && now < self.raised_until;
        self.is_behind = tucked && !raised;
        let (_, top) = place(&self.layout, self.work, pill.position, tucked, raised);
        self.y.target = top.into();
        self.is_fading |= now >= self.fade_at;
        self.opacity.target = match (self.is_fading, raised) {
            (true, _) => 0.0,
            (false, true) => 1.0,
            (false, false) => resting_opacity(tucked),
        };
    }

    /// None while the pointer is off the notice, else the button under it, if any. Tucked, only
    /// the part past the pill counts.
    fn pointer(&self, pill: PillPosition, cursor: Option<(i32, i32)>) -> Option<Option<CardTarget>> {
        let (x, y) = cursor?;
        let is_on_it = (0..self.layout.width).contains(&x) && (0..self.layout.height).contains(&y);
        let is_hidden = self.hidden_rows(pill).is_some_and(|(from, to)| (from..to).contains(&y));
        (is_on_it && !is_hidden).then(|| self.layout.target_at(x.into(), y.into()))
    }

    /// The rows not drawn while it rests behind the pill: all but the strip past its edge.
    fn hidden_rows(&self, pill: PillPosition) -> Option<(i32, i32)> {
        if !self.is_behind {
            return None;
        }
        let height = self.layout.height;
        let pill_y = pill.origin(self.work).1;
        let (pill_top, pill_bottom) = pill_edges(pill_y);
        let y = self.y.value.round_ties_even() as i32;
        if y < pill_top { Some(((pill_top - y).max(0), height)) } else { Some((0, (pill_bottom - y).clamp(0, height))) }
    }
}

fn pill_edges(pill_y: i32) -> (i32, i32) {
    let [_, top, _, bottom] = pill_box(PILL_SIZE.0, PILL_SIZE.1);
    (pill_y + top as i32, pill_y + bottom as i32)
}

fn resting_opacity(tucked: bool) -> f64 {
    if tucked { TUCKED_OPACITY } else { 1.0 }
}

fn place(layout: &CardLayout, work: WorkArea, pill: PillPosition, tucked: bool, raised: bool) -> (i32, i32) {
    let [left, top, right, _] = work;
    let (pill_x, pill_y) = pill.origin(work);
    let x = pill_x + (CANVAS_WIDTH - layout.width).div_euclid(2);
    let x = x.max(left).min((right - layout.width).max(left));
    let (pill_top, pill_bottom) = pill_edges(pill_y);
    if !tucked {
        let middle = f64::from(pill_top + pill_bottom - layout.height) / 2.0;
        return (x, middle.round_ties_even() as i32);
    }
    let raised_top = pill_top - GAP_FROM_PILL - layout.height;
    let fits_above = raised_top >= top;
    let showing = (f64::from(layout.height) * TUCKED_SHOWING).round_ties_even() as i32;
    let y = match (raised, fits_above) {
        (true, true) => raised_top,
        (true, false) => pill_bottom + GAP_FROM_PILL,
        (false, true) => pill_top - showing,
        (false, false) => pill_bottom + showing - layout.height,
    };
    (x, y)
}
