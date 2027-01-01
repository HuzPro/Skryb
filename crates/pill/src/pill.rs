//! The pill as it lives: grows in on record, shimmers while transcribing, leaves as the text is
//! pasted. Dragging it by anything but its buttons moves it, and a double click puts it back.

use std::sync::Arc;

use crate::glass::Backdrop;
use crate::motion::{BOUNCY, SMOOTH, Spring, VoiceHistory, shimmer_position};
use crate::paint::{Painter, pill_frost};
use crate::shape::{
    Button, COLLAPSED_SIZE, Frame, Label, Mode, Origin, PILL_SIZE, PillPosition, WorkArea, whole_seconds_left,
};
use crate::skin::PillSkin;
use crate::surface::Surface;

const LONGEST_FRAME_SECONDS: f64 = 0.05;
// Windows' own defaults for telling a drag from a wobbly click and a double click from two.
const DRAG_THRESHOLD: f64 = 4.0;
const DOUBLE_CLICK_SECONDS: f64 = 0.5;
const DOUBLE_CLICK_SLACK: f64 = 4.0;

/// What the user did to the pill.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PillEvent {
    /// Any press on it, before what it turns out to be.
    Pressed,
    Clicked(Button),
    /// Where it was left, to come back to next time.
    Moved(PillPosition),
}

struct Grab {
    at: (i32, i32),
    is_dragging: bool,
}

pub struct Pill<S> {
    pub surface: S,
    pub events: Vec<PillEvent>,
    position: PillPosition,
    skin: PillSkin,
    mode: Mode,
    visible: bool,
    paused: bool,
    model_loading: bool,
    width: Spring,
    height: Spring,
    opacity: Spring,
    controls: Spring,
    label: Spring,
    voice: VoiceHistory,
    silent_microphone: Option<Arc<str>>,
    countdown: Option<f64>,
    transcribing_since: f64,
    work: WorkArea,
    origin: Origin,
    pressed: Option<Button>,
    grab: Option<Grab>,
    last_click: Option<(f64, (i32, i32))>,
    frame: Frame,
    shown: Option<(Frame, Option<Arc<Backdrop>>)>,
    pixels: Vec<u8>,
    last_tick: f64,
    is_due: bool,
}

impl<S: Surface> Pill<S> {
    pub fn new(surface: S, position: PillPosition) -> Self {
        let mut pill = Pill {
            surface,
            events: Vec::new(),
            position,
            skin: PillSkin::new(Default::default(), true, None),
            mode: Mode::Closed,
            visible: false,
            paused: false,
            model_loading: false,
            width: Spring::new(COLLAPSED_SIZE.0, BOUNCY),
            height: Spring::new(COLLAPSED_SIZE.1, BOUNCY),
            opacity: Spring::new(0.0, SMOOTH),
            controls: Spring::new(0.0, SMOOTH),
            label: Spring::new(0.0, SMOOTH),
            voice: VoiceHistory::new(),
            silent_microphone: None,
            countdown: None,
            transcribing_since: 0.0,
            work: [0; 4],
            origin: (0, 0),
            pressed: None,
            grab: None,
            last_click: None,
            frame: Frame::recording(),
            shown: None,
            pixels: Vec::new(),
            last_tick: 0.0,
            is_due: false,
        };
        pill.frame = pill.current_frame(None, 0.0);
        pill
    }

    pub fn mode(&self) -> Mode {
        self.mode
    }

    #[cfg(test)]
    pub fn frame(&self) -> &Frame {
        &self.frame
    }

    pub fn is_visible(&self) -> bool {
        self.visible
    }

    pub fn position(&self) -> PillPosition {
        self.position
    }

    /// Moves the pill to `position`, repositioning immediately if it is currently visible.
    pub fn set_position(&mut self, position: PillPosition) {
        self.position = position;
        if self.visible {
            self.origin = self.position.origin(self.work);
            self.surface.move_to(self.origin);
        }
    }

    /// Whether the next refresh of the display needs another `tick`. A pill at rest needs none
    /// until something happens to it.
    pub fn is_moving(&self) -> bool {
        self.visible
            && (self.is_due
                || self.grab.is_some()
                || self.springs().iter().any(|spring| !spring.is_at_rest())
                || match self.mode {
                    Mode::Recording => !self.paused && self.silent_microphone.is_none(),
                    Mode::Transcribing => !self.skin.still,
                    Mode::Closed => true,
                })
    }

    /// Something it shows may have changed.
    pub fn touch(&mut self) {
        self.is_due = true;
    }

    /// Draw again if what is behind its glass has changed.
    pub fn look_behind(&mut self) {
        if self.skin.glass && self.visible {
            let shown = self.shown.as_ref().and_then(|(_, behind)| behind.as_ref());
            self.is_due |= !same(shown, self.surface.backdrop().as_ref());
        }
    }

    /// Make the window and the words it writes, all of it unseen.
    pub fn get_ready(&mut self, skin: impl FnOnce() -> PillSkin, painter: &mut Painter) {
        if self.visible {
            return;
        }
        self.surface.get_ready();
        let (skin, mut pixels) = (skin(), Vec::new());
        for frame in [Frame::recording(), Frame::transcribing(Label::Transcribing)] {
            painter.whole_pill(&frame, self.surface.scale(), &skin, &mut pixels);
        }
    }

    /// Grow in for a new recording, or back out of the last one's fading away.
    pub fn show(&mut self, now: f64, wanted: bool, skin: impl FnOnce() -> PillSkin) {
        self.wake(now, 0.0);
        if self.mode == Mode::Closed && !(wanted && self.put_on_screen(skin)) {
            return;
        }
        if !self.visible {
            self.visible = true;
            self.last_tick = now;
            self.opacity.value = 0.0;
            (self.width.value, self.height.value) = COLLAPSED_SIZE;
        }
        self.mode = Mode::Recording;
        self.paused = false;
        self.voice.clear();
        self.silent_microphone = None;
        self.countdown = None;
        self.retarget();
    }

    pub fn start_transcribing(&mut self, now: f64, level: f64) {
        if !self.visible || self.mode == Mode::Transcribing {
            return;
        }
        self.wake(now, level);
        self.mode = Mode::Transcribing;
        self.pressed = None;
        self.transcribing_since = now;
        self.retarget();
    }

    /// The text landed. The pill leaves with the last one there is to come.
    pub fn finish_on_paste(&mut self, now: f64, more_to_come: bool) {
        if self.mode == Mode::Transcribing && !more_to_come {
            self.hide(now);
        }
    }

    /// Shrink away; the window hides once it has faded out.
    pub fn hide(&mut self, now: f64) {
        if !self.visible {
            return;
        }
        self.wake(now, 0.0);
        self.mode = Mode::Closed;
        self.pressed = None;
        self.release_grab(now);
        self.retarget();
    }

    pub fn set_paused(&mut self, paused: bool, now: f64, level: f64) {
        self.wake(now, level);
        self.paused = paused;
    }

    pub fn set_silent_microphone(&mut self, name: Option<Arc<str>>, now: f64, level: f64) {
        self.wake(now, level);
        self.silent_microphone = name;
    }

    pub fn set_countdown(&mut self, seconds: f64, now: f64, level: f64) {
        self.wake(now, level);
        self.countdown = Some(seconds);
    }

    pub fn set_model_loading(&mut self, loading: bool) {
        self.model_loading = loading;
        self.is_due = true;
    }

    /// A screen came, went or changed: over to the one of the app in front.
    pub fn screens_changed(&mut self, skin: impl FnOnce() -> PillSkin) {
        if self.visible {
            self.surface.hide();
            self.put_on_screen(skin);
            self.is_due = true;
        }
    }

    fn put_on_screen(&mut self, skin: impl FnOnce() -> PillSkin) -> bool {
        let Some(work) = self.surface.work_area() else {
            return false;
        };
        self.work = work;
        self.skin = skin();
        let frost = (self.skin.glass).then(|| pill_frost(self.surface.scale(), &self.skin));
        if !self.surface.follow_backdrop(frost) {
            self.skin = self.skin.without_glass();
        }
        self.shown = None;
        self.origin = self.position.origin(work);
        self.surface.show_at(self.origin);
        true
    }

    /// Before a change to a pill that was at rest: let the time it slept count for what goes on
    /// without being drawn, and the next frame start from now.
    fn wake(&mut self, now: f64, level: f64) {
        if self.visible && !self.is_moving() {
            let slept = (now - self.last_tick).max(0.0);
            self.pass_time(slept, slept, level);
            self.last_tick = now;
        }
        self.is_due = true;
    }

    fn pass_time(&mut self, seconds: f64, elapsed: f64, level: f64) {
        // Paused, the row holds still, and the time doesn't count towards the limit.
        if self.mode != Mode::Recording || self.paused {
            return;
        }
        self.voice.update(level, seconds);
        if let Some(left) = &mut self.countdown {
            *left = (*left - elapsed).max(0.0);
        }
    }

    fn retarget(&mut self) {
        let share = |is_shown: bool| if is_shown { 1.0 } else { 0.0 };
        let size = match self.mode {
            Mode::Closed => COLLAPSED_SIZE,
            Mode::Recording | Mode::Transcribing => PILL_SIZE,
        };
        (self.width.target, self.height.target) = size;
        self.opacity.target = share(self.mode != Mode::Closed);
        self.controls.target = share(self.mode == Mode::Recording);
        self.label.target = share(self.mode == Mode::Transcribing);
    }

    pub fn mouse_down(&mut self, x: i32, y: i32) {
        self.events.push(PillEvent::Pressed);
        self.pressed = self.frame.button_at(x.into(), y.into());
        if self.pressed.is_none() {
            self.grab = Some(Grab { at: (x, y), is_dragging: false });
        }
    }

    pub fn mouse_up(&mut self, x: i32, y: i32, now: f64) {
        let pressed = self.pressed.take();
        if self.grab.is_some() {
            self.release_grab(now);
        } else if let Some(button) = pressed
            && self.frame.button_at(x.into(), y.into()) == pressed
        {
            self.events.push(PillEvent::Clicked(button));
        }
    }

    fn follow_drag(&mut self, now: f64) {
        let Some(grab) = &mut self.grab else {
            return;
        };
        // A release off the pill goes to the window under it, so the button itself is watched.
        if !self.surface.is_button_held() {
            return self.release_grab(now);
        }
        let Some(cursor) = self.surface.cursor() else {
            return;
        };
        let (dx, dy) = (cursor.0 - grab.at.0, cursor.1 - grab.at.1);
        if !grab.is_dragging && distance((dx, dy), (0, 0)) < DRAG_THRESHOLD {
            return;
        }
        grab.is_dragging = true;
        let wanted = (self.origin.0 + dx, self.origin.1 + dy);
        self.move_to(PillPosition::of(wanted, self.work));
    }

    fn release_grab(&mut self, now: f64) {
        let Some(grab) = self.grab.take() else {
            return;
        };
        if grab.is_dragging {
            self.last_click = None;
            self.remember(PillPosition::of(self.origin, self.work));
            return;
        }
        let last = self.last_click.replace((now, grab.at));
        let is_double = last.is_some_and(|(then, at)| {
            now - then <= DOUBLE_CLICK_SECONDS && distance(grab.at, at) <= DOUBLE_CLICK_SLACK
        });
        if is_double {
            self.last_click = None;
            self.move_to(PillPosition::default());
            self.remember(PillPosition::default());
        }
    }

    fn move_to(&mut self, position: PillPosition) {
        let origin = position.origin(self.work);
        if origin != self.origin {
            self.origin = origin;
            self.surface.move_to(origin);
        }
    }

    fn remember(&mut self, position: PillPosition) {
        self.position = position;
        self.events.push(PillEvent::Moved(position));
    }

    /// Move on to `now` and draw what changed.
    pub fn tick(&mut self, now: f64, level: f64, painter: &mut Painter) {
        let elapsed = (now - self.last_tick).max(0.0);
        let seconds = elapsed.min(LONGEST_FRAME_SECONDS);
        self.last_tick = now;
        self.is_due = false;
        let still = self.skin.still;
        for spring in self.springs_mut() {
            if still {
                spring.finish();
            } else {
                spring.step(seconds);
            }
        }
        self.pass_time(seconds, elapsed, level);
        self.follow_drag(now);
        let hovered = self.hovered();
        self.surface.set_hand_cursor(hovered.is_some());
        self.frame = self.current_frame(hovered, now);
        self.draw(painter);
        if self.mode == Mode::Closed && self.opacity.value < 0.01 {
            self.visible = false;
            self.surface.hide();
            self.shown = None;
            self.pixels = Vec::new();
        }
    }

    fn draw(&mut self, painter: &mut Painter) {
        let behind = self.surface.backdrop().filter(|_| self.skin.glass);
        let is_shown = self
            .shown
            .as_ref()
            .is_some_and(|(frame, shown_behind)| *frame == self.frame && same(shown_behind.as_ref(), behind.as_ref()));
        if is_shown {
            return;
        }
        painter.pill(&self.frame, self.surface.scale(), &self.skin, behind.as_deref(), &mut self.pixels);
        if self.surface.push(&self.pixels) {
            self.shown = Some((self.frame.clone(), behind));
        } else {
            self.shown = None;
            self.is_due = true;
        }
    }

    fn springs(&self) -> [&Spring; 5] {
        [&self.width, &self.height, &self.opacity, &self.controls, &self.label]
    }

    fn springs_mut(&mut self) -> [&mut Spring; 5] {
        [&mut self.width, &mut self.height, &mut self.opacity, &mut self.controls, &mut self.label]
    }

    fn hovered(&self) -> Option<Button> {
        if self.controls.value < 0.9 {
            return None;
        }
        let (x, y) = self.surface.cursor()?;
        self.frame.button_at(x.into(), y.into())
    }

    fn current_frame(&self, hovered: Option<Button>, now: f64) -> Frame {
        let sweeps = self.mode == Mode::Transcribing && !self.skin.still;
        Frame {
            width: self.width.value.max(0.0),
            height: self.height.value.max(0.0),
            opacity: self.opacity.value.clamp(0.0, 1.0),
            controls: self.controls.value.clamp(0.0, 1.0),
            label: self.label.value.clamp(0.0, 1.0),
            words: if self.model_loading { Label::LoadingModel } else { Label::Transcribing },
            levels: Some(self.voice.levels()),
            scroll: self.voice.scroll(),
            paused: self.paused,
            shimmer: sweeps.then(|| shimmer_position(now - self.transcribing_since)),
            hovered,
            silent_microphone: self.silent_microphone.clone(),
            countdown: self.countdown.map(whole_seconds_left),
        }
    }
}

/// Whether both are the very same copy of the screen, or none.
pub(crate) fn same(first: Option<&Arc<Backdrop>>, second: Option<&Arc<Backdrop>>) -> bool {
    match (first, second) {
        (Some(first), Some(second)) => Arc::ptr_eq(first, second),
        (None, None) => true,
        _ => false,
    }
}

fn distance(from: (i32, i32), to: (i32, i32)) -> f64 {
    f64::from(from.0 - to.0).hypot(f64::from(from.1 - to.1))
}
