use std::sync::Arc;

use super::{FRAME, FakeSurface, is_near, is_near_colour, painter};
use crate::glass::Frost;
use crate::paint::{Painter, pill_frost};
use crate::pill::{Pill, PillEvent};
use crate::shape::{Button, CANVAS_HEIGHT, CANVAS_WIDTH, Circles, Label, Mode, PILL_SIZE, PillPosition, WorkArea};
use crate::skin::{Colourway, PillSkin, Theme};

const WORK: WorkArea = [100, 50, 1100, 850];
const LAPTOP: WorkArea = [0, 0, 1920, 1040];
const BESIDE_IT: WorkArea = [1920, 0, 3626, 912];
/// A spot on the pill between its buttons.
const WAVEFORM: (i32, i32) = (CANVAS_WIDTH / 2 - 20, 38);
/// Above its buttons and bars.
const BARE: (i32, i32) = (74, 19);

struct Dictation {
    pill: Pill<FakeSurface>,
    painter: Painter,
    now: f64,
    level: f64,
    wanted: bool,
    skin: PillSkin,
}

impl Dictation {
    fn new() -> Self {
        Self::at(PillPosition::default())
    }

    fn at(position: PillPosition) -> Self {
        Dictation {
            pill: Pill::new(FakeSurface::new((CANVAS_WIDTH, CANVAS_HEIGHT), WORK), position),
            painter: painter(),
            now: 100.0,
            level: 0.25,
            wanted: true,
            skin: PillSkin::new(Theme::Default, true, Some(Colourway::Green)),
        }
    }

    fn in_theme(theme: Theme, dark: bool) -> Self {
        let mut dictation = Self::new();
        dictation.skin = PillSkin::new(theme, dark, None);
        dictation
    }

    /// Let time pass, drawing only when the pill asks for it. Says how many frames that took.
    fn run(&mut self, seconds: f64) -> usize {
        let mut frames = 0;
        for _ in 0..(seconds / FRAME).round() as usize {
            self.now += FRAME;
            self.pill.look_behind();
            if self.pill.is_moving() {
                self.pill.tick(self.now, self.level, &mut self.painter);
                frames += 1;
            }
        }
        frames
    }

    fn start(&mut self) {
        let skin = self.skin;
        self.pill.show(self.now, self.wanted, || skin);
    }

    fn record(&mut self) {
        self.start();
        self.run(1.0);
    }

    fn transcribe(&mut self) {
        self.pill.start_transcribing(self.now, self.level);
    }

    fn leave(&mut self) {
        self.pill.hide(self.now);
    }

    fn pause(&mut self, paused: bool) {
        self.pill.set_paused(paused, self.now, self.level);
    }

    fn silence(&mut self, name: Option<&str>) {
        self.pill.set_silent_microphone(name.map(Arc::from), self.now, self.level);
    }

    fn screens_change(&mut self) {
        let skin = self.skin;
        self.pill.screens_changed(|| skin);
    }

    fn centre(&self, button: Button) -> (i32, i32) {
        let circle = Circles::of(self.pill.frame()).of_button(button);
        (circle.x.round() as i32, circle.y.round() as i32)
    }

    fn click(&mut self, on: Button, release_on: Button) {
        let (x, y) = self.centre(on);
        self.pill.mouse_down(x, y);
        let (x, y) = self.centre(release_on);
        self.pill.mouse_up(x, y, self.now);
    }

    fn press(&mut self, at: (i32, i32)) {
        self.pill.surface.button_held = true;
        self.pill.surface.cursor = Some(at);
        self.pill.mouse_down(at.0, at.1);
    }

    fn move_by(&mut self, dx: i32, dy: i32) {
        let (x, y) = self.pill.surface.cursor.unwrap();
        self.pill.surface.cursor = Some((x + dx, y + dy));
        self.pill.touch();
        self.run(FRAME * 2.0);
    }

    fn release(&mut self) {
        self.pill.surface.button_held = false;
        let (x, y) = self.pill.surface.cursor.unwrap();
        self.pill.mouse_up(x, y, self.now);
    }

    fn drag_by(&mut self, dx: i32, dy: i32) {
        self.press(WAVEFORM);
        self.move_by(dx, dy);
        self.release();
    }

    fn clicked(&self) -> Vec<Button> {
        let clicked = |event: &PillEvent| match event {
            PillEvent::Clicked(button) => Some(*button),
            _ => None,
        };
        self.pill.events.iter().filter_map(clicked).collect()
    }

    fn saved(&self) -> Vec<PillPosition> {
        let moved = |event: &PillEvent| match event {
            PillEvent::Moved(position) => Some(*position),
            _ => None,
        };
        self.pill.events.iter().filter_map(moved).collect()
    }
}

fn picture_size(scale: f64) -> usize {
    let side = |side: i32| (f64::from(side) * scale).round_ties_even() as usize;
    side(CANVAS_WIDTH) * side(CANVAS_HEIGHT) * 4
}

/// One colour behind the whole pill, as blue, green, red.
fn wall(frost: &Frost, colour: [u8; 3]) -> Vec<u8> {
    let (width, height) = frost.size();
    let [blue, green, red] = colour;
    [blue, green, red, 255].repeat(width * height)
}

#[test]
fn switched_off_nothing_comes_up_for_a_whole_dictation() {
    let mut dictation = Dictation::new();
    dictation.wanted = false;
    dictation.record();
    dictation.pause(true);
    dictation.silence(Some("Mikrofon (Gerät für Café ✓)"));
    dictation.pill.set_countdown(30.0, dictation.now, 0.2);
    dictation.transcribe();
    dictation.run(1.0);
    dictation.pill.finish_on_paste(dictation.now, false);
    dictation.leave();
    assert_eq!(dictation.run(1.0), 0);
    assert!(dictation.pill.surface.shown_at.is_empty());
    assert!(dictation.pill.surface.pictures.is_empty());
    assert_eq!(dictation.pill.mode(), Mode::Closed);
}

#[test]
fn switching_it_off_counts_from_the_next_recording() {
    let mut dictation = Dictation::new();
    dictation.record();
    dictation.wanted = false;
    dictation.transcribe();
    dictation.run(0.5);
    assert_eq!(dictation.pill.mode(), Mode::Transcribing);

    dictation.leave();
    dictation.run(1.0);
    dictation.record();
    assert_eq!(dictation.pill.surface.shown_at.len(), 1);

    dictation.leave();
    dictation.wanted = true;
    dictation.record();
    assert_eq!(dictation.pill.surface.shown_at.len(), 2);
}

#[test]
fn it_grows_in_from_a_sliver_with_a_small_overshoot_then_settles() {
    let mut dictation = Dictation::new();
    dictation.start();
    let mut widths = Vec::new();
    for _ in 0..60 {
        dictation.run(FRAME);
        widths.push(dictation.pill.frame().width);
    }
    let widest = widths.iter().copied().fold(0.0, f64::max);
    assert!(widths[0] < PILL_SIZE.0 / 2.0);
    assert!(PILL_SIZE.0 < widest && widest < PILL_SIZE.0 * 1.08);
    assert!(is_near(widths[59], PILL_SIZE.0, 0.5));
    assert!(is_near(dictation.pill.frame().height, PILL_SIZE.1, 0.5));
    assert!(is_near(dictation.pill.frame().opacity, 1.0, 0.01));
}

#[test]
fn each_button_does_its_job_and_a_press_dragged_off_to_another_does_nothing() {
    for button in Button::ALL {
        let mut dictation = Dictation::new();
        dictation.record();
        dictation.click(button, button);
        assert_eq!(dictation.clicked(), [button]);
    }
    let mut dictation = Dictation::new();
    dictation.record();
    dictation.click(Button::Cancel, Button::Finish);
    assert!(dictation.clicked().is_empty());
}

#[test]
fn clicking_the_waveform_does_nothing_but_still_reports_the_press() {
    let mut dictation = Dictation::new();
    dictation.record();
    dictation.pill.mouse_down(WAVEFORM.0, WAVEFORM.1);
    dictation.pill.mouse_up(WAVEFORM.0, WAVEFORM.1, dictation.now);
    assert_eq!(dictation.pill.events, [PillEvent::Pressed]);
}

#[test]
fn the_buttons_answer_no_click_while_the_pill_grows_nor_once_it_transcribes() {
    let mut dictation = Dictation::new();
    dictation.start();
    dictation.click(Button::Finish, Button::Finish);
    dictation.run(1.0);
    let (x, y) = dictation.centre(Button::Finish);
    dictation.transcribe();
    dictation.run(1.0);
    dictation.pill.mouse_down(x, y);
    dictation.pill.mouse_up(x, y, dictation.now);
    assert!(dictation.clicked().is_empty());
}

#[test]
fn pointing_at_a_button_lights_it_and_shows_the_hand_until_the_pointer_leaves() {
    let mut dictation = Dictation::new();
    dictation.record();
    dictation.pill.surface.cursor = Some(dictation.centre(Button::Pause));
    dictation.run(0.1);
    assert!(dictation.pill.surface.hand_cursor);
    assert_eq!(dictation.pill.frame().hovered, Some(Button::Pause));

    dictation.pill.surface.cursor = Some((0, 0));
    dictation.run(0.1);
    assert!(!dictation.pill.surface.hand_cursor);
}

#[test]
fn a_paused_pill_holds_its_waveform_still_and_resuming_brings_it_back() {
    let mut dictation = Dictation::new();
    dictation.level = 0.9;
    dictation.record();
    dictation.pause(true);
    dictation.run(0.1);
    let held = (dictation.pill.frame().levels, dictation.pill.frame().scroll);
    dictation.run(0.5);
    assert!(dictation.pill.frame().paused);
    assert_eq!((dictation.pill.frame().levels, dictation.pill.frame().scroll), held);

    dictation.pause(false);
    dictation.run(0.2);
    assert!(!dictation.pill.frame().paused);
    assert!(dictation.pill.frame().levels.unwrap().last().unwrap() > &0.5);
}

#[test]
fn a_pill_that_shows_nothing_new_asks_for_no_frames() {
    let mut dictation = Dictation::new();
    dictation.record();
    dictation.pause(true);
    dictation.run(0.1);
    assert_eq!(dictation.run(5.0), 0);

    dictation.pause(false);
    dictation.silence(Some("Blue Yeti"));
    dictation.run(0.1);
    assert_eq!(dictation.run(5.0), 0);

    dictation.leave();
    dictation.run(1.0);
    assert!(!dictation.pill.is_visible());
    assert_eq!(dictation.run(5.0), 0);
}

#[test]
fn a_new_recording_never_starts_paused_silent_or_counting_down() {
    let mut dictation = Dictation::new();
    dictation.record();
    dictation.pill.set_countdown(30.0, dictation.now, 0.2);
    dictation.silence(Some("Windows default"));
    dictation.pause(true);
    dictation.leave();
    dictation.run(1.0);
    dictation.record();
    let frame = dictation.pill.frame();
    assert!(!frame.paused);
    assert_eq!(frame.silent_microphone, None);
    assert_eq!(frame.countdown, None);
}

#[test]
fn it_turns_into_the_transcribing_pill() {
    let mut dictation = Dictation::new();
    dictation.record();
    dictation.transcribe();
    dictation.run(1.0);
    let frame = dictation.pill.frame();
    assert!(is_near(frame.width, PILL_SIZE.0, 1.0));
    assert!(is_near(frame.controls, 0.0, 0.02));
    assert!(is_near(frame.label, 1.0, 0.02));
}

#[test]
fn being_told_twice_that_it_transcribes_never_starts_the_shimmer_over() {
    let mut dictation = Dictation::new();
    dictation.record();
    dictation.transcribe();
    dictation.run(0.2);
    let shimmer = dictation.pill.frame().shimmer;
    dictation.transcribe();
    dictation.run(FRAME);
    assert!(dictation.pill.frame().shimmer > shimmer);
}

#[test]
fn the_shimmer_sweeps_across_by_small_even_steps() {
    let mut dictation = Dictation::new();
    dictation.record();
    dictation.transcribe();
    dictation.run(1.0);
    let mut seen = Vec::new();
    for _ in 0..120 {
        dictation.run(FRAME);
        seen.push(dictation.pill.frame().shimmer.unwrap());
    }
    assert!(seen.iter().all(|position| (0.0..=1.0).contains(position)));
    let steps: Vec<f64> = seen.windows(2).map(|pair| (pair[1] - pair[0]).abs()).collect();
    let (wraps, small): (Vec<f64>, Vec<f64>) = steps.iter().partition(|step| **step > 0.5);
    assert!((1..=3).contains(&wraps.len()));
    assert!(small.iter().all(|step| *step < 0.06));
}

#[test]
fn a_text_that_waits_for_the_first_model_says_so_until_the_model_is_there() {
    let mut dictation = Dictation::new();
    dictation.pill.set_model_loading(true);
    dictation.record();
    dictation.transcribe();
    dictation.run(1.0);
    assert_eq!(dictation.pill.frame().words, Label::LoadingModel);
    let waiting = dictation.pill.surface.pictures.last().cloned();
    dictation.pill.set_model_loading(false);
    dictation.run(0.1);
    assert_eq!(dictation.pill.frame().words, Label::Transcribing);
    assert_ne!(dictation.pill.surface.pictures.last().cloned(), waiting);
}

#[test]
fn it_leaves_with_the_last_text_there_is_to_come_and_hides_its_window_once() {
    let mut dictation = Dictation::new();
    dictation.record();
    dictation.transcribe();
    dictation.pill.finish_on_paste(dictation.now, true);
    dictation.run(1.0);
    assert_eq!(dictation.pill.mode(), Mode::Transcribing);
    assert_eq!(dictation.pill.surface.hidden, 0);

    dictation.pill.finish_on_paste(dictation.now, false);
    assert_eq!(dictation.pill.mode(), Mode::Closed);
    dictation.run(1.0);
    dictation.leave();
    dictation.run(1.0);
    assert!(!dictation.pill.is_visible());
    assert_eq!(dictation.pill.surface.hidden, 1);
}

#[test]
fn a_paste_while_still_recording_leaves_it_up() {
    let mut dictation = Dictation::new();
    dictation.record();
    dictation.pill.finish_on_paste(dictation.now, false);
    dictation.run(0.5);
    assert_eq!(dictation.pill.mode(), Mode::Recording);
    assert!(dictation.pill.is_visible());
}

#[test]
fn the_next_recording_grows_out_of_the_transcribing_pill_and_goes_back_into_it() {
    let mut dictation = Dictation::new();
    dictation.record();
    dictation.transcribe();
    dictation.run(1.0);
    dictation.record();
    assert_eq!(dictation.pill.mode(), Mode::Recording);
    dictation.transcribe();
    dictation.run(1.0);
    assert_eq!(dictation.pill.mode(), Mode::Transcribing);
    assert_eq!(dictation.pill.surface.shown_at.len(), 1);
    assert_eq!(dictation.pill.surface.hidden, 0);
}

#[test]
fn after_the_paste_it_fades_smoothly_and_is_gone_within_half_a_second() {
    let mut dictation = Dictation::new();
    dictation.record();
    dictation.transcribe();
    dictation.run(1.0);
    dictation.pill.finish_on_paste(dictation.now, false);
    let mut last = 1.0;
    for _ in 0..30 {
        dictation.run(FRAME);
        let opacity = dictation.pill.frame().opacity;
        assert!(opacity <= last);
        last = opacity;
    }
    assert!(!dictation.pill.is_visible());
}

#[test]
fn cancelling_shrinks_it_away_without_a_label_and_a_new_recording_comes_straight_back() {
    let mut dictation = Dictation::new();
    dictation.record();
    dictation.leave();
    dictation.run(0.05);
    assert_eq!(dictation.pill.frame().label, 0.0);
    dictation.record();
    assert_eq!(dictation.pill.mode(), Mode::Recording);
    assert_eq!(dictation.pill.surface.hidden, 0);
    let shown_at = &dictation.pill.surface.shown_at;
    assert!(shown_at.iter().all(|origin| *origin == shown_at[0]));
    assert!(is_near(dictation.pill.frame().width, PILL_SIZE.0, 0.5));
}

#[test]
fn it_shows_at_the_remembered_place_of_the_screen_in_front() {
    let mut dictation = Dictation::new();
    dictation.record();
    assert_eq!(dictation.pill.surface.shown_at, [(100 + (1000 - 248) / 2, 850 - 72 - 26)]);

    let mut dictation = Dictation::at(PillPosition { across: 0.0, down: 0.0 });
    dictation.pill.surface.work = [-1920, 0, 0, 1040];
    dictation.record();
    assert_eq!(dictation.pill.surface.shown_at, [(-1920, 0)]);
}

#[test]
fn each_recording_is_drawn_for_the_screen_it_comes_up_on() {
    for theme in Theme::ALL {
        let mut dictation = Dictation::in_theme(theme, true);
        dictation.pill.surface.can_follow = true;
        for scale in [2.25, 1.0] {
            dictation.pill.surface.screen_scale = scale;
            dictation.start();
            dictation.run(0.1);
            dictation.transcribe();
            dictation.run(0.1);
            dictation.leave();
            dictation.run(1.0);
            let pictures = std::mem::take(&mut dictation.pill.surface.pictures);
            assert!(pictures.len() > 12);
            assert!(pictures.iter().all(|picture| picture.len() == picture_size(scale)));
        }
    }
}

#[test]
fn pictures_windows_refuses_neither_freeze_it_nor_keep_it_after_the_dictation() {
    for refused in [1, 45, 100_000] {
        let mut dictation = Dictation::new();
        dictation.record();
        let drawn = dictation.pill.surface.pictures.len();
        dictation.pill.surface.refuses = refused;
        dictation.run(1.0);
        assert_eq!(dictation.pill.surface.pictures.len() > drawn, refused < 60);
        dictation.transcribe();
        dictation.run(0.5);
        dictation.leave();
        dictation.run(1.0);
        assert!(!dictation.pill.is_visible());
        assert_eq!(dictation.pill.surface.hidden, 1);
    }
}

#[test]
fn a_paused_pill_whose_picture_was_refused_is_drawn_again_until_it_is_there() {
    let mut dictation = Dictation::new();
    dictation.record();
    dictation.pill.surface.refuses = 3;
    dictation.pause(true);
    dictation.run(0.2);
    assert_eq!(dictation.pill.surface.refuses, 0);
    assert!(!dictation.pill.is_moving());
}

#[test]
fn unplugging_its_screen_takes_it_to_the_one_that_is_left() {
    let mut dictation = Dictation::new();
    dictation.pill.surface.work = BESIDE_IT;
    dictation.pill.surface.screen_scale = 1.5;
    dictation.record();
    dictation.pill.surface.work = LAPTOP;
    dictation.pill.surface.screen_scale = 1.0;
    dictation.screens_change();
    dictation.run(0.5);

    let usual = PillPosition::default().origin(LAPTOP);
    assert_eq!(dictation.pill.surface.origin, usual);
    assert_eq!(dictation.pill.surface.pictures.last().unwrap().len(), picture_size(1.0));
    dictation.click(Button::Finish, Button::Finish);
    assert_eq!(dictation.clicked(), [Button::Finish]);
    dictation.drag_by(-300, -200);
    assert_eq!(dictation.pill.surface.origin, (usual.0 - 300, usual.1 - 200));
}

#[test]
fn a_screen_that_changes_while_there_is_no_pill_brings_none_up() {
    let mut dictation = Dictation::new();
    dictation.record();
    dictation.leave();
    dictation.run(1.0);
    dictation.screens_change();
    dictation.run(0.5);
    assert_eq!(dictation.pill.surface.shown_at.len(), 1);
    assert!(!dictation.pill.is_visible());
}

#[test]
fn a_recording_that_starts_while_the_last_pill_fades_gets_the_screen_and_theme_of_the_moment() {
    let mut dictation = Dictation::new();
    dictation.pill.surface.work = BESIDE_IT;
    dictation.pill.surface.screen_scale = 1.5;
    dictation.record();
    dictation.leave();
    dictation.run(0.05);
    assert!(dictation.pill.is_visible());

    dictation.pill.surface.work = LAPTOP;
    dictation.pill.surface.screen_scale = 1.0;
    dictation.skin = PillSkin::new(Theme::Paper, true, None);
    dictation.record();
    let surface = &dictation.pill.surface;
    assert_eq!(surface.origin, PillPosition::default().origin(LAPTOP));
    assert_eq!(surface.pictures.last().unwrap().len(), picture_size(1.0));
    assert!(is_near_colour(surface.colour(BARE.0, BARE.1), dictation.skin.fill));
}

#[test]
fn one_switched_off_while_the_last_one_fades_stays_away() {
    let mut dictation = Dictation::new();
    dictation.record();
    dictation.leave();
    dictation.run(0.05);
    dictation.wanted = false;
    dictation.record();
    assert!(!dictation.pill.is_visible());
    assert_eq!(dictation.pill.mode(), Mode::Closed);
}

#[test]
fn dragging_moves_it_and_remembers_where_it_was_left() {
    let mut dictation = Dictation::new();
    dictation.record();
    let start = dictation.pill.surface.origin;
    dictation.press(WAVEFORM);
    for _ in 0..30 {
        dictation.move_by(-7, -5);
    }
    let left_at = (start.0 - 210, start.1 - 150);
    assert_eq!(dictation.pill.surface.origin, left_at);
    assert!(dictation.saved().is_empty());
    dictation.release();
    let [saved] = dictation.saved()[..] else {
        panic!("the place is saved once");
    };
    assert!(is_near(saved.across, f64::from(left_at.0 - 100) / 752.0, 1e-9));
    assert!(is_near(saved.down, f64::from(left_at.1 - 50) / 702.0, 1e-9));

    dictation.leave();
    dictation.run(1.0);
    dictation.record();
    assert_eq!(dictation.pill.surface.shown_at.last(), Some(&left_at));
}

#[test]
fn a_drag_stops_at_the_edges_of_the_work_area() {
    let mut dictation = Dictation::new();
    dictation.record();
    dictation.drag_by(-5000, 5000);
    assert_eq!(dictation.pill.surface.origin, (100, 752));
    let corner = PillPosition { across: 0.0, down: 1.0 };
    assert_eq!(dictation.saved(), [corner]);
}

#[test]
fn a_drag_never_presses_a_button_and_a_press_on_a_button_never_drags() {
    let mut dictation = Dictation::new();
    dictation.record();
    let finish = dictation.centre(Button::Finish);
    dictation.press(WAVEFORM);
    dictation.move_by(finish.0 - WAVEFORM.0, 0);
    dictation.pill.surface.button_held = false;
    dictation.pill.mouse_up(finish.0, finish.1, dictation.now);
    assert!(dictation.clicked().is_empty());

    let moves = dictation.pill.surface.moved_to.len();
    dictation.press(dictation.centre(Button::Pause));
    dictation.move_by(-150, -150);
    dictation.release();
    assert_eq!(dictation.pill.surface.moved_to.len(), moves);
    assert!(dictation.clicked().is_empty());
}

#[test]
fn a_wobble_while_clicking_is_not_a_drag() {
    let mut dictation = Dictation::new();
    dictation.record();
    dictation.drag_by(2, -2);
    assert!(dictation.pill.surface.moved_to.is_empty());
    assert!(dictation.saved().is_empty());
}

#[test]
fn letting_go_off_the_pill_still_ends_the_drag() {
    let mut dictation = Dictation::new();
    dictation.record();
    dictation.press(WAVEFORM);
    dictation.move_by(-100, 0);
    dictation.pill.surface.button_held = false;
    dictation.move_by(-100, 0);
    assert_eq!(dictation.saved().len(), 1);
    assert_eq!(dictation.pill.surface.moved_to.len(), 1);
}

#[test]
fn it_can_be_dragged_while_paused_and_while_transcribing() {
    let mut dictation = Dictation::new();
    dictation.record();
    dictation.pause(true);
    dictation.run(0.5);
    dictation.drag_by(0, -100);
    dictation.transcribe();
    dictation.run(0.5);
    dictation.drag_by(0, -100);
    assert_eq!(dictation.saved().len(), 2);
}

#[test]
fn a_double_click_puts_it_back_at_the_bottom_centre() {
    let aside = PillPosition { across: 0.1, down: 0.2 };
    let mut dictation = Dictation::at(aside);
    dictation.record();
    dictation.drag_by(0, 0);
    dictation.run(0.2);
    dictation.drag_by(0, 0);
    assert_eq!(dictation.pill.surface.origin, (476, 752));
    assert_eq!(dictation.saved(), [PillPosition::default()]);
    assert!(dictation.clicked().is_empty());

    let mut slow = Dictation::at(aside);
    slow.record();
    slow.drag_by(0, 0);
    slow.run(0.8);
    slow.drag_by(0, 0);
    assert!(slow.saved().is_empty());

    slow.click(Button::Pause, Button::Pause);
    slow.click(Button::Pause, Button::Pause);
    assert_eq!(slow.clicked(), [Button::Pause; 2]);
    assert!(slow.saved().is_empty());
}

#[test]
fn a_drag_then_a_click_is_not_a_double_click() {
    let mut dictation = Dictation::new();
    dictation.record();
    dictation.drag_by(-100, 0);
    dictation.drag_by(0, 0);
    assert_eq!(dictation.saved().len(), 1);
    assert_ne!(dictation.saved()[0], PillPosition::default());
}

#[test]
fn a_silent_microphone_replaces_the_waveform_with_its_name_until_the_sound_is_back() {
    let mut dictation = Dictation::new();
    dictation.record();
    dictation.silence(Some("Norda PD300X Microphone"));
    dictation.run(0.1);
    let name = dictation.pill.frame().silent_microphone.clone();
    assert_eq!(name.as_deref(), Some("Norda PD300X Microphone"));
    dictation.silence(None);
    assert!(dictation.run(0.1) > 0);
    assert_eq!(dictation.pill.frame().silent_microphone, None);
}

/// Let `seconds` pass between two frames, as a busy machine might.
fn countdown_after(dictation: &mut Dictation, seconds: f64) -> Option<u32> {
    dictation.now += seconds;
    dictation.run(FRAME);
    dictation.pill.frame().countdown
}

#[test]
fn it_counts_down_the_time_left_but_not_while_paused_and_never_below_zero() {
    let mut dictation = Dictation::new();
    dictation.record();
    dictation.pill.set_countdown(30.0, dictation.now, 0.2);
    assert_eq!(countdown_after(&mut dictation, 0.0), Some(30));
    assert_eq!(countdown_after(&mut dictation, 10.0), Some(20));
    dictation.pause(true);
    assert_eq!(countdown_after(&mut dictation, 20.0), Some(20));
    dictation.pause(false);
    assert_eq!(countdown_after(&mut dictation, 5.0), Some(15));
    assert_eq!(countdown_after(&mut dictation, 45.0), Some(0));
}

#[test]
fn the_countdown_goes_on_behind_the_name_of_a_silent_microphone() {
    let mut dictation = Dictation::new();
    dictation.record();
    dictation.pill.set_countdown(30.0, dictation.now, 0.2);
    dictation.silence(Some("Blue Yeti"));
    dictation.run(10.0);
    dictation.silence(None);
    dictation.run(FRAME);
    assert_eq!(dictation.pill.frame().countdown, Some(20));
}

#[test]
fn a_theme_chosen_mid_recording_waits_for_the_next_one() {
    let mut dictation = Dictation::new();
    dictation.record();
    let first = dictation.skin.fill;
    dictation.skin = PillSkin::new(Theme::Paper, false, None);
    dictation.run(0.5);
    assert!(is_near_colour(dictation.pill.surface.colour(BARE.0, BARE.1), first));
    dictation.leave();
    dictation.run(1.0);
    dictation.record();
    assert!(is_near_colour(dictation.pill.surface.colour(BARE.0, BARE.1), dictation.skin.fill));
}

#[test]
fn with_animation_effects_off_it_is_there_whole_at_once_and_gone_at_once() {
    for theme in Theme::ALL {
        let mut dictation = Dictation::in_theme(theme, true);
        dictation.skin.still = true;
        dictation.start();
        dictation.run(FRAME);
        let frame = dictation.pill.frame();
        assert_eq!((frame.width, frame.height), PILL_SIZE);
        assert_eq!((frame.opacity, frame.controls, frame.label), (1.0, 1.0, 0.0));
        dictation.leave();
        dictation.run(FRAME);
        assert_eq!(dictation.pill.surface.hidden, 1);
    }
}

#[test]
fn with_animation_effects_off_the_bars_still_move_but_nothing_sweeps_across_the_label() {
    let mut dictation = Dictation::new();
    dictation.skin.still = true;
    dictation.record();
    assert!(dictation.pill.surface.pictures.len() > 5);
    dictation.transcribe();
    dictation.run(FRAME);
    assert_eq!(dictation.pill.frame().shimmer, None);
    assert_eq!(dictation.run(2.0), 0);
}

#[test]
fn every_picture_is_premultiplied() {
    let mut dictation = Dictation::new();
    dictation.record();
    for picture in &dictation.pill.surface.pictures {
        assert_eq!(picture[..4], [0; 4]);
        assert!(picture.chunks_exact(4).all(|pixel| pixel[..3].iter().all(|channel| *channel <= pixel[3])));
    }
}

#[test]
fn only_a_glass_pill_has_what_is_behind_it_copied() {
    let mut dictation = Dictation::in_theme(Theme::Glass, true);
    dictation.pill.surface.can_follow = true;
    dictation.pill.surface.screen_scale = 1.5;
    dictation.record();
    assert_eq!(dictation.pill.surface.followed, [Some((372, 108))]);
    dictation.leave();
    dictation.run(1.0);
    dictation.skin = PillSkin::new(Theme::Paper, false, Some(Colourway::Plum));
    dictation.record();
    assert_eq!(dictation.pill.surface.followed.last(), Some(&None));
}

#[test]
fn a_glass_pill_shows_the_frosted_screen_through_its_tint_even_while_paused() {
    let mut dictation = Dictation::in_theme(Theme::Glass, true);
    dictation.pill.surface.can_follow = true;
    let frost = pill_frost(1.0, &dictation.skin);
    let bare = (74, 28);
    dictation.level = 0.0;
    dictation.record();
    // Until the first copy is there it is a see-through tint.
    assert!(dictation.pill.surface.pixel(bare.0, bare.1)[3] < 200);

    dictation.pill.surface.behind = Some(Arc::new(frost.over(&wall(&frost, [40, 20, 230]))));
    dictation.run(0.1);
    let [blue, green, red, alpha] = dictation.pill.surface.pixel(bare.0, bare.1).map(u32::from);
    assert_eq!(alpha, 255);
    assert!(red > 100 && red > 3 * green && red > 2 * blue);

    dictation.pause(true);
    dictation.run(0.1);
    assert_eq!(dictation.run(1.0), 0);
    dictation.pill.surface.behind = Some(Arc::new(frost.over(&wall(&frost, [230, 20, 40]))));
    assert_eq!(dictation.run(1.0), 1);
    let [blue, _, red, _] = dictation.pill.surface.pixel(bare.0, bare.1);
    assert!(blue > red);
}

#[test]
fn where_windows_cannot_copy_what_is_behind_the_glass_pill_is_solid() {
    let mut dictation = Dictation::in_theme(Theme::Glass, false);
    dictation.record();
    assert!(dictation.pill.surface.pixel(74, 28)[3] >= 248);
}
