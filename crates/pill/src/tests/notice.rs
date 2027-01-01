use std::sync::{Arc, Mutex};

use super::{FakeSurface, is_near, is_near_colour, painter};
use crate::card::{CardLayout, CardTarget};
use crate::notice::{Notice, NoticeCard, PillPlace};
use crate::paint::{Painter, card_frost};
use crate::shape::{CANVAS_WIDTH, PILL_SIZE, PillPosition, WorkArea, pill_box};
use crate::skin::{Colourway, PillSkin, Theme};

const SCREEN: WorkArea = [0, 0, 1920, 1040];
const FRAME: f64 = 0.016;
const PILL_HEIGHT: i32 = PILL_SIZE.1 as i32;

struct Desk {
    card: NoticeCard<FakeSurface>,
    painter: Painter,
    now: f64,
    pill: PillPlace,
    skin: PillSkin,
    heard: Arc<Mutex<Vec<&'static str>>>,
}

impl Desk {
    fn new() -> Self {
        Self::with_pill_at(0.5, 1.0)
    }

    fn with_pill_at(across: f64, down: f64) -> Self {
        Desk {
            card: NoticeCard::new(FakeSurface::new((0, 0), SCREEN)),
            painter: painter(),
            now: 100.0,
            pill: PillPlace { is_up: false, position: PillPosition { across, down } },
            skin: PillSkin::new(Theme::Default, true, Some(Colourway::Green)),
            heard: Arc::default(),
        }
    }

    fn hears(&self, what: &'static str) -> impl FnOnce() + Send + 'static {
        let heard = Arc::clone(&self.heard);
        move || heard.lock().unwrap().push(what)
    }

    fn heard(&self) -> Vec<&'static str> {
        self.heard.lock().unwrap().clone()
    }

    fn failed(&self) -> Notice {
        Notice::new("Transcription failed.")
            .button("Retry", self.hears("retry"))
            .button("Open history", self.hears("history"))
    }

    fn cancelled(&self) -> Notice {
        Notice::new("Recording cancelled.").button("Transcribe anyway", self.hears("retry"))
    }

    fn show(&mut self, notice: Notice) {
        let skin = self.skin;
        self.card.show(notice, self.now, self.pill, || skin, &mut self.painter);
    }

    fn hold_back(&mut self, held_back: bool) {
        let skin = self.skin;
        self.card.hold_back(held_back, self.now, self.pill, || skin, &mut self.painter);
    }

    /// Let time pass, waking the notice only when it asked for it. Says how often that was.
    fn run(&mut self, seconds: f64) -> usize {
        let mut ticks = 0;
        for _ in 0..(seconds / FRAME).round() as usize {
            self.now += FRAME;
            self.card.look_behind();
            if self.card.next_tick().is_some_and(|due| due <= self.now + 1e-9) {
                self.card.tick(self.now, self.pill, &mut self.painter);
                ticks += 1;
            }
        }
        ticks
    }

    fn lift_pill(&mut self, is_up: bool) {
        self.pill.is_up = is_up;
        self.card.touch();
    }

    fn point_at(&mut self, cursor: Option<(i32, i32)>) {
        self.card.surface.cursor = cursor;
        self.card.touch();
    }

    fn centre(&self, target: CardTarget) -> (i32, i32) {
        let layout = self.card.layout();
        let (x, y) = match target {
            CardTarget::Close => (layout.close.x, layout.close.y),
            CardTarget::Button(index) => {
                let [left, top, right, bottom] = layout.buttons[index];
                ((left + right) / 2.0, (top + bottom) / 2.0)
            }
        };
        (x.round() as i32, y.round() as i32)
    }

    fn slide(&mut self, from: CardTarget, to: CardTarget) {
        let (x, y) = self.centre(from);
        self.card.mouse_down(x, y);
        let (x, y) = self.centre(to);
        self.card.mouse_up(x, y);
        self.run(0.032);
    }

    fn click(&mut self, target: CardTarget) {
        self.slide(target, target);
    }

    fn top(&self) -> i32 {
        self.card.surface.origin.1
    }

    fn height(&self) -> i32 {
        self.card.surface.size.1
    }

    /// The pill's left, top, right and bottom on the screen.
    fn pill_edges(&self) -> [i32; 4] {
        let (x, y) = self.pill.position.origin(SCREEN);
        let [left, top, right, bottom] = pill_box(PILL_SIZE.0, PILL_SIZE.1).map(|edge| edge as i32);
        [x + left, y + top, x + right, y + bottom]
    }

    fn tucked(&mut self) {
        self.show(self.cancelled());
        self.run(1.0);
        self.lift_pill(true);
        self.run(1.0);
    }
}

fn layout(message: &str, labels: &[&str], glass: bool) -> CardLayout {
    let labels = labels.iter().map(|label| label.to_string()).collect();
    painter().card_layout(message, labels, false, glass)
}

#[test]
fn a_one_line_notice_is_as_tall_as_the_pill_and_opens_where_the_pill_is_kept() {
    for (across, down) in [(0.5, 1.0), (0.25, 0.4)] {
        let mut desk = Desk::with_pill_at(across, down);
        desk.show(desk.failed().warning());
        let [left, top, right, bottom] = desk.pill_edges();
        let (x, y) = desk.card.surface.shown_at[0];
        let (width, height) = desk.card.surface.size;
        assert_eq!(height, PILL_HEIGHT + 2);
        assert!((2 * x + width - left - right).abs() <= 2);
        assert!((2 * y + height - top - bottom).abs() <= 2);
        assert_eq!(desk.card.layout().labels, ["Retry", "Open history"]);
    }
}

#[test]
fn it_fades_in_rather_than_appearing_at_once() {
    let mut desk = Desk::new();
    desk.show(desk.cancelled());
    let mut last = desk.card.opacity();
    assert_eq!(last, 0.0);
    for _ in 0..40 {
        desk.run(FRAME);
        assert!(desk.card.opacity() >= last);
        last = desk.card.opacity();
    }
    assert!(is_near(last, 1.0, 0.02));
}

#[test]
fn with_animation_effects_off_it_only_jumps() {
    for theme in Theme::ALL {
        let mut desk = Desk::new();
        desk.skin = PillSkin::new(theme, true, None);
        desk.skin.still = true;
        desk.show(desk.cancelled());
        desk.run(FRAME);
        let resting = desk.top();
        assert_eq!(desk.card.opacity(), 1.0);
        desk.lift_pill(true);
        desk.run(FRAME);
        let tucked = desk.top();
        desk.lift_pill(false);
        desk.run(FRAME);
        assert_eq!(desk.top(), resting);
        assert_ne!(resting, tucked);
        assert_eq!(desk.card.surface.moved_to.len(), 2);
        while desk.card.is_visible() {
            assert_eq!(desk.card.opacity(), 1.0);
            desk.run(FRAME);
        }
    }
}

#[test]
fn beside_a_pill_in_a_corner_it_stays_on_the_screen() {
    for across in [0.0, 1.0] {
        let mut desk = Desk::with_pill_at(across, 1.0);
        let message = "No text box here, so it's on your clipboard.";
        desk.show(Notice::new(message).button("Open history", || {}).warning());
        let x = desk.card.surface.shown_at[0].0;
        assert!(desk.card.surface.size.0 > CANVAS_WIDTH);
        assert!(0 <= x && x + desk.card.surface.size.0 <= 1920);
    }
}

#[test]
fn a_long_message_wraps_and_a_word_too_long_for_a_line_is_cut_short() {
    let message = "Zoë's naïve café dictation ✓ 東京 ".repeat(40);
    let long = layout(&message, &["Retry"], false);
    assert!(long.lines.len() > 1);
    assert!(long.width < 640);
    assert!(long.height > PILL_HEIGHT + 2);
    let words = long.lines.join(" ");
    assert!(words.split_whitespace().eq(message.split_whitespace()));

    let word = layout(&"x".repeat(5000), &[], false);
    assert_eq!(word.lines.len(), 1);
    assert!(word.lines[0].ends_with('…'));
    assert!(word.width < 640);
}

#[test]
fn an_empty_message_still_gets_a_close_cross() {
    let empty = layout("", &[], false);
    assert_eq!(empty.lines, [""]);
    assert!(empty.buttons.is_empty());
    assert!(empty.close.radius > 0.0);
}

#[test]
fn each_button_runs_its_own_action_and_puts_the_notice_away() {
    let mut desk = Desk::new();
    desk.show(desk.failed());
    desk.click(CardTarget::Button(1));
    assert_eq!(desk.heard(), ["history"]);
    assert!(!desk.card.is_visible());
    assert_eq!(desk.card.surface.hidden, 1);
}

#[test]
fn the_close_cross_runs_no_action() {
    let mut desk = Desk::new();
    desk.show(desk.failed());
    desk.click(CardTarget::Close);
    assert!(desk.heard().is_empty());
    assert!(!desk.card.is_visible());
}

#[test]
fn a_press_that_slides_off_its_button_and_a_click_on_the_message_do_nothing() {
    let mut desk = Desk::new();
    desk.show(desk.failed());
    desk.slide(CardTarget::Button(0), CardTarget::Button(1));
    desk.slide(CardTarget::Button(0), CardTarget::Close);
    let (x, y) = (desk.card.layout().text_left as i32 + 4, desk.height() / 2);
    desk.card.mouse_down(x, y);
    desk.card.mouse_up(x, y);
    desk.run(0.032);
    assert!(desk.heard().is_empty());
    assert!(desk.card.is_visible());
}

#[test]
fn a_second_notice_replaces_the_first() {
    let mut desk = Desk::new();
    desk.show(Notice::new("Recording cancelled.").button("Transcribe anyway", desk.hears("old")));
    desk.show(desk.failed());
    desk.click(CardTarget::Button(0));
    assert_eq!(desk.heard(), ["retry"]);
    assert_eq!(desk.card.surface.shown_at.len(), 2);
}

#[test]
fn one_made_while_the_pc_is_locked_comes_up_once_it_is_unlocked() {
    let mut desk = Desk::new();
    desk.hold_back(true);
    desk.show(desk.failed());
    desk.run(60.0);
    assert!(desk.card.surface.shown_at.is_empty());
    desk.hold_back(false);
    desk.run(9.0);
    desk.click(CardTarget::Button(1));
    assert_eq!(desk.heard(), ["history"]);

    desk.hold_back(true);
    desk.hold_back(false);
    assert!(!desk.card.is_visible());
    assert_eq!(desk.card.surface.shown_at.len(), 1);
}

#[test]
fn an_offer_made_while_the_pc_is_locked_never_replaces_the_news_about_a_dictation() {
    let mut desk = Desk::new();
    desk.hold_back(true);
    desk.show(Notice::new("Skryb 0.41.0 is ready to install."));
    desk.show(Notice::new("Skryb couldn't turn that into text.").warning());
    desk.show(Notice::new("Skryb 0.41.1 is ready to install."));
    desk.hold_back(false);
    assert_eq!(desk.card.layout().lines, ["Skryb couldn't turn that into text."]);
}

#[test]
fn at_most_three_buttons_are_offered() {
    let mut desk = Desk::new();
    let notice = (0..5).fold(Notice::new("Choose"), |notice, n| notice.button(format!("Option {n}"), || {}));
    desk.show(notice);
    assert_eq!(desk.card.layout().labels, ["Option 0", "Option 1", "Option 2"]);
}

#[test]
fn it_fades_away_on_its_own_after_ten_seconds_or_longer_if_asked() {
    for (extra, stays) in [(0.0, 9.9), (30.0, 39.5)] {
        let mut desk = Desk::new();
        desk.show(desk.cancelled().extra_seconds(extra));
        desk.run(stays);
        let mut last = desk.card.opacity();
        assert!(is_near(last, 1.0, 0.02));
        while desk.card.is_visible() {
            assert!(desk.card.opacity() <= last);
            last = desk.card.opacity();
            desk.run(FRAME);
        }
        assert!(desk.now < 100.0 + stays + 2.0);
        assert_eq!(desk.card.surface.hidden, 1);
        assert_eq!(desk.card.next_tick(), None);
    }
}

#[test]
fn a_notice_at_rest_sleeps_until_it_is_time_to_fade() {
    let mut desk = Desk::new();
    desk.show(desk.cancelled());
    desk.run(1.0);
    assert_eq!(desk.run(8.0), 0);
    assert_eq!(desk.card.next_tick(), Some(110.0));
}

#[test]
fn whoever_showed_it_hears_once_that_it_has_gone_and_before_the_button_acts() {
    let mut desk = Desk::new();
    desk.show(desk.failed().on_gone(desk.hears("gone")));
    desk.run(1.0);
    assert!(desk.heard().is_empty());
    desk.click(CardTarget::Button(0));
    assert_eq!(desk.heard(), ["gone", "retry"]);

    let endings: [fn(&mut Desk); 4] = [
        |desk| desk.click(CardTarget::Close),
        |desk| {
            desk.run(12.0);
        },
        |desk| {
            desk.show(Notice::new("Recording cancelled."));
            desk.card.hide();
        },
        |desk| desk.card.hide(),
    ];
    for ending in endings {
        let mut desk = Desk::new();
        desk.show(desk.failed().on_gone(desk.hears("gone")));
        desk.run(1.0);
        ending(&mut desk);
        assert_eq!(desk.heard(), ["gone"]);
    }
}

#[test]
fn pointing_at_it_keeps_it_from_fading() {
    let mut desk = Desk::new();
    desk.show(desk.cancelled());
    desk.point_at(Some((10, 10)));
    desk.run(20.0);
    assert!(is_near(desk.card.opacity(), 1.0, 0.02));
    // Nobody says that the pointer left; it looks for itself.
    desk.card.surface.cursor = None;
    desk.run(4.0);
    assert!(!desk.card.is_visible());
}

#[test]
fn pictures_windows_refuses_are_drawn_again_until_it_is_there_whole() {
    let mut whole = Desk::new();
    whole.show(whole.failed());
    whole.run(2.0);
    for refused in [1, 5, 60] {
        let mut desk = Desk::new();
        desk.card.surface.refuses = refused;
        desk.show(desk.failed());
        desk.run(2.0);
        assert!(desk.card.surface.pictures.last() == whole.card.surface.pictures.last());
    }
}

#[test]
fn one_windows_never_draws_still_goes_away_on_time_and_says_so() {
    let mut desk = Desk::new();
    desk.card.surface.refuses = 100_000;
    desk.show(desk.failed().on_gone(desk.hears("gone")));
    desk.run(12.0);
    assert!(!desk.card.is_visible());
    assert_eq!(desk.card.surface.hidden, 1);
    assert_eq!(desk.heard(), ["gone"]);
}

#[test]
fn a_recording_slides_it_half_behind_the_pill_without_raising_its_window_again() {
    let mut desk = Desk::new();
    desk.tucked();
    let [_, top, _, _] = desk.pill_edges();
    assert!(desk.top() < top && top < desk.top() + desk.height());
    assert!(is_near(desk.card.opacity(), 0.7, 0.01));
    assert_eq!(desk.card.surface.shown_at.len(), 1);
}

#[test]
fn only_the_strip_past_the_pills_edge_is_drawn_at_every_scaling() {
    for scale in [1.0, 1.5] {
        let mut desk = Desk::new();
        desk.card.surface.screen_scale = scale;
        desk.tucked();
        let width = (f64::from(desk.card.surface.size.0) * scale).round_ties_even() as usize;
        let strip = desk.pill_edges()[1] - desk.top();
        let cut = (f64::from(strip) * scale).round_ties_even() as usize * width * 4;
        let picture = desk.card.surface.pictures.last().unwrap();
        assert!(0 < cut && cut < picture.len());
        assert!(picture[..cut].iter().any(|value| *value > 0));
        assert!(picture[cut..].iter().all(|value| *value == 0));
    }
}

#[test]
fn pointing_at_the_part_that_shows_brings_it_out_above_the_pill_for_a_while() {
    let mut desk = Desk::new();
    desk.tucked();
    let tucked = desk.top();
    desk.point_at(Some((20, 4)));
    desk.run(0.6);
    assert!(desk.top() + desk.height() <= desk.pill_edges()[1]);
    assert!(is_near(desk.card.opacity(), 1.0, 0.02));

    desk.point_at(None);
    desk.run(1.0);
    assert_ne!(desk.top(), tucked);
    desk.run(1.0);
    assert_eq!(desk.top(), tucked);
}

#[test]
fn pointing_through_the_pill_at_the_hidden_part_does_nothing() {
    let mut desk = Desk::new();
    desk.tucked();
    let tucked = desk.top();
    let (width, height) = desk.card.surface.size;
    desk.point_at(Some((width / 2, height - 4)));
    desk.run(0.6);
    assert_eq!(desk.top(), tucked);
}

#[test]
fn left_alone_behind_the_pill_it_fades_away_sooner() {
    let mut desk = Desk::new();
    desk.tucked();
    desk.run(3.5);
    assert!(!desk.card.is_visible());
}

#[test]
fn one_that_comes_up_behind_the_pill_waits_for_it_to_go_and_then_has_its_ten_seconds() {
    let mut desk = Desk::new();
    desk.lift_pill(true);
    desk.show(desk.failed().warning());
    let [_, top, _, _] = desk.pill_edges();
    let (_, y) = desk.card.surface.shown_at[0];
    assert!(y < top && top < y + desk.height());
    desk.run(60.0);
    assert!(desk.card.is_visible());

    desk.lift_pill(false);
    desk.run(9.9);
    assert!(is_near(desk.card.opacity(), 1.0, 0.02));
    desk.run(1.0);
    assert!(!desk.card.is_visible());
}

#[test]
fn by_a_pill_at_the_top_of_the_screen_it_tucks_below_instead() {
    let mut desk = Desk::with_pill_at(0.5, 0.0);
    desk.tucked();
    let [_, _, _, bottom] = desk.pill_edges();
    assert!(0 <= desk.top() && desk.top() < bottom && bottom < desk.top() + desk.height());
}

#[test]
fn it_settles_back_where_the_pill_was_once_the_pill_has_gone() {
    let mut desk = Desk::new();
    desk.show(desk.cancelled());
    desk.run(1.0);
    let resting = desk.top();
    desk.lift_pill(true);
    desk.run(0.5);
    desk.lift_pill(false);
    desk.run(1.0);
    assert_eq!(desk.top(), resting);
}

#[test]
fn hiding_one_that_is_not_showing_does_nothing() {
    let mut desk = Desk::new();
    desk.card.hide();
    desk.show(desk.failed());
    desk.card.hide();
    desk.card.hide();
    assert_eq!(desk.card.surface.hidden, 1);
}

#[test]
fn pointing_at_a_button_lights_it_and_shows_the_hand() {
    let mut desk = Desk::new();
    desk.show(desk.failed());
    desk.run(1.0);
    let resting = desk.card.surface.pictures.last().cloned();
    desk.point_at(Some(desk.centre(CardTarget::Button(1))));
    desk.run(0.032);
    assert!(desk.card.surface.hand_cursor);
    assert!(desk.card.surface.pictures.last().cloned() != resting);

    desk.point_at(Some((-50, -50)));
    desk.run(0.032);
    assert!(!desk.card.surface.hand_cursor);
    assert!(desk.card.surface.pictures.last().cloned() == resting);
}

#[test]
fn the_close_cross_is_told_apart_from_the_buttons() {
    let layout = layout("Transcription failed.", &["Retry"], false);
    let [left, top, right, bottom] = layout.buttons[0];
    let close = layout.target_at(layout.close.x, layout.close.y);
    assert_eq!(close, Some(CardTarget::Close));
    let button = layout.target_at((left + right) / 2.0, (top + bottom) / 2.0);
    assert_eq!(button, Some(CardTarget::Button(0)));
    assert_eq!(layout.target_at(0.0, 0.0), None);
}

#[test]
fn each_notice_opens_in_the_theme_of_the_moment_and_for_the_screen_in_front() {
    let mut desk = Desk::new();
    for (theme, dark, scale) in [
        (Theme::Default, true, 1.0),
        (Theme::Paper, false, 1.5),
        (Theme::Material, true, 2.25),
        (Theme::Default, false, 1.0),
    ] {
        desk.skin = PillSkin::new(theme, dark, None);
        desk.card.surface.screen_scale = scale;
        desk.show(desk.failed());
        desk.run(1.0);
        let body = desk.card.surface.colour(10, desk.height() / 2);
        assert!(is_near_colour(body, desk.skin.fill));
    }
}

#[test]
fn a_glass_notice_shows_what_is_behind_it_and_leaves_room_for_its_shadow() {
    let mut desk = Desk::new();
    desk.skin = PillSkin::new(Theme::Glass, true, None);
    desk.card.surface.can_follow = true;
    desk.show(Notice::new("Recording cancelled."));
    let plain = layout("Recording cancelled.", &[], false);
    assert_eq!(desk.card.surface.size, (plain.width + 10, plain.height + 10));

    let frost = card_frost(desk.card.layout(), 1.0, &desk.skin);
    let (width, height) = frost.size();
    let screen = [230, 40, 20, 255].repeat(width * height);
    desk.card.surface.behind = Some(Arc::new(frost.over(&screen)));
    desk.run(1.0);
    let [blue, _, red, alpha] = desk.card.surface.pixel(12, desk.height() / 2);
    assert_eq!(alpha, 255);
    assert!(blue > 100 && u32::from(blue) > 2 * u32::from(red));
}

#[test]
fn where_windows_cannot_copy_what_is_behind_a_glass_notice_is_solid() {
    let mut desk = Desk::new();
    desk.skin = PillSkin::new(Theme::Glass, false, None);
    desk.show(Notice::new("Recording cancelled."));
    desk.run(1.0);
    assert!(desk.card.surface.pixel(12, desk.height() / 2)[3] >= 248);
}
