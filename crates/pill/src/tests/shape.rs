use crate::shape::{
    Button, CANVAS_HEIGHT, CANVAS_WIDTH, COLLAPSED_SIZE, Circles, Frame, PILL_SIZE, PillPosition, WorkArea,
    countdown_text, pill_box, whole_seconds_left,
};

use super::is_near;

const BELOW: i32 = CANVAS_HEIGHT + 26;

// As Windows reports them, with the taskbar taken off, some left of or above the primary one.
const WORK_AREAS: [WorkArea; 6] = [
    [0, 0, 1920, 1040],
    [0, 0, 1921, 1033],
    [-2560, -360, 0, 1080],
    [1920, 0, 3360, 860],
    [0, 0, 1366, 728],
    [3840, 0, 7680, 2120],
];

fn at(across: f64, down: f64) -> PillPosition {
    PillPosition { across, down }
}

#[test]
fn the_pill_grows_upward_from_a_fixed_bottom_edge_inside_its_canvas() {
    let small = pill_box(COLLAPSED_SIZE.0, COLLAPSED_SIZE.1);
    let large = pill_box(PILL_SIZE.0, PILL_SIZE.1);

    assert_eq!(small[3], large[3]);
    assert!(large[1] < small[1]);
    assert!(large[0] >= 0.0 && large[1] >= 0.0);
    assert!(large[2] <= f64::from(CANVAS_WIDTH) && large[3] <= f64::from(CANVAS_HEIGHT));
}

#[test]
fn the_buttons_sit_cancel_then_pause_then_finish_without_touching() {
    let circles = Circles::of(&Frame::recording());

    assert!(circles.cancel.x < circles.pause.x);
    assert!(circles.finish.x - circles.pause.x > circles.pause.radius + circles.finish.radius);
}

#[test]
fn each_button_answers_a_click_on_its_centre_and_the_clear_margin_none() {
    let frame = Frame::recording();
    for button in Button::ALL {
        let circle = Circles::of(&frame).of_button(button);

        assert_eq!(frame.button_at(circle.x, circle.y), Some(button));
    }
    assert_eq!(frame.button_at(1.0, 1.0), None);
}

#[test]
fn half_faded_buttons_do_not_answer_clicks() {
    let frame = Frame { controls: 0.5, ..Frame::recording() };
    let finish = Circles::of(&frame).finish;

    assert_eq!(frame.button_at(finish.x, finish.y), None);
}

#[test]
fn a_moving_fading_or_named_microphone_pill_is_drawn_whole() {
    let still = Frame::recording();
    assert!(still.is_settled_recording());
    let changed: [fn(&mut Frame); 4] = [
        |frame| frame.width += 2.0,
        |frame| frame.opacity = 0.9,
        |frame| frame.label = 0.2,
        |frame| frame.silent_microphone = Some("Desk microphone".into()),
    ];
    for change in changed {
        let mut frame = still.clone();
        change(&mut frame);

        assert!(!frame.is_settled_recording());
    }
}

#[test]
fn the_usual_place_is_centred_above_the_taskbar_on_every_screen() {
    for work in WORK_AREAS {
        let [left, _, right, bottom] = work;
        let centred = left + (right - left - CANVAS_WIDTH) / 2;

        assert_eq!(PillPosition::default().origin(work), (centred, bottom - BELOW));
    }
}

#[test]
fn every_pixel_on_a_screen_survives_being_saved_and_restored() {
    for work in WORK_AREAS {
        let [left, top, right, bottom] = work;
        for x in (left..=right - CANVAS_WIDTH).step_by(7) {
            for y in (top..=bottom - BELOW).step_by(53) {
                assert_eq!(PillPosition::of((x, y), work).origin(work), (x, y));
            }
        }
    }
}

#[test]
fn a_spot_on_one_screen_lands_on_the_same_spot_of_another() {
    let (laptop, big) = (WORK_AREAS[4], WORK_AREAS[2]);

    let position = PillPosition::of(at(0.25, 0.4).origin(laptop), laptop);
    let (x, y) = position.origin(big);

    assert!(is_near(f64::from(x + 2560) / f64::from(2560 - CANVAS_WIDTH), 0.25, 0.001));
    assert!(is_near(f64::from(y + 360) / f64::from(1440 - BELOW), 0.4, 0.002));
}

#[test]
fn off_the_edge_means_at_the_edge() {
    let work = WORK_AREAS[0];

    assert_eq!(PillPosition::of((-9999, -9999), work), at(0.0, 0.0));
    assert_eq!(PillPosition::of((9999, 9999), work), at(1.0, 1.0));
    for nonsense in [at(-3.0, 0.5), at(0.5, 7.5), at(f64::INFINITY, f64::NEG_INFINITY), at(f64::NAN, f64::NAN)] {
        let (x, y) = nonsense.origin(work);
        assert!((0..=1920 - CANVAS_WIDTH).contains(&x) && (0..=1040 - BELOW).contains(&y));
    }
}

#[test]
fn a_screen_narrower_than_the_pill_pins_it_to_the_corner() {
    let tiny = [10, 20, 100, 60];

    assert_eq!(at(0.7, 0.7).origin(tiny), (10, 20));
    assert_eq!(PillPosition::of((10, 20), tiny), PillPosition::default());
}

#[test]
fn the_countdown_rounds_up_to_whole_seconds() {
    for (seconds, text) in [
        (30.0, "0:30"),
        (29.2, "0:30"),
        (0.4, "0:01"),
        (0.0, "0:00"),
        (-5.0, "0:00"),
        (61.0, "1:01"),
        (600.0, "10:00"),
        (f64::NAN, "0:00"),
        (f64::INFINITY, "0:00"),
    ] {
        assert_eq!(countdown_text(whole_seconds_left(seconds)), text);
    }
}
