use std::collections::HashSet;

use super::painter;
use crate::card::CardTarget;
use crate::glass::Frost;
use crate::paint::Painter;
use crate::shape::{Button, CANVAS_HEIGHT, CANVAS_WIDTH, Circles, Frame, Label, PILL_SIZE, pill_box, scaled_size};
use crate::skin::{Colourway, ContrastColours, PillSkin, Rgb, Theme};

const NIGHT_SKY: ContrastColours = ContrastColours {
    window: [0, 0, 0],
    text: [255, 255, 255],
    highlight: [214, 180, 253],
    highlight_text: [43, 43, 43],
};
/// Above the buttons and the bars.
const BARE: (i32, i32) = (74, 19);

struct Picture {
    width: usize,
    scale: f64,
    /// Premultiplied blue, green, red and alpha.
    pixels: Vec<u8>,
}

impl Picture {
    fn at(&self, x: i32, y: i32) -> [u8; 4] {
        let across = |value: i32| (f64::from(value) * self.scale) as usize;
        let at = (across(y) * self.width + across(x)) * 4;
        self.pixels[at..at + 4].try_into().unwrap()
    }

    /// The columns and rows of the pixels that `is_wanted`.
    fn spots(&self, is_wanted: impl Fn([u8; 4]) -> bool) -> Vec<(usize, usize)> {
        let pixels = self.pixels.as_chunks::<4>().0.iter().enumerate();
        pixels
            .filter(|(_, pixel)| is_wanted(**pixel))
            .map(|(index, _)| (index % self.width, index / self.width))
            .collect()
    }

    /// How many of its solid pixels are nearly `colour`.
    fn count(&self, colour: Rgb) -> usize {
        let [red, green, blue] = colour;
        let is_like = |pixel: [u8; 4]| {
            pixel[3] > 200
                && [blue, green, red].iter().zip(pixel).all(|(wanted, channel)| wanted.abs_diff(channel) <= 40)
        };
        self.spots(is_like).len()
    }
}

fn brand() -> PillSkin {
    PillSkin::new(Theme::Default, true, Some(Colourway::Green))
}

fn draw(painter: &mut Painter, frame: &Frame, scale: f64, skin: &PillSkin) -> Picture {
    let mut pixels = Vec::new();
    painter.pill(frame, scale, skin, None, &mut pixels);
    let (width, height) = scaled_size(CANVAS_WIDTH, CANVAS_HEIGHT, scale);
    assert_eq!(pixels.len(), width * height * 4);
    Picture { width, scale, pixels }
}

fn drawn(frame: &Frame) -> Picture {
    draw(&mut painter(), frame, 1.0, &brand())
}

fn talking(level: f64) -> Frame {
    Frame { levels: Some([level; 13]), ..Frame::recording() }
}

fn furthest(first: &[u8], second: &[u8]) -> u8 {
    assert_eq!(first.len(), second.len());
    first.iter().zip(second).map(|(a, b)| a.abs_diff(*b)).max().unwrap()
}

#[test]
fn a_fully_faded_pill_is_nothing_and_the_corners_of_a_full_one_let_clicks_through() {
    let faded = Frame { opacity: 0.0, ..talking(0.5) };
    assert!(drawn(&faded).pixels.iter().all(|value| *value == 0));
    let picture = drawn(&talking(0.8));
    assert_eq!(picture.at(0, 0), [0; 4]);
    assert_eq!(picture.at(CANVAS_WIDTH - 1, CANVAS_HEIGHT - 1), [0; 4]);
}

#[test]
fn drawing_only_the_bars_gives_the_picture_that_drawing_everything_gives() {
    let mut painter = painter();
    for theme in Theme::ALL {
        let skin = PillSkin::new(theme, true, None);
        for scale in [1.0, 1.25, 2.0] {
            for step in 0..3 {
                let mut frame = talking(0.0);
                frame.levels = Some(std::array::from_fn(|bar| ((bar * 5 + step * 3) % 13) as f64 / 12.0));
                // At exact thirds a bar's edge falls between two of the drawing's own pixels.
                frame.scroll = [0.15, 0.4, 0.85][step];
                frame.countdown = (step % 2 == 0).then_some(29);
                let quick = draw(&mut painter, &frame, scale, &skin);
                let mut whole = Vec::new();
                painter.whole_pill(&frame, scale, &skin, &mut whole);
                assert!(furthest(&quick.pixels, &whole) <= 3, "{theme:?} at {scale}");
            }
        }
    }
}

#[test]
fn the_row_slides_by_fractions_of_a_slot_between_slices() {
    let mut painter = painter();
    let pictures: HashSet<Vec<u8>> = (0..8)
        .map(|step| {
            let mut frame = talking(0.0);
            frame.levels = Some(std::array::from_fn(|bar| bar as f64 / 12.0));
            frame.scroll = f64::from(step) / 8.0;
            draw(&mut painter, &frame, 1.0, &brand()).pixels
        })
        .collect();
    assert_eq!(pictures.len(), 8);
}

#[test]
fn a_paused_pill_and_each_hovered_button_look_different() {
    let paused = Frame { paused: true, ..talking(0.5) };
    let hovered = Button::ALL.map(|button| Frame { hovered: Some(button), ..talking(0.5) });
    let pictures: HashSet<Vec<u8>> =
        [talking(0.5), paused].iter().chain(&hovered).map(|frame| drawn(frame).pixels).collect();
    assert_eq!(pictures.len(), 5);
}

#[test]
fn fading_buttons_never_punch_holes_through_the_pill() {
    for controls in [0.0, 0.2, 0.5, 0.8] {
        let frame = Frame { width: 180.0, height: 40.0, controls, label: 0.5, ..Frame::recording() };
        let picture = drawn(&frame);
        for button in Button::ALL {
            let circle = Circles::of(&frame).of_button(button);
            assert!(picture.at(circle.x.round() as i32, circle.y.round() as i32)[3] > 240);
        }
    }
}

fn is_amber([blue, green, red, alpha]: [u8; 4]) -> bool {
    alpha > 200 && red > 200 && green > 120 && green < 210 && blue < 110
}

#[test]
fn any_microphone_name_fits_between_the_buttons() {
    let long = "USB ".repeat(60);
    for name in ["Windows default", "Gerät für Café ✓", &long, "\u{200b}\u{200b}", "", "x"] {
        let frame = Frame { silent_microphone: Some(name.into()), ..talking(1.0) };
        let circles = Circles::of(&frame);
        let amber = drawn(&frame).spots(is_amber);
        assert!(amber.len() > 50);
        let left = circles.cancel.x + circles.cancel.radius;
        let right = circles.pause.x - circles.pause.radius;
        assert!(amber.iter().all(|(x, _)| left < *x as f64 && (*x as f64) < right));
    }
}

#[test]
fn the_countdown_sits_beside_the_bars_and_a_silent_microphone_outranks_it() {
    let counting = Frame { countdown: Some(30), ..talking(1.0) };
    assert!(drawn(&talking(1.0)).spots(is_amber).is_empty());
    assert!(drawn(&counting).spots(is_amber).len() > 20);
    assert!(drawn(&counting).count(brand().wave) > 0);

    let silent = |countdown| Frame { silent_microphone: Some("Blue Yeti".into()), countdown, ..talking(1.0) };
    assert!(drawn(&silent(Some(30))).pixels == drawn(&silent(None)).pixels);
}

#[test]
fn every_theme_keeps_the_pills_size_and_place_but_for_the_shadow_of_glass() {
    let edges = |picture: Picture| {
        let spots = picture.spots(|pixel| pixel[3] > 0);
        let columns = || spots.iter().map(|spot| spot.0 as i32);
        let rows = || spots.iter().map(|spot| spot.1 as i32);
        [columns().min(), rows().min(), columns().max(), rows().max()].map(Option::unwrap)
    };
    let plain = edges(drawn(&Frame::recording()));
    for theme in Theme::ALL {
        for dark in [true, false] {
            let skin = PillSkin::new(theme, dark, None);
            let themed = edges(draw(&mut painter(), &Frame::recording(), 1.0, &skin));
            let (sides, below) = if skin.glass { (4, 6) } else { (1, 1) };
            assert!((themed[1] - plain[1]).abs() <= 1);
            assert!((-1..=sides).contains(&(plain[0] - themed[0])));
            assert!((-1..=sides).contains(&(themed[2] - plain[2])));
            assert!((-1..=below).contains(&(themed[3] - plain[3])));
        }
    }
}

#[test]
fn material_and_paper_have_squarer_corners_than_the_capsule() {
    let [left, top, _, _] = pill_box(PILL_SIZE.0, PILL_SIZE.1).map(|edge| edge as i32);
    let corner = |theme| {
        let skin = PillSkin::new(theme, true, None);
        draw(&mut painter(), &Frame::recording(), 1.0, &skin).at(left + 4, top + 4)[3]
    };
    assert_eq!(corner(Theme::Default), 0);
    assert!(corner(Theme::Material) > 0);
    assert!(corner(Theme::Paper) > 0);
}

fn sweeping(position: Option<f64>) -> Frame {
    Frame { shimmer: position, ..Frame::transcribing(Label::Transcribing) }
}

#[test]
fn the_sweep_only_darkens_a_light_pill_and_only_lifts_a_dark_one() {
    let mut painter = painter();
    for (theme, dark) in Theme::ALL.into_iter().flat_map(|theme| [(theme, true), (theme, false)]) {
        let skin = PillSkin::new(theme, dark, None);
        let still = draw(&mut painter, &sweeping(None), 1.0, &skin).pixels;
        for position in [0.0, 0.3, 0.5, 1.0] {
            let lit = draw(&mut painter, &sweeping(Some(position)), 1.0, &skin).pixels;
            let mut pairs = lit.iter().zip(&still);
            assert!(lit != still || position != 0.5);
            assert!(pairs.all(|(lit, still)| if skin.light { lit <= still } else { lit >= still }));
        }
    }
}

#[test]
fn the_sweep_leaves_the_words_of_a_contrast_theme_as_readable_as_they_were() {
    let skin = brand().in_contrast(NIGHT_SKY);
    let mut painter = painter();
    let still = draw(&mut painter, &sweeping(None), 1.0, &skin).pixels;
    for position in [0.0, 0.3, 0.5, 1.0] {
        let lit = draw(&mut painter, &sweeping(Some(position)), 1.0, &skin).pixels;
        assert!(furthest(&lit, &still) <= 12);
    }
}

#[test]
fn in_a_contrast_theme_the_border_is_two_pixels_thick_and_every_button_has_one() {
    for theme in Theme::ALL {
        let skin = PillSkin::new(theme, true, None).in_contrast(NIGHT_SKY);
        let picture = draw(&mut painter(), &Frame::recording(), 2.0, &skin);
        let top = pill_box(PILL_SIZE.0, PILL_SIZE.1)[1] as i32;
        let column = [0, 1, 2, 3].map(|row| picture.at(BARE.0, top + row));
        assert!(column[..2].iter().all(|pixel| pixel.iter().all(|value| *value >= 243)));
        assert!(column[2..].iter().all(|pixel| pixel[0] <= 12 && pixel[3] >= 243));

        let white = |hovered| {
            let frame = Frame { hovered, ..Frame::recording() };
            draw(&mut painter(), &frame, 1.0, &skin).count(NIGHT_SKY.text)
        };
        for button in Button::ALL {
            assert!(white(Some(button)) > white(None));
        }
    }
}

#[test]
fn in_a_contrast_theme_the_notices_buttons_get_a_thicker_border_under_the_pointer() {
    let skin = brand().in_contrast(NIGHT_SKY);
    let mut painter = painter();
    let labels = vec!["Transcribe anyway".to_owned(), "Open history".to_owned()];
    let layout = painter.card_layout("Recording cancelled.", labels, true, false);
    let mut white = |hovered| {
        let mut pixels = Vec::new();
        painter.card(&layout, hovered, 1.0, &skin, &mut pixels);
        let picture = Picture { width: layout.width as usize, scale: 1.0, pixels };
        picture.count(NIGHT_SKY.text)
    };
    let plain = white(None);
    for target in [CardTarget::Button(0), CardTarget::Button(1), CardTarget::Close] {
        assert!(white(Some(target)) > plain);
    }
}

#[test]
fn a_notice_is_drawn_in_the_pills_own_colour() {
    let mut painter = painter();
    let pill = draw(&mut painter, &Frame::transcribing(Label::Transcribing), 1.0, &brand());
    let layout = painter.card_layout("Transcription failed.", vec!["Retry".to_owned()], true, false);
    let mut pixels = Vec::new();
    painter.card(&layout, None, 1.0, &brand(), &mut pixels);
    let notice = Picture { width: layout.width as usize, scale: 1.0, pixels };
    assert!(furthest(&notice.at(26, 4), &pill.at(BARE.0, BARE.1)) <= 1);
}

#[test]
fn letting_go_of_what_it_kept_changes_no_picture() {
    let mut painter = painter();
    for frame in [talking(0.7), sweeping(Some(0.4))] {
        let before = draw(&mut painter, &frame, 1.5, &brand()).pixels;
        painter.forget();
        assert!(draw(&mut painter, &frame, 1.5, &brand()).pixels == before);
    }
}

#[test]
fn glass_catches_more_light_along_its_top_rim_than_its_sides() {
    let frame = Frame { controls: 0.0, ..Frame::recording() };
    let picture = draw(&mut painter(), &frame, 1.0, &PillSkin::new(Theme::Glass, true, None));
    let [left, top, right, bottom] = pill_box(PILL_SIZE.0, PILL_SIZE.1).map(|edge| edge as i32);
    let brightness = |x, y| {
        let [blue, green, red, alpha] = picture.at(x, y).map(u32::from);
        (blue + green + red) * 255 / alpha
    };
    assert!(brightness((left + right) / 2, top) > brightness(left + 1, (top + bottom) / 2) + 60);
}

fn frosted(scale: f64, screen: impl Fn(usize, usize) -> u8) -> (usize, Vec<u8>) {
    let (width, height) = scaled_size(CANVAS_WIDTH, CANVAS_HEIGHT, scale);
    let frost = Frost::new((width, height), pill_box(PILL_SIZE.0, PILL_SIZE.1), 24.0, scale);
    let pixels: Vec<u8> = (0..height)
        .flat_map(|y| (0..width).map(move |x| (x, y)))
        .flat_map(|(x, y)| [screen(x, y), screen(x, y), screen(x, y), 255])
        .collect();
    let backdrop = frost.over(&pixels);
    (width, backdrop.pixels.iter().map(|pixel| pixel[0]).collect())
}

#[test]
fn frosting_makes_a_hard_edge_behind_the_glass_soft() {
    let half = CANVAS_WIDTH as usize / 2;
    let (width, frost) = frosted(1.0, |x, _| if x < half { 0 } else { 255 });
    let row = (CANVAS_HEIGHT as usize / 2 + 8) * width;
    let middle = &frost[row + half - 6..row + half + 6];
    assert!(20 < middle[3] && middle[3] < middle[8] && middle[8] < 235);
    assert!(middle.is_sorted());
}

#[test]
fn near_its_rim_the_glass_shows_what_is_a_little_further_out() {
    let [left, top, right, bottom] = pill_box(PILL_SIZE.0, PILL_SIZE.1);
    for scale in [1.0, 1.5] {
        let (width, frost) = frosted(scale, |_, y| y as u8);
        let across = ((left + right) / 2.0 * scale).round() as usize;
        let shift = |down: f64| {
            let row = (down * scale).round() as usize;
            f64::from(frost[row * width + across]) - row as f64
        };
        assert!(shift(top + 1.5) < -2.0 * scale);
        assert!(shift(bottom - 1.5) > 2.0 * scale);
        assert!(shift((top + bottom) / 2.0).abs() <= 1.0);
    }
}
