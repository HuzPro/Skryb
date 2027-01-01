//! Every frame in `tests/frames` was drawn by the Python pill from the state beside it in
//! `cases.tsv`; the same state has to give the same pixels here.
//!
//! `SKRYB_PILL_FRAMES` points the test at another folder of the same shape, and
//! `SKRYB_PILL_DIFFERENCES` at one to write the frames that differ to.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufReader, BufWriter};
use std::path::{Path, PathBuf};

use skryb_pill::card::CardTarget;
use skryb_pill::glass::Frost;
use skryb_pill::paint::{Painter, card_frost, pill_frost};
use skryb_pill::shape::{Button, Frame, Label};
use skryb_pill::skin::{Colourway, ContrastColours, PillSkin, Theme};

const NIGHT_SKY: ContrastColours = ContrastColours {
    window: [0, 0, 0],
    text: [255, 255, 255],
    highlight: [214, 180, 253],
    highlight_text: [43, 43, 43],
};
const DESERT: ContrastColours = ContrastColours {
    window: [255, 250, 239],
    text: [61, 61, 61],
    highlight: [144, 57, 9],
    highlight_text: [255, 245, 227],
};

struct Fields<'a>(std::str::Split<'a, char>);

impl<'a> Fields<'a> {
    fn text(&mut self) -> &'a str {
        self.0.next().expect("a case is short of a field")
    }

    fn number(&mut self) -> f64 {
        self.text().parse().unwrap()
    }

    fn flag(&mut self) -> bool {
        self.text() == "1"
    }

    fn unless_dash(&mut self) -> Option<&'a str> {
        Some(self.text()).filter(|text| *text != "-")
    }
}

/// The skin, and whether something is behind its glass.
fn skin(fields: &mut Fields) -> (PillSkin, bool) {
    let theme = Theme::named(fields.text());
    let dark = fields.flag();
    let colourway = fields.unless_dash().map(|name| Colourway::named(name).unwrap());
    let skin = PillSkin::new(theme, dark, colourway);
    let skin = match fields.unless_dash() {
        Some("night") => skin.in_contrast(NIGHT_SKY),
        Some("desert") => skin.in_contrast(DESERT),
        _ => skin,
    };
    let solid = fields.flag();
    let skin = if solid { skin.without_glass() } else { skin };
    (skin, fields.flag() && skin.glass)
}

fn frame(fields: &mut Fields) -> Frame {
    Frame {
        width: fields.number(),
        height: fields.number(),
        opacity: fields.number(),
        controls: fields.number(),
        label: fields.number(),
        words: match fields.text() {
            "Transcribing" => Label::Transcribing,
            _ => Label::LoadingModel,
        },
        levels: fields.unless_dash().map(|levels| {
            let levels: Vec<f64> = levels.split(',').map(|level| level.parse().unwrap()).collect();
            levels.try_into().unwrap()
        }),
        scroll: fields.number(),
        paused: fields.flag(),
        shimmer: Some(fields.number()).filter(|position| *position >= 0.0),
        hovered: fields.unless_dash().map(|name| match name {
            "cancel" => Button::Cancel,
            "pause" => Button::Pause,
            _ => Button::Finish,
        }),
        silent_microphone: fields.unless_dash().map(Into::into),
        countdown: fields.unless_dash().map(|text| {
            let (minutes, seconds) = text.split_once(':').unwrap();
            minutes.parse::<u32>().unwrap() * 60 + seconds.parse::<u32>().unwrap()
        }),
    }
}

/// The picture the Python side put behind its glass.
fn behind(frost: &Frost) -> Vec<u8> {
    let (width, height) = frost.size();
    (0..height)
        .flat_map(|y| {
            (0..width).flat_map(move |x| {
                [(x * 7 + y * 3) as u8, (x * x / 5 + y) as u8, (((x / 16) ^ (y / 8)) * 23) as u8, 255]
            })
        })
        .collect()
}

fn drawn(painter: &mut Painter, kind: &str, fields: &mut Fields) -> Vec<u8> {
    let scale = fields.number();
    let (skin, backed) = skin(fields);
    let mut pixels = Vec::new();
    if kind == "pill" {
        let frost = backed.then(|| pill_frost(scale, &skin));
        let backdrop = frost.map(|frost| frost.over(&behind(&frost)));
        painter.pill(&frame(fields), scale, &skin, backdrop.as_ref(), &mut pixels);
        return pixels;
    }
    let message = fields.text();
    let labels = fields.text().split('|').filter(|label| !label.is_empty());
    let labels = labels.map(str::to_owned).collect();
    let layout = painter.card_layout(message, labels, fields.flag(), skin.glass);
    let hovered = fields.unless_dash().map(|target| match target.parse::<i32>() {
        Ok(index) if index >= 0 => CardTarget::Button(index as usize),
        _ => CardTarget::Close,
    });
    painter.card(&layout, hovered, scale, &skin, &mut pixels);
    if backed {
        let frost = card_frost(&layout, scale, &skin);
        painter.glaze_card(&mut pixels, &frost.over(&behind(&frost)), &layout, scale, &skin);
    }
    pixels
}

fn read(path: &Path) -> (u32, Vec<u8>) {
    let file = BufReader::new(File::open(path).unwrap());
    let mut reader = png::Decoder::new(file).read_info().unwrap();
    let mut pixels = vec![0; reader.output_buffer_size().unwrap()];
    let info = reader.next_frame(&mut pixels).unwrap();
    (info.width, pixels)
}

fn write(path: &Path, width: u32, pixels: &[u8]) {
    let height = pixels.len() as u32 / 4 / width;
    let mut encoder = png::Encoder::new(BufWriter::new(File::create(path).unwrap()), width, height);
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    encoder.write_header().unwrap().write_image_data(pixels).unwrap();
}

#[derive(Default)]
struct Tally {
    frames: usize,
    differing: usize,
    most: u8,
    sum: u64,
    values: u64,
}

#[test]
fn every_frame_has_the_pixels_of_the_original() {
    let folder = std::env::var_os("SKRYB_PILL_FRAMES")
        .map_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/frames"), PathBuf::from);
    let differences = std::env::var_os("SKRYB_PILL_DIFFERENCES").map(PathBuf::from);
    let cases = std::fs::read_to_string(folder.join("cases.tsv")).unwrap();
    let font = Some(skryb_pill::windows_font().expect("Windows comes with Segoe UI"));
    let mut painter = Painter::new(font);
    let mut tallies: BTreeMap<String, Tally> = BTreeMap::new();
    for case in cases.lines() {
        let mut fields = Fields(case.split('\t'));
        let (kind, name) = (fields.text(), fields.text());
        let state = name.trim_end_matches(".png").splitn(3, '-').nth(2).unwrap();
        let (width, expected) = read(&folder.join(name));
        let pixels = drawn(&mut painter, kind, &mut fields);
        assert_eq!(pixels.len(), expected.len(), "{case}");
        let off = pixels.iter().zip(&expected).map(|(a, b)| a.abs_diff(*b));
        let most = off.clone().max().unwrap_or(0);
        let tally = tallies.entry(state.to_owned()).or_default();
        tally.frames += 1;
        tally.differing += usize::from(most > 0);
        tally.most = tally.most.max(most);
        tally.sum += off.map(u64::from).sum::<u64>();
        tally.values += pixels.len() as u64;
        if let Some(folder) = differences.as_ref().filter(|_| most > 0) {
            write(&folder.join(format!("{most:03}-{name}")), width, &pixels);
        }
    }
    let mut most = 0;
    for (state, tally) in &tallies {
        println!(
            "{state:15} {:5} frames, {:5} differ, at most {:3}, {:.6} on average",
            tally.frames,
            tally.differing,
            tally.most,
            tally.sum as f64 / tally.values as f64,
        );
        most = most.max(tally.most);
    }
    assert!(most <= 1, "a channel is off by {most}");
}
