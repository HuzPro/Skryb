//! Text the way Pillow's basic layout draws it: hinted by the font, on whole pixels.

use std::collections::HashMap;

use skrifa::instance::{LocationRef, Size};
use skrifa::outline::{DrawSettings, Engine, HintingInstance, HintingOptions, OutlinePen, Target};
use skrifa::raw::TableProvider;
use skrifa::raw::tables::kern::SubtableKind;
use skrifa::{FontRef, GlyphId, MetadataProvider};

use super::coverage::{self, Coverage, Spot, Step};
use super::layer::{Bounds, Layer, Rgba, over_255};

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Anchor {
    Left,
    Middle,
}

struct Glyph {
    id: GlyphId,
    /// How far the pen moves past it, in 64ths of a pixel.
    advance: i32,
    picture: Option<Coverage>,
}

/// One font at one size, with every glyph it has drawn. Without a face it writes nothing.
pub struct Font {
    face: Option<Face>,
    glyphs: HashMap<char, Glyph>,
}

struct Face {
    font: FontRef<'static>,
    size: i32,
    /// 64ths of a pixel to a font unit, as 16.16.
    scale: i64,
    /// From the baseline up to the middle between ascent and descent, in pixels.
    middle: i32,
    hinting: Option<HintingInstance>,
}

impl Face {
    fn new(font: FontRef<'static>, size: i32) -> Self {
        let units = font.head().map_or(1000, |head| i64::from(head.units_per_em())).max(1);
        let scale = (((i64::from(size) * 64) << 16) + units / 2) / units;
        let (ascent, descent) =
            font.hhea().map_or((0, 0), |hhea| (hhea.ascender().to_i16(), hhea.descender().to_i16()));
        let ascent = (scaled(ascent.into(), scale) + 63) & !63;
        let descent = scaled(descent.into(), scale) & !63;
        let hinting = HintingInstance::new(
            &font.outline_glyphs(),
            Size::new(size as f32),
            LocationRef::default(),
            HintingOptions { engine: Engine::AutoFallback, target: Target::default() },
        );
        Face {
            font,
            size,
            scale,
            middle: pixel((ascent + descent) / 2),
            hinting: hinting.inspect_err(|error| log::warn!("The pill's font can't be hinted: {error}")).ok(),
        }
    }

    fn glyph(&self, letter: char) -> Glyph {
        let id = self.font.charmap().map(letter).unwrap_or_default();
        let mut outline = Outline::default();
        let mut advance = None;
        if let Some(glyph) = self.font.outline_glyphs().get(id) {
            let settings = match &self.hinting {
                Some(hinting) => DrawSettings::hinted(hinting, false),
                None => DrawSettings::unhinted(Size::new(self.size as f32), LocationRef::default()),
            };
            match glyph.draw(settings, &mut outline) {
                Ok(metrics) => advance = metrics.advance_width,
                Err(error) => log::warn!("The pill's font can't draw {letter:?}: {error}"),
            }
        }
        let advance = advance.map_or_else(
            || {
                let metrics = self.font.glyph_metrics(Size::unscaled(), LocationRef::default());
                let units = metrics.advance_width(id).unwrap_or(0.0);
                pixel(scaled(units as i32, self.scale)) * 64
            },
            |advance| (advance * 64.0).round() as i32,
        );
        Glyph { id, advance, picture: coverage::render(&outline.0) }
    }

    /// Pillow adds kerning worked out in whole pixels to an advance in 64ths of one.
    fn kerning(&self, left: GlyphId, right: GlyphId) -> i32 {
        if left == GlyphId::NOTDEF || right == GlyphId::NOTDEF {
            return 0;
        }
        let Ok(kern) = self.font.kern() else {
            return 0;
        };
        let units: i32 = kern
            .subtables()
            .flatten()
            .filter(|table| table.is_horizontal() && !table.is_cross_stream())
            .filter_map(|table| match table.kind() {
                Ok(SubtableKind::Format0(pairs)) => pairs.kerning(left, right),
                _ => None,
            })
            .sum();
        pixel(scaled(units, self.scale))
    }
}

impl Font {
    pub fn new(font: Option<FontRef<'static>>, size: i32) -> Self {
        Font { face: font.map(|font| Face::new(font, size)), glyphs: HashMap::new() }
    }

    fn load(&mut self, text: &str) {
        let Some(face) = &self.face else {
            return;
        };
        for letter in text.chars() {
            self.glyphs.entry(letter).or_insert_with(|| face.glyph(letter));
        }
    }

    /// Each letter of loaded `text` with how far it moves the pen.
    fn laid_out<'a>(&'a self, text: &'a str) -> impl Iterator<Item = (&'a Glyph, i32)> {
        let glyphs = || text.chars().filter_map(|letter| self.glyphs.get(&letter));
        glyphs().zip(glyphs().skip(1).map(Some).chain([None])).map(|(glyph, next)| {
            let closer = match (&self.face, next) {
                (Some(face), Some(next)) => face.kerning(glyph.id, next.id),
                _ => 0,
            };
            (glyph, glyph.advance + closer)
        })
    }

    /// How wide `text` is, in pixels.
    pub fn width(&mut self, text: &str) -> f64 {
        self.load(text);
        let width: i32 = self.laid_out(text).map(|(_, advance)| advance).sum();
        f64::from(width) / 64.0
    }

    /// Draw `text` with its vertical middle at `y`, starting or centred at `x`.
    pub fn draw(&mut self, layer: &mut Layer<Rgba>, text: &str, x: f64, y: f64, anchor: Anchor, colour: Rgba) {
        if text.is_empty() {
            return;
        }
        self.load(text);
        // The text's own box: its pen line and every glyph, y upwards from the baseline.
        let mut bounds = (0, 0, 0, 0);
        let mut pen = 0;
        for (glyph, advance) in self.laid_out(text) {
            let left = pixel(pen);
            pen += advance;
            bounds.2 = bounds.2.max(pixel(pen));
            if let Some(picture) = &glyph.picture {
                bounds.0 = bounds.0.min(left + picture.left);
                bounds.1 = bounds.1.min(picture.top - picture.mask.height());
                bounds.2 = bounds.2.max(left + picture.left + picture.mask.width());
                bounds.3 = bounds.3.max(picture.top);
            }
        }
        let (left, bottom, right, top) = bounds;
        let anchored = match anchor {
            Anchor::Left => 0,
            Anchor::Middle => pixel(pen / 2),
        };
        let (across, down) = (x.fract() as f32, y.fract() as f32);
        let width = right - left + across.ceil() as i32;
        let height = top - bottom + down.ceil() as i32;
        if width <= 0 || height <= 0 {
            return;
        }

        let mut mask = Layer::new(width, height);
        let start_x = ((-left as f32 + across) * 64.0).round() as i32;
        let start_y = ((-top as f32 - down) * 64.0).round() as i32;
        let mut pen = start_x;
        for (glyph, advance) in self.laid_out(text) {
            if let Some(picture) = &glyph.picture {
                let at = (pixel(pen) + picture.left, -(pixel(start_y) + picture.top));
                add(&mut mask, &picture.mask, at);
            }
            pen += advance;
        }
        mask.mark(Bounds { left: 0, top: 0, right: width, bottom: height });
        layer.stamp(
            x as i32 - anchored + left,
            y as i32 + self.face.as_ref().map_or(0, |face| face.middle) - top,
            &mask,
            colour,
        );
    }
}

/// Glyphs that overlap cover more together than either does.
fn add(mask: &mut Layer<u8>, glyph: &Layer<u8>, (x, y): (i32, i32)) {
    let first = (-x).max(0);
    let last = glyph.width().min(mask.width() - x);
    if first >= last {
        return;
    }
    for row in (-y).max(0)..glyph.height().min(mask.height() - y) {
        let from = &glyph.row(row)[first as usize..last as usize];
        let to = &mut mask.row_mut(row + y)[(first + x) as usize..(last + x) as usize];
        for (to, &from) in to.iter_mut().zip(from) {
            if from != 0 {
                let kept = over_255(u32::from(*to) * (255 - u32::from(from)));
                *to = (u32::from(from) + kept).min(255) as u8;
            }
        }
    }
}

/// 64ths of a pixel to the nearest whole one.
fn pixel(value: i32) -> i32 {
    (value + 32) >> 6
}

/// Font units to 64ths of a pixel, halves away from zero.
fn scaled(units: i32, scale: i64) -> i32 {
    let product = i64::from(units) * scale;
    ((product + 0x8000 + (product >> 63)) >> 16) as i32
}

#[derive(Default)]
struct Outline(Vec<Step>);

fn spot(x: f32, y: f32) -> Spot {
    ((x * 64.0).round() as i32, (y * 64.0).round() as i32)
}

/// The point the font leaves out between two controls. FreeType works it out after moving the
/// glyph to where every coordinate is positive, so it rounds down; the pen's rounds to zero.
fn implied(point: Spot, before: Spot, after: Spot) -> Spot {
    let (x, y) = (before.0 + after.0, before.1 + after.1);
    if point == (x / 2, y / 2) { (x >> 1, y >> 1) } else { point }
}

impl OutlinePen for Outline {
    fn move_to(&mut self, x: f32, y: f32) {
        self.0.push(Step::Move(spot(x, y)));
    }

    fn line_to(&mut self, x: f32, y: f32) {
        self.0.push(Step::Line(spot(x, y)));
    }

    fn quad_to(&mut self, control_x: f32, control_y: f32, x: f32, y: f32) {
        let control = spot(control_x, control_y);
        if let Some(Step::Curve(before, point)) = self.0.last_mut() {
            *point = implied(*point, *before, control);
        }
        self.0.push(Step::Curve(control, spot(x, y)));
    }

    // Only PostScript outlines have these, and none of the fonts the pill opens is one.
    fn curve_to(&mut self, _: f32, _: f32, _: f32, _: f32, x: f32, y: f32) {
        self.line_to(x, y);
    }

    fn close(&mut self) {
        let Some(first) = self.0.iter().rposition(|step| matches!(step, Step::Move(_))) else {
            return;
        };
        let contour = &mut self.0[first..];
        let Step::Move(mut start) = contour[0] else {
            return;
        };
        if let [_, Step::Curve(after, _), .., Step::Curve(before, end)] = contour
            && *end == start
        {
            start = implied(start, *before, *after);
            *end = start;
            contour[0] = Step::Move(start);
        }
        self.0.push(Step::Line(start));
    }
}
