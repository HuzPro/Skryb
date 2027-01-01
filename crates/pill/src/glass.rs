//! The glass theme: light caught along the rim, a soft shadow, and what is behind the pill
//! blurred and bent at its edge.

use crate::draw::blur;
use crate::draw::layer::{Bounds, Layer, Rgba};
use crate::draw::resample::shrink_mask;
use crate::draw::shapes::rounded_rectangle;
use crate::shape::Edges;
use crate::skin::PillSkin;

const SHADOW_DROP: i32 = 2;
const SHADOW_BLUR: f32 = 3.0;
const SHADOW_STRENGTH: f64 = 0.35;
/// The shadow is cut off where it fades, so only pixels close to the pill take its clicks.
const SHADOW_FLOOR: f64 = 10.0;

const FROST_BLUR: f64 = 7.0;
const LENS_BAND: f32 = 10.0;
const LENS_SHIFT: f64 = 8.0;

/// Where a glass body goes on its supersampled layer, in whole pixels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BodyPlace {
    pub size: (i32, i32),
    pub corners: [i32; 4],
    pub radius: i32,
}

impl BodyPlace {
    /// A body that is still settling draws as the settled one.
    pub fn new(size: (i32, i32), corners: Edges, radius: f64) -> Self {
        BodyPlace {
            size,
            corners: corners.map(|edge| edge.round_ties_even() as i32),
            radius: radius.round_ties_even() as i32,
        }
    }

    fn shape(&self, inset: i32) -> Layer<u8> {
        let [left, top, right, bottom] = self.corners;
        let mut shape = Layer::new(self.size.0, self.size.1);
        rounded_rectangle(
            &mut shape,
            [left + inset, top + inset, right - inset, bottom - inset].map(f64::from),
            f64::from((self.radius - inset).max(0)),
            255,
            None,
        );
        shape
    }
}

pub fn draw_body(place: BodyPlace, supersample: i32, skin: &PillSkin) -> Layer<Rgba> {
    let (width, height) = place.size;
    let body = place.shape(0);
    let inner = place.shape(supersample);
    let shadow = shadow_of(&body, supersample);
    let mut layer: Layer<Rgba> = Layer::new(width, height);
    layer.mark(Bounds { left: 0, top: 0, right: width, bottom: height });
    for y in 0..height {
        let row = &shadow[(y * width) as usize..((y + 1) * width) as usize];
        for (pixel, shade) in layer.row_mut(y).iter_mut().zip(row) {
            pixel[3] = shade[0];
        }
    }
    let [red, green, blue] = skin.fill;
    rounded_rectangle(
        &mut layer,
        place.corners.map(f64::from),
        f64::from(place.radius),
        [red, green, blue, skin.fill_alpha],
        None,
    );

    let mut rim_colour = Layer::new(width, height);
    let mut light = Layer::new(width, height);
    let (top, bottom) = (place.corners[1], place.corners[3]);
    for y in top.max(0)..=bottom.min(height - 1) {
        let (sheen, rim) = light_at(y, top, bottom, skin.light);
        let whole_row = Bounds { left: 0, top: y, right: width, bottom: y + 1 };
        rim_colour.mark(whole_row);
        light.mark(whole_row);
        let shapes = body.row(y).iter().zip(inner.row(y));
        let layers = rim_colour.row_mut(y).iter_mut().zip(light.row_mut(y));
        for ((&body, &inner), (rim_pixel, light_pixel)) in shapes.zip(layers) {
            let edge = body.saturating_sub(inner);
            let [red, green, blue, alpha] = skin.border;
            *rim_pixel = [red, green, blue, times(edge, alpha)];
            let shine = times(inner, sheen).saturating_add(times(edge, rim));
            *light_pixel = [255, 255, 255, shine];
        }
    }
    layer.composite(&rim_colour);
    layer.composite(&light);
    layer
}

fn times(a: u8, b: u8) -> u8 {
    (u32::from(a) * u32::from(b) / 255) as u8
}

fn shadow_of(body: &Layer<u8>, supersample: i32) -> Vec<[u8; 1]> {
    let (width, height) = (body.width(), body.height());
    let drop = SHADOW_DROP * supersample;
    let mut shadow: Vec<[u8; 1]> =
        (0..height).flat_map(|y| body.row((y - drop).rem_euclid(height)).iter().map(|&value| [value])).collect();
    blur::gaussian(&mut shadow, width as usize, height as usize, SHADOW_BLUR * supersample as f32);
    let faint: [u8; 256] = std::array::from_fn(|value| {
        let value = value as f64 * SHADOW_STRENGTH;
        if value < SHADOW_FLOOR { 0 } else { value.round_ties_even() as u8 }
    });
    let covered = (0..height).flat_map(|y| body.row(y));
    for (shade, &covered) in shadow.iter_mut().zip(covered) {
        shade[0] = faint[usize::from(shade[0].saturating_sub(covered))];
    }
    shadow
}

/// How brightly the sheen and the rim are lit in row `y`: a sheen over the top half, and a rim
/// brightest along the top edge and a little along the bottom.
fn light_at(y: i32, top: i32, bottom: i32, light: bool) -> (u8, u8) {
    let (sheen, rim) = if light { (70.0, [255.0, 110.0, 150.0]) } else { (34.0, [210.0, 70.0, 120.0]) };
    let down = ((y - top) as f32 / (bottom - top).max(1) as f32).clamp(0.0, 1.0);
    let fading = (1.0 - down / 0.5).clamp(0.0, 1.0);
    let sheen: f32 = fading * fading * sheen;
    let down = f64::from(down);
    let rim: f64 = if down < 0.5 {
        (rim[1] - rim[0]) / 0.5 * down + rim[0]
    } else {
        (rim[2] - rim[1]) / 0.5 * (down - 0.5) + rim[1]
    };
    (sheen.round_ties_even() as u8, rim.round_ties_even() as u8)
}

/// What is behind a window, as its glass shows it.
pub struct Backdrop {
    pub size: (usize, usize),
    /// Blue, green, red.
    pub pixels: Vec<[u8; 3]>,
}

/// Turns copies of the screen behind one window into its backdrop.
#[derive(Clone)]
pub struct Frost {
    size: (usize, usize),
    blur: f32,
    /// For each pixel, the one it shows: near the rim, one a little further out.
    seen: Vec<u32>,
}

impl Frost {
    /// For a body at `edges` with corners of `radius`, in the design's pixels, in a window of
    /// `size` screen pixels.
    pub fn new(size: (usize, usize), edges: Edges, radius: f64, scale: f64) -> Frost {
        let (width, height) = size;
        let [left, top, right, bottom] = edges;
        let (middle_x, middle_y) = (((left + right) / 2.0) as f32, ((top + bottom) / 2.0) as f32);
        let straight_x = ((right - left) / 2.0 - radius) as f32;
        let straight_y = ((bottom - top) / 2.0 - radius) as f32;
        let farthest = (LENS_SHIFT * scale) as f32;
        let mut seen = Vec::with_capacity(width * height);
        for row in 0..height {
            let down = (row as f32 + 0.5) / scale as f32 - middle_y;
            let past_y = down.abs() - straight_y;
            for column in 0..width {
                let across = (column as f32 + 0.5) / scale as f32 - middle_x;
                let past_x = across.abs() - straight_x;
                let (corner_x, corner_y) = (past_x.max(0.0), past_y.max(0.0));
                let corner = corner_x.hypot(corner_y);
                // To the rim, negative inside.
                let distance = corner + past_x.max(past_y).min(0.0) - radius as f32;
                let nearness = if distance < 0.0 { (1.0 + distance / LENS_BAND).clamp(0.0, 1.0) } else { 0.0 };
                let shift = farthest * (nearness * nearness);
                let (out_x, out_y) = if corner > 1e-6 {
                    (corner_x / corner, corner_y / corner)
                } else {
                    let sideways = past_x >= past_y;
                    (f32::from(sideways), f32::from(!sideways))
                };
                let from = |at: usize, out: f32, side: f32, size: usize| {
                    let side = if side == 0.0 { 0.0 } else { side.signum() };
                    let source = (at as f32 + out * side * shift).round_ties_even();
                    source.clamp(0.0, (size - 1) as f32) as u32
                };
                let x = from(column, out_x, across, width);
                let y = from(row, out_y, down, height);
                seen.push(y * width as u32 + x);
            }
        }
        Frost { size, blur: (FROST_BLUR * scale) as f32, seen }
    }

    pub fn size(&self) -> (usize, usize) {
        self.size
    }

    /// `screen` is what is behind the window, as BGRA.
    pub fn over(&self, screen: &[u8]) -> Backdrop {
        let mut pixels: Vec<[u8; 3]> = screen.chunks_exact(4).map(|pixel| [pixel[0], pixel[1], pixel[2]]).collect();
        blur::gaussian(&mut pixels, self.size.0, self.size.1, self.blur);
        Backdrop { size: self.size, pixels: self.seen.iter().map(|&at| pixels[at as usize]).collect() }
    }
}

/// How much of each screen pixel a body covers, 0 to 1.
pub fn coverage(place: BodyPlace, size: (usize, usize)) -> Vec<f32> {
    shrink_mask(&place.shape(0), size).into_iter().map(|value| f32::from(value) / 255.0).collect()
}

/// Put `pixels`, premultiplied BGRA, over `behind` wherever `coverage` puts the glass.
pub fn glaze(pixels: &mut [u8], behind: &Backdrop, coverage: &[f32], opacity: f64) {
    for ((pixel, behind), &covered) in pixels.chunks_exact_mut(4).zip(&behind.pixels).zip(coverage) {
        let under = covered * opacity as f32 * (1.0 - f32::from(pixel[3]) / 255.0);
        for channel in 0..3 {
            let lit = f32::from(pixel[channel]) + f32::from(behind[channel]) * under + 0.5;
            pixel[channel] = lit.min(255.0) as u8;
        }
        pixel[3] = (f32::from(pixel[3]) + 255.0 * under + 0.5).min(255.0) as u8;
    }
}
