//! Shrinking with a Lanczos filter, in the fixed-point steps Pillow takes.

use std::f64::consts::PI;

use super::layer::{Bounds, Layer, Rgba, over_255};

const PRECISION: u32 = 32 - 8 - 2;
const ROUNDING: i32 = 1 << (PRECISION - 1);
const SUPPORT: f64 = 3.0;

/// The part of the source one resize covers, in source pixels: left, top, right, bottom.
pub type SourceBox = [f32; 4];

pub fn whole<P: Copy + Default>(source: &Layer<P>) -> SourceBox {
    [0.0, 0.0, source.width() as f32, source.height() as f32]
}

struct Weights {
    /// The first source pixel each output pixel is made from, and how many.
    reach: Vec<(usize, usize)>,
    values: Vec<i32>,
    stride: usize,
}

impl Weights {
    fn new(source: i32, from: f32, to: f32, size: usize) -> Self {
        let scale = f64::from(to - from) / size as f64;
        let stretch = scale.max(1.0);
        let support = SUPPORT * stretch;
        let stride = support.ceil() as usize * 2 + 1;
        let mut reach = Vec::with_capacity(size);
        let mut values = vec![0; size * stride];
        let mut row = vec![0.0; stride];
        for (index, out) in values.chunks_exact_mut(stride).enumerate() {
            let centre = f64::from(from) + (index as f64 + 0.5) * scale;
            let first = ((centre - support + 0.5) as i32).max(0);
            let count = ((centre + support + 0.5) as i32).min(source) - first;
            let count = count.max(0) as usize;
            let mut sum = 0.0;
            for (x, weight) in row[..count].iter_mut().enumerate() {
                *weight = lanczos((f64::from(first) + x as f64 - centre + 0.5) * (1.0 / stretch));
                sum += *weight;
            }
            for (out, weight) in out.iter_mut().zip(&row[..count]) {
                let share = if sum == 0.0 { *weight } else { weight / sum };
                let scaled = share * f64::from(1 << PRECISION);
                *out = (if share < 0.0 { scaled - 0.5 } else { scaled + 0.5 }) as i32;
            }
            reach.push((first as usize, count));
        }
        Weights { reach, values, stride }
    }

    fn of(&self, index: usize) -> (usize, &[i32]) {
        let (first, count) = self.reach[index];
        let start = index * self.stride;
        (first, &self.values[start..start + count])
    }
}

fn lanczos(x: f64) -> f64 {
    if (-SUPPORT..SUPPORT).contains(&x) { sinc(x) * sinc(x / SUPPORT) } else { 0.0 }
}

fn sinc(x: f64) -> f64 {
    if x == 0.0 {
        return 1.0;
    }
    let x = x * PI;
    x.sin() / x
}

#[derive(PartialEq, Clone, Copy)]
struct Shape {
    source: (i32, i32),
    part: SourceBox,
    size: (usize, usize),
}

/// Resizes layers, keeping the filter weights of the shapes it last resized and its working memory.
#[derive(Default)]
pub struct Resampler {
    weights: Vec<(Shape, Weights, Weights)>,
    premultiplied: Vec<[i32; 4]>,
    across: Vec<i32>,
    sums: Vec<i32>,
}

const KEPT_SHAPES: usize = 4;

impl Resampler {
    /// `part` of `source` at `size`, as the premultiplied BGRA a layered window takes, into `out`.
    pub fn window_pixels(&mut self, source: &Layer<Rgba>, part: SourceBox, size: (usize, usize), out: &mut Vec<u8>) {
        out.clear();
        out.resize(size.0 * size.1 * 4, 0);
        if source.drawn().is_empty() {
            return;
        }
        if let Some((left, top)) = plain_crop(part, size) {
            for (y, out) in out.chunks_exact_mut(size.0 * 4).enumerate() {
                let row = &source.row((top + y) as i32)[left..left + size.0];
                for (out, pixel) in out.chunks_exact_mut(4).zip(row) {
                    let pixel = if is_whole(source, part) { *pixel } else { divided(premultiplied(*pixel)) };
                    out.copy_from_slice(&for_window(pixel));
                }
            }
            return;
        }
        let shape = Shape { source: (source.width(), source.height()), part, size };
        let kept = self.weights_for(shape);
        let (_, across, down) = &self.weights[kept];
        let pass = Pass { across, down, drawn: source.drawn(), size };
        let memory = Memory { premultiplied: &mut self.premultiplied, across: &mut self.across, sums: &mut self.sums };
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") {
            // SAFETY: the processor has AVX2.
            unsafe { shrink_with_avx2(source, &pass, memory, out) };
            return;
        }
        shrink(source, &pass, memory, out);
    }

    fn weights_for(&mut self, shape: Shape) -> usize {
        if let Some(index) = self.weights.iter().position(|kept| kept.0 == shape) {
            return index;
        }
        if self.weights.len() == KEPT_SHAPES {
            self.weights.remove(0);
        }
        let [left, top, right, bottom] = shape.part;
        self.weights.push((
            shape,
            Weights::new(shape.source.0, left, right, shape.size.0),
            Weights::new(shape.source.1, top, bottom, shape.size.1),
        ));
        self.weights.len() - 1
    }
}

/// How much of each output pixel `source` covers, 0 to 255.
pub fn shrink_mask(source: &Layer<u8>, size: (usize, usize)) -> Vec<u8> {
    let part = whole(source);
    if plain_crop(part, size).is_some() {
        return (0..source.height()).flat_map(|y| source.row(y).to_vec()).collect();
    }
    let across = Weights::new(source.width(), part[0], part[2], size.0);
    let down = Weights::new(source.height(), part[1], part[3], size.1);
    let mut middle = Vec::with_capacity(size.0 * source.height() as usize);
    for y in 0..source.height() {
        let row = source.row(y);
        middle.extend((0..size.0).map(|x| {
            let (first, weights) = across.of(x);
            weighted(row[first..].iter(), weights)
        }));
    }
    let mut out = Vec::with_capacity(size.0 * size.1);
    for y in 0..size.1 {
        let (first, weights) = down.of(y);
        out.extend((0..size.0).map(|x| weighted(middle[first * size.0 + x..].iter().step_by(size.0), weights)));
    }
    out
}

fn weighted<'a>(values: impl Iterator<Item = &'a u8>, weights: &[i32]) -> u8 {
    let sum: i32 = values.zip(weights).map(|(value, weight)| i32::from(*value) * weight).sum();
    clipped(sum + ROUNDING)
}

fn clipped(sum: i32) -> u8 {
    (sum >> PRECISION).clamp(0, 255) as u8
}

/// Where `part` starts when it is `size` whole pixels, which are then copied as they are.
fn plain_crop(part: SourceBox, size: (usize, usize)) -> Option<(usize, usize)> {
    let [left, top, right, bottom] = part;
    let whole =
        left.fract() == 0.0 && top.fract() == 0.0 && right - left == size.0 as f32 && bottom - top == size.1 as f32;
    whole.then_some((left as usize, top as usize))
}

fn is_whole(source: &Layer<Rgba>, part: SourceBox) -> bool {
    part == whole(source)
}

struct Pass<'a> {
    across: &'a Weights,
    down: &'a Weights,
    drawn: Bounds,
    size: (usize, usize),
}

struct Memory<'a> {
    premultiplied: &'a mut Vec<[i32; 4]>,
    across: &'a mut Vec<i32>,
    sums: &'a mut Vec<i32>,
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn shrink_with_avx2(source: &Layer<Rgba>, pass: &Pass, memory: Memory, out: &mut [u8]) {
    shrink(source, pass, memory, out);
}

/// Across first, then down. Only the rows and columns the drawn part reaches are worked out:
/// the rest of the source is clear and comes out clear.
#[inline(always)]
fn shrink(source: &Layer<Rgba>, pass: &Pass, memory: Memory, out: &mut [u8]) {
    let Pass { across, down, drawn, size: (width, height) } = *pass;
    let reaches = |weights: &Weights, size: usize, from: i32, to: i32| {
        let touches = |&index: &usize| {
            let (first, count) = weights.reach[index];
            first < to as usize && first + count > from as usize
        };
        let first = (0..size).find(touches).unwrap_or(0);
        let last = (0..size).rev().find(touches).map_or(0, |last| last + 1);
        first..last
    };
    let columns = reaches(across, width, drawn.left, drawn.right);
    let rows = reaches(down, height, drawn.top, drawn.bottom);
    let span = columns.len() * 4;

    memory.across.clear();
    memory.across.resize(span * (drawn.bottom - drawn.top) as usize, 0);
    memory.premultiplied.clear();
    memory.premultiplied.resize(source.width() as usize, [0; 4]);
    if span == 0 {
        return;
    }
    let (left, right) = (drawn.left as usize, drawn.right as usize);
    for (y, line) in (drawn.top..drawn.bottom).zip(memory.across.chunks_exact_mut(span)) {
        let ready = &mut memory.premultiplied[left..right];
        for (ready, pixel) in ready.iter_mut().zip(&source.row(y)[left..right]) {
            *ready = premultiplied(*pixel).map(i32::from);
        }
        for (x, line) in columns.clone().zip(line.chunks_exact_mut(4)) {
            let (first, weights) = across.of(x);
            let mut sums = [ROUNDING; 4];
            for (pixel, &weight) in memory.premultiplied[first..].iter().zip(weights) {
                for channel in 0..4 {
                    sums[channel] += pixel[channel] * weight;
                }
            }
            for channel in 0..4 {
                line[channel] = (sums[channel] >> PRECISION).clamp(0, 255);
            }
        }
    }

    memory.sums.resize(span, 0);
    for y in rows {
        let (first, weights) = down.of(y);
        memory.sums.fill(ROUNDING);
        for (row, &weight) in (first as i32..).zip(weights) {
            if row < drawn.top || row >= drawn.bottom {
                continue;
            }
            let start = (row - drawn.top) as usize * span;
            let line = &memory.across[start..start + span];
            for (sum, value) in memory.sums.iter_mut().zip(line) {
                *sum += value * weight;
            }
        }
        let start = (y * width + columns.start) * 4;
        let out = &mut out[start..start + span];
        for (out, sums) in out.chunks_exact_mut(4).zip(memory.sums.chunks_exact(4)) {
            let pixel = [clipped(sums[0]), clipped(sums[1]), clipped(sums[2]), clipped(sums[3])];
            out.copy_from_slice(&for_window(divided(pixel)));
        }
    }
}

#[inline(always)]
fn premultiplied(pixel: Rgba) -> Rgba {
    let alpha = u32::from(pixel[3]);
    let by_alpha = |value: u8| over_255(u32::from(value) * alpha) as u8;
    [by_alpha(pixel[0]), by_alpha(pixel[1]), by_alpha(pixel[2]), pixel[3]]
}

/// The straight colour again, in whole steps: the detour rounds, and the original takes it.
#[inline(always)]
fn divided(pixel: Rgba) -> Rgba {
    let alpha = u32::from(pixel[3]);
    if alpha == 0 || alpha == 255 {
        return pixel;
    }
    let by_alpha = |value: u8| (255 * u32::from(value) / alpha).min(255) as u8;
    [by_alpha(pixel[0]), by_alpha(pixel[1]), by_alpha(pixel[2]), pixel[3]]
}

/// Premultiplied BGRA, rounded down.
#[inline(always)]
fn for_window(pixel: Rgba) -> Rgba {
    let alpha = u32::from(pixel[3]);
    let by_alpha = |value: u8| (u32::from(value) * alpha / 255) as u8;
    [by_alpha(pixel[2]), by_alpha(pixel[1]), by_alpha(pixel[0]), pixel[3]]
}
