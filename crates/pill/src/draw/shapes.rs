//! Filled shapes without antialiasing, pixel for pixel as Pillow's ImageDraw fills them.

use std::f64::consts::PI;

use super::layer::Layer;

pub type Box4 = [f64; 4];
pub type Point = (f64, f64);

/// A line `width` pixels wide around the inside of a shape.
#[derive(Clone, Copy)]
pub struct Outline<P> {
    pub ink: P,
    pub width: i32,
}

pub fn rectangle<P: Copy + Default>(layer: &mut Layer<P>, x0: i32, y0: i32, x1: i32, y1: i32, ink: P) {
    for y in y0.max(0)..=y1.min(layer.height() - 1) {
        layer.span(x0, y, x1, ink);
    }
}

pub fn ellipse<P: Copy + Default + PartialEq>(
    layer: &mut Layer<P>,
    corners: Box4,
    fill: P,
    outline: Option<Outline<P>>,
) {
    let [x0, y0, x1, y1] = corners.map(|edge| edge as i32);
    plain_ellipse(layer, [x0, y0, x1, y1], fill, x1 - x0 + y1 - y0);
    if let Some(outline) = outline.filter(|outline| outline.ink != fill && outline.width != 0) {
        plain_ellipse(layer, [x0, y0, x1, y1], outline.ink, outline.width);
    }
}

pub fn rounded_rectangle<P: Copy + Default + PartialEq>(
    layer: &mut Layer<P>,
    corners: Box4,
    radius: f64,
    fill: P,
    outline: Option<Outline<P>>,
) {
    let [x0, y0, x1, y1] = corners.map(|edge| edge.round_ties_even() as i32);
    let mut across = radius * 2.0;
    let full_x = across >= f64::from(x1 - x0 - 1);
    if full_x {
        across = f64::from(x1 - x0);
    }
    let full_y = across >= f64::from(y1 - y0 - 1);
    if full_y {
        across = f64::from(y1 - y0);
    }
    if full_x && full_y {
        return ellipse(layer, corners, fill, outline);
    }
    let outline = outline.filter(|outline| outline.ink != fill && outline.width != 0);
    if across == 0.0 {
        rectangle(layer, x0, y0, x1, y1, fill);
        if let Some(Outline { ink, width }) = outline {
            rectangle(layer, x0, y0, x1, y0 + width - 1, ink);
            rectangle(layer, x0, y1 - width + 1, x1, y1, ink);
            rectangle(layer, x0, y0, x0 + width - 1, y1, ink);
            rectangle(layer, x1 - width + 1, y0, x1, y1, ink);
        }
        return;
    }

    let r = (across / 2.0).floor() as i32;
    // Where the far corners start and the near ones end, cut to whole pixels.
    let near = |edge: i32| (f64::from(edge) + across) as i32;
    let far = |edge: i32| (f64::from(edge) - across) as i32;
    let whole_corners: &[([i32; 4], f32, f32)] = if full_x {
        &[([x0, y0, near(x0), near(y0)], 180.0, 360.0), ([x0, far(y1), near(x0), y1], 0.0, 180.0)]
    } else if full_y {
        &[([x0, y0, near(x0), near(y0)], 90.0, 270.0), ([far(x1), y0, x1, near(y0)], 270.0, 90.0)]
    } else {
        &[
            ([x0, y0, near(x0), near(y0)], 180.0, 270.0),
            ([far(x1), y0, x1, near(y0)], 270.0, 360.0),
            ([far(x1), far(y1), x1, y1], 0.0, 90.0),
            ([x0, far(y1), near(x0), y1], 90.0, 180.0),
        ]
    };

    for &(corner, start, end) in whole_corners {
        pie_slice(layer, corner, start, end, fill);
    }
    if full_x {
        rectangle(layer, x0, y0 + r + 1, x1, y1 - r - 1, fill);
    } else if x1 - r > x0 + r + 1 {
        rectangle(layer, x0 + r + 1, y0, x1 - r - 1, y1, fill);
    }
    if !full_x && !full_y {
        rectangle(layer, x0, y0 + r + 1, x0 + r, y1 - r - 1, fill);
        rectangle(layer, x1 - r, y0 + r + 1, x1, y1 - r - 1, fill);
    }

    let Some(Outline { ink, width }) = outline else {
        return;
    };
    for &(corner, start, end) in whole_corners {
        arc(layer, corner, start, end, ink, width);
    }
    if !full_x {
        rectangle(layer, x0 + r + 1, y0, x1 - r - 1, y0 + width - 1, ink);
        rectangle(layer, x0 + r + 1, y1 - width + 1, x1 - r - 1, y1, ink);
    }
    if !full_y {
        rectangle(layer, x0, y0 + r + 1, x0 + width - 1, y1 - r - 1, ink);
        rectangle(layer, x1 - width + 1, y0 + r + 1, x1, y1 - r - 1, ink);
    }
}

pub fn polygon<P: Copy + Default>(layer: &mut Layer<P>, corners: &[Point], ink: P) {
    let whole: Vec<(i32, i32)> = corners.iter().map(|&(x, y)| (x as i32, y as i32)).collect();
    let edges: Vec<Edge> =
        (0..whole.len()).map(|index| Edge::new(whole[index], whole[(index + 1) % whole.len()])).collect();
    fill_edges(layer, &edges, ink);
}

/// Connected lines `width` pixels wide, with their corners rounded off.
pub fn curved_lines<P: Copy + Default>(layer: &mut Layer<P>, points: &[Point], ink: P, width: i32) {
    lines(layer, points, ink, width);
    if width <= 4 {
        return;
    }
    let half = f64::from(width) / 2.0;
    for corner in points.windows(3) {
        let (before, point, after) = (corner[0], corner[1], corner[2]);
        let heading = |from: Point, to: Point| (to.0 - from.0).atan2(from.1 - to.1).to_degrees().rem_euclid(360.0);
        let (first, second) = (heading(before, point), heading(point, after));
        if first == second {
            continue;
        }
        let flipped = (second > first && second - 180.0 > first) || (second < first && second + 180.0 > first);
        let (start, end) = if flipped { (second + 90.0, first + 90.0) } else { (first - 90.0, second - 90.0) };
        let round = [point.0 - half + 1.0, point.1 - half + 1.0, point.0 + half - 1.0, point.1 + half - 1.0];
        pie_slice(layer, round.map(|edge| edge as i32), (start - 90.0) as f32, (end - 90.0) as f32, ink);
        debug_assert!(width <= 8, "wider lines leave gaps this does not cover");
    }
}

pub fn lines<P: Copy + Default>(layer: &mut Layer<P>, points: &[Point], ink: P, width: i32) {
    for ends in points.windows(2) {
        let whole = |(x, y): Point| (x as i32, y as i32);
        wide_line(layer, whole(ends[0]), whole(ends[1]), ink, width);
    }
}

fn wide_line<P: Copy + Default>(layer: &mut Layer<P>, (x0, y0): (i32, i32), (x1, y1): (i32, i32), ink: P, width: i32) {
    let (dx, dy) = (x1 - x0, y1 - y0);
    if (dx, dy) == (0, 0) {
        return layer.span(x0, y0, x0, ink);
    }
    let length = f64::from(dx).hypot(f64::from(dy));
    let half = f64::from(width - 1) / 2.0;
    let more = f64::from(half_up(half)) / length;
    let less = f64::from(half_down(half)) / length;
    let (x_less, x_more) = (half_down(less * f64::from(dy)), half_down(more * f64::from(dy)));
    let (y_less, y_more) = (half_down(less * f64::from(dx)), half_down(more * f64::from(dx)));
    let corners = [
        (x0 - x_less, y0 + y_more),
        (x1 - x_less, y1 + y_more),
        (x1 + x_more, y1 - y_less),
        (x0 + x_more, y0 - y_less),
    ];
    let edges: [Edge; 4] = std::array::from_fn(|index| Edge::new(corners[index], corners[(index + 1) % 4]));
    fill_edges(layer, &edges, ink);
}

/// Halves away from zero.
fn half_up(value: f64) -> i32 {
    (value.abs() + 0.5).floor().copysign(value) as i32
}

/// Halves towards zero.
fn half_down(value: f64) -> i32 {
    (value.abs() - 0.5).ceil().copysign(value) as i32
}

struct Edge {
    x0: i32,
    y0: i32,
    x_min: i32,
    x_max: i32,
    y_min: i32,
    y_max: i32,
    slope: f32,
}

impl Edge {
    fn new((x0, y0): (i32, i32), (x1, y1): (i32, i32)) -> Self {
        Edge {
            x0,
            y0,
            x_min: x0.min(x1),
            x_max: x0.max(x1),
            y_min: y0.min(y1),
            y_max: y0.max(y1),
            slope: if y0 == y1 { 0.0 } else { (x1 - x0) as f32 / (y1 - y0) as f32 },
        }
    }

    fn at(&self, y: i32) -> f32 {
        (y - self.y0) as f32 * self.slope + self.x0 as f32
    }

    fn spans(&self, y: i32) -> bool {
        (self.y_min..=self.y_max).contains(&y)
    }
}

fn fill_edges<P: Copy + Default>(layer: &mut Layer<P>, edges: &[Edge], ink: P) {
    let top = edges.iter().map(|edge| edge.y_min).min().unwrap_or(0).max(0);
    let bottom = edges.iter().map(|edge| edge.y_max).max().unwrap_or(-1);
    let bottom = bottom.min(layer.height());
    for flat in edges.iter().filter(|edge| edge.y_min == edge.y_max) {
        layer.span(flat.x_min, flat.y_min, flat.x_max, ink);
    }
    let sloped: Vec<&Edge> = edges.iter().filter(|edge| edge.y_min != edge.y_max).collect();
    let mut crossings: Vec<f32> = Vec::with_capacity(sloped.len() * 2);
    for y in top..=bottom {
        crossings.clear();
        for (index, edge) in sloped.iter().enumerate().filter(|(_, edge)| edge.spans(y)) {
            let x = edge.at(y);
            if y == edge.y_max && y < bottom {
                crossings.extend([x, x]);
            } else if (y == edge.y_min || y == edge.y_max) && edge.slope != 0.0 {
                crossings.push(joined(edge, &sloped[..index], y, x));
            } else {
                crossings.push(x);
            }
        }
        crossings.sort_by(f32::total_cmp);
        for pair in crossings.chunks_exact(2) {
            layer.span(half_up_single(pair[0]), y, half_down_single(pair[1]), ink);
        }
    }
}

// The halves are added in single precision, which decides ties the double versions would not.
fn half_up_single(value: f32) -> i32 {
    (value.abs() + 0.5).floor().copysign(value) as i32
}

fn half_down_single(value: f32) -> i32 {
    (value.abs() - 0.5).ceil().copysign(value) as i32
}

/// Where `edge` crosses its end row `y`, pulled in to the row beside it where it makes a sharp
/// corner with one of the edges `before` it.
fn joined(edge: &Edge, before: &[&Edge], y: i32, x: f32) -> f32 {
    for other in before {
        if (y != other.y_min && y != other.y_max) || other.slope == 0.0 {
            continue;
        }
        if x.round() != other.at(y).round() {
            continue;
        }
        let beside = if y == edge.y_max { y - 1 } else { y + 1 };
        if !other.spans(beside) {
            continue;
        }
        let (mine, others) = (edge.at(beside), other.at(beside));
        if x > mine + 1.0 && x > others + 1.0 {
            return mine.max(others).round() + 1.0;
        }
        if x < mine - 1.0 && x < others - 1.0 {
            return mine.min(others).round() - 1.0;
        }
        return x;
    }
    x
}

fn plain_ellipse<P: Copy + Default>(layer: &mut Layer<P>, [x0, y0, x1, y1]: [i32; 4], ink: P, width: i32) {
    let (a, b) = (x1 - x0, y1 - y0);
    if a < 0 || b < 0 {
        return;
    }
    for (left, y, right) in EllipseRows::new(a, b, width) {
        layer.span(x0 + (left + a) / 2, y0 + (y + b) / 2, x0 + (right + a) / 2, ink);
    }
}

fn pie_slice<P: Copy + Default>(layer: &mut Layer<P>, corners: [i32; 4], start: f32, end: f32, ink: P) {
    let [x0, y0, x1, y1] = corners;
    let (start, end) = turned(start, end);
    let width = x1 + y1 - x0 - y0;
    if start + 360.0 == end {
        plain_ellipse(layer, corners, ink, width);
    } else if start != end {
        clipped_ellipse(layer, corners, ink, width, |a, b| pie(a, b, start, end));
    }
}

fn arc<P: Copy + Default>(layer: &mut Layer<P>, corners: [i32; 4], start: f32, end: f32, ink: P, width: i32) {
    let (start, end) = turned(start, end);
    if start + 360.0 == end {
        plain_ellipse(layer, corners, ink, width);
    } else if start != end {
        clipped_ellipse(layer, corners, ink, width, |a, b| square_ended_arc(a, b, start, end));
    }
}

/// Both angles in degrees, the first within one turn and the second at most one turn past it.
fn turned(start: f32, end: f32) -> (f32, f32) {
    if end - start >= 360.0 {
        return (0.0, 360.0);
    }
    let first = if start < 0.0 { 360.0 - (-start % 360.0) } else { start } % 360.0;
    let past = if end < first { 360.0 - (first - end) % 360.0 } else { end - first };
    (first, first + past % 360.0)
}

fn clipped_ellipse<P: Copy + Default>(
    layer: &mut Layer<P>,
    [x0, y0, x1, y1]: [i32; 4],
    ink: P,
    width: i32,
    clip: impl FnOnce(i32, i32) -> Clip,
) {
    let (a, b) = (x1 - x0, y1 - y0);
    if a < 0 || b < 0 {
        return;
    }
    let clip = clip(a, b);
    for (left, y, right) in EllipseRows::new(a, b, width) {
        for &(left, right) in clip.within(left, y, right).all() {
            layer.span(x0 + (left + a) / 2, y0 + (y + b) / 2, x0 + (right + a) / 2, ink);
        }
    }
}

/// The top right quarter of an ellipse's edge, on a grid of half pixels, from the right to the top.
struct Quarter {
    x: i32,
    y: i32,
    end: (i32, i32),
    a2: i64,
    b2: i64,
    finished: bool,
}

impl Quarter {
    fn new(a: i32, b: i32) -> Self {
        Quarter {
            x: a,
            y: b % 2,
            end: (a % 2, b),
            a2: i64::from(a) * i64::from(a),
            b2: i64::from(b) * i64::from(b),
            finished: a < 0 || b < 0,
        }
    }

    fn off_the_curve(&self, x: i32, y: i32) -> i64 {
        let (x, y) = (i64::from(x), i64::from(y));
        (self.a2 * y * y + self.b2 * x * x - self.a2 * self.b2).abs()
    }
}

impl Iterator for Quarter {
    type Item = (i32, i32);

    fn next(&mut self) -> Option<(i32, i32)> {
        if self.finished {
            return None;
        }
        let here = (self.x, self.y);
        if here == self.end {
            self.finished = true;
            return Some(here);
        }
        let mut next = (self.x, self.y + 2);
        if self.x > 1 {
            let mut off = self.off_the_curve(next.0, next.1);
            for candidate in [(self.x - 2, self.y + 2), (self.x - 2, self.y)] {
                let candidate_off = self.off_the_curve(candidate.0, candidate.1);
                if off > candidate_off {
                    next = candidate;
                    off = candidate_off;
                }
            }
        }
        (self.x, self.y) = next;
        Some(here)
    }
}

/// The rows of a ring `width` thick, or of the whole ellipse, as left, y and right about its
/// centre in half pixels.
struct EllipseRows {
    outer: Quarter,
    inner: Quarter,
    row: i32,
    left: i32,
    right: i32,
    leftmost: i32,
    finished: bool,
    pending: [(i32, i32, i32); 4],
    count: usize,
}

impl EllipseRows {
    fn new(a: i32, b: i32, width: i32) -> Self {
        let mut outer = Quarter::new(a, b);
        let first = if width < 1 { None } else { outer.next() };
        let (right, row) = first.unwrap_or_default();
        EllipseRows {
            outer,
            inner: Quarter::new(a - 2 * (width - 1), b - 2 * (width - 1)),
            row,
            left: a % 2,
            right,
            leftmost: a % 2,
            finished: first.is_none(),
            pending: [(0, 0, 0); 4],
            count: 0,
        }
    }

    fn add(&mut self, left: i32, y: i32, right: i32) {
        self.pending[self.count] = (left, y, right);
        self.count += 1;
    }

    fn work_out_a_row(&mut self) {
        let (y, mut left, right) = (self.row, self.left, self.right);
        match self.outer.by_ref().find(|&(_, next)| next > y) {
            Some(next) => (self.right, self.row) = next,
            None => self.finished = true,
        }
        self.left = loop {
            match self.inner.next() {
                Some((x, next)) if next <= y => left = x,
                Some((x, _)) => break x,
                None => break self.leftmost,
            }
        };
        let two_sided = left > 0 || left < right;
        let inner = if left == 0 { 2 } else { left };
        if two_sided && y > 0 {
            self.add(inner, y, right);
        }
        if y > 0 {
            self.add(-right, y, -left);
        }
        if two_sided {
            self.add(inner, -y, right);
        }
        self.add(-right, -y, -left);
    }
}

impl Iterator for EllipseRows {
    type Item = (i32, i32, i32);

    fn next(&mut self) -> Option<(i32, i32, i32)> {
        if self.count == 0 {
            if self.finished {
                return None;
            }
            self.work_out_a_row();
        }
        self.count -= 1;
        Some(self.pending[self.count])
    }
}

/// Which part of an ellipse is kept.
enum Clip {
    /// The side of a line where `a * x + b * y + c` is not negative.
    Side {
        a: f64,
        b: f64,
        c: f64,
    },
    Both(Box<Clip>, Box<Clip>),
    Either(Box<Clip>, Box<Clip>),
}

impl Clip {
    fn both(self, other: Clip) -> Clip {
        Clip::Both(Box::new(self), Box::new(other))
    }

    fn either(self, other: Clip) -> Clip {
        Clip::Either(Box::new(self), Box::new(other))
    }

    /// Both for less than half a turn, else either.
    fn joined(self, other: Clip, turn: f32) -> Clip {
        if turn < 180.0 { self.both(other) } else { self.either(other) }
    }

    fn mirrored(self) -> Clip {
        match self {
            Clip::Side { a, b, c } => Clip::Side { a: b, b: a, c },
            Clip::Both(first, second) => first.mirrored().both(second.mirrored()),
            Clip::Either(first, second) => first.mirrored().either(second.mirrored()),
        }
    }

    /// The parts of the row `y` from `left` to `right` that are kept, left to right.
    fn within(&self, left: i32, y: i32, right: i32) -> Parts {
        let mut kept = Parts::default();
        match self {
            Clip::Side { a, b, c } => {
                if let Some(part) = side(*a, *b, *c, left, y, right) {
                    kept.push(part);
                }
            }
            Clip::Both(first, second) => {
                let second = second.within(left, y, right);
                for &(l, r) in first.within(left, y, right).all() {
                    for &(other_l, other_r) in second.all() {
                        let part = (l.max(other_l), r.min(other_r));
                        if part.0 <= part.1 {
                            kept.push(part);
                        }
                    }
                }
            }
            Clip::Either(first, second) => {
                let (first, second) = (first.within(left, y, right), second.within(left, y, right));
                let (mut first, mut second) = (first.all(), second.all());
                while let Some(&part) = match (first, second) {
                    ([a, ..], [b, ..]) if b.0 < a.0 => second.split_off_first(),
                    ([_, ..], _) => first.split_off_first(),
                    _ => second.split_off_first(),
                } {
                    match kept.last() {
                        Some(last) if part.0 <= last.1 => last.1 = last.1.max(part.1),
                        _ => kept.push(part),
                    }
                }
            }
        }
        kept
    }
}

/// Up to four separate stretches of a row; no clip here cuts one into more than two.
#[derive(Default)]
struct Parts {
    list: [(i32, i32); 4],
    count: usize,
}

impl Parts {
    fn push(&mut self, part: (i32, i32)) {
        self.list[self.count] = part;
        self.count += 1;
    }

    fn all(&self) -> &[(i32, i32)] {
        &self.list[..self.count]
    }

    fn last(&mut self) -> Option<&mut (i32, i32)> {
        self.list[..self.count].last_mut()
    }
}

fn side(a: f64, b: f64, c: f64, left: i32, y: i32, right: i32) -> Option<(i32, i32)> {
    const CLOSE: f64 = 1e-9;
    let (mut left, mut right) = (left, right);
    let at_y = b * f64::from(y) + c;
    if a.abs() < CLOSE {
        return (at_y >= -CLOSE).then_some((left, right));
    }
    let crossing = -at_y / a;
    if a * f64::from(left) + b * f64::from(y) + c < CLOSE {
        left = f64::from(left).max(crossing).round() as i32;
    }
    if a * f64::from(right) + b * f64::from(y) + c < CLOSE {
        right = f64::from(right).min(crossing).round() as i32;
    }
    (left <= right).then_some((left, right))
}

fn radians(degrees: f32) -> f64 {
    f64::from(degrees) * PI / 180.0
}

fn pie(a: i32, b: i32, start: f32, end: f32) -> Clip {
    let (a, b) = (f64::from(a), f64::from(b));
    let (x_start, x_end) = (a * radians(start).cos(), a * radians(end).cos());
    let (y_start, y_end) = (b * radians(start).sin(), b * radians(end).sin());
    let from_start = Clip::Side { a: -y_start, b: x_start, c: 0.0 };
    let to_end = Clip::Side { a: y_end, b: -x_end, c: 0.0 };
    let slice = from_start.joined(to_end, end - start);
    if end - start >= 90.0 {
        return slice;
    }
    // Keeps the far side of the centre from growing a spike.
    slice.both(Clip::Side { a: (x_start + x_end) / 2.0, b: (y_start + y_end) / 2.0, c: 0.0 })
}

/// An arc whose ends are cut square to its curve.
fn square_ended_arc(a: i32, b: i32, start: f32, end: f32) -> Clip {
    if a < b {
        return square_ended_arc(b, a, 90.0 - end, 90.0 - start).mirrored();
    }
    let (start, end) = turned(start, end);
    let (a, b) = (f64::from(a), f64::from(b));
    let double = |degrees: f32| (f64::from(degrees) * PI / 90.0).sin();
    let from_start = Clip::Side {
        a: -a * radians(start).sin(),
        b: b * radians(start).cos(),
        c: (a * a - b * b) * double(start) / 2.0,
    };
    let to_end =
        Clip::Side { a: a * radians(end).sin(), b: -b * radians(end).cos(), c: (b * b - a * a) * double(end) / 2.0 };
    let half = |turns: i32| Clip::Side { a: 0.0, b: if turns % 2 == 0 { 1.0 } else { -1.0 }, c: 0.0 };
    let (start_half, end_half) = ((start / 180.0) as i32, (end / 180.0) as i32);
    if start % 180.0 == 0.0 || end % 180.0 == 0.0 {
        from_start.joined(to_end, end - start)
    } else if (start_half + end_half) % 2 == 1 {
        half(start_half).both(from_start).either(half(end_half).both(to_end))
    } else {
        let within = i32::from((180.0..=540.0).contains(&end));
        from_start.joined(to_end, end - start).joined(half(within), end - start)
    }
}
