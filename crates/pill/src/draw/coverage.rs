//! Exact-area coverage of an outline, in the integer steps of FreeType's smooth rasteriser.

use super::layer::{Bounds, Layer};

const ONE: i32 = 256;

/// A point in 64ths of a pixel, y upwards.
pub type Spot = (i32, i32);

#[derive(Clone, Copy, Debug)]
pub enum Step {
    Move(Spot),
    Line(Spot),
    Curve(Spot, Spot),
}

/// A rendered outline and where its top left pixel goes from the pen, y upwards.
pub struct Coverage {
    pub mask: Layer<u8>,
    pub left: i32,
    pub top: i32,
}

pub fn render(steps: &[Step]) -> Option<Coverage> {
    let points = || {
        steps.iter().flat_map(|step| match *step {
            Step::Move(to) | Step::Line(to) => [to, to],
            Step::Curve(control, to) => [control, to],
        })
    };
    let left = points().map(|(x, _)| x >> 6).min()?;
    let bottom = points().map(|(_, y)| y >> 6).min()?;
    let right = points().map(|(x, _)| (x + 63) >> 6).max()?;
    let top = points().map(|(_, y)| (y + 63) >> 6).max()?;
    let mut cells = Cells::new(right - left, top - bottom);
    let shifted = |(x, y): Spot| ((x - left * 64) * 4, (y - bottom * 64) * 4);
    for step in steps {
        match *step {
            Step::Move(to) => cells.start_at(shifted(to)),
            Step::Line(to) => cells.line(shifted(to)),
            Step::Curve(control, to) => cells.curve(shifted(control), shifted(to)),
        }
    }
    Some(Coverage { mask: cells.sweep(), left, top })
}

#[derive(Clone, Copy, Default)]
struct Cell {
    cover: i32,
    area: i32,
}

struct Cells {
    width: i32,
    height: i32,
    /// One column more on the left, for what lies left of the outline's own pixels.
    cells: Vec<Cell>,
    outside: Cell,
    x: i32,
    y: i32,
}

impl Cells {
    fn new(width: i32, height: i32) -> Self {
        Cells {
            width,
            height,
            cells: vec![Cell::default(); ((width + 1) * height) as usize],
            outside: Cell::default(),
            x: 0,
            y: 0,
        }
    }

    fn start_at(&mut self, (x, y): (i32, i32)) {
        (self.x, self.y) = (x, y);
    }

    fn add(&mut self, (column, row): (i32, i32), cover: i32, across: i32) {
        let cell = if row < 0 || row >= self.height || column >= self.width {
            &mut self.outside
        } else {
            &mut self.cells[(row * (self.width + 1) + column.max(-1) + 1) as usize]
        };
        cell.cover += cover;
        cell.area += cover * across;
    }

    fn line(&mut self, (to_x, to_y): (i32, i32)) {
        let (mut column, mut row) = (self.x >> 8, self.y >> 8);
        let (last_column, last_row) = (to_x >> 8, to_y >> 8);
        let (mut x, mut y) = (self.x & 255, self.y & 255);
        let (dx, dy) = (i64::from(to_x - self.x), i64::from(to_y - self.y));
        (self.x, self.y) = (to_x, to_y);
        if dy == 0 {
            return;
        }
        if dx == 0 {
            let (leaving, entering, step) = if dy > 0 { (ONE, 0, 1) } else { (0, ONE, -1) };
            while row != last_row {
                self.add((column, row), leaving - y, x * 2);
                y = entering;
                row += step;
            }
        } else if (column, row) != (last_column, last_row) {
            // Truncated reciprocals: the exact quotients would differ in the last place.
            let per_dx = if column != last_column { 0xFFFF_FFFF / dx } else { 0 };
            let per_dy = if row != last_row { 0xFFFF_FFFF / dy } else { 0 };
            let share = |amount: i64, reciprocal: i64| ((amount as u64).wrapping_mul(reciprocal as u64) >> 32) as i32;
            let one = i64::from(ONE);
            // Its sign tells through which side of the cell the line leaves.
            let mut side = dx * i64::from(y) - dy * i64::from(x);
            while (column, row) != (last_column, last_row) {
                if side - dx * one > 0 && side <= 0 {
                    let leaves = share(-side, -per_dx);
                    side -= dy * one;
                    self.add((column, row), leaves - y, x);
                    (x, y) = (ONE, leaves);
                    column -= 1;
                } else if side - dx * one + dy * one > 0 && side - dx * one <= 0 {
                    side -= dx * one;
                    let leaves = share(-side, per_dy);
                    self.add((column, row), ONE - y, x + leaves);
                    (x, y) = (leaves, 0);
                    row += 1;
                } else if side + dy * one >= 0 && side - dx * one + dy * one <= 0 {
                    side += dy * one;
                    let leaves = share(side, per_dx);
                    self.add((column, row), leaves - y, x + ONE);
                    (x, y) = (0, leaves);
                    column += 1;
                } else {
                    let leaves = share(side, -per_dy);
                    side += dx * one;
                    self.add((column, row), -y, x + leaves);
                    (x, y) = (leaves, ONE);
                    row -= 1;
                }
            }
        }
        self.add((column, row), (to_y & 255) - y, x + (to_x & 255));
    }

    fn curve(&mut self, control: (i32, i32), to: (i32, i32)) {
        let (bx, by) = (control.0 - self.x, control.1 - self.y);
        let (ax, ay) = (to.0 - control.0 - bx, to.1 - control.1 - by);
        let mut bend = ax.abs().max(ay.abs());
        if bend <= ONE / 4 {
            return self.line(to);
        }
        // Each halving straightens the pieces fourfold.
        let mut shift = 16;
        while bend > ONE / 4 {
            bend >>= 2;
            shift -= 1;
        }
        let (ax, ay, bx, by) = (i64::from(ax), i64::from(ay), i64::from(bx), i64::from(by));
        let (turn_x, turn_y) = (ax << (shift * 2), ay << (shift * 2));
        let mut step_x = (bx << (shift + 17)) + turn_x;
        let mut step_y = (by << (shift + 17)) + turn_y;
        let (mut x, mut y) = (i64::from(self.x) << 32, i64::from(self.y) << 32);
        for _ in 0..0x10000 >> shift {
            x += step_x;
            y += step_y;
            step_x += turn_x * 2;
            step_y += turn_y * 2;
            self.line(((x >> 32) as i32, (y >> 32) as i32));
        }
    }

    fn sweep(&self) -> Layer<u8> {
        let mut mask = Layer::new(self.width, self.height);
        for (row, cells) in self.cells.chunks_exact(self.width as usize + 1).enumerate() {
            let mut cover = cells[0].cover * ONE * 2;
            let line = mask.row_mut(self.height - 1 - row as i32);
            for (out, cell) in line.iter_mut().zip(&cells[1..]) {
                cover += cell.cover * ONE * 2;
                *out = filled(cover - cell.area);
            }
        }
        mask.mark(Bounds { left: 0, top: 0, right: self.width, bottom: self.height });
        mask
    }
}

/// An area as a coverage, whichever way round the outline runs and however often.
fn filled(area: i32) -> u8 {
    let coverage = area >> 9;
    let coverage = if coverage < 0 { !coverage } else { coverage };
    coverage.min(255) as u8
}
