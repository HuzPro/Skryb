//! An image that remembers which part of it was drawn on, so clearing, blending and shrinking
//! only visit that part.

pub type Rgba = [u8; 4];

/// Half-open pixel bounds; empty while `right <= left`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Bounds {
    pub left: i32,
    pub top: i32,
    pub right: i32,
    pub bottom: i32,
}

impl Bounds {
    pub const EMPTY: Bounds = Bounds { left: i32::MAX, top: i32::MAX, right: 0, bottom: 0 };

    pub fn is_empty(&self) -> bool {
        self.right <= self.left || self.bottom <= self.top
    }

    fn include(&mut self, other: Bounds) {
        self.left = self.left.min(other.left);
        self.top = self.top.min(other.top);
        self.right = self.right.max(other.right);
        self.bottom = self.bottom.max(other.bottom);
    }
}

#[derive(Clone)]
pub struct Layer<P> {
    width: i32,
    height: i32,
    pixels: Vec<P>,
    drawn: Bounds,
}

impl<P: Copy + Default> Layer<P> {
    pub fn new(width: i32, height: i32) -> Self {
        Layer { width, height, pixels: vec![P::default(); (width * height) as usize], drawn: Bounds::EMPTY }
    }

    pub fn width(&self) -> i32 {
        self.width
    }

    pub fn height(&self) -> i32 {
        self.height
    }

    pub fn drawn(&self) -> Bounds {
        self.drawn
    }

    pub fn row(&self, y: i32) -> &[P] {
        let start = (y * self.width) as usize;
        &self.pixels[start..start + self.width as usize]
    }

    pub fn row_mut(&mut self, y: i32) -> &mut [P] {
        let start = (y * self.width) as usize;
        &mut self.pixels[start..start + self.width as usize]
    }

    /// Blank, at `width` by `height`, keeping the memory.
    pub fn reset(&mut self, width: i32, height: i32) {
        if (width, height) == (self.width, self.height) {
            let drawn = self.drawn;
            for y in drawn.top..drawn.bottom {
                self.row_mut(y)[drawn.left as usize..drawn.right as usize].fill(P::default());
            }
        } else {
            self.pixels.clear();
            self.pixels.resize((width * height) as usize, P::default());
            (self.width, self.height) = (width, height);
        }
        self.drawn = Bounds::EMPTY;
    }

    pub fn mark(&mut self, bounds: Bounds) {
        if !bounds.is_empty() {
            self.drawn.include(bounds);
        }
    }

    pub fn copy_from(&mut self, other: &Layer<P>) {
        self.reset(other.width, other.height);
        let drawn = other.drawn;
        let columns = drawn.left as usize..drawn.right as usize;
        for y in drawn.top..drawn.bottom {
            self.row_mut(y)[columns.clone()].copy_from_slice(&other.row(y)[columns.clone()]);
        }
        self.drawn = drawn;
    }

    pub fn crop(&self, bounds: Bounds) -> Layer<P> {
        let mut part = Layer::new(bounds.right - bounds.left, bounds.bottom - bounds.top);
        let left = bounds.left.max(0);
        let right = bounds.right.min(self.width);
        for y in bounds.top.max(0)..bounds.bottom.min(self.height) {
            part.row_mut(y - bounds.top)[(left - bounds.left) as usize..(right - bounds.left) as usize]
                .copy_from_slice(&self.row(y)[left as usize..right as usize]);
        }
        part.mark(Bounds { left: 0, top: 0, right: part.width, bottom: part.height });
        part
    }

    /// `ink` in place of the pixels `x0..=x1` of row `y`, cut off at the edges.
    pub fn span(&mut self, x0: i32, y: i32, x1: i32, ink: P) {
        if y < 0 || y >= self.height || x0 >= self.width || x1 < 0 {
            return;
        }
        let (left, right) = (x0.max(0), x1.min(self.width - 1) + 1);
        if left >= right {
            return;
        }
        self.row_mut(y)[left as usize..right as usize].fill(ink);
        self.drawn.include(Bounds { left, top: y, right, bottom: y + 1 });
    }
}

/// `a / 255`, rounded, for `a` up to 65535.
pub fn over_255(a: u32) -> u32 {
    let a = a + 128;
    ((a >> 8) + a) >> 8
}

fn mixed(share: u8, below: u8, above: u8) -> u8 {
    let share = u32::from(share);
    over_255(u32::from(below) * (255 - share) + u32::from(above) * share) as u8
}

impl Layer<Rgba> {
    /// Multiply the alpha by `strength`.
    pub fn fade(&mut self, strength: f64) {
        if strength >= 1.0 {
            return;
        }
        let faded: [u8; 256] = std::array::from_fn(|value| (value as f64 * strength).round_ties_even() as u8);
        let drawn = self.drawn;
        for y in drawn.top..drawn.bottom {
            for pixel in &mut self.row_mut(y)[drawn.left as usize..drawn.right as usize] {
                pixel[3] = faded[usize::from(pixel[3])];
            }
        }
    }

    /// Put `top`, of the same size, over this one.
    pub fn composite(&mut self, top: &Layer<Rgba>) {
        debug_assert_eq!((self.width, self.height), (top.width, top.height));
        let drawn = top.drawn;
        let columns = drawn.left as usize..drawn.right as usize;
        for y in drawn.top..drawn.bottom {
            let below = &mut self.row_mut(y)[columns.clone()];
            for (below, above) in below.iter_mut().zip(&top.row(y)[columns.clone()]) {
                if above[3] != 0 {
                    *below = composited(*below, *above);
                }
            }
        }
        self.mark(drawn);
    }

    /// `colour` through `mask`, whose top left corner goes to `x`, `y`.
    pub fn stamp(&mut self, x: i32, y: i32, mask: &Layer<u8>, colour: Rgba) {
        let left = x.max(0);
        let right = (x + mask.width).min(self.width);
        let (top, bottom) = (y.max(0), (y + mask.height).min(self.height));
        if left >= right || top >= bottom {
            return;
        }
        for row in top..bottom {
            let shares = &mask.row(row - y)[(left - x) as usize..(right - x) as usize];
            let pixels = &mut self.row_mut(row)[left as usize..right as usize];
            for (pixel, &share) in pixels.iter_mut().zip(shares) {
                if share == 0 {
                    continue;
                }
                let of_colour = if pixel[3] == 0 { 255 } else { share };
                for channel in 0..3 {
                    pixel[channel] = mixed(of_colour, pixel[channel], colour[channel]);
                }
                pixel[3] = mixed(share, pixel[3], colour[3]);
            }
        }
        self.mark(Bounds { left, top, right, bottom });
    }
}

fn composited(below: Rgba, above: Rgba) -> Rgba {
    const PRECISION: u32 = 7;
    let alpha = u32::from(above[3]);
    let out_alpha = alpha * 255 + u32::from(below[3]) * (255 - alpha);
    let share = alpha * 255 * 255 * (1 << PRECISION) / out_alpha;
    let rest = 255 * (1 << PRECISION) - share;
    let channel = |index: usize| {
        let sum = u32::from(above[index]) * share + u32::from(below[index]) * rest + (0x80 << PRECISION);
        ((((sum >> 8) + sum) >> 8) >> PRECISION) as u8
    };
    [channel(0), channel(1), channel(2), over_255(out_alpha) as u8]
}
