//! A Gaussian blur as three box blurs, the way Pillow approximates it.

const PASSES: i32 = 3;

/// Blur interleaved 8-bit `pixels` of `N` channels.
pub fn gaussian<const N: usize>(pixels: &mut [[u8; N]], width: usize, height: usize, radius: f32) {
    if width == 0 || height == 0 {
        return;
    }
    let radius = box_radius(radius);
    let mut turned = vec![[0; N]; pixels.len()];
    blur_rows(pixels, width, radius);
    turn(pixels, &mut turned, width);
    blur_rows(&mut turned, height, radius);
    turn(&turned, pixels, height);
}

/// The box whose three passes come closest to a Gaussian of `radius`, fraction and all.
fn box_radius(radius: f32) -> f32 {
    let variance = radius * radius / PASSES as f32;
    let length = (12.0 * f64::from(variance) + 1.0).sqrt() as f32;
    let whole = ((f64::from(length) - 1.0) / 2.0).floor() as f32;
    let mut fraction = (2.0 * whole + 1.0) * (whole * (whole + 1.0) - 3.0 * variance);
    fraction /= 6.0 * (variance - (whole + 1.0) * (whole + 1.0));
    whole + fraction
}

fn turn<const N: usize>(from: &[[u8; N]], to: &mut [[u8; N]], width: usize) {
    let height = from.len() / width;
    for (y, row) in from.chunks_exact(width).enumerate() {
        for (x, pixel) in row.iter().enumerate() {
            to[x * height + y] = *pixel;
        }
    }
}

fn blur_rows<const N: usize>(pixels: &mut [[u8; N]], width: usize, radius: f32) {
    let reach = radius as usize;
    let whole = ((1 << 24) as f32 / (radius * 2.0 + 1.0)) as u32;
    let edge = ((1 << 24) - (reach as u32 * 2 + 1) * whole) / 2;
    // Past its ends a row goes on in its last pixels.
    let beyond = reach + 1;
    let mut line = vec![[0; N]; width + 2 * beyond];
    for row in pixels.chunks_exact_mut(width) {
        for _ in 0..PASSES {
            line[..beyond].fill(row[0]);
            line[beyond..beyond + width].copy_from_slice(row);
            line[beyond + width..].fill(row[width - 1]);
            blur_line(&line, row, reach, whole, edge);
        }
    }
}

/// `from` starts `reach` and one pixel before `to` and ends as far after it.
fn blur_line<const N: usize>(from: &[[u8; N]], to: &mut [[u8; N]], reach: usize, whole: u32, edge: u32) {
    let mut sums = [0u32; N];
    for pixel in &from[..2 * reach + 1] {
        for (sum, value) in sums.iter_mut().zip(pixel) {
            *sum += u32::from(*value);
        }
    }
    let rest = from.iter().zip(&from[2 * reach + 1..]).zip(&from[2 * reach + 2..]);
    for (out, ((leaving, entering), beyond)) in to.iter_mut().zip(rest) {
        for channel in 0..N {
            sums[channel] = sums[channel] + u32::from(entering[channel]) - u32::from(leaving[channel]);
            let sum = sums[channel]
                .wrapping_mul(whole)
                .wrapping_add((u32::from(leaving[channel]) + u32::from(beyond[channel])).wrapping_mul(edge));
            out[channel] = (sum.wrapping_add(1 << 23) >> 24) as u8;
        }
    }
}
