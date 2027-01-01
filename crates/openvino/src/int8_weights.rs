//! Symmetric per-output-channel int8 weight packing and fp16/bf16 conversions.

use crate::{OpenVinoError, Result};

/// Quantized symmetric per-row int8 tensor and its per-row fp32 scales (`weight ~= q * scale`).
#[derive(Clone, Debug, PartialEq)]
pub struct Int8Weight {
    pub values: Vec<i8>,
    pub shape: Vec<usize>,
    pub scales: Vec<f32>,
    pub scale_shape: Vec<usize>,
}

/// Quantizes `weight` to symmetric int8 with one fp32 scale per slice along axis 0.
pub fn int8_rows(weight: &[f32], shape: &[usize]) -> Result<Int8Weight> {
    if shape.is_empty() {
        return Err(OpenVinoError::graph("int8_rows requires a tensor with at least one dimension"));
    }
    let expected: usize = shape.iter().copied().product();
    if weight.len() != expected {
        return Err(OpenVinoError::graph(format!(
            "int8_rows length mismatch: got {} elements for shape {:?}",
            weight.len(),
            shape
        )));
    }
    let rows = shape[0];
    let row_len = expected.checked_div(rows).unwrap_or(0);
    let mut values = Vec::with_capacity(expected);
    let mut scales = Vec::with_capacity(rows);

    for r in 0..rows {
        let slice = &weight[r * row_len..(r + 1) * row_len];
        let max_abs = slice.iter().map(|v| v.abs()).fold(0.0_f32, f32::max);
        let scale = if max_abs == 0.0 { 1.0_f32 } else { max_abs / 127.0_f32 };
        scales.push(scale);
        for &v in slice {
            let q = (v / scale).round_ties_even().clamp(-127.0, 127.0) as i8;
            values.push(q);
        }
    }

    let mut scale_shape = vec![1; shape.len()];
    scale_shape[0] = rows;
    Ok(Int8Weight { values, shape: shape.to_vec(), scales, scale_shape })
}

/// Widens raw bf16 bits (`u16`) to exact `f32` values.
pub fn widen_bf16(bits: &[u16]) -> Vec<f32> {
    bits.iter().map(|&b| f32::from_bits((b as u32) << 16)).collect()
}

/// Converts a single `f32` to bf16 bits using round-to-nearest-even.
pub fn f32_to_bf16(value: f32) -> u16 {
    let bits = value.to_bits();
    if value.is_nan() {
        return ((bits >> 16) as u16) | 0x0040;
    }
    let lsb = (bits >> 16) & 1;
    let rounding_bias = 0x7FFF + lsb;
    (bits.wrapping_add(rounding_bias) >> 16) as u16
}

/// Converts an `f32` slice to IEEE 754 binary16 bits (`u16`), round-to-nearest-even.
pub fn f32_slice_to_f16(values: &[f32]) -> Vec<u16> {
    values.iter().map(|&v| f32_to_f16(v)).collect()
}

/// Converts IEEE 754 binary16 bits (`u16`) to `f32`.
pub fn f16_slice_to_f32(bits: &[u16]) -> Vec<f32> {
    bits.iter().map(|&b| f16_to_f32(b)).collect()
}

/// Converts a single `f32` to IEEE 754 binary16 bits (`u16`), round-to-nearest-even.
pub fn f32_to_f16(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let frac = bits & 0x007F_FFFF;

    if exp == 0xFF {
        if frac == 0 {
            return sign | 0x7C00;
        }
        let payload = (frac >> 13) as u16;
        return sign | 0x7C00 | payload.max(1);
    }

    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7C00;
    }
    if unbiased < -25 {
        return sign;
    }
    if unbiased < -14 {
        let mant = frac | 0x0080_0000;
        let shift = (-14 - unbiased) as u32;
        let half_bit = 1_u32 << (shift + 12);
        let mask = (1_u32 << (shift + 13)) - 1;
        let rem = mant & mask;
        let mut sub = mant >> (shift + 13);
        if rem > half_bit || (rem == half_bit && (sub & 1) != 0) {
            sub += 1;
        }
        return sign | (sub as u16);
    }

    let h_exp = ((unbiased + 15) as u32) << 10;
    let mut h_frac = frac >> 13;
    let rem = frac & 0x1FFF;
    if rem > 0x1000 || (rem == 0x1000 && (h_frac & 1) != 0) {
        h_frac += 1;
        if h_frac == 0x0400 {
            let next_exp = h_exp + 0x0400;
            if next_exp >= 0x7C00 {
                return sign | 0x7C00;
            }
            return sign | (next_exp as u16);
        }
    }
    sign | ((h_exp | h_frac) as u16)
}

/// Converts IEEE 754 binary16 bits (`u16`) to `f32`.
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let frac = (bits & 0x03FF) as u32;

    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign);
        }
        let mut m = frac;
        let mut e: i32 = -14;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        let f_exp = ((e + 127) as u32) << 23;
        return f32::from_bits(sign | f_exp | (m << 13));
    }
    if exp == 31 {
        let f_frac = if frac == 0 { 0 } else { (frac << 13) | 0x0040_0000 };
        return f32::from_bits(sign | 0x7F80_0000 | f_frac);
    }
    let f_exp = (exp + 112) << 23;
    f32::from_bits(sign | f_exp | (frac << 13))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn int8_rows_quantizes_symmetric_per_row_and_handles_zero_rows() {
        let data = vec![0.0, 0.0, 0.0, -12.7, 6.35, 12.7];
        let packed = int8_rows(&data, &[2, 3]).unwrap();
        assert_eq!(packed.shape, vec![2, 3]);
        assert_eq!(packed.scale_shape, vec![2, 1]);
        assert_eq!(packed.scales[0], 1.0);
        assert_eq!(&packed.values[0..3], &[0, 0, 0]);
        assert!((packed.scales[1] - 0.1).abs() < 1e-6);
        assert_eq!(&packed.values[3..6], &[-127, 64, 127]);
    }

    #[test]
    fn int8_rows_preserves_higher_rank_scale_shape() {
        let data = vec![1.0_f32; 24];
        let packed = int8_rows(&data, &[2, 3, 2, 2]).unwrap();
        assert_eq!(packed.scale_shape, vec![2, 1, 1, 1]);
        assert_eq!(packed.values, vec![127; 24]);
    }

    #[test]
    fn f16_roundtrip_handles_special_and_subnormal_values() {
        for &v in &[0.0_f32, -0.0, 1.0, -2.5, 65504.0, 1e-5, f32::INFINITY, f32::NEG_INFINITY] {
            let h = f32_to_f16(v);
            let back = f16_to_f32(h);
            if v.is_infinite() {
                assert!(back.is_infinite());
                assert_eq!(back.is_sign_negative(), v.is_sign_negative());
            } else {
                assert!((back - v).abs() <= v.abs() * 1e-3 + 1e-5, "v={v} back={back}");
            }
        }
        assert!(f16_to_f32(f32_to_f16(f32::NAN)).is_nan());
        // Exact 2^-25 ties to even (0), while 2^-25 + ulp rounds up to smallest subnormal 0x0001.
        let half_min_subnormal = f32::from_bits((127 - 25) << 23);
        let above_half = f32::from_bits(((127 - 25) << 23) | 1);
        assert_eq!(f32_to_f16(half_min_subnormal), 0x0000);
        assert_eq!(f32_to_f16(above_half), 0x0001);
        assert_eq!(f32_to_f16(-above_half), 0x8001);
    }

    #[test]
    fn bf16_roundtrip_matches_exact_bit_shift() {
        let vals = [0.0_f32, 1.5, -3.25, 1024.0];
        let bits: Vec<u16> = vals.iter().map(|&v| f32_to_bf16(v)).collect();
        let widened = widen_bf16(&bits);
        assert_eq!(widened, vals);
    }
}
