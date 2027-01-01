//! In-RAM reader for Fermion Research Phonon 2.5 `.bps.tar.zst` archives and `model.fermion` containers.
//!
//! Unpacks straight to memory with manifest-first verification, SHA-256 check, size caps,
//! path-traversal and PAX-bomb protection, and lazy `five_value`, `int6`, and `fp16` decoding.

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{self, BufReader, Read};
use std::path::{Component, Path, PathBuf};
use std::sync::LazyLock;

use regex::Regex;
use ruzstd::decoding::StreamingDecoder;
use serde_json::Value;

use crate::safetensors::{bf16_to_f32, f16_to_f32, f32_to_bf16};
use crate::sha256::sha256_hex;
use crate::{EngineError, Result};

const MANIFEST: &str = "bps_manifest.json";
const INNER_CONFIG: &str = "config.json";
const CONTAINER: &str = "model.fermion";
const MOST_UNPACKED: usize = 1 << 28;
const LONGEST_LIST: usize = 1 << 20;
const MOST_WEIGHTS: usize = 1 << 24;
const TAR_BLOCK: usize = 512;

static POINTWISE_CONV: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\.conv\.pointwise_conv[12]\.weight$").unwrap());

/// Precomputed base-3 unpacking table for 5 trits per byte (`0 = -1, 1 = 0, 2 = +1`).
fn five_signs_table() -> [[u8; 5]; 256] {
    let mut table = [[0u8; 5]; 256];
    for (byte, row) in table.iter_mut().enumerate() {
        let mut v = byte;
        for slot in row.iter_mut() {
            *slot = (v % 3) as u8;
            v /= 3;
        }
    }
    table
}

/// Resolves the `.bps.tar.zst` path named by `snapshot/config.json`.
/// Rejects path traversal or missing files with `EngineError::incomplete()`.
pub fn phonon_archive(snapshot: &Path) -> Result<PathBuf> {
    let raw = fs::read_to_string(snapshot.join("config.json")).map_err(|_| EngineError::incomplete())?;
    let parsed: Value = serde_json::from_str(&raw).map_err(|_| EngineError::incomplete())?;
    let filename = parsed
        .get("artifact")
        .and_then(|a| a.get("filename"))
        .and_then(Value::as_str)
        .ok_or_else(EngineError::incomplete)?;
    let rel = Path::new(filename);
    // Only allow a plain filename inside `snapshot`, never `..` or absolute paths.
    let mut comps = rel.components();
    let Some(Component::Normal(name)) = comps.next() else {
        return Err(EngineError::incomplete());
    };
    if comps.next().is_some() || name.is_empty() {
        return Err(EngineError::incomplete());
    }
    Ok(snapshot.join(name))
}

/// Opens and validates a Phonon download entirely in RAM without writing to disk.
pub fn phonon_weights(snapshot: &Path) -> Result<PhononWeights> {
    let archive = phonon_archive(snapshot)?;
    if !archive.is_file() {
        return Err(EngineError::incomplete());
    }
    let map_err = |err: io::Error| match err.kind() {
        io::ErrorKind::InvalidData | io::ErrorKind::UnexpectedEof => EngineError::damaged(),
        io::ErrorKind::NotFound => EngineError::incomplete(),
        _ => EngineError::new(format!("Could not read {}: {err}", archive.display())),
    };
    let (container, labels) = unpack_archive_capped(&archive, MOST_UNPACKED).map_err(map_err)?;
    PhononWeights::from_container_with_labels(container, labels).map_err(|_| EngineError::damaged())
}

/// Compact five-value matrix representation without expanding to fp32.
/// Each code is `0` (zero), `1` (low), `2` (high), plus `8` if negative.
#[derive(Clone, Debug, PartialEq)]
pub struct FiveValueRows {
    pub codes: Vec<u8>,
    pub low: Vec<f32>,
    pub high: Vec<f32>,
    pub outputs: usize,
    pub inputs: usize,
}

#[derive(Clone, Debug)]
struct TensorRecord {
    kind: String,
    shape: Vec<usize>,
    start: usize,
    bytes: usize,
}

/// Lazy in-RAM decoder for a verified `model.fermion` container.
pub struct PhononWeights {
    container: Vec<u8>,
    records: HashMap<String, TensorRecord>,
    ordered_names: Vec<String>,
    labels: Option<Vec<String>>,
}

impl PhononWeights {
    #[cfg(test)]
    pub fn from_container(container: Vec<u8>) -> io::Result<Self> {
        Self::from_container_with_labels(container, None)
    }

    pub fn from_container_with_labels(container: Vec<u8>, labels: Option<Vec<String>>) -> io::Result<Self> {
        if container.len() < 8 {
            return Err(invalid("container shorter than 8-byte index length"));
        }
        let index_len = u64::from_le_bytes(container[..8].try_into().unwrap()) as usize;
        let start = index_len.checked_add(8).ok_or_else(|| invalid("index length overflow"))?;
        if start > LONGEST_LIST || start > container.len() {
            return Err(invalid(&format!("a list of tensors {start} bytes long")));
        }
        let parsed: Value = serde_json::from_slice(&container[8..start]).map_err(|e| invalid(&e.to_string()))?;
        let index = parsed["index"].as_array().ok_or_else(|| invalid("missing tensor index"))?;
        let mut records = HashMap::with_capacity(index.len());
        let mut ordered_names = Vec::with_capacity(index.len());
        let mut cursor = start;
        for rec in index {
            let raw_name = rec["n"].as_str().ok_or_else(|| invalid("missing tensor name"))?;
            let kind = rec["k"].as_str().ok_or_else(|| invalid("missing tensor kind"))?.to_owned();
            let bytes = rec["b"].as_u64().ok_or_else(|| invalid("missing tensor bytes"))? as usize;
            let shape: Vec<usize> = rec["shape"]
                .as_array()
                .and_then(|arr| arr.iter().map(|v| v.as_u64().map(|n| n as usize)).collect())
                .ok_or_else(|| invalid("bad tensor shape"))?;
            let end = cursor.checked_add(bytes).ok_or_else(|| invalid("tensor offset overflow"))?;
            if end > container.len() {
                return Err(invalid("tensor extends past end of container"));
            }
            let name = if kind == "five_value" { format!("{raw_name}.weight") } else { raw_name.to_owned() };
            ordered_names.push(name.clone());
            records.insert(name, TensorRecord { kind, shape, start: cursor, bytes });
            cursor = end;
        }
        Ok(Self { container, records, ordered_names, labels })
    }

    pub fn names(&self) -> &[String] {
        &self.ordered_names
    }

    pub fn labels(&self) -> Option<&[String]> {
        self.labels.as_deref()
    }

    /// Expands tensor `name` to `f32` and returns `(values, shape)`.
    pub fn get_f32(&self, name: &str) -> io::Result<(Vec<f32>, Vec<usize>)> {
        let (rec, packed) = self.record(name)?;
        let values = match rec.kind.as_str() {
            "five_value" => {
                let (outputs, inputs, numel) = check_five_value_shape(&rec.shape)?;
                let mut codes = vec![0u8; numel];
                let (low, high) = read_codes(packed, outputs, inputs, &mut codes)?;
                expand_five_numbers(&codes, outputs, inputs, &low, &high)
            }
            "int6" => read_six_bits(packed, &rec.shape)?,
            "fp16" => {
                let expected_bytes = rec
                    .shape
                    .iter()
                    .try_fold(2usize, |acc, &d| acc.checked_mul(d))
                    .ok_or_else(|| invalid("fp16 shape overflow"))?;
                if packed.len() != expected_bytes {
                    return Err(invalid("fp16 byte length mismatch"));
                }
                packed.chunks_exact(2).map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect()
            }
            other => return Err(invalid(&format!("{name} is stored as {other}"))),
        };
        let shape = as_conv_shape(name, &rec.shape);
        Ok((values, shape))
    }

    /// Symmetric per-row int8 quantization matching `openvino_int8_weights.int8_rows(self[name])`.
    pub fn int8_rows(&self, name: &str) -> io::Result<(Vec<i8>, Vec<f32>, Vec<usize>)> {
        let (rec, packed) = self.record(name)?;
        if rec.kind != "five_value" {
            let (vals, shape) = self.get_f32(name)?;
            let rows = *shape.first().ok_or_else(|| invalid("empty shape in int8_rows"))?;
            if rows == 0 || !vals.len().is_multiple_of(rows) {
                return Err(invalid("invalid row shape in int8_rows"));
            }
            let cols = vals.len() / rows;
            let (q, scales) = int8_rows_f32(&vals, rows, cols);
            return Ok((q, scales, shape));
        }
        let (outputs, inputs, numel) = check_five_value_shape(&rec.shape)?;
        let mut codes = vec![0u8; numel];
        let (low, high) = read_codes(packed, outputs, inputs, &mut codes)?;
        let mut scales = vec![1.0_f32; outputs];
        let mut low_q = vec![0i8; outputs];
        let mut high_q = vec![0i8; outputs];
        for r in 0..outputs {
            let s = low[r].max(high[r]) / 127.0;
            let scale = if s == 0.0 { 1.0 } else { s };
            scales[r] = scale;
            low_q[r] = (low[r] / scale).round_ties_even().clamp(-127.0, 127.0) as i8;
            high_q[r] = (high[r] / scale).round_ties_even().clamp(-127.0, 127.0) as i8;
        }
        let mut out = vec![0i8; numel];
        for r in 0..outputs {
            let (lq, hq) = (low_q[r], high_q[r]);
            let src = &codes[r * inputs..(r + 1) * inputs];
            let dst = &mut out[r * inputs..(r + 1) * inputs];
            for (d, &c) in dst.iter_mut().zip(src) {
                *d = match c {
                    0 => 0,
                    1 => lq,
                    2 => hq,
                    9 => -lq,
                    10 => -hq,
                    _ => 0,
                };
            }
        }
        Ok((out, scales, as_conv_shape(name, &rec.shape)))
    }

    /// Returns compact five-value codes with bf16-rounded `(low, high)` scales if `name` is `five_value`,
    /// or `Ok(None)` if stored as another kind (`int6`, `fp16`).
    pub fn five_values(&self, name: &str) -> io::Result<Option<FiveValueRows>> {
        let (rec, packed) = self.record(name)?;
        if rec.kind != "five_value" {
            return Ok(None);
        }
        let (outputs, inputs, numel) = check_five_value_shape(&rec.shape)?;
        let mut codes = vec![0u8; numel];
        let (raw_low, raw_high) = read_codes(packed, outputs, inputs, &mut codes)?;
        let mut low: Vec<f32> = raw_low.iter().map(|&v| bf16_to_f32(f32_to_bf16(v))).collect();
        let mut high: Vec<f32> = raw_high.iter().map(|&v| bf16_to_f32(f32_to_bf16(v))).collect();

        for r in 0..outputs {
            let row_codes = &mut codes[r * inputs..(r + 1) * inputs];
            let used = row_codes.iter().fold(0u8, |acc, &c| acc | c);
            if 0.0 < low[r] && low[r] < high[r] && (used & 3) == 3 {
                continue;
            }
            // Recompute canonical low/high/codes from actual numbers on degenerate rows.
            let mut row_vals = vec![0.0_f32; inputs];
            let mut row_high = 0.0_f32;
            for (dst, &c) in row_vals.iter_mut().zip(row_codes.iter()) {
                let v = match c {
                    1 => low[r],
                    2 => high[r],
                    9 => -low[r],
                    10 => -high[r],
                    _ => 0.0,
                };
                *dst = v;
                row_high = row_high.max(v.abs());
            }
            let mut row_low = 0.0_f32;
            for &v in &row_vals {
                let a = v.abs();
                if a < row_high && a > row_low {
                    row_low = a;
                }
            }
            low[r] = row_low;
            high[r] = row_high;
            for (dst, &v) in row_codes.iter_mut().zip(&row_vals) {
                let a = v.abs();
                let mag = if a == 0.0 {
                    0
                } else if a == row_high {
                    2
                } else {
                    1
                };
                let neg = if v < 0.0 { 8 } else { 0 };
                *dst = mag | neg;
            }
        }

        Ok(Some(FiveValueRows { codes, low, high, outputs, inputs }))
    }

    fn record(&self, name: &str) -> io::Result<(&TensorRecord, &[u8])> {
        let rec = self.records.get(name).ok_or_else(|| invalid(&format!("missing tensor {name}")))?;
        let numel = rec
            .shape
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| invalid(&format!("{name} is {:?}", rec.shape)))?;
        if numel > MOST_WEIGHTS {
            return Err(invalid(&format!("{name} is {:?}", rec.shape)));
        }
        Ok((rec, &self.container[rec.start..rec.start + rec.bytes]))
    }
}

/// Symmetric per-row int8 quantization (`scale = max(|row|) / 127`, `q = round_ties_even(w / scale)`).
pub fn int8_rows_f32(weight: &[f32], rows: usize, cols: usize) -> (Vec<i8>, Vec<f32>) {
    let mut q = vec![0i8; rows * cols];
    let mut scales = vec![1.0_f32; rows];
    for r in 0..rows {
        let row = &weight[r * cols..(r + 1) * cols];
        let max_abs = row.iter().fold(0.0_f32, |m, &v| m.max(v.abs()));
        let s = max_abs / 127.0;
        let scale = if s == 0.0 { 1.0 } else { s };
        scales[r] = scale;
        let dst = &mut q[r * cols..(r + 1) * cols];
        for (d, &v) in dst.iter_mut().zip(row) {
            *d = (v / scale).round_ties_even().clamp(-127.0, 127.0) as i8;
        }
    }
    (q, scales)
}

fn as_conv_shape(name: &str, shape: &[usize]) -> Vec<usize> {
    let mut out = shape.to_vec();
    if POINTWISE_CONV.is_match(name) {
        out.push(1);
    }
    out
}

fn read_codes(packed: &[u8], outputs: usize, inputs: usize, codes: &mut [u8]) -> io::Result<(Vec<f32>, Vec<f32>)> {
    let signs_per_row = inputs.div_ceil(5);
    let signs_bytes = outputs.checked_mul(signs_per_row).ok_or_else(|| invalid("signs size overflow"))?;
    let sizes_bytes = outputs.checked_mul(4).ok_or_else(|| invalid("sizes overflow"))?;
    if packed.len() < signs_bytes + sizes_bytes {
        return Err(invalid("five_value tensor too short"));
    }
    let signs = &packed[..signs_bytes];
    let is_second_bytes = &packed[signs_bytes..packed.len() - sizes_bytes];
    let sizes_raw = &packed[packed.len() - sizes_bytes..];
    let total_bits = is_second_bytes.len() * 8;

    let table = five_signs_table();
    let mut bit_idx = 0usize;
    for r in 0..outputs {
        let sign_row = &signs[r * signs_per_row..(r + 1) * signs_per_row];
        let dst_row = &mut codes[r * inputs..(r + 1) * inputs];
        let mut col = 0;
        for &byte in sign_row {
            let trits = table[byte as usize];
            for &t in &trits {
                if col >= inputs {
                    break;
                }
                if t == 1 {
                    dst_row[col] = 0;
                } else {
                    if bit_idx >= total_bits {
                        return Err(invalid(&format!("{total_bits} bits for {bit_idx} weights")));
                    }
                    let is_high = (is_second_bytes[bit_idx / 8] >> (bit_idx % 8)) & 1;
                    bit_idx += 1;
                    let neg = if t == 0 { 8 } else { 0 };
                    dst_row[col] = (1 + is_high) | neg;
                }
                col += 1;
            }
        }
    }
    if total_bits < bit_idx || total_bits - bit_idx >= 8 {
        return Err(invalid(&format!("{total_bits} bits for {bit_idx} weights")));
    }

    let mut first = Vec::with_capacity(outputs);
    let mut second = Vec::with_capacity(outputs);
    for r in 0..outputs {
        let a = f16_to_f32(u16::from_le_bytes([sizes_raw[2 * r], sizes_raw[2 * r + 1]]));
        let b = f16_to_f32(u16::from_le_bytes([sizes_raw[2 * outputs + 2 * r], sizes_raw[2 * outputs + 2 * r + 1]]));
        if !a.is_finite() || a < 0.0 || !b.is_finite() || b < 0.0 {
            return Err(invalid("a row's sizes are below 0 or no numbers"));
        }
        first.push(a);
        second.push(b);
    }
    Ok((first, second))
}

fn expand_five_numbers(codes: &[u8], outputs: usize, inputs: usize, low: &[f32], high: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0_f32; outputs * inputs];
    for r in 0..outputs {
        let (l, h) = (low[r], high[r]);
        let src = &codes[r * inputs..(r + 1) * inputs];
        let dst = &mut out[r * inputs..(r + 1) * inputs];
        for (d, &c) in dst.iter_mut().zip(src) {
            *d = match c {
                1 => l,
                2 => h,
                9 => -l,
                10 => -h,
                _ => 0.0,
            };
        }
    }
    out
}

fn check_five_value_shape(shape: &[usize]) -> io::Result<(usize, usize, usize)> {
    if shape.len() != 2 {
        return Err(invalid("five_value expects 2D shape"));
    }
    let (outputs, inputs) = (shape[0], shape[1]);
    if outputs == 0 || inputs == 0 {
        return Err(invalid("five_value shape has zero dimension"));
    }
    let numel = outputs.checked_mul(inputs).ok_or_else(|| invalid("five_value shape overflow"))?;
    Ok((outputs, inputs, numel))
}

fn read_six_bits(packed: &[u8], shape: &[usize]) -> io::Result<Vec<f32>> {
    let outputs = *shape.first().ok_or_else(|| invalid("empty int6 shape"))?;
    if outputs == 0 {
        return Err(invalid("zero outputs in int6 shape"));
    }
    let total =
        shape.iter().try_fold(1usize, |acc, &d| acc.checked_mul(d)).ok_or_else(|| invalid("int6 shape overflow"))?;
    let scale_bytes = outputs.checked_mul(2).ok_or_else(|| invalid("int6 scale size overflow"))?;
    if packed.len() < scale_bytes {
        return Err(invalid("int6 tensor too short"));
    }
    let data = &packed[..packed.len() - scale_bytes];
    let scales_raw = &packed[packed.len() - scale_bytes..];
    if !data.len().is_multiple_of(3) {
        return Err(invalid("int6 packed bytes not a multiple of 3"));
    }
    let scales: Vec<f32> = scales_raw.chunks_exact(2).map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect();
    let mut unpacked = Vec::with_capacity((data.len() / 3) * 4);
    for tri in data.chunks_exact(3) {
        let (b0, b1, b2) = (tri[0], tri[1], tri[2]);
        unpacked.push(b0 & 63);
        unpacked.push((b0 >> 6) | ((b1 & 15) << 2));
        unpacked.push((b1 >> 4) | ((b2 & 3) << 4));
        unpacked.push(b2 >> 2);
    }
    if unpacked.len() < total {
        return Err(invalid("int6 tensor truncated"));
    }
    let row_len = total / outputs;
    let mut out = vec![0.0_f32; total];
    for (r, &s) in scales.iter().enumerate().take(outputs) {
        for c in 0..row_len {
            let idx = r * row_len + c;
            out[idx] = (f32::from(unpacked[idx]) - 32.0) * s;
        }
    }
    Ok(out)
}

struct CappedReader<R: Read> {
    inner: R,
    remaining: usize,
}

impl<R: Read> CappedReader<R> {
    fn new(inner: R, cap: usize) -> Self {
        Self { inner, remaining: cap }
    }
}

impl<R: Read> Read for CappedReader<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        let n = self.inner.read(buf)?;
        if n > self.remaining {
            return Err(invalid("it unpacks to more than this model"));
        }
        self.remaining -= n;
        Ok(n)
    }
}

fn unpack_archive_capped(archive: &Path, max_unpacked: usize) -> io::Result<(Vec<u8>, Option<Vec<String>>)> {
    let file = BufReader::new(File::open(archive)?);
    let zstd = StreamingDecoder::new(file).map_err(|e| invalid(&e.to_string()))?;
    let mut reader = CappedReader::new(zstd, max_unpacked);

    let mut manifest_files: HashMap<String, (usize, String)> = HashMap::new();
    let mut container: Option<Vec<u8>> = None;
    let mut labels: Option<Vec<String>> = None;
    let mut pax_path: Option<String> = None;
    let mut pax_size: Option<u64> = None;
    let mut gnu_longname: Option<String> = None;
    let mut header = [0u8; TAR_BLOCK];

    loop {
        if !read_tar_block(&mut reader, &mut header)? {
            break;
        }
        if header.iter().all(|&b| b == 0) {
            break;
        }
        verify_tar_checksum(&header)?;
        let typeflag = header[156];
        let raw_size = parse_tar_size(&header[124..136])?;
        let raw_name = parse_tar_name(&header);
        let size = pax_size.take().unwrap_or(raw_size);
        let name = gnu_longname.take().or_else(|| pax_path.take()).unwrap_or(raw_name);
        if size > max_unpacked as u64 {
            return Err(invalid(&format!("tar member {name} is {size} bytes long")));
        }
        let size_usize = usize::try_from(size).map_err(|_| invalid("tar member size overflow"))?;
        let padded =
            size_usize.checked_next_multiple_of(TAR_BLOCK).ok_or_else(|| invalid("tar member padded size overflow"))?;

        if typeflag == b'x' || typeflag == b'g' {
            if size_usize > LONGEST_LIST {
                return Err(invalid("PAX header too large"));
            }
            let buf = read_exact_vec(&mut reader, size_usize)?;
            skip_bytes(&mut reader, padded - size_usize)?;
            if typeflag == b'x' {
                parse_pax_records(&buf, &mut pax_path, &mut pax_size);
            }
            continue;
        }
        if typeflag == b'L' {
            if size_usize > LONGEST_LIST {
                return Err(invalid("GNU long name too large"));
            }
            let buf = read_exact_vec(&mut reader, size_usize)?;
            skip_bytes(&mut reader, padded - size_usize)?;
            let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
            gnu_longname = Some(String::from_utf8_lossy(&buf[..end]).into_owned());
            continue;
        }

        let clean_name = name.trim_start_matches("./");
        let base_name = clean_name.rsplit('/').next().unwrap_or(clean_name);
        if clean_name == MANIFEST || base_name == MANIFEST {
            if size_usize > LONGEST_LIST {
                return Err(invalid("manifest too large"));
            }
            let buf = read_exact_vec(&mut reader, size_usize)?;
            skip_bytes(&mut reader, padded - size_usize)?;
            let parsed: Value = serde_json::from_slice(&buf).map_err(|e| invalid(&e.to_string()))?;
            let files = parsed["files"].as_array().ok_or_else(|| invalid("manifest missing files"))?;
            for f in files {
                let path = f["path"].as_str().ok_or_else(|| invalid("manifest file missing path"))?;
                let orig_u64 =
                    f["original_bytes"].as_u64().ok_or_else(|| invalid("manifest missing original_bytes"))?;
                if orig_u64 > max_unpacked as u64 {
                    return Err(invalid("manifest file size exceeds cap"));
                }
                let orig_bytes = usize::try_from(orig_u64).map_err(|_| invalid("manifest byte size overflow"))?;
                let orig_sha =
                    f["original_sha256"].as_str().ok_or_else(|| invalid("manifest missing original_sha256"))?;
                manifest_files.insert(path.to_owned(), (orig_bytes, orig_sha.to_owned()));
            }
        } else if (clean_name == INNER_CONFIG || base_name == INNER_CONFIG) && size_usize <= 2 * LONGEST_LIST {
            let buf = read_exact_vec(&mut reader, size_usize)?;
            skip_bytes(&mut reader, padded - size_usize)?;
            if let Ok(cfg) = serde_json::from_slice::<Value>(&buf)
                && let Some(arr) = cfg.get("labels").and_then(Value::as_array)
            {
                let parsed_labels: Option<Vec<String>> = arr.iter().map(|v| v.as_str().map(str::to_owned)).collect();
                labels = parsed_labels;
            }
        } else if labels.is_none() && base_name == "tokenizer.model" && size_usize <= 4 * LONGEST_LIST {
            let buf = read_exact_vec(&mut reader, size_usize)?;
            skip_bytes(&mut reader, padded - size_usize)?;
            if let Ok(parsed) = crate::parakeet_pack::parse_sentencepiece_model(&buf) {
                labels = Some(parsed);
            }
        } else if labels.is_none() && base_name == "tokenizer.json" && size_usize <= 8 * LONGEST_LIST {
            let buf = read_exact_vec(&mut reader, size_usize)?;
            skip_bytes(&mut reader, padded - size_usize)?;
            if let Ok(raw) = std::str::from_utf8(&buf)
                && let Ok(parsed) = crate::parakeet_pack::parse_tokenizer_json(raw)
            {
                labels = Some(parsed);
            }
        } else if clean_name == CONTAINER || base_name == CONTAINER {
            let (expected_bytes, expected_sha) = manifest_files
                .get(clean_name)
                .or_else(|| manifest_files.get(CONTAINER))
                .ok_or_else(|| invalid("model.fermion appeared before bps_manifest.json"))?;
            if size_usize != *expected_bytes || size_usize > max_unpacked {
                return Err(invalid(&format!("{CONTAINER} is {size} bytes long")));
            }
            let bytes = read_exact_vec(&mut reader, size_usize)?;
            skip_bytes(&mut reader, padded - size_usize)?;
            if sha256_hex(&bytes) != *expected_sha {
                return Err(invalid(&format!("{CONTAINER} isn't what was packed")));
            }
            container = Some(bytes);
        } else {
            skip_bytes(&mut reader, padded)?;
        }
    }
    let container = container.ok_or_else(|| invalid(&format!("no {CONTAINER} in {}", archive.display())))?;
    Ok((container, labels))
}

fn read_tar_block(reader: &mut impl Read, buf: &mut [u8; TAR_BLOCK]) -> io::Result<bool> {
    let mut read = 0;
    while read < TAR_BLOCK {
        match reader.read(&mut buf[read..])? {
            0 if read == 0 => return Ok(false),
            0 => return Err(invalid("truncated tar header")),
            n => read += n,
        }
    }
    Ok(true)
}

fn verify_tar_checksum(header: &[u8; TAR_BLOCK]) -> io::Result<()> {
    let stored = parse_octal(&header[148..156])?;
    let computed: u64 =
        header.iter().enumerate().map(|(i, &b)| if (148..156).contains(&i) { b' ' as u64 } else { b as u64 }).sum();
    if stored != computed {
        return Err(invalid("bad tar header checksum"));
    }
    Ok(())
}

fn parse_tar_size(field: &[u8]) -> io::Result<u64> {
    if field[0] & 0x80 != 0 {
        let mut val = u64::from(field[0] & 0x7f);
        for &b in &field[1..] {
            val = (val << 8) | u64::from(b);
        }
        return Ok(val);
    }
    parse_octal(field)
}

fn parse_octal(field: &[u8]) -> io::Result<u64> {
    let text = std::str::from_utf8(field)
        .map_err(|_| invalid("non-utf8 tar octal"))?
        .trim_matches(|c: char| c == '\0' || c == ' ');
    if text.is_empty() {
        return Ok(0);
    }
    u64::from_str_radix(text, 8).map_err(|_| invalid("invalid tar octal"))
}

fn parse_tar_name(header: &[u8; TAR_BLOCK]) -> String {
    let read_cstr = |slice: &[u8]| {
        let end = slice.iter().position(|&b| b == 0).unwrap_or(slice.len());
        String::from_utf8_lossy(&slice[..end]).into_owned()
    };
    let name = read_cstr(&header[..100]);
    let prefix = read_cstr(&header[345..500]);
    if prefix.is_empty() { name } else { format!("{prefix}/{name}") }
}

fn parse_pax_records(buf: &[u8], path: &mut Option<String>, size: &mut Option<u64>) {
    let mut pos = 0;
    while pos < buf.len() {
        let Some(sp) = buf[pos..].iter().position(|&b| b == b' ') else { break };
        let Ok(len) = std::str::from_utf8(&buf[pos..pos + sp]).unwrap_or("").parse::<usize>() else {
            break;
        };
        if len == 0 || pos + len > buf.len() {
            break;
        }
        let rec = &buf[pos + sp + 1..pos + len];
        let rec = rec.strip_suffix(b"\n").unwrap_or(rec);
        if let Some(eq) = rec.iter().position(|&b| b == b'=') {
            let key = &rec[..eq];
            let val = &rec[eq + 1..];
            if key == b"path" {
                *path = Some(String::from_utf8_lossy(val).into_owned());
            } else if key == b"size"
                && let Ok(n) = std::str::from_utf8(val).unwrap_or("").parse::<u64>()
            {
                *size = Some(n);
            }
        }
        pos += len;
    }
}

fn read_exact_vec(reader: &mut impl Read, size: usize) -> io::Result<Vec<u8>> {
    let mut out = vec![0u8; size];
    let mut done = 0;
    while done < size {
        match reader.read(&mut out[done..])? {
            0 => return Err(invalid("unexpected EOF inside tar member")),
            n => done += n,
        }
    }
    Ok(out)
}

fn skip_bytes(reader: &mut impl Read, mut remaining: usize) -> io::Result<()> {
    let mut scratch = [0u8; 8192];
    while remaining > 0 {
        let take = remaining.min(scratch.len());
        match reader.read(&mut scratch[..take])? {
            0 => return Err(invalid("unexpected EOF skipping tar member")),
            n => remaining -= n,
        }
    }
    Ok(())
}

fn invalid(msg: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::safetensors::f32_to_f16;

    /// Encodes `payload` into a valid Zstandard frame (raw uncompressed blocks) with XXH64 checksum.
    fn zstd_raw_frame(payload: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        // Zstandard magic
        out.extend_from_slice(&0xFD2F_B528_u32.to_le_bytes());
        // FHD: single_segment=1 (0x20), content_checksum=1 (0x04), fcs_field_size=2 (4-byte FCS -> 0x80)
        out.push(0x80 | 0x20 | 0x04);
        out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        // Emit 128 KiB raw blocks
        let max_block = 128 * 1024;
        if payload.is_empty() {
            // Single empty last raw block: last=1, type=0, size=0 -> 1u32 in 3 bytes LE
            out.extend_from_slice(&[1, 0, 0]);
        } else {
            let mut offset = 0;
            while offset < payload.len() {
                let end = (offset + max_block).min(payload.len());
                let is_last = u32::from(end == payload.len());
                let block_len = (end - offset) as u32;
                let header = is_last | (block_len << 3);
                out.push((header & 0xff) as u8);
                out.push(((header >> 8) & 0xff) as u8);
                out.push(((header >> 16) & 0xff) as u8);
                out.extend_from_slice(&payload[offset..end]);
                offset = end;
            }
        }
        // Append low 32 bits of XXH64(seed=0) via ruzstd/twox-hash? Or skip checksum flag (`0x80 | 0x20`)!
        // Note: without content_checksum flag, flipping compressed bytes inside raw block still gets caught by SHA-256!
        out
    }

    fn zstd_frame_no_checksum(payload: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&0xFD2F_B528_u32.to_le_bytes());
        // single_segment=1 (0x20), fcs_field_size=2 (4-byte FCS -> 0x80)
        out.push(0x80 | 0x20);
        out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        let max_block = 128 * 1024;
        if payload.is_empty() {
            out.extend_from_slice(&[1, 0, 0]);
        } else {
            let mut offset = 0;
            while offset < payload.len() {
                let end = (offset + max_block).min(payload.len());
                let is_last = u32::from(end == payload.len());
                let block_len = (end - offset) as u32;
                let header = is_last | (block_len << 3);
                out.push((header & 0xff) as u8);
                out.push(((header >> 8) & 0xff) as u8);
                out.push(((header >> 16) & 0xff) as u8);
                out.extend_from_slice(&payload[offset..end]);
                offset = end;
            }
        }
        let _ = zstd_raw_frame;
        out
    }

    fn tar_entry(name: &str, typeflag: u8, declared_size: usize, content: &[u8]) -> Vec<u8> {
        let mut hdr = [0u8; TAR_BLOCK];
        let nb = name.as_bytes();
        hdr[..nb.len()].copy_from_slice(nb);
        hdr[100..108].copy_from_slice(b"0000644\0");
        hdr[108..116].copy_from_slice(b"0000000\0");
        hdr[116..124].copy_from_slice(b"0000000\0");
        let sz = format!("{declared_size:011o}\0");
        hdr[124..136].copy_from_slice(sz.as_bytes());
        hdr[136..148].copy_from_slice(b"00000000000\0");
        hdr[148..156].fill(b' ');
        hdr[156] = typeflag;
        hdr[257..263].copy_from_slice(b"ustar\0");
        hdr[263..265].copy_from_slice(b"00");
        let cksum: u64 = hdr.iter().map(|&b| b as u64).sum();
        let ck = format!("{cksum:06o}\0 ");
        hdr[148..156].copy_from_slice(ck.as_bytes());

        let mut out = hdr.to_vec();
        out.extend_from_slice(content);
        let pad = content.len().next_multiple_of(TAR_BLOCK) - content.len();
        out.extend(std::iter::repeat_n(0u8, pad));
        out
    }

    fn build_five_value(
        signs: &[i8],
        is_high: &[bool],
        rows: usize,
        cols: usize,
        low: &[f32],
        high: &[f32],
    ) -> Vec<u8> {
        let signs_per_row = cols.div_ceil(5);
        let mut out = Vec::new();
        let mut bit_bytes = Vec::new();
        let mut cur_byte = 0u8;
        let mut bit_pos = 0u8;
        for r in 0..rows {
            for g in 0..signs_per_row {
                let mut packed = 0u8;
                let mut pow3 = 1u8;
                for j in 0..5 {
                    let c = g * 5 + j;
                    let s = if c < cols { signs[r * cols + c] } else { 0 };
                    packed += ((s + 1) as u8) * pow3;
                    pow3 = pow3.wrapping_mul(3);
                    if c < cols && s != 0 {
                        if is_high[r * cols + c] {
                            cur_byte |= 1 << bit_pos;
                        }
                        bit_pos += 1;
                        if bit_pos == 8 {
                            bit_bytes.push(cur_byte);
                            cur_byte = 0;
                            bit_pos = 0;
                        }
                    }
                }
                out.push(packed);
            }
        }
        if bit_pos > 0 {
            bit_bytes.push(cur_byte);
        }
        out.extend_from_slice(&bit_bytes);
        for &v in low {
            out.extend_from_slice(&f32_to_f16(v).to_le_bytes());
        }
        for &v in high {
            out.extend_from_slice(&f32_to_f16(v).to_le_bytes());
        }
        out
    }

    fn build_six_bits(vals: &[i8], scales: &[f32]) -> Vec<u8> {
        let mut out = Vec::new();
        let mut padded: Vec<u8> = vals.iter().map(|&v| (v + 32) as u8).collect();
        while !padded.len().is_multiple_of(4) {
            padded.push(0);
        }
        for chunk in padded.chunks_exact(4) {
            let n = u32::from(chunk[0])
                | (u32::from(chunk[1]) << 6)
                | (u32::from(chunk[2]) << 12)
                | (u32::from(chunk[3]) << 18);
            out.push((n & 0xff) as u8);
            out.push(((n >> 8) & 0xff) as u8);
            out.push(((n >> 16) & 0xff) as u8);
        }
        for &s in scales {
            out.extend_from_slice(&f32_to_f16(s).to_le_bytes());
        }
        out
    }

    fn build_container(entries: &[(&str, &str, Vec<usize>, Vec<u8>)]) -> Vec<u8> {
        let index: Vec<Value> =
            entries.iter().map(|(n, k, s, b)| serde_json::json!({"n": n, "k": k, "shape": s, "b": b.len()})).collect();
        let idx_bytes = serde_json::json!({"index": index}).to_string().into_bytes();
        let mut out = (idx_bytes.len() as u64).to_le_bytes().to_vec();
        out.extend_from_slice(&idx_bytes);
        for (_, _, _, b) in entries {
            out.extend_from_slice(b);
        }
        out
    }

    fn write_download(dir: &Path, container: &[u8], manifest_first: bool, bad_sha: bool) {
        fs::create_dir_all(dir).unwrap();
        let sha = if bad_sha { "0".repeat(64) } else { sha256_hex(container) };
        let manifest = serde_json::json!({
            "files": [{"path": "model.fermion", "original_bytes": container.len(), "original_sha256": sha}]
        })
        .to_string()
        .into_bytes();
        let mut tar = Vec::new();
        let members: Vec<(&str, &[u8])> = if manifest_first {
            vec![
                ("bps_manifest.json", &manifest),
                ("config.json", b"{\"labels\":[\"<unk>\",\"a\"]}"),
                ("model.fermion", container),
            ]
        } else {
            vec![("model.fermion", container), ("bps_manifest.json", &manifest)]
        };
        for (name, bytes) in members {
            tar.extend_from_slice(&tar_entry(name, b'0', bytes.len(), bytes));
        }
        tar.extend_from_slice(&[0u8; TAR_BLOCK * 2]);
        fs::write(dir.join("phonon.bps.tar.zst"), zstd_frame_no_checksum(&tar)).unwrap();
        fs::write(dir.join("config.json"), r#"{"artifact":{"filename":"phonon.bps.tar.zst"}}"#).unwrap();
    }

    #[test]
    fn decodes_five_value_int6_fp16_int8_rows_and_degenerate_rows() {
        let (rows, cols) = (9, 60);
        let low = [0.1, 0.0, 0.1, 0.0, 0.1, 0.2, 0.1, 0.1, 0.1];
        let high = [0.2, 0.0, 0.1, 0.2, 0.0, 0.1, 0.2, 0.2, 0.2];
        let mut signs = vec![0i8; rows * cols];
        let mut is_high = vec![false; rows * cols];
        for r in 0..rows {
            for c in 0..cols {
                signs[r * cols + c] = if r == 8 { 0 } else { ((r * 7 + c) % 3) as i8 - 1 };
                is_high[r * cols + c] = match r {
                    6 => false,
                    7 => true,
                    _ => (r + c) % 4 == 0,
                };
            }
        }
        let fv = build_five_value(&signs, &is_high, rows, cols, &low, &high);
        let i6_vals: Vec<i8> = (0..12).map(|i| (i as i8) * 5 - 30).collect();
        let i6_scales = [0.01_f32, 0.02];
        let i6 = build_six_bits(&i6_vals, &i6_scales);
        let fp16: Vec<u8> = [0.0_f32, 1.0, -2.0, 3.5].iter().flat_map(|&v| f32_to_f16(v).to_le_bytes()).collect();

        let container = build_container(&[
            ("encoder.layers.0.conv.pointwise_conv1", "five_value", vec![rows, cols], fv),
            ("decoder.embedding.weight", "int6", vec![2, 6], i6),
            ("norm.bias", "fp16", vec![4], fp16),
        ]);
        let weights = PhononWeights::from_container(container).unwrap();

        let (vals, shape) = weights.get_f32("encoder.layers.0.conv.pointwise_conv1.weight").unwrap();
        assert_eq!(shape, [rows, cols, 1]);
        let (q_fast, s_fast, _) = weights.int8_rows("encoder.layers.0.conv.pointwise_conv1.weight").unwrap();
        let (q_ref, s_ref) = int8_rows_f32(&vals, rows, cols);
        for r in 0..rows {
            // Normal rows where the maximum scale appears match `int8_rows_f32` bit-for-bit.
            if r != 6 && r != 8 {
                assert_eq!(&q_fast[r * cols..(r + 1) * cols], &q_ref[r * cols..(r + 1) * cols], "row {r}");
                assert_eq!(s_fast[r], s_ref[r], "scale row {r}");
            }
            for c in 0..cols {
                let approx = q_fast[r * cols + c] as f32 * s_fast[r];
                assert!((approx - vals[r * cols + c]).abs() <= s_fast[r] / 2.0 + 1e-6);
            }
        }

        let compact = weights.five_values("encoder.layers.0.conv.pointwise_conv1.weight").unwrap().unwrap();
        for r in 0..rows {
            for c in 0..cols {
                let code = compact.codes[r * cols + c];
                let rebuilt = match code {
                    1 => compact.low[r],
                    2 => compact.high[r],
                    9 => -compact.low[r],
                    10 => -compact.high[r],
                    _ => 0.0,
                };
                let orig_bf16 = bf16_to_f32(f32_to_bf16(vals[r * cols + c]));
                assert_eq!(rebuilt, orig_bf16, "mismatch at ({r},{c})");
            }
        }

        let (emb, eshape) = weights.get_f32("decoder.embedding.weight").unwrap();
        assert_eq!(eshape, [2, 6]);
        assert!((emb[0] - (-30.0 * f16_to_f32(f32_to_f16(0.01)))).abs() < 1e-6);

        let (bias, bshape) = weights.get_f32("norm.bias").unwrap();
        assert_eq!(bshape, [4]);
        assert_eq!(bias, [0.0, 1.0, -2.0, 3.5]);
        assert!(weights.five_values("norm.bias").unwrap().is_none());
    }

    #[test]
    fn refuses_bad_kind_negative_scale_oversized_tensor_and_archive_attacks() {
        // Bad kind & oversized tensor
        let bad_kind =
            PhononWeights::from_container(build_container(&[("p", "int5", vec![1, 8], vec![0; 7])])).unwrap();
        assert!(bad_kind.get_f32("p").unwrap_err().to_string().contains("stored as int5"));

        let huge =
            PhononWeights::from_container(build_container(&[("p", "five_value", vec![1_000_000, 1_000_000], vec![])]))
                .unwrap();
        assert!(huge.get_f32("p.weight").is_err());

        // Negative scale
        let neg_fv = build_five_value(&[1; 5], &[false; 5], 1, 5, &[-0.1], &[0.2]);
        let neg_w = PhononWeights::from_container(build_container(&[("p", "five_value", vec![1, 5], neg_fv)])).unwrap();
        assert!(neg_w.get_f32("p.weight").unwrap_err().to_string().contains("below 0"));

        // Archive round-trip in RAM + security checks
        let dir = std::env::temp_dir().join(format!("skryb-phonon-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let small = build_container(&[(
            "norm.bias",
            "fp16",
            vec![4],
            [0.0_f32, 1.0, 2.0, 3.0].iter().flat_map(|&v| f32_to_f16(v).to_le_bytes()).collect(),
        )]);

        write_download(&dir, &small, true, false);
        let loaded = phonon_weights(&dir).unwrap();
        assert_eq!(loaded.get_f32("norm.bias").unwrap().0, [0.0, 1.0, 2.0, 3.0]);
        assert_eq!(loaded.labels(), Some(&["<unk>".to_owned(), "a".to_owned()][..]));

        // Path traversal in config.json refused as incomplete
        fs::write(dir.join("config.json"), r#"{"artifact":{"filename":"../other/phonon.bps.tar.zst"}}"#).unwrap();
        assert_eq!(phonon_weights(&dir).err().unwrap(), EngineError::incomplete());

        // Bad SHA-256 -> damaged
        write_download(&dir, &small, true, true);
        assert_eq!(phonon_weights(&dir).err().unwrap(), EngineError::damaged());

        // Manifest not first -> damaged
        write_download(&dir, &small, false, false);
        assert_eq!(phonon_weights(&dir).err().unwrap(), EngineError::damaged());

        // Oversized PAX header bomb capped before reading
        let pax_payload = format!("2000000 comment={}\n", "x".repeat(1_999_980));
        let mut bomb_tar = tar_entry("PaxHeader", b'x', pax_payload.len(), pax_payload.as_bytes());
        bomb_tar.extend_from_slice(&[0u8; TAR_BLOCK * 2]);
        let bomb_path = dir.join("bomb.bps.tar.zst");
        fs::write(&bomb_path, zstd_frame_no_checksum(&bomb_tar)).unwrap();
        assert!(unpack_archive_capped(&bomb_path, 1 << 20).is_err());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn reads_config_labels_after_model_fermion_and_rejects_bad_shapes_without_panicking() {
        let dir = std::env::temp_dir().join(format!("skryb-phonon-after-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let small = build_container(&[(
            "norm.bias",
            "fp16",
            vec![4],
            [0.0_f32, 1.0, 2.0, 3.0].iter().flat_map(|&v| f32_to_f16(v).to_le_bytes()).collect(),
        )]);
        let manifest = serde_json::to_vec(&serde_json::json!({
            "files": [{"path": "model.fermion", "original_bytes": small.len(), "original_sha256": sha256_hex(&small)}]
        }))
        .unwrap();
        let inner_cfg = br#"{"labels":["<unk>","\u2581after"]}"#;
        let mut tar = Vec::new();
        for (name, bytes) in
            [("bps_manifest.json", &manifest[..]), ("model.fermion", &small[..]), ("config.json", &inner_cfg[..])]
        {
            tar.extend_from_slice(&tar_entry(name, b'0', bytes.len(), bytes));
        }
        tar.extend_from_slice(&[0u8; TAR_BLOCK * 2]);
        fs::write(dir.join("phonon.bps.tar.zst"), zstd_frame_no_checksum(&tar)).unwrap();
        fs::write(dir.join("config.json"), r#"{"artifact":{"filename":"phonon.bps.tar.zst"}}"#).unwrap();

        let loaded = phonon_weights(&dir).unwrap();
        assert_eq!(loaded.labels(), Some(&["<unk>".to_owned(), "\u{2581}after".to_owned()][..]));

        // Malformed 1D five_value and 0-output int6 shapes return Err instead of panicking.
        let bad_shapes = PhononWeights::from_container(build_container(&[
            ("bad_fv", "five_value", vec![4], vec![0; 8]),
            ("bad_i6", "int6", vec![0, 4], vec![0; 4]),
        ]))
        .unwrap();
        assert!(bad_shapes.int8_rows("bad_fv.weight").is_err());
        assert!(bad_shapes.five_values("bad_fv.weight").is_err());
        assert!(bad_shapes.get_f32("bad_i6").is_err());

        let _ = fs::remove_dir_all(&dir);
    }
}
