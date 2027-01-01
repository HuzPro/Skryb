//! Pack Nemotron-3 Diarization weights into `PKCPU002` for `native/cpu/nd_cpu.c`,
//! reading either NVIDIA's small GGUF (`Nemotron-3-Diarization.q8_0.gguf`) or `model.safetensors`.

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::os::windows::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock, PoisonError};
use std::time::Instant;

use log::{info, warn};
use rayon::prelude::*;
use windows::Win32::Storage::FileSystem::{MOVEFILE_REPLACE_EXISTING, MoveFileExW};
use windows::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL};
use windows::core::HSTRING;

use crate::diarization::{SafetensorMeta, load_configs, read_safetensor_f32_from, safetensors_header};
use crate::error::{ListenError, Result};

/// Packed weights directory beside the downloaded snapshot.
pub const PACK_DIRECTORY_NAME: &str = ".native-cpu";
/// NVIDIA's 8-bit GGUF filename inside the snapshot.
pub const SMALL_DIARIZER_WEIGHTS: &str = "Nemotron-3-Diarization.q8_0.gguf";

pub const MAGIC: &[u8; 8] = b"PKCPU002";
pub const HEADER_BYTES: usize = 131_072;
const ENTRY_BYTES: usize = 56;
const MOST_TENSORS: usize = (HEADER_BYTES - 20) / ENTRY_BYTES;
const ALIGN: u64 = 4096;
const BLOCK: usize = 64;
const GROUP: usize = 64;

static ONE_PACK_AT_A_TIME: Mutex<()> = Mutex::new(());

const MAX_PACK_THREADS: usize = 8;

/// Dedicated rayon pool for packing diarizer weights at below-normal thread priority.
fn pack_pool() -> &'static rayon::ThreadPool {
    static POOL: OnceLock<rayon::ThreadPool> = OnceLock::new();
    POOL.get_or_init(|| {
        let threads = std::thread::available_parallelism().map(|n| n.get().clamp(1, MAX_PACK_THREADS)).unwrap_or(4);
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .thread_name(|i| format!("skryb-diar-pack-{i}"))
            .start_handler(|_| {
                // SAFETY: lowers priority of this newly spawned worker thread only.
                let _ = unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL) };
            })
            .build()
            .expect("diarizer pack rayon thread pool")
    })
}

/// Writes aligned named tensors behind a 128 KiB CRC-32 `PKCPU002` header.
pub struct PackWriter {
    file: BufWriter<File>,
    end: u64,
    entries: Vec<(String, u64, u64)>,
}

impl PackWriter {
    pub fn new(file: File) -> Result<Self> {
        let mut writer = BufWriter::with_capacity(1 << 20, file);
        writer.write_all(&vec![0u8; HEADER_BYTES])?;
        Ok(Self { file: writer, end: HEADER_BYTES as u64, entries: Vec::new() })
    }

    pub fn begin(&mut self, name: &str) -> Result<()> {
        let aligned = self.end.next_multiple_of(ALIGN);
        if aligned > self.end {
            let pad = (aligned - self.end) as usize;
            self.file.write_all(&vec![0u8; pad])?;
            self.end = aligned;
        }
        self.entries.push((name.to_owned(), self.end, 0));
        Ok(())
    }

    pub fn add_bytes(&mut self, bytes: &[u8]) -> Result<()> {
        self.file.write_all(bytes)?;
        self.end += bytes.len() as u64;
        if let Some(last) = self.entries.last_mut() {
            last.2 += bytes.len() as u64;
        }
        Ok(())
    }

    pub fn tensor_bytes(&mut self, name: &str, bytes: &[u8]) -> Result<()> {
        self.begin(name)?;
        self.add_bytes(bytes)
    }

    pub fn tensor_f32(&mut self, name: &str, values: &[f32]) -> Result<()> {
        let mut raw = Vec::with_capacity(values.len() * 4);
        for &v in values {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        self.tensor_bytes(name, &raw)
    }

    pub fn tensor_i32(&mut self, name: &str, values: &[i32]) -> Result<()> {
        let mut raw = Vec::with_capacity(values.len() * 4);
        for &v in values {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        self.tensor_bytes(name, &raw)
    }

    pub fn finish(mut self) -> Result<()> {
        if self.entries.len() > MOST_TENSORS {
            return Err(ListenError::InvalidData(format!(
                "pack holds {} tensors, more than the {MOST_TENSORS} limit",
                self.entries.len()
            )));
        }
        let mut header = vec![0u8; HEADER_BYTES];
        header[..8].copy_from_slice(MAGIC);
        header[8..12].copy_from_slice(&(self.entries.len() as u32).to_le_bytes());
        for (i, (name, offset, size)) in self.entries.iter().enumerate() {
            let at = 16 + i * ENTRY_BYTES;
            let name_bytes = name.as_bytes();
            let copy_len = name_bytes.len().min(40);
            header[at..at + copy_len].copy_from_slice(&name_bytes[..copy_len]);
            header[at + 40..at + 48].copy_from_slice(&offset.to_le_bytes());
            header[at + 48..at + 56].copy_from_slice(&size.to_le_bytes());
        }
        let crc = crc32fast::hash(&header[..HEADER_BYTES - 4]);
        header[HEADER_BYTES - 4..].copy_from_slice(&crc.to_le_bytes());

        self.file.flush()?;
        let mut inner = self.file.into_inner().map_err(|e| ListenError::Io(e.into_error()))?;
        inner.seek(SeekFrom::Start(0))?;
        inner.write_all(&header)?;
        inner.sync_all()?;
        Ok(())
    }
}

/// Entry parsed from a `PKCPU002` header.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PackEntry {
    pub name: String,
    pub offset: u64,
    pub size: u64,
}

/// Verify magic, CRC-32, tensor count, and file bounds of a `PKCPU002` pack.
pub fn is_readable_pack(path: &Path) -> bool {
    parse_pack_header(path).is_ok()
}

/// Parse and CRC-verify the 128 KiB `PKCPU002` header.
pub fn parse_pack_header(path: &Path) -> Result<HashMap<String, PackEntry>> {
    let mut file = File::open(path)?;
    let length = file.metadata()?.len();
    if length < HEADER_BYTES as u64 {
        return Err(ListenError::InvalidData(format!("{} is truncated", path.display())));
    }
    let mut header = vec![0u8; HEADER_BYTES];
    file.read_exact(&mut header)?;
    if &header[..8] != MAGIC {
        return Err(ListenError::InvalidData(format!("{} is not a PKCPU002 pack", path.display())));
    }
    let expected_crc = u32::from_le_bytes(header[HEADER_BYTES - 4..].try_into().unwrap());
    let actual_crc = crc32fast::hash(&header[..HEADER_BYTES - 4]);
    if actual_crc != expected_crc {
        return Err(ListenError::InvalidData(format!("{} header CRC mismatch", path.display())));
    }
    let count = u32::from_le_bytes(header[8..12].try_into().unwrap()) as usize;
    if count > MOST_TENSORS {
        return Err(ListenError::InvalidData(format!("{} has too many tensors ({count})", path.display())));
    }
    let mut map = HashMap::with_capacity(count);
    for i in 0..count {
        let at = 16 + i * ENTRY_BYTES;
        let name_raw = &header[at..at + 40];
        let name_end = name_raw.iter().position(|&b| b == 0).unwrap_or(40);
        let name = std::str::from_utf8(&name_raw[..name_end])
            .map_err(|_| ListenError::InvalidData("invalid UTF-8 tensor name".into()))?
            .to_owned();
        let offset = u64::from_le_bytes(header[at + 40..at + 48].try_into().unwrap());
        let size = u64::from_le_bytes(header[at + 48..at + 56].try_into().unwrap());
        if offset.checked_add(size).is_none_or(|end| end > length) {
            return Err(ListenError::InvalidData(format!("tensor {name} exceeds file length")));
        }
        map.insert(name.clone(), PackEntry { name, offset, size });
    }
    Ok(map)
}

/// Read one tensor from a `PKCPU002` file as `f32` values (copied so the file stays unmapped).
pub fn read_pack_f32(path: &Path, name: &str) -> Result<Vec<f32>> {
    let entries = parse_pack_header(path)?;
    let entry = entries
        .get(name)
        .ok_or_else(|| ListenError::InvalidData(format!("tensor {name} missing from {}", path.display())))?;
    let mut file = File::open(path)?;
    file.seek(SeekFrom::Start(entry.offset))?;
    let mut bytes = vec![0u8; entry.size as usize];
    file.read_exact(&mut bytes)?;
    Ok(bytes.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect())
}

/// Pack `target` once using atomic staged replacement unless a valid `PKCPU002` pack is already present.
pub fn packed_once(target: &Path, write: impl FnOnce(&mut PackWriter) -> Result<()>) -> Result<PathBuf> {
    let _guard = ONE_PACK_AT_A_TIME.lock().unwrap_or_else(PoisonError::into_inner);
    if !is_readable_pack(target) {
        let started = Instant::now();
        if let Some(parent) = target.parent() {
            fs::create_dir_all(parent)?;
        }
        let _ = fs::remove_file(target);
        let staged = target.with_extension("partial");
        let write_res = (|| {
            let mut writer = PackWriter::new(File::create(&staged)?)?;
            write(&mut writer)?;
            writer.finish()
        })();
        if let Err(err) = write_res {
            let _ = fs::remove_file(&staged);
            return Err(err);
        }
        // SAFETY: atomic file replacement on Windows.
        unsafe { MoveFileExW(&HSTRING::from(staged.as_path()), &HSTRING::from(target), MOVEFILE_REPLACE_EXISTING) }
            .map_err(|e| {
                let _ = fs::remove_file(&staged);
                ListenError::Runtime(format!("Could not place packed model {}: {e}", target.display()))
            })?;
        info!("Packed {} (once per download) in {:.1}s", target.display(), started.elapsed().as_secs_f64());
    }
    Ok(target.to_path_buf())
}

/// Load a packed model, repacking once automatically if an existing pack is corrupt.
pub fn load_packed<T>(
    target: &Path,
    mut write: impl FnMut(&mut PackWriter) -> Result<()>,
    mut load: impl FnMut(&Path) -> Result<T>,
) -> Result<T> {
    let damaged_download =
        || ListenError::Diarization("The model is damaged. Download it again on the Model page.".into());
    let is_new = !target.exists();
    let packed = match packed_once(target, &mut write) {
        Ok(path) => path,
        Err(ListenError::InvalidData(_)) => return Err(damaged_download()),
        Err(other) => return Err(other),
    };
    match load(&packed) {
        Ok(loaded) => Ok(loaded),
        Err(ListenError::InvalidData(msg)) if !is_new => {
            warn!("{} is damaged, so the model is packed again: {msg}", target.display());
            let _ = fs::remove_file(target);
            let repacked = match packed_once(target, &mut write) {
                Ok(path) => path,
                Err(ListenError::InvalidData(_)) => return Err(damaged_download()),
                Err(other) => return Err(other),
            };
            match load(&repacked) {
                Ok(loaded) => Ok(loaded),
                Err(ListenError::InvalidData(_)) => Err(damaged_download()),
                Err(other) => Err(other),
            }
        }
        Err(ListenError::InvalidData(_)) => Err(damaged_download()),
        Err(other) => Err(other),
    }
}

/// Quantize a 2D `[rows][cols]` weight matrix into int8 with one scale per row such that
/// `|q[r][c]| <= 127` and `|q[r][2k] + q[r][2k+1]| <= 128` (preventing 16-bit AVX2 VPMADDUBSW overflow).
pub fn rows_in_8_bits(weight: &[f32], rows: usize, cols: usize) -> (Vec<i8>, Vec<f32>) {
    assert_eq!(weight.len(), rows * cols);
    if rows == 0 || cols == 0 {
        return (Vec::new(), vec![1.0f32; rows]);
    }
    let mut q = vec![0i8; rows * cols];
    let mut scales = vec![1.0f32; rows];
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = std::arch::is_x86_feature_detected!("avx2");

    let quant_row = |row: &[f32], out_row: &mut [i8]| -> f32 {
        #[cfg(target_arch = "x86_64")]
        if use_avx2 {
            // SAFETY: runtime feature detection confirmed AVX2 support.
            return unsafe { quantize_row_8bit_avx2(row, out_row) };
        }
        quantize_row_8bit_scalar(row, out_row)
    };

    if rows * cols >= 16_384 && rows >= 8 {
        pack_pool().install(|| {
            q.par_chunks_exact_mut(cols).zip(scales.par_iter_mut()).enumerate().for_each(
                |(r, (out_row, scale_slot))| {
                    *scale_slot = quant_row(&weight[r * cols..(r + 1) * cols], out_row);
                },
            );
        });
    } else {
        for r in 0..rows {
            scales[r] = quant_row(&weight[r * cols..(r + 1) * cols], &mut q[r * cols..(r + 1) * cols]);
        }
    }
    (q, scales)
}

fn quantize_row_8bit_scalar(row: &[f32], out_row: &mut [i8]) -> f32 {
    let mut largest = 0.0f32;
    let mut pairs = row.chunks_exact(2);
    for pair in &mut pairs {
        let a = pair[0];
        let b = pair[1];
        largest = largest.max(a.abs()).max(b.abs()).max((a + b).abs());
    }
    if let Some(&last) = pairs.remainder().first() {
        largest = largest.max(last.abs());
    }
    let scale = if largest == 0.0 { 1.0 } else { largest / 127.0 };
    for (o, &v) in out_row.iter_mut().zip(row) {
        *o = (v / scale).round_ties_even().clamp(-127.0, 127.0) as i8;
    }
    scale
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn quantize_row_8bit_avx2(row: &[f32], out_row: &mut [i8]) -> f32 {
    use std::arch::x86_64::*;

    let cols = row.len();
    assert_eq!(out_row.len(), cols);
    let sign_mask = _mm256_set1_ps(-0.0_f32);
    let mut max_v = _mm256_setzero_ps();
    let mut i = 0usize;
    let rp = row.as_ptr();

    while i + 16 <= cols {
        let v0 = unsafe { _mm256_loadu_ps(rp.add(i)) };
        let v1 = unsafe { _mm256_loadu_ps(rp.add(i + 8)) };
        let abs0 = _mm256_andnot_ps(sign_mask, v0);
        let abs1 = _mm256_andnot_ps(sign_mask, v1);
        let pairs = _mm256_andnot_ps(sign_mask, _mm256_hadd_ps(v0, v1));
        max_v = _mm256_max_ps(abs0, max_v);
        max_v = _mm256_max_ps(abs1, max_v);
        max_v = _mm256_max_ps(pairs, max_v);
        i += 16;
    }

    let mut lanes = [0.0_f32; 8];
    unsafe { _mm256_storeu_ps(lanes.as_mut_ptr(), max_v) };
    let mut largest = lanes.into_iter().fold(0.0_f32, f32::max);
    while i + 2 <= cols {
        let a = row[i];
        let b = row[i + 1];
        largest = largest.max(a.abs()).max(b.abs()).max((a + b).abs());
        i += 2;
    }
    if i < cols {
        largest = largest.max(row[i].abs());
    }

    let scale = if largest == 0.0 { 1.0 } else { largest / 127.0 };
    let scale_v = _mm256_set1_ps(scale);
    let lo_v = _mm256_set1_ps(-127.0_f32);
    let hi_v = _mm256_set1_ps(127.0_f32);
    let op = out_row.as_mut_ptr();
    let mut j = 0usize;

    macro_rules! quant8 {
        ($ptr:expr) => {{
            let q = _mm256_div_ps(unsafe { _mm256_loadu_ps($ptr) }, scale_v);
            let ordered = _mm256_and_ps(q, _mm256_cmp_ps(q, q, _CMP_ORD_Q));
            _mm256_cvttps_epi32(_mm256_min_ps(
                hi_v,
                _mm256_max_ps(lo_v, _mm256_round_ps(ordered, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)),
            ))
        }};
    }

    while j + 32 <= cols {
        let r0 = quant8!(rp.add(j));
        let r1 = quant8!(rp.add(j + 8));
        let r2 = quant8!(rp.add(j + 16));
        let r3 = quant8!(rp.add(j + 24));
        let p01 = _mm256_packs_epi32(r0, r1);
        let p23 = _mm256_packs_epi32(r2, r3);
        let packed = _mm256_packs_epi16(p01, p23);
        let idx = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
        let ordered = _mm256_permutevar8x32_epi32(packed, idx);
        unsafe { _mm256_storeu_si256(op.add(j).cast::<__m256i>(), ordered) };
        j += 32;
    }

    while j + 8 <= cols {
        let qv = quant8!(rp.add(j));
        let mut tmp = [0i32; 8];
        unsafe { _mm256_storeu_si256(tmp.as_mut_ptr().cast::<__m256i>(), qv) };
        for k in 0..8 {
            out_row[j + k] = tmp[k] as i8;
        }
        j += 8;
    }

    while j < cols {
        out_row[j] = (row[j] / scale).round_ties_even().clamp(-127.0, 127.0) as i8;
        j += 1;
    }
    scale
}

struct PackedLinearBuffers {
    q: Vec<u8>,
    z: Vec<u8>,
    s: Vec<f32>,
    b: Option<Vec<f32>>,
}

fn pack_linear_buffers(weight: &[f32], rows: usize, cols: usize, bias: Option<&[f32]>) -> PackedLinearBuffers {
    let (q_raw, scales_raw) = rows_in_8_bits(weight, rows, cols);
    let padded_rows = rows.next_multiple_of(BLOCK);
    let padded_cols = cols.next_multiple_of(GROUP);
    let blocks = padded_rows / BLOCK;
    let groups = padded_cols / GROUP;
    let steps_per_row = padded_cols / 4;

    let mut q_packed = vec![0u8; padded_rows * padded_cols];
    let mut z_packed = vec![0u8; padded_rows * groups * 2];

    for b in 0..blocks {
        let q_block = &mut q_packed[b * steps_per_row * (BLOCK * 4)..(b + 1) * steps_per_row * (BLOCK * 4)];
        for k in 0..BLOCK {
            let r = b * BLOCK + k;
            let row_slice = if r < rows { Some(&q_raw[r * cols..(r + 1) * cols]) } else { None };
            for g in 0..groups {
                let mut sum: i16 = 0;
                let base_c = g * GROUP;
                let step_base = g * (GROUP / 4);
                if let Some(s) = row_slice
                    && base_c + GROUP <= cols
                {
                    let grp = &s[base_c..base_c + GROUP];
                    for (sub, chunk) in grp.chunks_exact(4).enumerate() {
                        sum = sum
                            .wrapping_add(i16::from(chunk[0]))
                            .wrapping_add(i16::from(chunk[1]))
                            .wrapping_add(i16::from(chunk[2]))
                            .wrapping_add(i16::from(chunk[3]));
                        let dst_idx = (step_base + sub) * (BLOCK * 4) + k * 4;
                        q_block[dst_idx] = chunk[0] as u8;
                        q_block[dst_idx + 1] = chunk[1] as u8;
                        q_block[dst_idx + 2] = chunk[2] as u8;
                        q_block[dst_idx + 3] = chunk[3] as u8;
                    }
                } else {
                    for i in 0..GROUP {
                        let c = base_c + i;
                        let val = row_slice.and_then(|s| s.get(c)).copied().unwrap_or(0);
                        sum = sum.wrapping_add(i16::from(val));
                        let step = step_base + i / 4;
                        let dst_idx = step * (BLOCK * 4) + k * 4 + (i % 4);
                        q_block[dst_idx] = val as u8;
                    }
                }
                let neg_sum = -sum;
                let z_idx = ((b * groups + g) * BLOCK + k) * 2;
                z_packed[z_idx..z_idx + 2].copy_from_slice(&neg_sum.to_le_bytes());
            }
        }
    }

    let mut scales = Vec::with_capacity(padded_rows);
    scales.extend_from_slice(&scales_raw);
    scales.resize(padded_rows, 0.0);

    let padded_bias = bias.map(|b| {
        let mut out_b = Vec::with_capacity(padded_rows);
        out_b.extend_from_slice(b);
        out_b.resize(padded_rows, 0.0);
        out_b
    });
    PackedLinearBuffers { q: q_packed, z: z_packed, s: scales, b: padded_bias }
}

/// Pack one linear layer into group-64 int8 blocks (`.q`, `.z`, `.s`, optional `.b`) matching `cpu.h`.
pub fn pack_linear(
    name: &str,
    weight: &[f32],
    rows: usize,
    cols: usize,
    bias: Option<&[f32]>,
    out: &mut PackWriter,
) -> Result<()> {
    let packed = pack_linear_buffers(weight, rows, cols, bias);
    out.tensor_bytes(&format!("{name}.q"), &packed.q)?;
    out.tensor_bytes(&format!("{name}.z"), &packed.z)?;
    out.tensor_f32(&format!("{name}.s"), &packed.s)?;
    if let Some(bias) = &packed.b {
        out.tensor_f32(&format!("{name}.b"), bias)?;
    }
    Ok(())
}

fn pack_fp32(name: &str, weight: &[f32], rows: usize, cols: usize, bias: &[f32], out: &mut PackWriter) -> Result<()> {
    let padded_rows = rows.next_multiple_of(BLOCK);
    let blocks = padded_rows / BLOCK;
    let mut packed_w = vec![0.0f32; blocks * cols * BLOCK];
    for b in 0..blocks {
        for c in 0..cols {
            let dst_base = (b * cols + c) * BLOCK;
            for k in 0..BLOCK {
                let r = b * BLOCK + k;
                if r < rows {
                    packed_w[dst_base + k] = weight[r * cols + c];
                }
            }
        }
    }
    let mut padded_b = Vec::with_capacity(padded_rows);
    padded_b.extend_from_slice(bias);
    padded_b.resize(padded_rows, 0.0);
    out.tensor_f32(&format!("{name}.w"), &packed_w)?;
    out.tensor_f32(&format!("{name}.b"), &padded_b)
}

/// Source of named float32 tensors for packing (either [`Gguf`] or [`FullSize`]).
pub trait WeightSource: Sync {
    fn tensor(&self, name: &str) -> Result<(Vec<f32>, Vec<usize>)>;
}

/// Pack a Nemotron-3 Diarization snapshot into `out`, preferring the 107 MB GGUF if present,
/// else falling back to `model.safetensors`.
pub fn pack(snapshot: &Path, out: &mut PackWriter) -> Result<()> {
    let (config, _) = load_configs(snapshot)?;
    let small = snapshot.join(SMALL_DIARIZER_WEIGHTS);
    if small.is_file() {
        let weights = Gguf::open(&small)?;
        pack_weights(&weights, config.audio_config.num_hidden_layers, config.audio_config.num_attention_heads, out)
    } else {
        let weights = FullSize::open(&snapshot.join("model.safetensors"))?;
        pack_weights(&weights, config.audio_config.num_hidden_layers, config.audio_config.num_attention_heads, out)
    }
}

struct PackedLayer {
    n1_w: Vec<f32>,
    n1_b: Vec<f32>,
    n2_w: Vec<f32>,
    n2_b: Vec<f32>,
    qkv: PackedLinearBuffers,
    out: PackedLinearBuffers,
    fc1: PackedLinearBuffers,
    fc2: PackedLinearBuffers,
}

/// Pack all diarizer tensors from `weights` into `out` in `nd_cpu.c`'s exact layout.
pub fn pack_weights(weights: &dyn WeightSource, layers: usize, heads: usize, out: &mut PackWriter) -> Result<()> {
    // Pack layers in parallel batches to keep peak RAM bounded while using all CPU cores cleanly.
    const LAYER_BATCH: usize = 8;
    for batch_start in (0..layers).step_by(LAYER_BATCH) {
        let batch_end = (batch_start + LAYER_BATCH).min(layers);
        let packed_layers: Vec<Result<PackedLayer>> = pack_pool().install(|| {
            (batch_start..batch_end)
                .into_par_iter()
                .map(|i| {
                    let src = format!("encoder.layers.{i}.");
                    let (n1_w, _) = weights.tensor(&format!("{src}norm1.weight"))?;
                    let (n1_b, _) = weights.tensor(&format!("{src}norm1.bias"))?;
                    let (n2_w, _) = weights.tensor(&format!("{src}norm2.weight"))?;
                    let (n2_b, _) = weights.tensor(&format!("{src}norm2.bias"))?;
                    let (qkv_w, qkv_shape) = weights.tensor(&format!("{src}attn.w_qkv.weight"))?;
                    let qkv = pack_linear_buffers(&qkv_w, qkv_shape[0], qkv_shape[1], None);
                    let (out_w, out_s) = weights.tensor(&format!("{src}attn.out_proj.weight"))?;
                    let (out_b, _) = weights.tensor(&format!("{src}attn.out_proj.bias"))?;
                    let out_l = pack_linear_buffers(&out_w, out_s[0], out_s[1], Some(&out_b));
                    let (fc1_w, fc1_s) = weights.tensor(&format!("{src}ffn.net.0.weight"))?;
                    let (fc1_b, _) = weights.tensor(&format!("{src}ffn.net.0.bias"))?;
                    let fc1 = pack_linear_buffers(&fc1_w, fc1_s[0], fc1_s[1], Some(&fc1_b));
                    let (fc2_w, fc2_s) = weights.tensor(&format!("{src}ffn.net.3.weight"))?;
                    let (fc2_b, _) = weights.tensor(&format!("{src}ffn.net.3.bias"))?;
                    let fc2 = pack_linear_buffers(&fc2_w, fc2_s[0], fc2_s[1], Some(&fc2_b));
                    Ok(PackedLayer { n1_w, n1_b, n2_w, n2_b, qkv, out: out_l, fc1, fc2 })
                })
                .collect()
        });
        for (offset, layer_res) in packed_layers.into_iter().enumerate() {
            let i = batch_start + offset;
            let dst = format!("A{i}.");
            let layer = layer_res?;
            out.tensor_f32(&format!("{dst}n1.w"), &layer.n1_w)?;
            out.tensor_f32(&format!("{dst}n1.b"), &layer.n1_b)?;
            out.tensor_f32(&format!("{dst}n2.w"), &layer.n2_w)?;
            out.tensor_f32(&format!("{dst}n2.b"), &layer.n2_b)?;
            for (short, buf) in [("qkv", &layer.qkv), ("out", &layer.out), ("fc1", &layer.fc1), ("fc2", &layer.fc2)] {
                let name = format!("{dst}{short}");
                out.tensor_bytes(&format!("{name}.q"), &buf.q)?;
                out.tensor_bytes(&format!("{name}.z"), &buf.z)?;
                out.tensor_f32(&format!("{name}.s"), &buf.s)?;
                if let Some(bias) = &buf.b {
                    out.tensor_f32(&format!("{name}.b"), bias)?;
                }
            }
        }
    }
    pack_norm(weights, "encoder.embed_norm", "in", out)?;
    pack_norm(weights, "encoder.final_norm", "post", out)?;

    let (proj_w, proj_shape) = weights.tensor("encoder_proj.weight")?;
    let (proj_b, _) = weights.tensor("encoder_proj.bias")?;
    pack_fp32("proj", &proj_w, proj_shape[0], proj_shape[1], &proj_b, out)?;

    // Upsampler weight `[out][in][3]` -> `[out][3][in]` -> `[out, 3 * in]`.
    let (up_w, up_shape) = weights.tensor("subpixel_upsample.weight")?;
    let (up_b, _) = weights.tensor("subpixel_upsample.bias")?;
    let (up_out, up_in, up_k) = (up_shape[0], up_shape[1], up_shape[2]);
    let mut up_transposed = vec![0.0f32; up_out * up_k * up_in];
    for o in 0..up_out {
        for inp in 0..up_in {
            for k in 0..up_k {
                up_transposed[(o * up_k + k) * up_in + inp] = up_w[(o * up_in + inp) * up_k + k];
            }
        }
    }
    pack_fp32("up", &up_transposed, up_out, up_k * up_in, &up_b, out)?;

    for (name, src) in [("dense", "head.first_hidden_to_hidden"), ("out", "head.single_hidden_to_spks")] {
        let (w, shape) = weights.tensor(&format!("{src}.weight"))?;
        let (b, _) = weights.tensor(&format!("{src}.bias"))?;
        pack_fp32(name, &w, shape[0], shape[1], &b, out)?;
    }

    let (embedder, _) = weights.tensor("encoder.pre_encode.proj.weight")?;
    let (silence, _) = weights.tensor("learnable_sil_emb")?;
    out.tensor_f32("embedder", &embedder)?;
    out.tensor_f32("silence", &silence)?;

    let (_, fc2_shape) = weights.tensor("encoder.layers.0.ffn.net.3.weight")?;
    let (_, out_b_shape) = weights.tensor("head.single_hidden_to_spks.bias")?;
    let (width, middle) = (fc2_shape[0], fc2_shape[1]);
    let head = proj_b.len();
    let speakers = out_b_shape[0];
    let config = [
        layers as i32,
        width as i32,
        heads as i32,
        middle as i32,
        head as i32,
        (up_out / head) as i32,
        speakers as i32,
    ];
    out.tensor_i32("config", &config)
}

fn pack_norm(weights: &dyn WeightSource, src: &str, name: &str, out: &mut PackWriter) -> Result<()> {
    let (w, _) = weights.tensor(&format!("{src}.weight"))?;
    let (b, _) = weights.tensor(&format!("{src}.bias"))?;
    out.tensor_f32(&format!("{name}.w"), &w)?;
    out.tensor_f32(&format!("{name}.b"), &b)
}

/// Reads `model.safetensors` using NVIDIA's small-GGUF tensor naming convention.
pub struct FullSize {
    path: PathBuf,
    file: File,
    file_len: u64,
    header: HashMap<String, SafetensorMeta>,
    data_start: u64,
}

impl FullSize {
    pub fn open(path: &Path) -> Result<Self> {
        let (header, data_start) = safetensors_header(path)?;
        let file = File::open(path)?;
        let file_len = file.metadata()?.len();
        Ok(Self { path: path.to_path_buf(), file, file_len, header, data_start })
    }

    fn read_tensor(&self, name: &str) -> Result<(Vec<f32>, Vec<usize>)> {
        read_safetensor_f32_from(&self.file, self.file_len, &self.path, &self.header, self.data_start, name)
    }
}

impl WeightSource for FullSize {
    fn tensor(&self, name: &str) -> Result<(Vec<f32>, Vec<usize>)> {
        if name == "learnable_sil_emb" {
            return self.read_tensor("silence_embeds");
        }
        let Some((of, part)) = name.rsplit_once('.') else {
            return Err(ListenError::InvalidData(format!("unexpected tensor name {name}")));
        };
        if let Some(rest) = of.strip_prefix("encoder.layers.")
            && let Some((idx_str, sub)) = rest.split_once('.')
            && idx_str.bytes().all(|b| b.is_ascii_digit())
        {
            let prefix = format!("model.audio_tower.layers.{idx_str}.");
            if sub == "attn.w_qkv" {
                let (q, qs) = self.read_tensor(&format!("{prefix}self_attn.q_proj.weight"))?;
                let (k, ks) = self.read_tensor(&format!("{prefix}self_attn.k_proj.weight"))?;
                let (v, vs) = self.read_tensor(&format!("{prefix}self_attn.v_proj.weight"))?;
                let mut combined = Vec::with_capacity(q.len() + k.len() + v.len());
                combined.extend_from_slice(&q);
                combined.extend_from_slice(&k);
                combined.extend_from_slice(&v);
                return Ok((combined, vec![qs[0] + ks[0] + vs[0], qs[1]]));
            }
            let mapped = match sub {
                "norm1" => "layer_norm1",
                "norm2" => "layer_norm2",
                "attn.out_proj" => "self_attn.o_proj",
                "ffn.net.0" => "mlp.fc1",
                "ffn.net.3" => "mlp.fc2",
                _ => return Err(ListenError::InvalidData(format!("unknown layer tensor {name}"))),
            };
            return self.read_tensor(&format!("{prefix}{mapped}.{part}"));
        }
        let mapped = match of {
            "encoder.pre_encode.proj" => "model.audio_tower.embedder.projection",
            "encoder.embed_norm" => "model.audio_tower.input_layer_norm",
            "encoder.final_norm" => "model.audio_tower.layer_norm",
            "encoder_proj" => "model.proj",
            "subpixel_upsample" => "model.upsampler.conv",
            "head.first_hidden_to_hidden" => "classifier.dense",
            "head.single_hidden_to_spks" => "classifier.out_proj",
            _ => return Err(ListenError::InvalidData(format!("unknown tensor {name}"))),
        };
        self.read_tensor(&format!("{mapped}.{part}"))
    }
}

const GGUF_FP32: u32 = 0;
const GGUF_FP16: u32 = 1;
const GGUF_Q8_0: u32 = 8;

struct GgufTensor {
    shape: Vec<usize>,
    kind: u32,
    offset: u64,
}

/// Reads FP32, FP16, and Q8_0 tensors from a GGUF file as float32.
pub struct Gguf {
    path: PathBuf,
    file: File,
    file_len: u64,
    tensors: HashMap<String, GgufTensor>,
    data_start: u64,
}

impl Gguf {
    pub fn open(path: &Path) -> Result<Self> {
        let name = path.file_name().map(|n| n.to_string_lossy()).unwrap_or_default();
        let damaged = || ListenError::InvalidData(format!("{name} is damaged"));
        let file = File::open(path)?;
        let file_len = file.metadata()?.len();
        let mut reader = BufReader::new(&file);

        let mut magic = [0u8; 4];
        reader.read_exact(&mut magic).map_err(|_| damaged())?;
        if &magic != b"GGUF" {
            return Err(damaged());
        }
        let _version = read_u32(&mut reader).map_err(|_| damaged())?;
        let tensor_count = read_u64(&mut reader).map_err(|_| damaged())?;
        let kv_count = read_u64(&mut reader).map_err(|_| damaged())?;

        let mut alignment = 32u64;
        for _ in 0..kv_count {
            let key = read_gguf_string(&mut reader).map_err(|_| damaged())?;
            let val = read_gguf_value(&mut reader).map_err(|_| damaged())?;
            if key == "general.alignment"
                && let Some(a) = val
                && a > 0
            {
                alignment = a;
            }
        }

        const MAX_GGUF_TENSORS: u64 = 100_000;
        const MAX_GGUF_DIMS: u32 = 16;
        if tensor_count > MAX_GGUF_TENSORS {
            return Err(damaged());
        }
        let mut tensors = HashMap::with_capacity(tensor_count as usize);
        for _ in 0..tensor_count {
            let tname = read_gguf_string(&mut reader).map_err(|_| damaged())?;
            let ndims = read_u32(&mut reader).map_err(|_| damaged())?;
            if ndims > MAX_GGUF_DIMS {
                return Err(damaged());
            }
            let mut dims = Vec::with_capacity(ndims as usize);
            for _ in 0..ndims {
                let d = read_u64(&mut reader).map_err(|_| damaged())?;
                dims.push(usize::try_from(d).map_err(|_| damaged())?);
            }
            dims.reverse();
            let kind = read_u32(&mut reader).map_err(|_| damaged())?;
            let offset = read_u64(&mut reader).map_err(|_| damaged())?;
            tensors.insert(tname, GgufTensor { shape: dims, kind, offset });
        }

        let pos = reader.stream_position()?;
        drop(reader);
        let data_start = pos.checked_next_multiple_of(alignment).ok_or_else(damaged)?;
        Ok(Self { path: path.to_path_buf(), file, file_len, tensors, data_start })
    }

    fn read_exact_at(&self, offset: u64, len: usize) -> Result<Vec<u8>> {
        let mut raw = vec![0u8; len];
        let mut done = 0usize;
        while done < len {
            match self.file.seek_read(&mut raw[done..], offset + done as u64)? {
                0 => return Err(ListenError::InvalidData(format!("unexpected EOF in {}", self.path.display()))),
                n => done += n,
            }
        }
        Ok(raw)
    }
}

impl WeightSource for Gguf {
    fn tensor(&self, name: &str) -> Result<(Vec<f32>, Vec<usize>)> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| ListenError::InvalidData(format!("{name} missing from {}", self.path.display())))?;
        let total = info
            .shape
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| ListenError::InvalidData(format!("GGUF tensor {name} shape overflows")))?;
        let start = self
            .data_start
            .checked_add(info.offset)
            .ok_or_else(|| ListenError::InvalidData(format!("GGUF tensor {name} offset overflows")))?;
        let byte_len = match info.kind {
            GGUF_FP32 => total.checked_mul(4),
            GGUF_FP16 => total.checked_mul(2),
            GGUF_Q8_0 => {
                if !total.is_multiple_of(32) {
                    return Err(ListenError::InvalidData(format!(
                        "Q8_0 tensor {name} length {total} not divisible by 32"
                    )));
                }
                (total / 32).checked_mul(34)
            }
            other => return Err(ListenError::InvalidData(format!("unsupported GGUF tensor type {other}"))),
        }
        .ok_or_else(|| ListenError::InvalidData(format!("GGUF tensor {name} byte size overflows")))?;
        if start.checked_add(byte_len as u64).is_none_or(|end| end > self.file_len) {
            return Err(ListenError::InvalidData(format!("GGUF tensor {name} extends past end of file")));
        }

        let raw = self.read_exact_at(start, byte_len)?;
        let values = match info.kind {
            GGUF_FP32 => raw.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect(),
            GGUF_FP16 => raw.chunks_exact(2).map(|b| f16_to_f32(u16::from_le_bytes([b[0], b[1]]))).collect(),
            GGUF_Q8_0 => {
                let mut out = Vec::with_capacity(total);
                for block in raw.chunks_exact(34) {
                    let scale = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
                    for &byte in &block[2..] {
                        out.push(f32::from(byte as i8) * scale);
                    }
                }
                out
            }
            _ => unreachable!(),
        };
        Ok((values, info.shape.clone()))
    }
}

fn read_u32(r: &mut impl Read) -> std::io::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64(r: &mut impl Read) -> std::io::Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

fn read_gguf_string(r: &mut impl Read) -> std::io::Result<String> {
    const MAX_GGUF_STR: u64 = 1024 * 1024;
    let raw_len = read_u64(r)?;
    if raw_len > MAX_GGUF_STR {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "GGUF string exceeds limit"));
    }
    let mut buf = vec![0u8; raw_len as usize];
    r.read_exact(&mut buf)?;
    String::from_utf8(buf).map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))
}

/// Reads a GGUF metadata value, returning `Some(u64)` when it is an unsigned integer (for alignment).
fn read_gguf_value(r: &mut impl Read) -> std::io::Result<Option<u64>> {
    let kind = read_u32(r)?;
    if kind == 9 {
        let elem_kind = read_u32(r)?;
        let count = read_u64(r)?;
        for _ in 0..count {
            let _ = read_gguf_scalar(r, elem_kind)?;
        }
        return Ok(None);
    }
    read_gguf_scalar(r, kind)
}

fn read_gguf_scalar(r: &mut impl Read, kind: u32) -> std::io::Result<Option<u64>> {
    match kind {
        0 => {
            let mut b = [0u8; 1];
            r.read_exact(&mut b)?;
            Ok(Some(u64::from(b[0])))
        }
        1 | 7 => {
            let mut b = [0u8; 1];
            r.read_exact(&mut b)?;
            Ok(None)
        }
        2 => {
            let mut b = [0u8; 2];
            r.read_exact(&mut b)?;
            Ok(Some(u64::from(u16::from_le_bytes(b))))
        }
        3 => {
            let mut b = [0u8; 2];
            r.read_exact(&mut b)?;
            Ok(None)
        }
        4 => Ok(Some(u64::from(read_u32(r)?))),
        5 | 6 => {
            let _ = read_u32(r)?;
            Ok(None)
        }
        8 => {
            let _ = read_gguf_string(r)?;
            Ok(None)
        }
        10 => Ok(Some(read_u64(r)?)),
        11 | 12 => {
            let _ = read_u64(r)?;
            Ok(None)
        }
        _ => Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "unknown GGUF value type")),
    }
}

/// Convert IEEE 754 binary16 bits to `f32`.
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits >> 15) << 31;
    let exp = u32::from((bits >> 10) & 0x1F);
    let frac = u32::from(bits & 0x3FF);
    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign);
        }
        let val = (frac as f32) * 2.0f32.powi(-24);
        return if sign != 0 { -val } else { val };
    }
    if exp == 31 {
        let out_bits = sign | (0xFF << 23) | (frac << 13);
        return f32::from_bits(out_bits);
    }
    f32::from_bits(sign | ((exp + 112) << 23) | (frac << 13))
}

#[cfg(test)]
pub(crate) fn f32_to_f16(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let abs = value.abs();
    if abs.is_nan() {
        return sign | 0x7E00;
    }
    if abs == 0.0 {
        return sign;
    }
    let exp = ((bits >> 23) & 0xFF) as i32 - 127;
    if exp > 15 {
        return sign | 0x7C00;
    }
    if exp < -25 {
        return sign;
    }
    let frac = (bits & 0x007F_FFFF) | 0x0080_0000;
    let (shift, above) = if exp < -14 { (-1 - exp, 0) } else { (13, (exp + 14) << 10) };
    let (kept, rest, mid) = (frac >> shift, frac & ((1 << shift) - 1), 1 << (shift - 1));
    let up = rest > mid || (rest == mid && (kept & 1) == 1);
    sign | (above as u32 + kept + u32::from(up)) as u16
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    fn scratch_dir(tag: &str) -> PathBuf {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "skryb-listen-pack-{tag}-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn random_f32(count: usize, mut seed: u64) -> Vec<f32> {
        (0..count)
            .map(|_| {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                (((seed >> 33) as f32 / (1u64 << 31) as f32) - 0.5) * 1.5
            })
            .collect()
    }

    fn write_test_gguf(path: &Path, tensors: &[(&str, &[usize], &[f32], u32)]) {
        let mut out = Vec::new();
        let write_str = |buf: &mut Vec<u8>, s: &str| {
            buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
            buf.extend_from_slice(s.as_bytes());
        };
        let mut settings = Vec::new();
        // general.name (string)
        write_str(&mut settings, "general.name");
        settings.extend_from_slice(&8u32.to_le_bytes());
        write_str(&mut settings, "Zoë's diarizer");
        // general.alignment = 64 (u32)
        write_str(&mut settings, "general.alignment");
        settings.extend_from_slice(&4u32.to_le_bytes());
        settings.extend_from_slice(&64u32.to_le_bytes());
        // array of 2 strings
        write_str(&mut settings, "labels");
        settings.extend_from_slice(&9u32.to_le_bytes());
        settings.extend_from_slice(&8u32.to_le_bytes());
        settings.extend_from_slice(&2u64.to_le_bytes());
        write_str(&mut settings, "one");
        write_str(&mut settings, "zwei");
        // bool + float32
        write_str(&mut settings, "streaming");
        settings.extend_from_slice(&7u32.to_le_bytes());
        settings.push(1);
        write_str(&mut settings, "threshold");
        settings.extend_from_slice(&6u32.to_le_bytes());
        settings.extend_from_slice(&0.25f32.to_le_bytes());

        let mut places = Vec::new();
        let mut body = Vec::new();
        for &(name, shape, data, kind) in tensors {
            write_str(&mut places, name);
            places.extend_from_slice(&(shape.len() as u32).to_le_bytes());
            for &dim in shape.iter().rev() {
                places.extend_from_slice(&(dim as u64).to_le_bytes());
            }
            places.extend_from_slice(&kind.to_le_bytes());
            places.extend_from_slice(&(body.len() as u64).to_le_bytes());

            let start = body.len();
            match kind {
                GGUF_FP32 => {
                    for &v in data {
                        body.extend_from_slice(&v.to_le_bytes());
                    }
                }
                GGUF_FP16 => {
                    for &v in data {
                        body.extend_from_slice(&f32_to_f16(v).to_le_bytes());
                    }
                }
                GGUF_Q8_0 => {
                    for block in data.chunks_exact(32) {
                        let max_abs = block.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
                        let scale_bits = f32_to_f16(if max_abs == 0.0 { 1.0 } else { max_abs / 127.0 });
                        let scale = f16_to_f32(scale_bits);
                        body.extend_from_slice(&scale_bits.to_le_bytes());
                        for &v in block {
                            let q = (v / scale).round_ties_even().clamp(-127.0, 127.0) as i8;
                            body.push(q as u8);
                        }
                    }
                }
                _ => unreachable!(),
            }
            let written = body.len() - start;
            let pad = written.next_multiple_of(64) - written;
            body.resize(body.len() + pad, 0);
        }

        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&5u64.to_le_bytes());
        out.extend_from_slice(&settings);
        out.extend_from_slice(&places);
        let pad = out.len().next_multiple_of(64) - out.len();
        out.resize(out.len() + pad, 0);
        out.extend_from_slice(&body);
        fs::write(path, out).unwrap();
    }

    #[test]
    fn rows_in_8_bits_enforces_pair_sum_bound_for_avx2_vpmaddubsw() {
        let w = random_f32(128 * 256, 7);
        let (q, scales) = rows_in_8_bits(&w, 128, 256);
        for r in 0..128 {
            assert!(scales[r] > 0.0);
            let mut scalar_row = vec![0i8; 256];
            let scalar_scale = quantize_row_8bit_scalar(&w[r * 256..(r + 1) * 256], &mut scalar_row);
            assert_eq!(scales[r].to_bits(), scalar_scale.to_bits(), "row={r} scale mismatch");
            assert_eq!(&q[r * 256..(r + 1) * 256], scalar_row.as_slice(), "row={r} quantized mismatch");
            for pair in q[r * 256..(r + 1) * 256].chunks_exact(2) {
                let sum = i32::from(pair[0]) + i32::from(pair[1]);
                assert!(sum.abs() <= 128, "row={r} pair={pair:?} sum={sum}");
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn rows_in_8_bits_avx2_matches_scalar_bit_exact_for_widths_1_to_70_and_edge_floats() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        // Every column width from 1 through 70 plus larger odd/even sizes.
        for cols in (1..=70).chain([95, 127, 128, 129, 256, 513]) {
            let row: Vec<f32> = (0..cols)
                .map(|c| {
                    let v = ((c as f32 * 0.73).sin() + (c as f32 * 0.19).cos()) * 1.5;
                    if c % 11 == 0 { v * 5.0 } else { v }
                })
                .collect();
            let mut q_scalar = vec![0i8; cols];
            let mut q_avx2 = vec![0i8; cols];
            let s_scalar = quantize_row_8bit_scalar(&row, &mut q_scalar);
            let s_avx2 = unsafe { quantize_row_8bit_avx2(&row, &mut q_avx2) };
            assert_eq!(s_avx2.to_bits(), s_scalar.to_bits(), "scale mismatch at cols={cols}");
            assert_eq!(q_avx2, q_scalar, "quantized byte mismatch at cols={cols}");
        }

        // Edge floats: NaN in 16-wide and 32-wide lanes, +Inf/-Inf, subnormals (< 9e-44 where largest/127 == 0), -0.0.
        let mut edge_cases: Vec<Vec<f32>> = vec![
            vec![1e-44_f32; 40],
            vec![0.0_f32; 40],
            (0..40).map(|i| if i == 3 || i == 17 || i == 33 { f32::NAN } else { (i as f32 - 20.0) * 0.25 }).collect(),
            (0..40)
                .map(|i| match i {
                    5 => f32::INFINITY,
                    19 => f32::NEG_INFINITY,
                    34 => f32::NAN,
                    _ => (i as f32 - 10.0) * 0.5,
                })
                .collect(),
        ];
        // Also test NaN before a large pair sum so running max is never reset.
        let mut nan_before_pair = vec![0.1_f32; 40];
        nan_before_pair[0] = f32::NAN;
        nan_before_pair[16] = 10.0;
        nan_before_pair[17] = 10.0;
        edge_cases.push(nan_before_pair);

        for (idx, row) in edge_cases.iter().enumerate() {
            let mut q_scalar = vec![0i8; row.len()];
            let mut q_avx2 = vec![0i8; row.len()];
            let s_scalar = quantize_row_8bit_scalar(row, &mut q_scalar);
            let s_avx2 = unsafe { quantize_row_8bit_avx2(row, &mut q_avx2) };
            assert_eq!(s_avx2.to_bits(), s_scalar.to_bits(), "edge case {idx} scale mismatch");
            assert_eq!(q_avx2, q_scalar, "edge case {idx} byte mismatch");
        }
    }

    #[test]
    fn gguf_reads_fp32_fp16_and_q8_0_tensors_and_rejects_damaged_files() {
        let dir = scratch_dir("gguf");
        let gguf_path = dir.join("small.gguf");
        let t_f32 = random_f32(64, 1);
        let t_f16 = random_f32(64, 2);
        let t_q8 = random_f32(128 * 64, 3);
        write_test_gguf(
            &gguf_path,
            &[
                ("bias", &[64], &t_f32, GGUF_FP32),
                ("up.weight", &[8, 8], &t_f16, GGUF_FP16),
                ("encoder.layers.0.attn.w_qkv.weight", &[128, 64], &t_q8, GGUF_Q8_0),
            ],
        );

        let gguf = Gguf::open(&gguf_path).unwrap();
        let (got_f32, s1) = gguf.tensor("bias").unwrap();
        assert_eq!((s1, got_f32), (vec![64], t_f32));

        let (got_f16, s2) = gguf.tensor("up.weight").unwrap();
        assert_eq!(s2, vec![8, 8]);
        for (a, b) in got_f16.iter().zip(&t_f16) {
            assert!((a - b).abs() < 2e-3);
        }

        let (got_q8, s3) = gguf.tensor("encoder.layers.0.attn.w_qkv.weight").unwrap();
        assert_eq!(s3, vec![128, 64]);
        let max_abs = t_q8.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        for (a, b) in got_q8.iter().zip(&t_q8) {
            assert!((a - b).abs() <= max_abs / 127.0 + 1e-3);
        }

        let broken = dir.join("broken.gguf");
        fs::write(&broken, b"<!DOCTYPE html>not a gguf").unwrap();
        let err = Gguf::open(&broken).err().unwrap().to_string();
        assert!(err.contains("broken.gguf is damaged"), "{err}");
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn pkcpu002_crc_validation_and_corrupt_auto_repack_work() {
        let dir = scratch_dir("pkcpu");
        let target = dir.join("diarizer.bin");
        packed_once(&target, |w| w.tensor_f32("embedder", &[1.0, 2.0, 3.0, 4.0])).unwrap();
        assert!(is_readable_pack(&target));
        assert_eq!(read_pack_f32(&target, "embedder").unwrap(), vec![1.0, 2.0, 3.0, 4.0]);

        // Corrupt a header byte -> CRC mismatch detected -> packed_once repacks cleanly.
        let mut bytes = fs::read(&target).unwrap();
        bytes[20] ^= 0xFF;
        fs::write(&target, &bytes).unwrap();
        assert!(!is_readable_pack(&target));

        let mut repacks = 0usize;
        let loaded = load_packed(
            &target,
            |w| {
                repacks += 1;
                w.tensor_f32("embedder", &[5.0, 6.0])
            },
            |p| read_pack_f32(p, "embedder"),
        )
        .unwrap();
        assert_eq!(repacks, 1);
        assert_eq!(loaded, vec![5.0, 6.0]);
        let _ = fs::remove_dir_all(dir);
    }
}
