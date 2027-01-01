//! `PKCPU002` packed tensor file format for CPU and GPU Cohere/Parakeet/Qwen engines.
//!
//! Layout: 128 KiB header (`PKCPU002`, u32 count <= 2340, 56-byte `<40sQQ` entries, trailing CRC-32),
//! followed by 4096-byte-aligned tensor payloads.

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::os::windows::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock, PoisonError};
use std::time::Instant;

use rayon::prelude::*;
use skryb_download::reserve;
use windows::Win32::Foundation::{CloseHandle, HANDLE};
use windows::Win32::Storage::FileSystem::{
    CreateFileW, FILE_ATTRIBUTE_NORMAL, FILE_GENERIC_READ, FILE_SHARE_DELETE, FILE_SHARE_READ, FILE_SHARE_WRITE,
    OPEN_EXISTING,
};
use windows::Win32::System::Memory::{
    CreateFileMappingW, FILE_MAP_READ, MapViewOfFile, PAGE_READONLY, PrefetchVirtualMemory, UnmapViewOfFile,
    WIN32_MEMORY_RANGE_ENTRY,
};
use windows::Win32::System::Threading::{
    GetCurrentProcess, GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL,
};
use windows::core::HSTRING;

use crate::whole_file::written_whole;
use crate::{EngineError, Result};

/// Subfolder beside the downloaded snapshot holding packed CPU/Cohere files.
pub const PACK_DIRECTORY_NAME: &str = ".native-cpu";
pub const MAGIC: &[u8; 8] = b"PKCPU002";
pub const HEADER_BYTES: usize = 131_072;
pub const ENTRY_BYTES: usize = 56;
pub const NAME_BYTES: usize = 40;
pub const MOST_TENSORS: usize = (HEADER_BYTES - 20) / ENTRY_BYTES;
pub const ALIGN: usize = 4096;
/// Windows error code raised by native CPU DLLs when a packed file is corrupt.
pub const ERROR_FILE_CORRUPT: i32 = 1392;

const FROM_DISK_SECONDS: f64 = 40e-6;
const ONE_MIB: usize = 1 << 20;
/// How much room a packed file gets at a time, so that a hard disk has it in few pieces.
const RESERVED_AT_ONCE: u64 = 256 << 20;
const QUARTER_MIB: usize = 1 << 18;

static ONE_PACK_AT_A_TIME: Mutex<()> = Mutex::new(());
static ONE_LOOK_AT_A_TIME: Mutex<()> = Mutex::new(());

/// Distinguishes corrupt packed/downloaded files (repack once, then ask user to re-download)
/// from environment or system errors (propagate as-is, keep file).
#[derive(Debug)]
pub enum LoadError {
    Corrupt(String),
    System(EngineError),
}

impl LoadError {
    /// Classifies a Win32/IO error: `ERROR_FILE_CORRUPT` (1392) or `"damaged:"` is corrupt; everything else is system.
    pub fn from_io(err: io::Error) -> Self {
        if err.raw_os_error() == Some(ERROR_FILE_CORRUPT) || err.to_string().starts_with("damaged") {
            Self::Corrupt(err.to_string())
        } else {
            Self::System(EngineError::new(err.to_string()))
        }
    }
}

impl From<io::Error> for LoadError {
    fn from(err: io::Error) -> Self {
        Self::from_io(err)
    }
}

/// Metadata entry for a single tensor in a `PKCPU002` file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PackEntry {
    pub name: String,
    pub offset: u64,
    pub size: u64,
}

/// Streaming writer for `PKCPU002` files: writes 4096-byte-aligned tensors and commits the CRC-32 header last.
pub struct PackWriter<W: Write + Seek> {
    file: W,
    end: u64,
    entries: Vec<(Vec<u8>, u64, u64)>,
    /// The file that `file` writes to and how much room it has.
    reserved: Option<(File, u64)>,
}

impl<W: Write + Seek> PackWriter<W> {
    pub fn new(file: W) -> Self {
        Self { file, end: HEADER_BYTES as u64, entries: Vec::new(), reserved: None }
    }

    /// Starts a new named tensor aligned to 4096 bytes.
    pub fn begin(&mut self, name: &str) -> io::Result<()> {
        let name_bytes = name.as_bytes();
        if name_bytes.len() > NAME_BYTES {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, format!("tensor name too long: {name}")));
        }
        if self.entries.len() >= MOST_TENSORS {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "too many tensors in PKCPU002 header"));
        }
        self.end = align_up(self.end, ALIGN as u64);
        self.file.seek(SeekFrom::Start(self.end))?;
        self.entries.push((name_bytes.to_vec(), self.end, 0));
        Ok(())
    }

    /// Appends raw bytes to the currently open tensor.
    pub fn add_bytes(&mut self, bytes: &[u8]) -> io::Result<()> {
        let entry = self.entries.last_mut().ok_or_else(|| io::Error::other("add_bytes called before begin"))?;
        let len = bytes.len() as u64;
        if let Some((file, room)) = &mut self.reserved
            && self.end + len > *room
        {
            *room = self.end + len + RESERVED_AT_ONCE;
            let _ = reserve(file, *room);
        }
        self.file.write_all(bytes)?;
        self.end += len;
        entry.2 += len;
        Ok(())
    }

    /// Writes a whole tensor from raw bytes.
    pub fn tensor_bytes(&mut self, name: &str, bytes: &[u8]) -> io::Result<()> {
        self.begin(name)?;
        self.add_bytes(bytes)
    }

    pub fn tensor_f32(&mut self, name: &str, data: &[f32]) -> io::Result<()> {
        self.tensor_bytes(name, slice_as_bytes(data))
    }

    pub fn tensor_i32(&mut self, name: &str, data: &[i32]) -> io::Result<()> {
        self.tensor_bytes(name, slice_as_bytes(data))
    }

    pub fn tensor_u32(&mut self, name: &str, data: &[u32]) -> io::Result<()> {
        self.tensor_bytes(name, slice_as_bytes(data))
    }

    pub fn tensor_u16(&mut self, name: &str, data: &[u16]) -> io::Result<()> {
        self.tensor_bytes(name, slice_as_bytes(data))
    }

    pub fn tensor_i16(&mut self, name: &str, data: &[i16]) -> io::Result<()> {
        self.tensor_bytes(name, slice_as_bytes(data))
    }

    pub fn add_i8(&mut self, data: &[i8]) -> io::Result<()> {
        self.add_bytes(slice_as_bytes(data))
    }

    pub fn entries(&self) -> &[(Vec<u8>, u64, u64)] {
        &self.entries
    }

    /// Writes the 128 KiB header with CRC-32 at offset 0 and flushes the underlying writer.
    pub fn finish(mut self) -> io::Result<()> {
        let mut header = vec![0u8; HEADER_BYTES];
        header[..8].copy_from_slice(MAGIC);
        header[8..12].copy_from_slice(&(self.entries.len() as u32).to_le_bytes());
        for (i, (name, offset, size)) in self.entries.iter().enumerate() {
            let at = 16 + i * ENTRY_BYTES;
            header[at..at + name.len()].copy_from_slice(name);
            header[at + NAME_BYTES..at + NAME_BYTES + 8].copy_from_slice(&offset.to_le_bytes());
            header[at + NAME_BYTES + 8..at + ENTRY_BYTES].copy_from_slice(&size.to_le_bytes());
        }
        let crc = crc32fast::hash(&header[..HEADER_BYTES - 4]);
        header[HEADER_BYTES - 4..].copy_from_slice(&crc.to_le_bytes());
        self.file.seek(SeekFrom::Start(0))?;
        self.file.write_all(&header)?;
        self.file.flush()
    }
}

/// Read-only handle to a `PKCPU002` file's tensor directory and bytes.
pub struct PackView {
    file: File,
    entries: HashMap<String, PackEntry>,
    ordered: Vec<PackEntry>,
}

impl PackView {
    pub fn open(path: &Path) -> std::result::Result<Self, LoadError> {
        let mut file = File::open(path).map_err(LoadError::from_io)?;
        let len = file.metadata().map_err(LoadError::from_io)?.len();
        if len < HEADER_BYTES as u64 {
            return Err(LoadError::Corrupt("pack file shorter than header".into()));
        }
        let mut header = vec![0u8; HEADER_BYTES];
        file.read_exact(&mut header).map_err(LoadError::from_io)?;
        let ordered = parse_header(&header, len).ok_or_else(|| LoadError::Corrupt("invalid PKCPU002 header".into()))?;
        let entries = ordered.iter().cloned().map(|e| (e.name.clone(), e)).collect();
        Ok(Self { file, entries, ordered })
    }

    pub fn contains(&self, name: &str) -> bool {
        self.entries.contains_key(name)
    }

    pub fn entry(&self, name: &str) -> Option<&PackEntry> {
        self.entries.get(name)
    }

    pub fn entries(&self) -> &[PackEntry] {
        &self.ordered
    }

    pub fn read_bytes(&self, name: &str) -> std::result::Result<Vec<u8>, LoadError> {
        let entry = self.entries.get(name).ok_or_else(|| LoadError::Corrupt(format!("missing tensor: {name}")))?;
        let mut buf = vec![0u8; entry.size as usize];
        let mut done = 0usize;
        while done < buf.len() {
            match self.file.seek_read(&mut buf[done..], entry.offset + done as u64) {
                Ok(0) => return Err(LoadError::Corrupt(format!("truncated tensor: {name}"))),
                Ok(n) => done += n,
                Err(e) => return Err(LoadError::from_io(e)),
            }
        }
        Ok(buf)
    }

    pub fn read_f32(&self, name: &str) -> std::result::Result<Vec<f32>, LoadError> {
        let bytes = self.read_bytes(name)?;
        if !bytes.len().is_multiple_of(4) {
            return Err(LoadError::Corrupt(format!("misaligned f32 tensor: {name}")));
        }
        Ok(bytes.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect())
    }

    pub fn read_u32(&self, name: &str) -> std::result::Result<Vec<u32>, LoadError> {
        let bytes = self.read_bytes(name)?;
        if !bytes.len().is_multiple_of(4) {
            return Err(LoadError::Corrupt(format!("misaligned u32 tensor: {name}")));
        }
        Ok(bytes.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect())
    }

    pub fn read_i32(&self, name: &str) -> std::result::Result<Vec<i32>, LoadError> {
        let bytes = self.read_bytes(name)?;
        if !bytes.len().is_multiple_of(4) {
            return Err(LoadError::Corrupt(format!("misaligned i32 tensor: {name}")));
        }
        Ok(bytes.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect())
    }

    #[cfg(test)]
    pub fn read_i16(&self, name: &str) -> std::result::Result<Vec<i16>, LoadError> {
        let bytes = self.read_bytes(name)?;
        if !bytes.len().is_multiple_of(2) {
            return Err(LoadError::Corrupt(format!("misaligned i16 tensor: {name}")));
        }
        Ok(bytes.chunks_exact(2).map(|c| i16::from_le_bytes(c.try_into().unwrap())).collect())
    }

    pub fn read_i8(&self, name: &str) -> std::result::Result<Vec<i8>, LoadError> {
        let bytes = self.read_bytes(name)?;
        Ok(bytes.into_iter().map(|b| b as i8).collect())
    }
}

/// Validates that `path` exists, has magic `PKCPU002`, matching header CRC-32, `count <= 2340`,
/// and every tensor range fits inside the file.
pub fn is_readable(path: &Path) -> bool {
    let check = || -> io::Result<bool> {
        if !path.is_file() {
            return Ok(false);
        }
        let mut file = File::open(path)?;
        let len = file.metadata()?.len();
        if len < HEADER_BYTES as u64 {
            return Ok(false);
        }
        let mut header = vec![0u8; HEADER_BYTES];
        file.read_exact(&mut header)?;
        Ok(parse_header(&header, len).is_some())
    };
    check().unwrap_or(false)
}

fn parse_header(header: &[u8], file_len: u64) -> Option<Vec<PackEntry>> {
    if header.len() != HEADER_BYTES || &header[..8] != MAGIC {
        return None;
    }
    let stored_crc = u32::from_le_bytes(header[HEADER_BYTES - 4..].try_into().ok()?);
    if crc32fast::hash(&header[..HEADER_BYTES - 4]) != stored_crc {
        return None;
    }
    let count = u32::from_le_bytes(header[8..12].try_into().ok()?) as usize;
    if count > MOST_TENSORS {
        return None;
    }
    let mut entries = Vec::with_capacity(count);
    for i in 0..count {
        let at = 16 + i * ENTRY_BYTES;
        let raw_name = &header[at..at + NAME_BYTES];
        let name_end = raw_name.iter().position(|&b| b == 0).unwrap_or(NAME_BYTES);
        let name = std::str::from_utf8(&raw_name[..name_end]).ok()?.to_owned();
        let offset = u64::from_le_bytes(header[at + NAME_BYTES..at + NAME_BYTES + 8].try_into().ok()?);
        let size = u64::from_le_bytes(header[at + NAME_BYTES + 8..at + ENTRY_BYTES].try_into().ok()?);
        if offset.checked_add(size)? > file_len {
            return None;
        }
        entries.push(PackEntry { name, offset, size });
    }
    Some(entries)
}

/// Ensures `target` exists and passes [`is_readable`], packing atomically via [`written_whole`] if needed.
pub fn packed_once<F>(target: &Path, write: F) -> std::result::Result<PathBuf, LoadError>
where
    F: FnOnce(&mut PackWriter<io::BufWriter<File>>) -> std::result::Result<(), LoadError>,
{
    let _guard = ONE_PACK_AT_A_TIME.lock().unwrap_or_else(PoisonError::into_inner);
    if !is_readable(target) {
        let started = Instant::now();
        let _ = fs::remove_file(target);
        let mut write = Some(write);
        let mut inner_err: Option<LoadError> = None;
        let io_res = written_whole(target, |staged| {
            let file = File::create(staged)?;
            let reserved = Some((file.try_clone()?, 0));
            let mut writer = PackWriter { reserved, ..PackWriter::new(io::BufWriter::with_capacity(1 << 20, file)) };
            let res = (write.take().unwrap())(&mut writer);
            match res {
                Ok(()) => writer.finish(),
                Err(err) => {
                    inner_err = Some(err);
                    Err(io::Error::other("pack aborted"))
                }
            }
        });
        if let Some(err) = inner_err {
            return Err(err);
        }
        io_res.map_err(LoadError::from_io)?;
        log::info!("Packed {} (once per download) in {:.1}s", target.display(), started.elapsed().as_secs_f64());
    }
    Ok(target.to_owned())
}

/// Loads `target`, repacking once if the existing file turns out corrupt (`ERROR_FILE_CORRUPT` or corrupt contents).
/// If repacking fails or the freshly packed file is still corrupt, returns `EngineError::damaged()`.
pub fn load_packed<T, W, L>(target: &Path, mut write: W, mut load: L) -> Result<T>
where
    W: FnMut(&mut PackWriter<io::BufWriter<File>>) -> std::result::Result<(), LoadError>,
    L: FnMut(&Path) -> std::result::Result<T, LoadError>,
{
    for attempt in 0..2 {
        let is_new = attempt > 0 || !target.exists();
        let path = match packed_once(target, |w| write(w)) {
            Ok(p) => p,
            Err(LoadError::Corrupt(_)) => return Err(EngineError::damaged()),
            Err(LoadError::System(e)) => return Err(e),
        };
        match load(&path) {
            Ok(loaded) => return Ok(loaded),
            Err(LoadError::System(e)) => return Err(e),
            Err(LoadError::Corrupt(why)) => {
                if is_new {
                    return Err(EngineError::damaged());
                }
                log::warn!("{} is damaged, so the model is packed again: {why}", target.display());
                let _ = fs::remove_file(target);
            }
        }
    }
    Err(EngineError::damaged())
}

const MAX_PACK_THREADS: usize = 8;

/// Dedicated rayon thread pool for model packing: capped at 8 threads and lowered to below-normal
/// Windows thread priority so background packing does not starve games or live calls.
pub fn pack_pool() -> &'static rayon::ThreadPool {
    static POOL: OnceLock<rayon::ThreadPool> = OnceLock::new();
    POOL.get_or_init(|| {
        let threads = std::thread::available_parallelism().map(|n| n.get().clamp(1, MAX_PACK_THREADS)).unwrap_or(4);
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .thread_name(|i| format!("skryb-pack-{i}"))
            .start_handler(|_| {
                // SAFETY: lowers priority of this newly spawned worker thread only.
                let _ = unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL) };
            })
            .build()
            .expect("pack rayon thread pool")
    })
}

/// Quantizes `weight` (`rows x cols`) to int8 with one fp32 scale per row, clamping adjacent pair sums to `<= 128`
/// so AVX2 `VPMADDUBSW` (`255 * (w[2k] + w[2k+1])`) never overflows signed 16-bit arithmetic.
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
                    let row = &weight[r * cols..(r + 1) * cols];
                    *scale_slot = quant_row(row, out_row);
                },
            );
        });
    } else {
        for r in 0..rows {
            let row = &weight[r * cols..(r + 1) * cols];
            let out_row = &mut q[r * cols..(r + 1) * cols];
            scales[r] = quant_row(row, out_row);
        }
    }
    (q, scales)
}

fn quantize_row_8bit_scalar(row: &[f32], out_row: &mut [i8]) -> f32 {
    let mut largest = 0.0_f32;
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
    for (dst, &v) in out_row.iter_mut().zip(row) {
        *dst = (v / scale).round_ties_even().clamp(-127.0, 127.0) as i8;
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
        // Keep `max_v` as the second operand so `_mm256_max_ps` preserves the running maximum if any lane is NaN.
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

    // Mask NaN quotients (from NaN inputs, Inf/Inf, or subnormal 0/0) to 0.0 so AVX2 matches Rust `NaN as i8 == 0`.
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
        // Pack 4x8 i32 -> 2x16 i16 -> 32 i8, fixing AVX2 128-bit lane interleaving.
        let p01 = _mm256_packs_epi32(r0, r1);
        let p23 = _mm256_packs_epi32(r2, r3);
        let packed = _mm256_packs_epi16(p01, p23);
        // After two packs_epi32 + packs_epi16, 32-bit lane order is [0, 2, 4, 6, 1, 3, 5, 7] -> permute back.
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

/// Spawns a background thread that prefetches `path` (optionally from tensor `since` onward) back into RAM.
pub fn fetch(path: PathBuf, since: Option<String>) {
    let _ = std::thread::Builder::new().name("pack-fetch".into()).spawn(move || {
        let _ = read_in_one_go(&path, since.as_deref());
    });
}

/// Returns the byte offset of tensor `name` inside `path`.
pub fn place_of(path: &Path, name: &str) -> io::Result<u64> {
    let view = PackView::open(path).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, format!("{e:?}")))?;
    view.entry(name)
        .map(|e| e.offset)
        .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, format!("tensor not found: {name}")))
}

/// Maps `path` read-only and calls `PrefetchVirtualMemory` when sampled pages show Windows has evicted it.
pub fn read_in_one_go(path: &Path, since: Option<&str>) -> io::Result<bool> {
    let skipped = match since {
        None => HEADER_BYTES as u64,
        Some(tensor) => place_of(path, tensor)?,
    };
    let size = path.metadata()?.len();
    if skipped >= size {
        return Ok(true);
    }
    let mapped = ReadOnlyMap::open(path)?;
    let start_ptr = unsafe { mapped.ptr.add(skipped as usize) };
    let range_len = (size - skipped) as usize;
    if is_in_memory(start_ptr, range_len) {
        return Ok(true);
    }
    let entry =
        WIN32_MEMORY_RANGE_ENTRY { VirtualAddress: start_ptr as *mut std::ffi::c_void, NumberOfBytes: range_len };
    let ok = unsafe { PrefetchVirtualMemory(GetCurrentProcess(), &[entry], 0) }.is_ok();
    Ok(ok)
}

/// Samples up to 4 pages per MiB (256 KiB apart); returns `false` if every sampled page in any MiB takes > 40 us.
fn is_in_memory(start: *const u8, size: usize) -> bool {
    let _guard = ONE_LOOK_AT_A_TIME.lock().unwrap_or_else(PoisonError::into_inner);
    is_in_memory_with(size, |offset| {
        let started = Instant::now();
        // SAFETY: `offset < size`, mapped read-only for the duration of `ReadOnlyMap`.
        let _ = unsafe { std::ptr::read_volatile(start.add(offset)) };
        started.elapsed().as_secs_f64() > FROM_DISK_SECONDS
    })
}

pub(crate) fn is_in_memory_with(size: usize, mut takes_long: impl FnMut(usize) -> bool) -> bool {
    let mut mb = 0;
    while mb < size {
        let end = (mb + ONE_MIB).min(size);
        let mut page = mb;
        let mut all_slow = true;
        while page < end {
            if !takes_long(page) {
                all_slow = false;
                break;
            }
            page += QUARTER_MIB;
        }
        if all_slow {
            return false;
        }
        mb += ONE_MIB;
    }
    true
}

struct ReadOnlyMap {
    ptr: *const u8,
}

impl ReadOnlyMap {
    fn open(path: &Path) -> io::Result<Self> {
        let wide = HSTRING::from(path);
        let file = unsafe {
            CreateFileW(
                &wide,
                FILE_GENERIC_READ.0,
                FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                None,
                OPEN_EXISTING,
                FILE_ATTRIBUTE_NORMAL,
                None,
            )
        }
        .map_err(|e| io::Error::other(e.message()))?;
        let mapping = unsafe { CreateFileMappingW(file, None, PAGE_READONLY, 0, 0, None) };
        let _ = unsafe { CloseHandle(file) };
        let mapping: HANDLE = mapping.map_err(|e| io::Error::other(e.message()))?;
        let view = unsafe { MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0) };
        let _ = unsafe { CloseHandle(mapping) };
        if view.Value.is_null() {
            return Err(io::Error::last_os_error());
        }
        Ok(Self { ptr: view.Value.cast() })
    }
}

impl Drop for ReadOnlyMap {
    fn drop(&mut self) {
        let _ = unsafe {
            UnmapViewOfFile(windows::Win32::System::Memory::MEMORY_MAPPED_VIEW_ADDRESS {
                Value: self.ptr as *mut std::ffi::c_void,
            })
        };
    }
}

pub(crate) fn align_up(value: u64, align: u64) -> u64 {
    value.div_ceil(align) * align
}

pub(crate) fn slice_as_bytes<T>(slice: &[T]) -> &[u8] {
    // SAFETY: Caller passes primitive numeric slices (`f32`, `i32`, `u32`, `u16`, `i16`, `i8`) on little-endian x86_64.
    unsafe { std::slice::from_raw_parts(slice.as_ptr().cast::<u8>(), std::mem::size_of_val(slice)) }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;

    static TEST_SEQ: AtomicUsize = AtomicUsize::new(0);

    fn temp_dir(tag: &str) -> PathBuf {
        let n = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("skryb-pkcpu-{tag}-{}-{n}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn write_two_tensors(w: &mut PackWriter<io::BufWriter<File>>) -> std::result::Result<(), LoadError> {
        let first: Vec<i32> = (0..2000).collect();
        let last: Vec<f32> = (0..10).map(|i| i as f32).collect();
        w.tensor_i32("first", &first)?;
        w.tensor_f32("last", &last)?;
        Ok(())
    }

    fn patch_with_crc(path: &Path, at: usize, bytes: &[u8]) {
        let mut raw = fs::read(path).unwrap();
        raw[at..at + bytes.len()].copy_from_slice(bytes);
        let crc = crc32fast::hash(&raw[..HEADER_BYTES - 4]);
        raw[HEADER_BYTES - 4..HEADER_BYTES].copy_from_slice(&crc.to_le_bytes());
        fs::write(path, raw).unwrap();
    }

    #[test]
    fn pack_round_trips_byte_for_byte_and_packs_only_once() {
        let dir = temp_dir("roundtrip");
        let target = dir.join("model").join("pack.bin");
        let mut packs = 0;

        packed_once(&target, |w| {
            packs += 1;
            w.tensor_i32("small", &[0, 1, 2])?;
            w.begin("in pieces")?;
            let vals: Vec<f32> = (0..10_000).map(|i| i as f32).collect();
            for chunk in vals.chunks(2500) {
                w.add_bytes(slice_as_bytes(chunk))?;
            }
            Ok(())
        })
        .unwrap();
        packed_once(&target, |_| {
            packs += 1;
            Ok(())
        })
        .unwrap();

        assert_eq!(packs, 1);
        let view = PackView::open(&target).unwrap();
        assert_eq!(view.read_i32("small").unwrap(), [0, 1, 2]);
        let pieces = view.read_f32("in pieces").unwrap();
        assert_eq!(pieces.len(), 10_000);
        assert_eq!(pieces[9999], 9999.0);
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn a_packed_file_lies_together_on_the_drive_and_takes_no_more_room_than_it_has() {
        let dir = temp_dir("together");
        let tensor = vec![7_u8; 4 << 20];
        let file = packed_once(&dir.join("pack.bin"), |w| {
            (0..16).try_for_each(|n| w.tensor_bytes(&format!("tensor {n}"), &tensor)).map_err(LoadError::from_io)
        })
        .unwrap();
        assert!(is_readable(&file));
        assert_eq!(fs::metadata(&file).unwrap().len(), HEADER_BYTES as u64 + 16 * tensor.len() as u64);
        assert!(skryb_download::testing::pieces(&file) <= 2, "{}", skryb_download::testing::pieces(&file));
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn header_crc_catches_any_bit_flip_and_rejects_excessive_tensor_counts() {
        let dir = temp_dir("crc");
        let file = packed_once(&dir.join("pack.bin"), write_two_tensors).unwrap();
        let whole = fs::read(&file).unwrap();

        let table_end = 16 + 2 * ENTRY_BYTES;
        let mut positions: Vec<usize> = (0..table_end).collect();
        positions.extend((table_end..HEADER_BYTES).step_by(997));
        positions.extend(HEADER_BYTES - 4..HEADER_BYTES);

        for at in positions {
            let mut damaged = whole.clone();
            damaged[at] ^= 0xFF;
            fs::write(&file, &damaged).unwrap();
            assert!(!is_readable(&file), "bit flip at {at} went unnoticed");
        }
        fs::write(&file, &whole).unwrap();
        assert!(is_readable(&file));

        for bad_count in [2341_u32, 3000, u32::MAX] {
            fs::write(&file, &whole).unwrap();
            patch_with_crc(&file, 8, &bad_count.to_le_bytes());
            assert!(!is_readable(&file), "count {bad_count} should be rejected");
        }

        for trunc in [0, 5, 100_000, HEADER_BYTES + 4096, whole.len() - 1] {
            fs::write(&file, &whole[..trunc]).unwrap();
            assert!(!is_readable(&file), "truncated length {trunc} should be rejected");
        }
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn load_packed_repacks_once_on_corruption_and_propagates_system_errors() {
        let dir = temp_dir("repack");
        let file = packed_once(&dir.join("pack.bin"), write_two_tensors).unwrap();

        let mut packed_count = 0;
        let mut fail_once = true;
        let loaded = load_packed(
            &file,
            |w| {
                packed_count += 1;
                write_two_tensors(w)
            },
            |p| {
                if fail_once {
                    fail_once = false;
                    return Err(LoadError::from_io(io::Error::from_raw_os_error(ERROR_FILE_CORRUPT)));
                }
                Ok(p.file_name().unwrap().to_string_lossy().into_owned())
            },
        )
        .unwrap();
        assert_eq!(loaded, "pack.bin");
        assert_eq!(packed_count, 1);

        // Still corrupt after repack -> clear user-facing error, repacked at most once.
        let mut packed_again = 0;
        let err = load_packed::<(), _, _>(
            &file,
            |w| {
                packed_again += 1;
                write_two_tensors(w)
            },
            |_| Err(LoadError::Corrupt("damaged: config".into())),
        )
        .unwrap_err();
        assert_eq!(err.message, "The model is damaged. Download it again on the Model page.");
        assert_eq!(packed_again, 1);

        // System errors propagate untouched and keep the file on disk.
        let file2 = packed_once(&dir.join("keep.bin"), write_two_tensors).unwrap();
        let mut packed_sys = 0;
        let err = load_packed::<(), _, _>(
            &file2,
            |w| {
                packed_sys += 1;
                write_two_tensors(w)
            },
            |_| Err(LoadError::System(EngineError::new("out of memory"))),
        )
        .unwrap_err();
        assert_eq!(err.message, "out of memory");
        assert_eq!(packed_sys, 0);
        assert!(file2.is_file());
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn rows_in_8_bits_keeps_avx2_pair_sums_within_16_bit_limit() {
        let (rows, cols) = (32, 130);
        let mut weights = vec![0.0_f32; rows * cols];
        for (i, w) in weights.iter_mut().enumerate() {
            *w = ((i as f32 * 0.37).sin()) * 0.5;
        }
        // Two huge same-sign neighbours in row 0.
        weights[6] = -12.0;
        weights[7] = -12.0;
        // Row 1 all zeros.
        weights[cols..2 * cols].fill(0.0);

        let (q, scales) = rows_in_8_bits(&weights, rows, cols);
        assert_eq!(scales[1], 1.0);
        for r in 0..rows {
            let row = &q[r * cols..(r + 1) * cols];
            for pair in row.chunks_exact(2) {
                let sum = i32::from(pair[0]) + i32::from(pair[1]);
                assert!(255 * sum <= 32_767 && 255 * sum >= -32_768, "pair overflow: {pair:?}");
            }
        }
    }

    #[test]
    fn in_memory_page_check_requires_four_slow_pages_in_one_mib() {
        let size = (3 * ONE_MIB) + 5000;
        assert!(is_in_memory_with(size, |_| false));
        assert!(!is_in_memory_with(size, |_| true));
        // Only the last partial MiB is evicted.
        assert!(!is_in_memory_with(size, |off| off >= 3 * ONE_MIB));
        // Isolated slow pages (e.g. scheduler preemption) do not trigger a prefetch.
        let mut calls = 0;
        assert!(is_in_memory_with(size, |_| {
            let slow = calls == 0 || calls == 2 || calls == 3;
            calls += 1;
            slow
        }));
    }

    #[test]
    fn read_in_one_go_maps_and_releases_file_handle() {
        let dir = temp_dir("prefetch");
        let file = packed_once(&dir.join("pack.bin"), write_two_tensors).unwrap();
        assert!(read_in_one_go(&file, None).unwrap());
        assert!(read_in_one_go(&file, Some("last")).unwrap());
        // File handle must be released so Windows permits unlinking.
        fs::remove_file(&file).unwrap();
        let _ = fs::remove_dir_all(dir);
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
}
