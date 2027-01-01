//! Incremental streaming 16-bit mono FLAC writer, reader, and crashed-file STREAMINFO length repair.

use std::fs::{File, OpenOptions};
use std::io::{self, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::os::windows::fs::OpenOptionsExt;
use std::path::Path;

use crate::error::{ListenError, Result};

const BLOCK: usize = 4096;
const MOST_PARTITIONS: u32 = 6;
const HIGHEST_RICE: u32 = 14;
const STREAMINFO_RATE_OFFSET: u64 = 18;
const MAX_STREAMINFO_SAMPLES: u64 = (1u64 << 36) - 1;
const FILE_SHARE_READ: u32 = 0x0000_0001;
const ERROR_SHARING_VIOLATION: i32 = 32;

const CRC8_TABLE: [u8; 256] = {
    let mut table = [0u8; 256];
    let mut i = 0;
    while i < 256 {
        let mut crc = i as u8;
        let mut bit = 0;
        while bit < 8 {
            crc = if crc & 0x80 != 0 { (crc << 1) ^ 0x07 } else { crc << 1 };
            bit += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
};

const CRC16_TABLE: [u16; 256] = {
    let mut table = [0u16; 256];
    let mut i = 0;
    while i < 256 {
        let mut crc = (i as u16) << 8;
        let mut bit = 0;
        while bit < 8 {
            crc = if crc & 0x8000 != 0 { (crc << 1) ^ 0x8005 } else { crc << 1 };
            bit += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
};

#[inline]
fn crc8(bytes: &[u8]) -> u8 {
    let mut crc = 0u8;
    for &b in bytes {
        crc = CRC8_TABLE[(crc ^ b) as usize];
    }
    crc
}

#[inline]
fn crc16(bytes: &[u8]) -> u16 {
    let mut crc = 0u16;
    for &b in bytes {
        crc = (crc << 8) ^ CRC16_TABLE[((crc >> 8) as u8 ^ b) as usize];
    }
    crc
}

struct FrameScratch {
    left: Vec<i32>,
    best_left: Vec<i32>,
    zig: Vec<u32>,
    bits: Bits,
}

impl FrameScratch {
    fn new() -> Self {
        Self {
            left: vec![0; BLOCK],
            best_left: vec![0; BLOCK],
            zig: vec![0; BLOCK],
            bits: Bits::with_capacity(BLOCK * 2 + 32),
        }
    }
}

/// Metadata from a FLAC file's STREAMINFO block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FlacInfo {
    pub rate: u32,
    pub channels: u32,
    pub bits_per_sample: u32,
    pub samples: Option<u64>,
}

/// Convert float32 audio (`[-1, 1]`) to 16-bit signed PCM.
#[inline]
pub fn as_pcm(sample: f32) -> i16 {
    (sample * 32768.0) as i16
}

/// Incremental 16-bit mono FLAC writer that writes complete frames as audio arrives and patches
/// the 36-bit STREAMINFO total sample count when finished.
pub struct FlacWriter {
    file: Option<BufWriter<File>>,
    rate: u32,
    pending: Vec<i16>,
    scratch: FrameScratch,
    frame_number: u64,
    total_samples: u64,
    finished: bool,
}

impl FlacWriter {
    /// Other programs can read the file while it is written, but not write to it.
    pub fn create(path: &Path, rate: u32) -> Result<Self> {
        let file = File::options().write(true).create(true).truncate(true).share_mode(FILE_SHARE_READ).open(path)?;
        let mut writer = BufWriter::with_capacity(64 * 1024, file);
        let header = streaminfo_header(rate, 0);
        writer.write_all(&header)?;
        writer.flush()?;
        Ok(Self {
            file: Some(writer),
            rate,
            pending: Vec::with_capacity(BLOCK),
            scratch: FrameScratch::new(),
            frame_number: 0,
            total_samples: 0,
            finished: false,
        })
    }

    /// Append float32 mono samples (`[-1, 1]`), flushing complete 4096-sample frames immediately.
    pub fn write_f32(&mut self, samples: &[f32]) -> Result<()> {
        let mut idx = 0;
        while idx < samples.len() {
            let need = BLOCK - self.pending.len();
            let take = need.min(samples.len() - idx);
            self.pending.extend(samples[idx..idx + take].iter().map(|&s| as_pcm(s)));
            idx += take;
            if self.pending.len() == BLOCK {
                self.flush_full_block()?;
            }
        }
        Ok(())
    }

    /// Flush buffered file writes without closing or patching STREAMINFO (useful during live capture).
    pub fn flush(&mut self) -> Result<()> {
        if let Some(writer) = self.file.as_mut() {
            writer.flush()?;
        }
        Ok(())
    }

    /// Flush any trailing samples, patch the STREAMINFO total sample count, and close the file.
    pub fn finish(mut self) -> Result<u64> {
        self.finish_inner()
    }

    pub fn samples_written(&self) -> u64 {
        self.total_samples + self.pending.len() as u64
    }

    fn flush_full_block(&mut self) -> Result<()> {
        encode_frame_into(&self.pending, self.frame_number, &mut self.scratch);
        let count = self.pending.len() as u64;
        self.pending.clear();
        if let Some(writer) = self.file.as_mut() {
            writer.write_all(&self.scratch.bits.bytes)?;
            // A crash may cost a quarter of a second of a meeting, not more.
            writer.flush()?;
        }
        self.frame_number += 1;
        self.total_samples += count;
        Ok(())
    }

    fn finish_inner(&mut self) -> Result<u64> {
        if self.finished {
            return Ok(self.total_samples);
        }
        self.finished = true;
        if !self.pending.is_empty() {
            encode_frame_into(&self.pending, self.frame_number, &mut self.scratch);
            let count = self.pending.len() as u64;
            self.pending.clear();
            if let Some(writer) = self.file.as_mut() {
                writer.write_all(&self.scratch.bits.bytes)?;
            }
            self.frame_number += 1;
            self.total_samples += count;
        }
        if let Some(mut writer) = self.file.take() {
            writer.flush()?;
            let mut file = writer.into_inner().map_err(|e| e.into_error())?;
            patch_streaminfo_length(&mut file, self.rate, self.total_samples)?;
            file.flush()?;
        }
        Ok(self.total_samples)
    }
}

impl Drop for FlacWriter {
    fn drop(&mut self) {
        let _ = self.finish_inner();
    }
}

/// Write a complete float32 mono buffer to a FLAC file in one call.
pub fn write_flac_f32(path: &Path, samples: &[f32], rate: u32) -> Result<u64> {
    let mut writer = FlacWriter::create(path, rate)?;
    writer.write_f32(samples)?;
    writer.finish()
}

/// Read STREAMINFO metadata from a FLAC file without decoding its frames.
pub fn flac_info(path: &Path) -> Result<FlacInfo> {
    let reader = claxon::FlacReader::open(path).map_err(claxon_err)?;
    let info = reader.streaminfo();
    Ok(FlacInfo {
        rate: info.sample_rate,
        channels: info.channels,
        bits_per_sample: info.bits_per_sample,
        samples: info.samples,
    })
}

/// Whether a program has `path` open to write to it. Windows then refuses to open it for somebody who won't share that.
pub fn is_being_written(path: &Path) -> bool {
    let alone = File::options().read(true).share_mode(FILE_SHARE_READ).open(path);
    alone.is_err_and(|err| err.raw_os_error() == Some(ERROR_SHARING_VIOLATION))
}

/// Detect an unclosed or sentinel STREAMINFO sample count (`0` or all-ones / huge sentinel)
/// left by a crash, count all decodable frames, and patch the 36-bit big-endian sample count
/// at byte offset 18 in-place. Fails for a file that is still being written.
pub fn repair_missing_length(path: &Path) -> Result<u64> {
    let mut probe = File::open(path)?;
    let mut header = [0u8; 26];
    probe
        .read_exact(&mut header)
        .map_err(|_| ListenError::InvalidData(format!("{} is not a FLAC file.", path.display())))?;
    drop(probe);
    if &header[..4] != b"fLaC" {
        return Err(ListenError::InvalidData(format!("{} is not a FLAC file.", path.display())));
    }
    let fields = u64::from_be_bytes(header[18..26].try_into().unwrap());
    let stored = fields & MAX_STREAMINFO_SAMPLES;

    let mut reader = claxon::FlacReader::open(path).map_err(claxon_err)?;
    let info = reader.streaminfo();
    let needs_repair = stored == 0 || stored == MAX_STREAMINFO_SAMPLES || info.samples.is_none();
    if !needs_repair {
        return Ok(stored);
    }

    let mut counted = 0u64;
    let mut blocks = reader.blocks();
    let mut scratch = Vec::new();
    loop {
        match blocks.read_next_or_eof(scratch) {
            Ok(Some(block)) => {
                counted += u64::from(block.duration());
                scratch = block.into_buffer();
            }
            Ok(None) => break,
            Err(_) => {
                // A crash mid-frame may leave trailing incomplete bytes after valid frames.
                break;
            }
        }
    }
    drop(reader);

    if counted > 0 {
        let mut file = OpenOptions::new().read(true).write(true).share_mode(FILE_SHARE_READ).open(path)?;
        file.seek(SeekFrom::Start(STREAMINFO_RATE_OFFSET))?;
        let mut raw = [0u8; 8];
        file.read_exact(&mut raw)?;
        let current = u64::from_be_bytes(raw);
        if current != fields {
            return Ok(current & MAX_STREAMINFO_SAMPLES); // closed by its writer in the meantime
        }
        let patched = (current & !MAX_STREAMINFO_SAMPLES) | (counted & MAX_STREAMINFO_SAMPLES);
        file.seek(SeekFrom::Start(STREAMINFO_RATE_OFFSET))?;
        file.write_all(&patched.to_be_bytes())?;
        file.flush()?;
    }
    Ok(counted)
}

/// Read an entire FLAC file as mono float32 samples (`[-1, 1]`) and its sample rate.
pub fn read_flac_mono_f32(path: &Path) -> Result<(Vec<f32>, u32)> {
    let mut cursor = FlacCursor::open(path)?;
    let rate = cursor.rate();
    let mut out = Vec::new();
    let mut chunk = Vec::new();
    while cursor.read_mono_f32(32_768, &mut chunk)? > 0 {
        out.extend_from_slice(&chunk);
    }
    Ok((out, rate))
}

struct PrefixedFile {
    header: Vec<u8>,
    header_pos: usize,
    file: BufReader<File>,
}

impl Read for PrefixedFile {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if self.header_pos < self.header.len() {
            let take = (self.header.len() - self.header_pos).min(buf.len());
            buf[..take].copy_from_slice(&self.header[self.header_pos..self.header_pos + take]);
            self.header_pos += take;
            return Ok(take);
        }
        self.file.read(buf)
    }
}

#[derive(Clone, Copy)]
struct StreamSpec {
    rate: u32,
    channels: u32,
    bits_per_sample: u32,
    fixed_block_size: Option<u32>,
    total_samples: Option<u64>,
}

/// Streaming block-by-block FLAC reader yielding mono float32 samples without loading the whole file.
pub(crate) struct FlacCursor {
    path: std::path::PathBuf,
    reader: claxon::FlacReader<PrefixedFile>,
    header_bytes: Vec<u8>,
    audio_start: u64,
    file_len: u64,
    spec: StreamSpec,
    scale: f32,
    current_sample: u64,
    current: Vec<f32>,
    pos: usize,
    block_buf: Vec<i32>,
    eof: bool,
}

impl FlacCursor {
    pub(crate) fn open(path: &Path) -> Result<Self> {
        let mut raw_file = File::open(path)?;
        let file_len = raw_file.metadata()?.len();
        let (header_bytes, audio_start) = read_flac_metadata_header(&mut raw_file)?;
        raw_file.seek(SeekFrom::Start(audio_start))?;
        let prefixed = PrefixedFile {
            header: header_bytes.clone(),
            header_pos: 0,
            file: BufReader::with_capacity(64 * 1024, raw_file),
        };
        let reader = claxon::FlacReader::new(prefixed).map_err(claxon_err)?;
        let info = reader.streaminfo();
        if info.bits_per_sample == 0 || info.bits_per_sample > 32 {
            return Err(ListenError::InvalidData(format!("Unsupported FLAC bit depth: {}", info.bits_per_sample)));
        }
        let scale = 1.0 / (1u64 << (info.bits_per_sample - 1)) as f32;
        let fixed_block_size = (info.min_block_size == info.max_block_size && info.min_block_size > 0)
            .then_some(u32::from(info.min_block_size));
        let spec = StreamSpec {
            rate: info.sample_rate,
            channels: info.channels.max(1),
            bits_per_sample: info.bits_per_sample,
            fixed_block_size,
            total_samples: info.samples,
        };
        Ok(Self {
            path: path.to_path_buf(),
            reader,
            header_bytes,
            audio_start,
            file_len,
            spec,
            scale,
            current_sample: 0,
            current: Vec::new(),
            pos: 0,
            block_buf: Vec::new(),
            eof: false,
        })
    }

    pub(crate) fn rate(&self) -> u32 {
        self.spec.rate
    }

    /// Skip `count` samples (mono frames) without retaining audio in memory.
    /// Uses O(log N) binary-search frame seeking for large forward skips, falling back to linear decode on edge cases.
    pub(crate) fn skip_samples(&mut self, mut count: u64) -> Result<()> {
        if count == 0 || self.eof {
            return Ok(());
        }
        let avail = (self.current.len() - self.pos) as u64;
        if avail > 0 {
            let step = avail.min(count);
            self.pos += step as usize;
            self.current_sample += step;
            count -= step;
            if count == 0 {
                return Ok(());
            }
        }
        let target_sample = self.current_sample + count;
        if count >= 16_384
            && self.file_len > self.audio_start + 16_384
            && let Some(landed) = self.try_binary_seek(target_sample)
        {
            count = target_sample.saturating_sub(landed);
        }
        while count > 0 && !self.eof {
            let avail = (self.current.len() - self.pos) as u64;
            if avail > 0 {
                let step = avail.min(count);
                self.pos += step as usize;
                self.current_sample += step;
                count -= step;
                continue;
            }
            let buf = std::mem::take(&mut self.block_buf);
            match self.reader.blocks().read_next_or_eof(buf) {
                Ok(Some(block)) => {
                    let duration = u64::from(block.duration());
                    if count >= duration {
                        count -= duration;
                        self.current_sample += duration;
                        self.block_buf = block.into_buffer();
                    } else {
                        self.load_block(&block);
                        self.block_buf = block.into_buffer();
                        self.pos = count as usize;
                        self.current_sample += count;
                        count = 0;
                    }
                }
                Ok(None) | Err(_) => {
                    self.eof = true;
                    break;
                }
            }
        }
        Ok(())
    }

    fn try_binary_seek(&mut self, target_sample: u64) -> Option<u64> {
        let mut probe = File::open(&self.path).ok()?;
        let (frame_byte, frame_sample) =
            binary_search_flac_frame(&mut probe, self.audio_start, self.file_len, target_sample, &self.spec)?;
        if frame_sample <= self.current_sample || frame_sample > target_sample {
            return None;
        }
        probe.seek(SeekFrom::Start(frame_byte)).ok()?;
        let prefixed = PrefixedFile {
            header: self.header_bytes.clone(),
            header_pos: 0,
            file: BufReader::with_capacity(64 * 1024, probe),
        };
        let mut candidate = claxon::FlacReader::new(prefixed).ok()?;
        // Verify the landed frame actually decodes with valid CRC-16 before committing the seek.
        let buf = std::mem::take(&mut self.block_buf);
        match candidate.blocks().read_next_or_eof(buf) {
            Ok(Some(block)) => {
                self.load_block(&block);
                self.block_buf = block.into_buffer();
                self.reader = candidate;
                self.current_sample = frame_sample;
                self.eof = false;
                Some(frame_sample)
            }
            _ => None,
        }
    }

    /// Read up to `max_samples` mono float32 samples into `out` (clearing `out` first).
    pub(crate) fn read_mono_f32(&mut self, max_samples: usize, out: &mut Vec<f32>) -> Result<usize> {
        out.clear();
        out.reserve(max_samples);
        while out.len() < max_samples && !self.eof {
            if self.pos < self.current.len() {
                let take = (max_samples - out.len()).min(self.current.len() - self.pos);
                out.extend_from_slice(&self.current[self.pos..self.pos + take]);
                self.pos += take;
                self.current_sample += take as u64;
                continue;
            }
            let buf = std::mem::take(&mut self.block_buf);
            match self.reader.blocks().read_next_or_eof(buf) {
                Ok(Some(block)) => {
                    self.load_block(&block);
                    self.block_buf = block.into_buffer();
                }
                Ok(None) | Err(_) => {
                    self.eof = true;
                    break;
                }
            }
        }
        Ok(out.len())
    }

    fn load_block(&mut self, block: &claxon::Block) {
        let frames = block.duration() as usize;
        self.current.clear();
        self.current.reserve(frames);
        self.pos = 0;
        let channels = self.spec.channels as usize;
        let inv_ch = self.scale / channels as f32;
        if channels == 1 {
            let ch0 = block.channel(0);
            self.current.extend(ch0.iter().map(|&s| s as f32 * self.scale));
        } else {
            for frame in 0..frames {
                let mut sum = 0.0f32;
                for ch in 0..channels {
                    sum += block.sample(ch as u32, frame as u32) as f32;
                }
                self.current.push(sum * inv_ch);
            }
        }
    }
}

fn read_flac_metadata_header(file: &mut File) -> Result<(Vec<u8>, u64)> {
    file.seek(SeekFrom::Start(0))?;
    let mut magic = [0u8; 4];
    file.read_exact(&mut magic)?;
    if &magic != b"fLaC" {
        return Err(ListenError::InvalidData("Not a FLAC file.".into()));
    }
    let mut header = Vec::with_capacity(64);
    header.extend_from_slice(&magic);
    loop {
        let mut block_hdr = [0u8; 4];
        file.read_exact(&mut block_hdr)?;
        let is_last = (block_hdr[0] & 0x80) != 0;
        let len = (usize::from(block_hdr[1]) << 16) | (usize::from(block_hdr[2]) << 8) | usize::from(block_hdr[3]);
        header.extend_from_slice(&block_hdr);
        let start = header.len();
        header.resize(start + len, 0);
        file.read_exact(&mut header[start..])?;
        if is_last {
            break;
        }
    }
    let audio_start = header.len() as u64;
    Ok((header, audio_start))
}

fn decode_flac_utf8(bytes: &[u8]) -> Option<(u64, usize)> {
    let first = *bytes.first()?;
    if first < 0x80 {
        return Some((u64::from(first), 1));
    }
    let (extra, mut val) = if first & 0xE0 == 0xC0 {
        (1, u64::from(first & 0x1F))
    } else if first & 0xF0 == 0xE0 {
        (2, u64::from(first & 0x0F))
    } else if first & 0xF8 == 0xF0 {
        (3, u64::from(first & 0x07))
    } else if first & 0xFC == 0xF8 {
        (4, u64::from(first & 0x03))
    } else if first & 0xFE == 0xFC {
        (5, u64::from(first & 0x01))
    } else if first == 0xFE {
        (6, 0u64)
    } else {
        return None;
    };
    if bytes.len() < 1 + extra {
        return None;
    }
    for &b in &bytes[1..=extra] {
        if (b & 0xC0) != 0x80 {
            return None;
        }
        val = (val << 6) | u64::from(b & 0x3F);
    }
    Some((val, 1 + extra))
}

fn parse_flac_frame_header(slice: &[u8], spec: &StreamSpec) -> Option<u64> {
    if slice.len() < 6 || slice[0] != 0xFF || (slice[1] & 0xFE) != 0xF8 {
        return None;
    }
    let variable_block = (slice[1] & 1) != 0;
    let bs_code = slice[2] >> 4;
    let sr_code = slice[2] & 0x0F;
    let ch_code = slice[3] >> 4;
    let bps_code = (slice[3] >> 1) & 0x07;
    if bs_code == 0 || sr_code == 0x0F || (slice[3] & 1) != 0 {
        return None;
    }
    let channels = match ch_code {
        0..=7 => u32::from(ch_code) + 1,
        8..=10 => 2,
        _ => return None,
    };
    if channels != spec.channels {
        return None;
    }
    let bps = match bps_code {
        0 => spec.bits_per_sample,
        1 => 8,
        2 => 12,
        4 => 16,
        5 => 20,
        6 => 24,
        _ => return None,
    };
    if bps != spec.bits_per_sample {
        return None;
    }
    let (num, num_len) = decode_flac_utf8(&slice[4..])?;
    let mut pos = 4 + num_len;
    match bs_code {
        6 => pos += 1,
        7 => pos += 2,
        _ => {}
    }
    let hdr_rate = match sr_code {
        0 => spec.rate,
        1 => 88_200,
        2 => 176_400,
        3 => 192_000,
        4 => 8_000,
        5 => 16_000,
        6 => 22_050,
        7 => 24_000,
        8 => 32_000,
        9 => 44_100,
        10 => 48_000,
        11 => 96_000,
        12 => {
            let v = *slice.get(pos)?;
            pos += 1;
            u32::from(v) * 1000
        }
        13 => {
            let hi = *slice.get(pos)?;
            let lo = *slice.get(pos + 1)?;
            pos += 2;
            u32::from(u16::from_be_bytes([hi, lo]))
        }
        14 => {
            let hi = *slice.get(pos)?;
            let lo = *slice.get(pos + 1)?;
            pos += 2;
            u32::from(u16::from_be_bytes([hi, lo])) * 10
        }
        _ => return None,
    };
    if hdr_rate != spec.rate {
        return None;
    }
    let expected_crc = *slice.get(pos)?;
    if crc8(&slice[..pos]) != expected_crc {
        return None;
    }
    let frame_sample = if variable_block { num } else { num.checked_mul(u64::from(spec.fixed_block_size?))? };
    if let Some(total) = spec.total_samples
        && frame_sample > total
    {
        return None;
    }
    Some(frame_sample)
}

fn find_first_frame_in(file: &mut File, start: u64, end: u64, spec: &StreamSpec) -> Option<(u64, u64)> {
    let window_end = end.min(start.saturating_add(128 * 1024));
    let len = window_end.saturating_sub(start) as usize;
    if len < 6 {
        return None;
    }
    file.seek(SeekFrom::Start(start)).ok()?;
    let mut buf = vec![0u8; len];
    let n = file.read(&mut buf).ok()?;
    let slice = &buf[..n];
    let mut i = 0;
    while i + 6 <= slice.len() {
        if slice[i] == 0xFF
            && (slice[i + 1] & 0xFE) == 0xF8
            && let Some(sample) = parse_flac_frame_header(&slice[i..], spec)
        {
            return Some((start + i as u64, sample));
        }
        i += 1;
    }
    None
}

fn binary_search_flac_frame(
    file: &mut File,
    audio_start: u64,
    file_len: u64,
    target_sample: u64,
    spec: &StreamSpec,
) -> Option<(u64, u64)> {
    let mut lo = audio_start;
    let mut hi = file_len;
    let mut best: Option<(u64, u64)> = None;
    for _ in 0..32 {
        if hi <= lo + 16_384 {
            break;
        }
        let mid = lo + (hi - lo) / 2;
        match find_first_frame_in(file, mid, hi, spec) {
            Some((pos, sample)) if sample <= target_sample => {
                best = Some((pos, sample));
                lo = pos.saturating_add(2);
            }
            Some(_) | None => {
                hi = mid;
            }
        }
    }
    best
}

fn claxon_err(err: claxon::Error) -> ListenError {
    match err {
        claxon::Error::IoError(io_err) => ListenError::Io(io_err),
        other => ListenError::InvalidData(other.to_string()),
    }
}

fn streaminfo_header(rate: u32, total_samples: u64) -> Vec<u8> {
    let mut bits = Bits::with_capacity(42);
    bits.bytes.extend_from_slice(b"fLaC\x80\x00\x00\x22");
    bits.put(BLOCK as u64, 16);
    bits.put(BLOCK as u64, 16);
    bits.put(0, 48); // unknown min/max frame size
    bits.put(u64::from(rate), 20);
    bits.put(0, 3); // 1 channel
    bits.put(15, 5); // 16 bits per sample
    bits.put(total_samples & MAX_STREAMINFO_SAMPLES, 36);
    bits.align_zero();
    bits.bytes.extend_from_slice(&[0u8; 16]); // MD5 unset
    bits.bytes
}

fn patch_streaminfo_length(file: &mut File, rate: u32, total_samples: u64) -> io::Result<()> {
    let header = streaminfo_header(rate, total_samples);
    file.seek(SeekFrom::Start(STREAMINFO_RATE_OFFSET))?;
    file.write_all(&header[18..26])
}

fn encode_frame_into(block: &[i16], frame_number: u64, scratch: &mut FrameScratch) {
    scratch.bits.clear();
    let is_full = block.len() == BLOCK;
    scratch.bits.bytes.extend_from_slice(&[0xFF, 0xF8, if is_full { 0xC0 } else { 0x70 }, 0x08]);
    scratch.bits.put_number(frame_number);
    if !is_full {
        scratch.bits.put(block.len() as u64 - 1, 16);
    }
    scratch.bits.align_zero();
    let header_crc = crc8(&scratch.bits.bytes);
    scratch.bits.bytes.push(header_crc);
    put_block_into(block, scratch);
    scratch.bits.align_zero();
    let frame_crc = crc16(&scratch.bits.bytes);
    scratch.bits.bytes.extend_from_slice(&frame_crc.to_be_bytes());
}

struct Bits {
    bytes: Vec<u8>,
    acc: u64,
    nbits: u32,
}

impl Bits {
    fn with_capacity(cap: usize) -> Self {
        Self { bytes: Vec::with_capacity(cap), acc: 0, nbits: 0 }
    }

    fn clear(&mut self) {
        self.bytes.clear();
        self.acc = 0;
        self.nbits = 0;
    }

    #[inline]
    fn put(&mut self, value: u64, width: u32) {
        if width == 0 {
            return;
        }
        let masked = if width == 64 { value } else { value & ((1u64 << width) - 1) };
        if self.nbits + width < 64 {
            self.acc = (self.acc << width) | masked;
            self.nbits += width;
            return;
        }
        let shift = 64 - self.nbits;
        let combined = if self.nbits == 0 { masked } else { (self.acc << shift) | (masked >> (width - shift)) };
        self.bytes.extend_from_slice(&combined.to_be_bytes());
        self.nbits = self.nbits + width - 64;
        self.acc = if self.nbits == 0 { 0 } else { masked & ((1u64 << self.nbits) - 1) };
    }

    #[inline]
    fn put_zeros(&mut self, mut count: u32) {
        while count >= 32 {
            self.put(0, 32);
            count -= 32;
        }
        if count > 0 {
            self.put(0, count);
        }
    }

    #[inline]
    fn align_zero(&mut self) {
        if self.nbits == 0 {
            return;
        }
        let pad = (8 - (self.nbits & 7)) & 7;
        if pad > 0 {
            self.acc <<= pad;
            self.nbits += pad;
        }
        let full_bytes = (self.nbits / 8) as usize;
        let shifted = self.acc << (64 - self.nbits);
        let be = shifted.to_be_bytes();
        self.bytes.extend_from_slice(&be[..full_bytes]);
        self.acc = 0;
        self.nbits = 0;
    }

    fn put_number(&mut self, number: u64) {
        self.align_zero();
        let more = match number {
            0..0x80 => {
                self.bytes.push(number as u8);
                return;
            }
            0x80..0x800 => 1,
            0x800..0x1_0000 => 2,
            0x1_0000..0x20_0000 => 3,
            0x20_0000..0x400_0000 => 4,
            _ => 5,
        };
        self.bytes.push((((0xFFu64 << (7 - more)) & 0xFF) | (number >> (6 * more))) as u8);
        for at in (0..more).rev() {
            self.bytes.push((0x80 | ((number >> (6 * at)) & 0x3F)) as u8);
        }
    }
}

fn put_block_into(block: &[i16], scratch: &mut FrameScratch) {
    if block.iter().all(|&sample| sample == block[0]) {
        scratch.bits.put(0, 8);
        scratch.bits.put(u64::from(block[0] as u16), 16);
        return;
    }
    let len = block.len();
    let order = predicted_into(block, &mut scratch.left[..len], &mut scratch.best_left[..len]);
    let zig = &mut scratch.zig[..len];
    for (dst, &err) in zig[order..len].iter_mut().zip(&scratch.best_left[order..len]) {
        *dst = zigzag(err);
    }
    let parts = best_partitions(&zig[order..], order, len);
    if parts.bits + 16 * order as u64 >= 16 * len as u64 {
        scratch.bits.put(2, 8);
        for &sample in block {
            scratch.bits.put(u64::from(sample as u16), 16);
        }
        return;
    }
    scratch.bits.put((8 | order as u64) << 1, 8);
    for &sample in &block[..order] {
        scratch.bits.put(u64::from(sample as u16), 16);
    }
    scratch.bits.put(0, 2);
    scratch.bits.put(u64::from(parts.order), 4);
    let length = len >> parts.order;
    let count = 1usize << parts.order;
    for at in 0..count {
        let rice = parts.rice[at];
        let mask = (1u64 << rice) - 1;
        let stop_bit = 1u64 << rice;
        let rem_width = rice + 1;
        scratch.bits.put(u64::from(rice), 4);
        let lo = (at * length).max(order);
        let hi = (at + 1) * length;
        for &folded in &zig[lo..hi] {
            let q = folded >> rice;
            if q + rem_width < 64 {
                scratch.bits.put(stop_bit | (u64::from(folded) & mask), q + rem_width);
            } else {
                scratch.bits.put_zeros(q);
                scratch.bits.put(stop_bit | (u64::from(folded) & mask), rem_width);
            }
        }
    }
}

fn predicted_into(block: &[i16], left: &mut [i32], best_left: &mut [i32]) -> usize {
    let len = block.len();
    for i in 0..len {
        let v = i32::from(block[i]);
        left[i] = v;
        best_left[i] = v;
    }
    let mut best_order = 0usize;
    let mut smallest: u64 = left.iter().map(|v| u64::from(v.unsigned_abs())).sum();
    let max_order = 4.min(len.saturating_sub(1));
    for order in 1..=max_order {
        let mut s = 0u64;
        for at in (order..len).rev() {
            let d = left[at] - left[at - 1];
            left[at] = d;
            s += u64::from(d.unsigned_abs());
        }
        if s < smallest {
            smallest = s;
            best_order = order;
            best_left[order..len].copy_from_slice(&left[order..len]);
        }
    }
    best_order
}

#[inline]
fn zigzag(value: i32) -> u32 {
    ((value << 1) ^ (value >> 31)) as u32
}

struct Partitions {
    order: u32,
    rice: [u32; 1 << MOST_PARTITIONS],
    bits: u64,
}

fn best_partitions(zig_after_order: &[u32], skipped: usize, block: usize) -> Partitions {
    let mut best = Partitions { order: 0, rice: [0; 1 << MOST_PARTITIONS], bits: u64::MAX / 2 };
    for order in 0..=MOST_PARTITIONS {
        let count = 1usize << order;
        if !block.is_multiple_of(count) || (block >> order) <= skipped {
            break;
        }
        let length = block >> order;
        let first_len = length - skipped;
        let mut rice = [0u32; 1 << MOST_PARTITIONS];
        let mut total_bits = 4 * count as u64;
        let (r0, b0) = cheapest_rice_zig(&zig_after_order[..first_len]);
        rice[0] = r0;
        total_bits += b0;
        let mut off = first_len;
        for r in rice.iter_mut().take(count).skip(1) {
            let (rk, bk) = cheapest_rice_zig(&zig_after_order[off..off + length]);
            *r = rk;
            total_bits += bk;
            off += length;
        }
        if total_bits < best.bits {
            best = Partitions { order, rice, bits: total_bits };
        }
    }
    best
}

#[inline]
fn cheapest_rice_zig(part: &[u32]) -> (u32, u64) {
    let n = part.len() as u64;
    if n == 0 {
        return (0, 0);
    }
    let sum: u64 = part.iter().map(|&v| u64::from(v)).sum();
    let mean = sum / n;
    let near = mean.max(1).ilog2().min(HIGHEST_RICE);
    let lo = near.saturating_sub(1);
    let hi = (near + 1).min(HIGHEST_RICE);
    let mut best_r = near;
    let mut best_bits = u64::MAX;
    for rice in lo..=hi {
        let q_sum: u64 = part.iter().map(|&v| u64::from(v >> rice)).sum();
        let bits = q_sum + n * u64::from(rice + 1);
        if bits < best_bits {
            best_bits = bits;
            best_r = rice;
        }
    }
    (best_r, best_bits)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    fn scratch_dir(tag: &str) -> PathBuf {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "skryb-listen-flac-{tag}-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn incremental_flac_round_trips_exact_samples_across_chunk_sizes() {
        let dir = scratch_dir("roundtrip");
        let path = dir.join("them.flac");
        let samples: Vec<f32> = (0..10_005).map(|i| (i as f32 * 0.03).sin() * 0.6).collect();
        let mut writer = FlacWriter::create(&path, 16_000).unwrap();
        for piece in samples.chunks(777) {
            writer.write_f32(piece).unwrap();
        }
        let written = writer.finish().unwrap();
        assert_eq!(written, samples.len() as u64);

        let info = flac_info(&path).unwrap();
        assert_eq!((info.rate, info.channels, info.bits_per_sample, info.samples), (16_000, 1, 16, Some(10_005)));

        let (decoded, rate) = read_flac_mono_f32(&path).unwrap();
        assert_eq!(rate, 16_000);
        let expected: Vec<f32> = samples.iter().map(|&s| f32::from(as_pcm(s)) / 32768.0).collect();
        assert_eq!(decoded, expected);
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn repair_missing_length_patches_unclosed_crashed_flac_in_place() {
        let dir = scratch_dir("crash");
        let path = dir.join("crashed.flac");
        // Write 3 seconds of audio, flush blocks, and snapshot BEFORE finish() patches STREAMINFO.
        let snapshot_bytes = {
            let mut writer = FlacWriter::create(&path, 16_000).unwrap();
            writer.write_f32(&vec![0.25f32; 16_000 * 3]).unwrap();
            writer.flush().unwrap();
            fs::read(&path).unwrap()
        };
        // Overwrite with the unclosed snapshot (total_samples == 0 in STREAMINFO).
        fs::write(&path, &snapshot_bytes).unwrap();
        assert_eq!(flac_info(&path).unwrap().samples, None);

        let repaired = repair_missing_length(&path).unwrap();
        // 3 * 16000 = 48000 samples -> 11 complete 4096-sample blocks flushed before crash = 45056 samples.
        assert_eq!(repaired, 11 * 4096);
        assert_eq!(flac_info(&path).unwrap().samples, Some(11 * 4096));

        let (decoded, rate) = read_flac_mono_f32(&path).unwrap();
        assert_eq!(rate, 16_000);
        assert_eq!(decoded.len(), 11 * 4096);
        assert!(decoded.iter().all(|&s| (s - 0.25).abs() < 1e-3));
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn repair_missing_length_handles_zero_frame_crash_and_rejects_garbage() {
        let dir = scratch_dir("empty-crash");
        let zero_path = dir.join("empty_crash.flac");
        fs::write(&zero_path, streaminfo_header(16_000, 0)).unwrap();
        assert_eq!(repair_missing_length(&zero_path).unwrap(), 0);

        let bad_path = dir.join("garbage.flac");
        fs::write(&bad_path, b"not a flac at all").unwrap();
        assert!(repair_missing_length(&bad_path).is_err());
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn every_full_block_is_in_the_file_before_the_recording_ends() {
        let dir = scratch_dir("on-disk");
        let path = dir.join("them.flac");
        let mut writer = FlacWriter::create(&path, 16_000).unwrap();
        for blocks in 1..=3 {
            writer.write_f32(&vec![0.1; BLOCK]).unwrap();
            let so_far = dir.join("so-far.flac");
            fs::copy(&path, &so_far).unwrap();
            assert_eq!(read_flac_mono_f32(&so_far).unwrap().0.len(), blocks * BLOCK);
        }
        drop(writer);
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn binary_search_seek_matches_linear_decode_bit_for_bit() {
        let dir = scratch_dir("binseek");
        let path = dir.join("long.flac");
        // 12 seconds = 192,000 samples (> 46 frames, exercises binary search across multiple bisections).
        let samples: Vec<f32> =
            (0..192_000).map(|i| (i as f32 * 0.017).sin() * 0.4 + (i as f32 * 0.071).cos() * 0.25).collect();
        write_flac_f32(&path, &samples, 16_000).unwrap();
        let (full, _) = read_flac_mono_f32(&path).unwrap();
        assert_eq!(full.len(), samples.len());

        for offset in [0u64, 100, 4096, 16_384, 50_123, 120_000, 188_415, 191_990] {
            let mut cursor = FlacCursor::open(&path).unwrap();
            cursor.skip_samples(offset).unwrap();
            let mut got = Vec::new();
            cursor.read_mono_f32(5_000, &mut got).unwrap();
            let expected = &full[offset as usize..(offset as usize + 5_000).min(full.len())];
            assert_eq!(got, expected, "seek mismatch at offset {offset}");
        }
        let _ = fs::remove_dir_all(dir);
    }
    #[test]
    fn a_file_being_written_can_be_read_but_neither_changed_nor_repaired() {
        let dir = scratch_dir("shared");
        let path = dir.join("them.flac");
        let mut writer = FlacWriter::create(&path, 16_000).unwrap();
        writer.write_f32(&vec![0.25f32; 3 * BLOCK]).unwrap();
        assert!(is_being_written(&path));
        assert!(File::options().read(true).write(true).open(&path).is_err());
        assert_eq!(read_flac_mono_f32(&path).unwrap().0.len(), 3 * BLOCK);
        let unclosed = fs::read(&path).unwrap();
        writer.finish().unwrap();
        assert!(!is_being_written(&path));

        // Python's recorder lets others write to its file.
        fs::write(&path, &unclosed).unwrap();
        let theirs = File::options().write(true).share_mode(FILE_SHARE_READ | 2).open(&path).unwrap();
        assert!(is_being_written(&path));
        assert!(repair_missing_length(&path).is_err());
        assert_eq!(fs::read(&path).unwrap(), unclosed);
        drop(theirs);
        assert_eq!(repair_missing_length(&path).unwrap(), 3 * BLOCK as u64);
        let _ = fs::remove_dir_all(dir);
    }
}
