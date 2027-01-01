//! Turns a downloaded Qwen3-ASR into the one file `qasr.dll` streams onto the graphics card.
//!
//! The file is the card's memory as the kernels read it: a header of 64 KiB with the name, place and size of every
//! tensor, then the tensors, each from a multiple of 256 bytes. What stays on the processor comes last.

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{self, BufWriter, Read, Seek, SeekFrom, Write};
use std::os::windows::fs::FileExt;
use std::panic::resume_unwind;
use std::path::Path;
use std::sync::mpsc::{SyncSender, sync_channel};
use std::sync::{Mutex, PoisonError};

use serde_json::Value;
use tokenizers::Tokenizer;

use crate::prompt::prompt_text;
use crate::qwen::Qwen;
use crate::whole_file::written_whole;

/// What it takes on the disk beside the download.
pub const PACKED_BYTES: u64 = 2_171_395_328;

const MAGIC: &[u8; 8] = b"QASR0002";
const ALIGN: usize = 256;
const HEADER: usize = 65_536;
const NAME: usize = 64;
const ENTRY: usize = NAME + 8 + 8 + 4;
const ENCODER_LAYERS: usize = 24;
const ENCODER_WIDTH: usize = 1024;
const CHANNELS: usize = 480;
const DECODER_LAYERS: usize = 28;
const VOCABULARY: usize = 151_936;
/// So many weights share a scale.
const GROUP: usize = 32;
/// So many weights are in memory at a time.
const BLOCK: usize = 32 << 20;
const MOST_THREADS: usize = 8;
/// So many of them may wait for the disk.
const BLOCKS_BEHIND: usize = 2;
/// Longer than any header of a model's file, so a damaged one can't ask for all the memory.
const LONGEST_HEADER: u64 = 100 << 20;

/// Whether `snapshot` has no file for the engine yet, or one from an older Skryb.
pub fn is_needed(snapshot: &Path) -> bool {
    let is_whole = || -> io::Result<bool> {
        let mut file = File::open(Qwen::packed_model(snapshot))?;
        let mut header = vec![0; HEADER];
        file.read_exact(&mut header)?;
        Ok(header.starts_with(MAGIC) && ends_at(&header) == Some(file.metadata()?.len()))
    };
    !is_whole().unwrap_or(false)
}

/// How long the file with this header has to be.
fn ends_at(header: &[u8]) -> Option<u64> {
    let count = u32::from_le_bytes(header.get(8..12)?.try_into().ok()?) as usize;
    let last = 12 + count.checked_sub(1)?.checked_mul(ENTRY)?;
    let number = |at: usize| Some(u64::from_le_bytes(header.get(at..at + 8)?.try_into().ok()?));
    number(last + NAME)?.checked_add(number(last + NAME + 8)?)?.checked_next_multiple_of(ALIGN as u64)
}

/// Write the engine's file for the download in `snapshot` unless it is there. `stop` is asked now and then.
///
/// It is there whole or not at all.
pub fn pack(snapshot: &Path, stop: &dyn Fn() -> bool) -> io::Result<()> {
    static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());
    let _turn = ONE_AT_A_TIME.lock().unwrap_or_else(PoisonError::into_inner);
    if !is_needed(snapshot) {
        return Ok(());
    }
    let target = Qwen::packed_model(snapshot);
    written_whole(&target, |staged| write(snapshot, staged, stop))
}

/// Write the engine's packed file for `snapshot` to an explicit `target` path atomically.
pub fn pack_to(snapshot: &Path, target: &Path, stop: &dyn Fn() -> bool) -> io::Result<()> {
    written_whole(target, |staged| write(snapshot, staged, stop))
}

fn write(snapshot: &Path, staged: &Path, stop: &dyn Fn() -> bool) -> io::Result<()> {
    let checkpoint = Checkpoint::open(snapshot)?;
    let entries = entries(&checkpoint, snapshot)?;
    write_behind(File::create(staged)?, |out| {
        out.write_all(&header(&entries))?;
        for entry in &entries {
            if stop() {
                return Err(io::Error::new(io::ErrorKind::Interrupted, "Stopped"));
            }
            entry.content.write(&checkpoint, out)?;
            fill(out, entry.content.bytes())?;
        }
        Ok(())
    })
}

/// Takes what `make` writes to `file` on a thread of its own, so that the disk is busy while the next part is worked out.
fn write_behind(mut file: File, make: impl FnOnce(&mut BufWriter<Behind>) -> io::Result<()>) -> io::Result<()> {
    let (blocks, made) = sync_channel::<Vec<u8>>(BLOCKS_BEHIND);
    std::thread::scope(|threads| {
        let writer = threads.spawn(move || made.iter().try_for_each(|block| file.write_all(&block)).map(|()| file));
        let mut out = BufWriter::with_capacity(1 << 20, Behind(blocks));
        let is_made = make(&mut out).and_then(|()| out.flush());
        drop(out);
        // The disk's own error first: with one, `make` only knows that nobody takes its blocks any more.
        let file = writer.join().unwrap_or_else(|panic| resume_unwind(panic))?;
        is_made.and_then(|()| file.sync_all())
    })
}

struct Behind(SyncSender<Vec<u8>>);

impl Write for Behind {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.0.send(bytes.to_vec()).map_err(|_| io::ErrorKind::BrokenPipe)?;
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn header(entries: &[Entry]) -> Vec<u8> {
    let mut header = MAGIC.to_vec();
    header.extend((entries.len() as u32).to_le_bytes());
    let mut at = HEADER;
    for entry in entries {
        let mut name = entry.name.clone().into_bytes();
        name.resize(NAME, 0);
        header.extend(name);
        header.extend((at as u64).to_le_bytes());
        header.extend((entry.content.bytes() as u64).to_le_bytes());
        header.extend(u32::from(matches!(entry.content, Content::Host(_))).to_le_bytes());
        at += entry.content.bytes().next_multiple_of(ALIGN);
    }
    assert!(header.len() <= HEADER && ENTRY == 84);
    header.resize(HEADER, 0);
    header
}

/// Zeros after `bytes` of a tensor, up to where the next one starts.
fn fill(out: &mut impl Write, bytes: usize) -> io::Result<()> {
    out.write_all(&[0; ALIGN][..bytes.next_multiple_of(ALIGN) - bytes])
}

// -- what is in the download ---------------------------------------------------

struct Checkpoint {
    files: Vec<File>,
    tensors: HashMap<String, Stored>,
}

#[derive(Clone)]
struct Stored {
    file: usize,
    at: u64,
    shape: Vec<usize>,
}

impl Stored {
    fn weights(&self) -> usize {
        self.shape.iter().product()
    }
}

impl Checkpoint {
    fn open(snapshot: &Path) -> io::Result<Self> {
        let mut checkpoint = Self { files: Vec::new(), tensors: HashMap::new() };
        for name in shards(snapshot)? {
            checkpoint.add(File::open(snapshot.join(name))?)?;
        }
        Ok(checkpoint)
    }

    /// A safetensors file: how long its JSON is, the JSON, then the numbers.
    fn add(&mut self, mut file: File) -> io::Result<()> {
        let mut length = [0; 8];
        file.read_exact(&mut length)?;
        let length = u64::from_le_bytes(length);
        if length > LONGEST_HEADER {
            return Err(damaged("its header is too long"));
        }
        let mut about = vec![0; length as usize];
        file.read_exact(&mut about)?;
        let about: Value = serde_json::from_slice(&about)?;
        let end = file.seek(SeekFrom::End(0))?;
        for (name, tensor) in about.as_object().into_iter().flatten().filter(|(name, _)| *name != "__metadata__") {
            let numbers = |list: &Value| -> Option<Vec<u64>> { list.as_array()?.iter().map(Value::as_u64).collect() };
            let shape: Option<Vec<usize>> =
                numbers(&tensor["shape"]).map(|shape| shape.into_iter().map(|side| side as usize).collect());
            let place = numbers(&tensor["data_offsets"]);
            let (Some(shape), Some([from, to])) = (shape, place.as_deref()) else {
                return Err(damaged(&format!("{name} has no place")));
            };
            let bytes = shape.iter().try_fold(2, |bytes: usize, side| bytes.checked_mul(*side));
            let is_whole = bytes.is_some_and(|bytes| to.checked_sub(*from) == Some(bytes as u64))
                && to.checked_add(8 + length).is_some_and(|to| to <= end);
            let stored = Stored { file: self.files.len(), at: from.saturating_add(8 + length), shape };
            if tensor["dtype"] != "BF16" || !is_whole {
                return Err(damaged(&format!("{name} isn't as expected")));
            }
            self.tensors.insert(name.clone(), stored);
        }
        self.files.push(file);
        Ok(())
    }

    fn find(&self, name: &str) -> io::Result<Stored> {
        self.tensors.get(name).cloned().ok_or_else(|| damaged(&format!("{name} isn't in it")))
    }

    fn read(&self, stored: &Stored, from: usize, weights: usize) -> io::Result<Vec<u16>> {
        let mut numbers = vec![0_u16; weights];
        // SAFETY: any two bytes are a number, and a PC has the lower one first, as the file does.
        let bytes = unsafe { std::slice::from_raw_parts_mut(numbers.as_mut_ptr().cast::<u8>(), 2 * weights) };
        let (mut done, at) = (0, stored.at + 2 * from as u64);
        while done < bytes.len() {
            match self.files[stored.file].seek_read(&mut bytes[done..], at + done as u64)? {
                0 => return Err(io::ErrorKind::UnexpectedEof.into()),
                read => done += read,
            }
        }
        Ok(numbers)
    }

    fn whole(&self, name: &str) -> io::Result<(Vec<u16>, Vec<usize>)> {
        let stored = self.find(name)?;
        Ok((self.read(&stored, 0, stored.weights())?, stored.shape))
    }
}

/// The files with the weights: one, or those an index names.
fn shards(snapshot: &Path) -> io::Result<Vec<String>> {
    let index = snapshot.join("model.safetensors.index.json");
    if !index.is_file() {
        return Ok(vec!["model.safetensors".to_owned()]);
    }
    let index: Value = serde_json::from_slice(&fs::read(index)?)?;
    let named = index["weight_map"].as_object().into_iter().flat_map(|map| map.values());
    let mut names: Vec<String> = named.filter_map(|name| name.as_str().map(str::to_owned)).collect();
    names.sort_unstable();
    names.dedup();
    Ok(names)
}

fn damaged(why: &str) -> io::Error {
    log::warn!("The model's files can't be used: {why}");
    io::Error::new(
        io::ErrorKind::InvalidData,
        "The model's files are damaged. Delete the model, then download it again.",
    )
}

// -- what the engine wants -----------------------------------------------------

struct Entry {
    name: String,
    content: Content,
}

enum Content {
    /// Weights as they are in the download, one tensor after the other.
    Plain(Vec<Stored>),
    /// The same in 8 bits.
    Small(Vec<Stored>),
    /// Weights in another order.
    Moved(Vec<u16>),
    MovedSmall(Vec<u16>),
    /// For the processor.
    Host(Vec<u8>),
}

impl Content {
    fn bytes(&self) -> usize {
        let stored = |parts: &[Stored]| parts.iter().map(Stored::weights).sum::<usize>();
        match self {
            Self::Plain(parts) => 2 * stored(parts),
            Self::Small(parts) => small_bytes(stored(parts)),
            Self::Moved(weights) => 2 * weights.len(),
            Self::MovedSmall(weights) => small_bytes(weights.len()),
            Self::Host(bytes) => bytes.len(),
        }
    }

    fn write(&self, checkpoint: &Checkpoint, out: &mut impl Write) -> io::Result<()> {
        match self {
            Self::Plain(parts) => {
                for part in parts {
                    out.write_all(bytes_of(&checkpoint.read(part, 0, part.weights())?))?;
                }
                Ok(())
            }
            Self::Small(parts) => {
                let mut scales = Vec::new();
                for part in parts {
                    for from in (0..part.weights()).step_by(BLOCK) {
                        let weights = checkpoint.read(part, from, BLOCK.min(part.weights() - from))?;
                        scales.extend(write_small(&weights, out)?);
                    }
                }
                write_scales(&scales, out)
            }
            Self::Moved(weights) => out.write_all(bytes_of(weights)),
            Self::MovedSmall(weights) => {
                let scales = write_small(weights, out)?;
                write_scales(&scales, out)
            }
            Self::Host(bytes) => out.write_all(bytes),
        }
    }
}

/// A byte a weight, and from the next multiple of 256 a 16-bit scale for each group.
fn small_bytes(weights: usize) -> usize {
    weights.next_multiple_of(ALIGN) + 2 * (weights / GROUP)
}

fn write_small(weights: &[u16], out: &mut impl Write) -> io::Result<Vec<u16>> {
    let mut small = vec![0_i8; weights.len()];
    let mut scales = vec![0_u16; weights.len() / GROUP];
    let threads = std::thread::available_parallelism().map_or(1, |cores| cores.get().min(MOST_THREADS));
    let groups = scales.len().div_ceil(threads).max(1);
    std::thread::scope(|scope| {
        let parts = weights.chunks(groups * GROUP).zip(small.chunks_mut(groups * GROUP)).zip(scales.chunks_mut(groups));
        for ((weights, small), scales) in parts {
            scope.spawn(move || quantize(weights, small, scales));
        }
    });
    // SAFETY: `i8` and `u8` have identical size and alignment; reinterpreting bytes for file output is lossless.
    let bytes = unsafe { std::slice::from_raw_parts(small.as_ptr().cast::<u8>(), small.len()) };
    out.write_all(bytes)?;
    Ok(scales)
}

fn write_scales(scales: &[u16], out: &mut impl Write) -> io::Result<()> {
    fill(out, scales.len() * GROUP)?;
    out.write_all(bytes_of(scales))
}

fn quantize(weights: &[u16], small: &mut [i8], scales: &mut [u16]) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if std::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 availability was just checked.
        unsafe { quantize_avx2(weights, small, scales) };
        return;
    }
    quantize_scalar(weights, small, scales);
}

fn quantize_scalar(weights: &[u16], small: &mut [i8], scales: &mut [u16]) {
    let groups = weights.as_chunks::<GROUP>().0.iter().zip(small.as_chunks_mut::<GROUP>().0).zip(scales);
    for ((weights, small), scale) in groups {
        let weights = weights.map(|bits| f32::from_bits(u32::from(bits) << 16));
        let largest = weights.iter().fold(0.0_f32, |largest, weight| largest.max(weight.abs()));
        *scale = if largest > 0.0 { to_half(largest / 127.0) } else { 0 };
        if *scale == 0 {
            *scale = to_half(1.0);
        }
        let times = 1.0 / from_half(*scale);
        *small = weights.map(|weight| (weight * times).round_ties_even().clamp(-127.0, 127.0) as i8);
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn quantize_avx2(weights: &[u16], small: &mut [i8], scales: &mut [u16]) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    assert_eq!(weights.len(), small.len());
    let group_count = (weights.len() / GROUP).min(scales.len());
    let sign_mask = _mm256_set1_ps(-0.0_f32);
    let lo_clamp = _mm256_set1_ps(-127.0_f32);
    let hi_clamp = _mm256_set1_ps(127.0_f32);
    let zero_f = _mm256_setzero_ps();

    for (g, scale_slot) in scales.iter_mut().enumerate().take(group_count) {
        let base = g * GROUP;
        // Load 32 bf16 values as 4 x 8 f32 vectors.
        // SAFETY: `base + 32 <= weights.len() == small.len()` because `g < group_count`.
        let (v0, v1, v2, v3) = unsafe {
            let p = weights.as_ptr().add(base);
            let u0 = _mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(p.cast())), 16);
            let u1 = _mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(p.add(8).cast())), 16);
            let u2 = _mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(p.add(16).cast())), 16);
            let u3 = _mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(p.add(24).cast())), 16);
            (_mm256_castsi256_ps(u0), _mm256_castsi256_ps(u1), _mm256_castsi256_ps(u2), _mm256_castsi256_ps(u3))
        };

        // NaN-safe max: keep running max in the second operand so `_mm256_max_ps` ignores NaN lanes (matches `f32::max`).
        let mut m = _mm256_max_ps(_mm256_andnot_ps(sign_mask, v0), zero_f);
        m = _mm256_max_ps(_mm256_andnot_ps(sign_mask, v1), m);
        m = _mm256_max_ps(_mm256_andnot_ps(sign_mask, v2), m);
        m = _mm256_max_ps(_mm256_andnot_ps(sign_mask, v3), m);

        let hi128 = _mm256_extractf128_ps(m, 1);
        let lo128 = _mm256_castps256_ps128(m);
        let m128 = _mm_max_ps(hi128, lo128);
        let shuf1 = _mm_movehl_ps(m128, m128);
        let m64 = _mm_max_ps(shuf1, m128);
        let shuf2 = _mm_shuffle_ps(m64, m64, 1);
        let largest = _mm_cvtss_f32(_mm_max_ss(shuf2, m64));

        let mut sc = if largest > 0.0 { to_half(largest / 127.0) } else { 0 };
        if sc == 0 {
            sc = to_half(1.0);
        }
        *scale_slot = sc;
        let times = _mm256_set1_ps(1.0_f32 / from_half(sc));

        // Round ties to even, clamp to [-127, 127] (keeping NaN -> 0 as in Rust `f32 as i8`), pack to 32 x i8.
        let quant8 = |v: __m256| -> __m256i {
            let scaled = _mm256_mul_ps(v, times);
            let ord = _mm256_cmp_ps(scaled, scaled, _CMP_ORD_Q);
            let clean = _mm256_and_ps(scaled, ord);
            let rounded = _mm256_round_ps(clean, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            let clamped = _mm256_min_ps(_mm256_max_ps(rounded, lo_clamp), hi_clamp);
            _mm256_cvtps_epi32(clamped)
        };
        let i0 = quant8(v0);
        let i1 = quant8(v1);
        let i2 = quant8(v2);
        let i3 = quant8(v3);

        // Pack 4x8 i32 -> 2x16 i16 -> 32 i8, fixing cross-lane permutes from `_mm256_packs_*`.
        let p01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i0, i1), 0xD8);
        let p23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i2, i3), 0xD8);
        let packed = _mm256_permute4x64_epi64(_mm256_packs_epi16(p01, p23), 0xD8);
        // SAFETY: `base + 32 <= small.len()`.
        unsafe {
            _mm256_storeu_si256(small.as_mut_ptr().add(base).cast(), packed);
        }
    }
}

/// `value`, which isn't negative, as a 16-bit float: the nearest one, and between two the even one.
fn to_half(value: f32) -> u16 {
    let exponent = (value.to_bits() >> 23) as i32 - 127;
    if exponent > 15 {
        return 0x7c00;
    }
    if exponent < -25 {
        return 0;
    }
    let fraction = (value.to_bits() & 0x007f_ffff) | 0x0080_0000;
    // The fraction's own first bit adds one to the exponent of a normal number.
    let (shift, above) = if exponent < -14 { (-1 - exponent, 0) } else { (13, (exponent + 14) << 10) };
    let (kept, rest, middle) = (fraction >> shift, fraction & ((1 << shift) - 1), 1 << (shift - 1));
    let is_up = rest > middle || (rest == middle && kept & 1 == 1);
    (above as u32 + kept + u32::from(is_up)) as u16
}

fn from_half(bits: u16) -> f32 {
    let (exponent, fraction) = (u32::from(bits >> 10) & 0x1f, f32::from(bits & 0x3ff));
    if exponent == 0 {
        fraction * f32::from_bits(103 << 23)
    } else {
        (1024.0 + fraction) * f32::from_bits((exponent + 102) << 23)
    }
}

fn bytes_of(numbers: &[u16]) -> &[u8] {
    // SAFETY: a number is two bytes, and a PC has the lower one first, as the file wants it.
    unsafe { std::slice::from_raw_parts(numbers.as_ptr().cast(), 2 * numbers.len()) }
}

struct Entries<'a> {
    checkpoint: &'a Checkpoint,
    made: Vec<Entry>,
}

impl Entries<'_> {
    fn push(&mut self, name: String, content: Content) {
        self.made.push(Entry { name, content });
    }

    fn plain(&mut self, name: &str, parts: &[&str]) -> io::Result<()> {
        let parts = parts.iter().map(|part| self.checkpoint.find(part)).collect::<io::Result<_>>()?;
        self.push(name.to_owned(), Content::Plain(parts));
        Ok(())
    }

    fn small(&mut self, name: &str, parts: &[&str]) -> io::Result<()> {
        let parts = parts.iter().map(|part| self.checkpoint.find(part)).collect::<io::Result<Vec<_>>>()?;
        let row = parts.first().map_or(0, |part| part.shape.iter().skip(1).product());
        let fits = |part: &Stored| part.shape.iter().skip(1).product::<usize>() == row;
        if row == 0 || !row.is_multiple_of(GROUP) || !parts.iter().all(fits) {
            return Err(damaged(&format!("{name} doesn't fit together")));
        }
        self.push(format!("{name}.q8"), Content::Small(parts));
        Ok(())
    }
}

fn entries(checkpoint: &Checkpoint, snapshot: &Path) -> io::Result<Vec<Entry>> {
    let mut entries = Entries { checkpoint, made: Vec::new() };
    encoder(&mut entries)?;
    decoder(&mut entries)?;
    let mut entries = entries.made;
    let (offsets, bytes) = vocabulary(snapshot)?;
    let (prefix, suffix) = prompt(snapshot)?;
    let host =
        [("vocab.offsets", offsets), ("vocab.bytes", bytes), ("prompt.prefix", prefix), ("prompt.suffix", suffix)];
    entries.extend(host.map(|(name, bytes)| Entry { name: name.to_owned(), content: Content::Host(bytes) }));
    Ok(entries)
}

fn encoder(entries: &mut Entries) -> io::Result<()> {
    let tower = |rest: &str| format!("model.audio_tower.{rest}");
    entries.plain("enc.conv1.w", &[&tower("conv2d1.weight")])?;
    entries.plain("enc.conv1.b", &[&tower("conv2d1.bias")])?;
    for number in [2, 3] {
        let (weights, shape) = entries.checkpoint.whole(&tower(&format!("conv2d{number}.weight")))?;
        let moved = channels_last(&weights, &shape).ok_or_else(|| damaged("a convolution has no four sides"))?;
        entries.push(format!("enc.conv{number}.w"), Content::Moved(moved));
        entries.plain(&format!("enc.conv{number}.b"), &[&tower(&format!("conv2d{number}.bias"))])?;
    }
    let (weights, _) = entries.checkpoint.whole(&tower("conv_out.weight"))?;
    let row = weights.len() / ENCODER_WIDTH;
    if row * ENCODER_WIDTH != weights.len() || row == 0 || !row.is_multiple_of(CHANNELS) || !row.is_multiple_of(GROUP) {
        return Err(damaged("conv_out has another size"));
    }
    // The engine has the channels side by side, the download the frequencies.
    let moved = weights.chunks(row).flat_map(|row| turned(row, CHANNELS)).collect();
    entries.push("enc.conv_out.w.q8".to_owned(), Content::MovedSmall(moved));
    entries.plain("enc.ln_post.w", &[&tower("ln_post.weight")])?;
    entries.plain("enc.ln_post.b", &[&tower("ln_post.bias")])?;
    for layer in 0..ENCODER_LAYERS {
        let of = |rest: &str| tower(&format!("layers.{layer}.{rest}"));
        let own = |rest: &str| format!("enc.{layer}.{rest}");
        let three = |kind: &str| ["q", "k", "v"].map(|one| of(&format!("self_attn.{one}_proj.{kind}")));
        entries.plain(&own("ln1.w"), &[&of("self_attn_layer_norm.weight")])?;
        entries.plain(&own("ln1.b"), &[&of("self_attn_layer_norm.bias")])?;
        entries.small(&own("qkv.w"), &three("weight").each_ref().map(String::as_str))?;
        entries.plain(&own("qkv.b"), &three("bias").each_ref().map(String::as_str))?;
        entries.small(&own("out.w"), &[&of("self_attn.out_proj.weight")])?;
        entries.plain(&own("out.b"), &[&of("self_attn.out_proj.bias")])?;
        entries.plain(&own("ln2.w"), &[&of("final_layer_norm.weight")])?;
        entries.plain(&own("ln2.b"), &[&of("final_layer_norm.bias")])?;
        for part in ["fc1", "fc2"] {
            entries.small(&own(&format!("{part}.w")), &[&of(&format!("{part}.weight"))])?;
            entries.plain(&own(&format!("{part}.b")), &[&of(&format!("{part}.bias"))])?;
        }
    }
    for number in [1, 2] {
        let of = |kind: &str| format!("model.multi_modal_projector.linear_{number}.{kind}");
        entries.small(&format!("proj.{number}.w"), &[&of("weight")])?;
        entries.plain(&format!("proj.{number}.b"), &[&of("bias")])?;
    }
    Ok(())
}

fn decoder(entries: &mut Entries) -> io::Result<()> {
    let model = |rest: &str| format!("model.language_model.{rest}");
    entries.small("dec.embed", &[&model("embed_tokens.weight")])?;
    entries.plain("dec.norm", &[&model("norm.weight")])?;
    for layer in 0..DECODER_LAYERS {
        let of = |rest: &str| model(&format!("layers.{layer}.{rest}.weight"));
        let own = |rest: &str| format!("dec.{layer}.{rest}");
        entries.plain(&own("ln1"), &[&of("input_layernorm")])?;
        entries.plain(&own("qnorm"), &[&of("self_attn.q_norm")])?;
        entries.plain(&own("knorm"), &[&of("self_attn.k_norm")])?;
        entries.plain(&own("ln2"), &[&of("post_attention_layernorm")])?;
        let three = ["q", "k", "v"].map(|one| of(&format!("self_attn.{one}_proj")));
        entries.small(&own("qkv"), &three.each_ref().map(String::as_str))?;
        entries.small(&own("o"), &[&of("self_attn.o_proj")])?;
        entries.small(&own("gateup"), &[&of("mlp.gate_proj"), &of("mlp.up_proj")])?;
        entries.small(&own("down"), &[&of("mlp.down_proj")])?;
    }
    Ok(())
}

/// Rows of `[outputs][inputs][high][wide]` as `[outputs][high][wide][inputs]`.
fn channels_last(weights: &[u16], shape: &[usize]) -> Option<Vec<u16>> {
    let [_, inputs, high, wide] = shape else { return None };
    let output = inputs * high * wide;
    (output > 0).then(|| weights.chunks(output).flat_map(|one| turned(one, *inputs)).collect())
}

/// A table of `rows` with its rows as columns.
fn turned(table: &[u16], rows: usize) -> Vec<u16> {
    let columns = table.len() / rows;
    (0..columns).flat_map(|column| (0..rows).map(move |row| table[row * columns + column])).collect()
}

// -- the tokens ----------------------------------------------------------------

/// Where the bytes of each token start, and the bytes. A special token has none.
fn vocabulary(snapshot: &Path) -> io::Result<(Vec<u8>, Vec<u8>)> {
    let tokenizer: Value = serde_json::from_slice(&fs::read(snapshot.join("tokenizer.json"))?)?;
    let (Some(known), Some(added)) = (tokenizer["model"]["vocab"].as_object(), tokenizer["added_tokens"].as_array())
    else {
        return Err(damaged("the tokenizer has no words"));
    };
    let letters = letters();
    let mut pieces: Vec<Vec<u8>> = vec![Vec::new(); VOCABULARY];
    for (text, id) in known {
        let bytes: Option<Vec<u8>> = text.chars().map(|letter| letters.get(&letter).copied()).collect();
        let (Some(bytes), Some(id)) = (bytes, id.as_u64()) else { return Err(damaged("a word has other letters")) };
        if let Some(piece) = pieces.get_mut(id as usize) {
            *piece = bytes;
        }
    }
    for token in added {
        let text = if token["special"] == true { "" } else { token["content"].as_str().unwrap_or_default() };
        if let Some(piece) = token["id"].as_u64().and_then(|id| pieces.get_mut(id as usize)) {
            *piece = text.as_bytes().to_vec();
        }
    }
    let mut offsets = Vec::with_capacity(4 * (VOCABULARY + 1));
    let mut bytes: Vec<u8> = Vec::new();
    for piece in pieces {
        offsets.extend((bytes.len() as u32).to_le_bytes());
        bytes.extend(piece);
    }
    offsets.extend((bytes.len() as u32).to_le_bytes());
    Ok((offsets, bytes))
}

/// The byte each letter in the tokenizer's words stands for. A byte that can't be shown has a letter from 256 on.
fn letters() -> HashMap<char, u8> {
    let is_shown = |byte: &u8| matches!(byte, b'!'..=b'~' | 0xA1..=0xAC | 0xAE..=0xFF);
    let shown = (0..=u8::MAX).filter(is_shown).map(|byte| (char::from(byte), byte));
    let hidden = (0..=u8::MAX).filter(|byte| !is_shown(byte)).zip(256_u32..);
    shown.chain(hidden.filter_map(|(byte, letter)| Some((char::from_u32(letter)?, byte)))).collect()
}

/// The tokens before and after the sound of an English dictation without names.
fn prompt(snapshot: &Path) -> io::Result<(Vec<u8>, Vec<u8>)> {
    let tokenizer = Tokenizer::from_file(snapshot.join("tokenizer.json")).map_err(io::Error::other)?;
    let tokens = |text: &str| -> io::Result<Vec<u8>> {
        let encoded = tokenizer.encode_fast(text, false).map_err(io::Error::other)?;
        Ok(encoded.get_ids().iter().flat_map(|id| id.to_le_bytes()).collect())
    };
    let (prefix, suffix) = prompt_text(None, Some("en"));
    Ok((tokens(&prefix)?, tokens(&suffix)?))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_scale_is_the_nearest_16_bit_float() {
        // As numpy rounds them.
        let known: [(f32, u16); 9] = [
            (0.0, 0),
            (1.0, 0x3c00),
            (0.1, 0x2e66),
            (65504.0, 0x7bff),
            (1e9, 0x7c00),
            (5.960_464_5e-8, 1),
            (2.980_232_2e-8, 0),
            (6.097_555e-5, 0x03ff),
            (1.000_488_3, 0x3c00),
        ];
        for (value, bits) in known {
            assert_eq!(to_half(value), bits, "{value}");
        }
        assert_eq!(to_half(1.001_464_8), 0x3c02);
        for bits in 0..0x7c00 {
            assert_eq!(to_half(from_half(bits)), bits);
        }
    }

    #[test]
    fn a_group_of_weights_is_scaled_to_its_largest_and_one_of_zeros_stays_zero() {
        let mut weights = [0_u16; 2 * GROUP];
        weights[0] = (1.0_f32.to_bits() >> 16) as u16;
        weights[1] = ((-0.5_f32).to_bits() >> 16) as u16;
        let (mut small, mut scales) = ([9_i8; 2 * GROUP], [0_u16; 2]);
        quantize(&weights, &mut small, &mut scales);
        assert_eq!((small[0], small[1], small[2], small[GROUP]), (127, -64, 0, 0));
        assert_eq!(scales, [to_half(1.0 / 127.0), 0x3c00]);
    }

    #[test]
    fn from_half_bit_math_matches_power_of_two_formula() {
        for bits in 0..=0x7fff_u16 {
            let (exponent, fraction) = (i32::from(bits >> 10), f32::from(bits & 0x3ff));
            let expected = if exponent == 0 {
                fraction * 2_f32.powi(-24)
            } else {
                (1024.0 + fraction) * 2_f32.powi(exponent - 25)
            };
            assert_eq!(from_half(bits).to_bits(), expected.to_bits(), "bits={bits:#06x}");
        }
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[test]
    fn quantize_avx2_matches_scalar_bit_for_bit() {
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        let bf16 = |v: f32| (v.to_bits() >> 16) as u16;
        let mut weights = Vec::with_capacity(8 * GROUP);
        // Group 0: all zeros
        weights.extend([0u16; GROUP]);
        // Group 1: ties to even (+0.5, +1.5, +2.5, -0.5, -1.5, -2.5) and extremes
        let mut g1 = [0u16; GROUP];
        let specials = [
            0.0_f32, -0.0, 0.5, 1.5, 2.5, 3.5, -0.5, -1.5, -2.5, -3.5, 127.0, -127.0, 126.5, -126.5, 0.001, -0.001,
            1e-6, -1e-6, 1e-20, -1e-20, 64.0, -64.0, 32.5, -32.5, 1.0, -1.0, 0.25, -0.25, 0.75, -0.75, 100.0, -100.0,
        ];
        for (slot, val) in g1.iter_mut().zip(specials) {
            *slot = bf16(val);
        }
        weights.extend(g1);
        // Group 2: NaNs mixed with finite values
        let mut g2 = [bf16(0.25); GROUP];
        g2[0] = 0x7fc0; // quiet NaN
        g2[7] = 0xffc0; // negative quiet NaN
        g2[15] = bf16(2.0);
        g2[31] = bf16(-1.0);
        weights.extend(g2);
        // Group 3: all NaNs
        weights.extend([0x7fc0u16; GROUP]);
        // Group 4: Infinities mixed with finite values
        let mut g4 = [bf16(1.0); GROUP];
        g4[3] = 0x7f80; // +Inf
        g4[19] = 0xff80; // -Inf
        weights.extend(g4);
        // Groups 5..8: pseudo-random normal + subnormal patterns
        let mut seed = 0x1234_5678_u32;
        for _ in 0..(3 * GROUP) {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            let bits = (seed >> 16) as u16;
            weights.push(bits);
        }

        let n_groups = weights.len() / GROUP;
        let (mut s_small, mut s_scales) = (vec![0i8; weights.len()], vec![0u16; n_groups]);
        let (mut a_small, mut a_scales) = (vec![0i8; weights.len()], vec![0u16; n_groups]);
        quantize_scalar(&weights, &mut s_small, &mut s_scales);
        // SAFETY: AVX2 availability checked above.
        unsafe { quantize_avx2(&weights, &mut a_small, &mut a_scales) };
        assert_eq!(a_scales, s_scales);
        assert_eq!(a_small, s_small);
    }

    #[test]
    fn a_packed_file_that_is_cut_off_is_made_again() {
        let snapshot = std::env::temp_dir().join(format!("skryb-pack-{}", std::process::id()));
        let packed = Qwen::packed_model(&snapshot);
        fs::create_dir_all(packed.parent().unwrap()).unwrap();
        let mut whole =
            header(&[300, 5].map(|size| Entry { name: "it".into(), content: Content::Host(vec![7; size]) }));
        whole.resize(HEADER + 512 + 256, 7);
        let is_needed_with = |bytes: &[u8]| {
            fs::write(&packed, bytes).unwrap();
            is_needed(&snapshot)
        };
        let needed = [&whole[..], &whole[..whole.len() - 1], &whole[..HEADER], b"QASR0002"].map(is_needed_with);
        fs::remove_dir_all(&snapshot).unwrap();
        assert_eq!(needed, [false, true, true, true]);
    }

    #[test]
    fn channels_move_to_the_end() {
        // One output, two inputs of two by two.
        assert_eq!(channels_last(&[0, 1, 2, 3, 10, 11, 12, 13], &[1, 2, 2, 2]).unwrap(), [0, 10, 1, 11, 2, 12, 3, 13]);
        assert_eq!(channels_last(&[0], &[1]), None);
    }

    #[test]
    fn every_byte_has_a_letter_and_a_space_has_the_one_of_gpt_2() {
        let letters = letters();
        assert_eq!(letters.len(), 256);
        assert_eq!((letters[&'Ġ'], letters[&'Ċ'], letters[&'a'], letters[&'é']), (b' ', b'\n', b'a', 0xE9));
    }

    /// `SKRYB_SNAPSHOT` is a downloaded Qwen3-ASR that the Python Skryb has packed, `SKRYB_PACK_TO` an empty folder.
    #[test]
    #[ignore = "needs a downloaded model and 2.2 GB of disk"]
    fn the_packed_file_is_the_one_the_python_skryb_writes() {
        let snapshot = std::path::PathBuf::from(std::env::var_os("SKRYB_SNAPSHOT").unwrap());
        let ours = std::path::PathBuf::from(std::env::var_os("SKRYB_PACK_TO").unwrap()).join("ours.bin");
        let started = std::time::Instant::now();
        write(&snapshot, &ours, &|| false).unwrap();
        println!("packed in {:?}", started.elapsed());
        let (mut ours, mut theirs) = (File::open(ours).unwrap(), File::open(Qwen::packed_model(&snapshot)).unwrap());
        assert_eq!(ours.metadata().unwrap().len(), PACKED_BYTES);
        assert_eq!(theirs.metadata().unwrap().len(), PACKED_BYTES);
        let (mut left, mut right) = (vec![0; 16 << 20], vec![0; 16 << 20]);
        let mut at = 0;
        while at < PACKED_BYTES {
            let length = left.len().min((PACKED_BYTES - at) as usize);
            ours.read_exact(&mut left[..length]).unwrap();
            theirs.read_exact(&mut right[..length]).unwrap();
            let differs = left[..length].iter().zip(&right[..length]).position(|(ours, theirs)| ours != theirs);
            assert_eq!(differs.map(|place| at + place as u64), None);
            at += length as u64;
        }
    }
}
