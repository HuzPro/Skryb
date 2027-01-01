//! Recordings as files: written as FLAC, read back from that or from the WAV files of before, and copied out as WAV.

use std::fs::{self, File};
use std::io;
use std::path::Path;

const BLOCK: usize = 4096;
const MOST_PARTITIONS: u32 = 6;
const HIGHEST_RICE: u32 = 14;

/// One channel of sound; full volume is 1.
#[derive(Clone, Copy, Debug)]
pub struct Sound<'a> {
    pub samples: &'a [f32],
    pub rate: u32,
}

impl Sound<'_> {
    pub fn seconds(self) -> f64 {
        self.samples.len() as f64 / f64::from(self.rate)
    }

    pub(crate) fn peak(self) -> f32 {
        self.samples.iter().fold(0.0, |peak, sample| peak.max(sample.abs()))
    }
}

/// The 16-bit samples, channel after channel for each moment, of a file.
struct Pcm {
    samples: Vec<i16>,
    channels: u16,
    rate: u32,
}

pub(crate) fn as_pcm(sample: f32) -> i16 {
    (sample * 32768.0) as i16
}

pub(crate) fn save_flac(path: &Path, sound: Sound) -> io::Result<()> {
    let pcm: Vec<i16> = sound.samples.iter().map(|sample| as_pcm(*sample)).collect();
    fs::write(path, flac(&pcm, sound.rate))
}

/// A recording as one channel, with its sample rate.
pub fn load(path: &Path) -> io::Result<(Vec<f32>, u32)> {
    let pcm = read(path)?;
    let scale = 32768.0 * f32::from(pcm.channels);
    let mono = pcm.samples.chunks_exact(usize::from(pcm.channels));
    Ok((mono.map(|frame| frame.iter().map(|sample| f32::from(*sample)).sum::<f32>() / scale).collect(), pcm.rate))
}

/// Write a recording as a WAV file, sample for sample.
pub(crate) fn copy_as_wav(recording: &Path, destination: &Path) -> io::Result<()> {
    let pcm = read(recording)?;
    let frame = pcm.channels * 2;
    let size = u32::try_from(pcm.samples.len() * 2).map_err(io::Error::other)?;
    let mut wav = Vec::with_capacity(44 + pcm.samples.len() * 2);
    wav.extend(b"RIFF");
    wav.extend((size.saturating_add(36)).to_le_bytes());
    wav.extend(b"WAVEfmt ");
    wav.extend(16u32.to_le_bytes());
    wav.extend(1u16.to_le_bytes());
    wav.extend(pcm.channels.to_le_bytes());
    wav.extend(pcm.rate.to_le_bytes());
    wav.extend((pcm.rate * u32::from(frame)).to_le_bytes());
    wav.extend(frame.to_le_bytes());
    wav.extend(16u16.to_le_bytes());
    wav.extend(b"data");
    wav.extend(size.to_le_bytes());
    wav.extend(pcm.samples.iter().flat_map(|sample| sample.to_le_bytes()));
    fs::write(destination, wav)
}

fn read(path: &Path) -> io::Result<Pcm> {
    if path.extension().is_some_and(|ending| ending == "flac") {
        read_flac(path)
    } else {
        wav_samples(&fs::read(path)?).ok_or_else(|| damaged("only 16-bit recordings can be read"))
    }
}

fn damaged(why: impl Into<Box<dyn std::error::Error + Send + Sync>>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, why)
}

fn read_flac(path: &Path) -> io::Result<Pcm> {
    let as_io = |error| match error {
        claxon::Error::IoError(error) => error,
        error => damaged(error),
    };
    let mut reader = claxon::FlacReader::new(File::open(path)?).map_err(as_io)?;
    let info = reader.streaminfo();
    if info.bits_per_sample != 16 {
        return Err(damaged("only 16-bit recordings can be read"));
    }
    let mut samples = Vec::new();
    for sample in reader.samples() {
        match sample {
            Ok(s) => samples.push(s as i16),
            Err(err) if !samples.is_empty() => {
                log::warn!("FLAC recording ended with a damaged frame; keeping decoded samples: {err}");
                break;
            }
            Err(err) => return Err(as_io(err)),
        }
    }
    Ok(Pcm { samples, channels: info.channels as u16, rate: info.sample_rate })
}

fn wav_samples(file: &[u8]) -> Option<Pcm> {
    const PCM: u16 = 1;
    const EXTENSIBLE: u16 = 0xFFFE;
    let number = |bytes: &[u8]| bytes.iter().rev().fold(0u32, |all, byte| all << 8 | u32::from(*byte));
    let mut rest = file.strip_prefix(b"RIFF")?.get(4..)?.strip_prefix(b"WAVE")?;
    let mut format = None;
    loop {
        let (name, size) = (rest.get(..4)?, number(rest.get(4..8)?) as usize);
        let body = &rest[8..];
        let body = &body[..size.min(body.len())];
        if name == b"fmt " {
            let kind = number(body.get(..2)?) as u16;
            let channels = number(body.get(2..4)?) as u16;
            if !matches!(kind, PCM | EXTENSIBLE) || number(body.get(14..16)?) != 16 || channels == 0 {
                return None;
            }
            format = Some((channels, number(body.get(4..8)?)));
        } else if name == b"data" {
            let (channels, rate) = format?;
            let samples = body.chunks_exact(2).map(|pair| i16::from_le_bytes([pair[0], pair[1]])).collect();
            return Some(Pcm { samples, channels, rate });
        }
        rest = rest.get(8 + size + size % 2..)?;
    }
}

/// One channel as a FLAC file.
fn flac(samples: &[i16], rate: u32) -> Vec<u8> {
    let mut file = Bits { bytes: Vec::with_capacity(samples.len() + 64), spare: 0 };
    file.bytes.extend(b"fLaC\x80\x00\x00\x22");
    file.put(BLOCK as u64, 16);
    file.put(BLOCK as u64, 16);
    file.put(0, 48); // frame sizes, not known
    file.put(u64::from(rate), 20);
    file.put(0, 3); // one channel
    file.put(15, 5); // 16 bits
    file.put(samples.len() as u64, 36);
    file.bytes.extend([0; 16]); // no checksum of the whole
    for (number, block) in samples.chunks(BLOCK).enumerate() {
        let start = file.bytes.len();
        let is_full = block.len() == BLOCK;
        file.bytes.extend([0xFF, 0xF8, if is_full { 0xC0 } else { 0x70 }, 0x08]);
        file.put_number(number as u64);
        if !is_full {
            file.put(block.len() as u64 - 1, 16);
        }
        let check = crc(&file.bytes[start..], 0x07, 8);
        file.put(u64::from(check), 8);
        file.put_block(block);
        file.spare = 0;
        let check = crc(&file.bytes[start..], 0x8005, 16);
        file.put(u64::from(check), 16);
    }
    file.bytes
}

struct Bits {
    bytes: Vec<u8>,
    /// How many low bits of the last byte are still free.
    spare: u32,
}

impl Bits {
    fn put(&mut self, value: u64, mut width: u32) {
        while width > 0 {
            if self.spare == 0 {
                self.bytes.push(0);
                self.spare = 8;
            }
            let taken = width.min(self.spare);
            let part = value.checked_shr(width - taken).unwrap_or(0) & ((1 << taken) - 1);
            if let Some(last) = self.bytes.last_mut() {
                *last |= (part << (self.spare - taken)) as u8;
            }
            self.spare -= taken;
            width -= taken;
        }
    }

    /// A number in as many bytes as it needs, the way UTF-8 does it.
    fn put_number(&mut self, number: u64) {
        let more = match number {
            0..0x80 => return self.put(number, 8),
            0x80..0x800 => 1,
            0x800..0x1_0000 => 2,
            0x1_0000..0x20_0000 => 3,
            0x20_0000..0x400_0000 => 4,
            _ => 5,
        };
        self.put((0xFF << (7 - more)) & 0xFF | number >> (6 * more), 8);
        for at in (0..more).rev() {
            self.put(0x80 | number >> (6 * at) & 0x3F, 8);
        }
    }

    fn put_block(&mut self, block: &[i16]) {
        if block.iter().all(|sample| *sample == block[0]) {
            self.put(0, 8);
            self.put(block[0] as u16 as u64, 16);
            return;
        }
        let (order, left) = predicted(block);
        let parts = Partitions::best(&left[order..], order, block.len());
        if parts.bits + 16 * order as u64 >= 16 * block.len() as u64 {
            self.put(2, 8);
            for sample in block {
                self.put(*sample as u16 as u64, 16);
            }
            return;
        }
        self.put((8 | order as u64) << 1, 8);
        for sample in &block[..order] {
            self.put(*sample as u16 as u64, 16);
        }
        self.put(0, 2);
        self.put(u64::from(parts.order), 4);
        let length = block.len() >> parts.order;
        for (at, rice) in parts.rice.iter().enumerate() {
            self.put(u64::from(*rice), 4);
            for value in &left[(at * length).max(order)..(at + 1) * length] {
                let folded = zigzag(*value);
                self.put(0, folded >> rice);
                self.put(1 << rice | u64::from(folded) & ((1 << rice) - 1), rice + 1);
            }
        }
    }
}

/// How `block` differs from a straight continuation, for the order of that which leaves least.
fn predicted(block: &[i16]) -> (usize, Vec<i32>) {
    let mut left: Vec<i32> = block.iter().map(|sample| i32::from(*sample)).collect();
    let size =
        |order: usize, left: &[i32]| left[order..].iter().map(|value| u64::from(value.unsigned_abs())).sum::<u64>();
    let mut best = (0, left.clone());
    let mut smallest = size(0, &left);
    for order in 1..=4.min(block.len() - 1) {
        for at in (order..left.len()).rev() {
            left[at] -= left[at - 1];
        }
        let size = size(order, &left);
        if size < smallest {
            smallest = size;
            best = (order, left.clone());
        }
    }
    best
}

fn zigzag(value: i32) -> u32 {
    (value << 1 ^ value >> 31) as u32
}

/// The cheapest split of a block into equal parts, each with its own Rice parameter.
struct Partitions {
    order: u32,
    rice: Vec<u32>,
    bits: u64,
}

impl Partitions {
    fn best(left: &[i32], skipped: usize, block: usize) -> Self {
        let fits = |order: &u32| block.is_multiple_of(1 << order) && block >> order > skipped;
        let splits = (0..=MOST_PARTITIONS).take_while(fits).map(|order| {
            let length = block >> order;
            let (first, others) = left.split_at(length - skipped);
            let parts = std::iter::once(first).chain(others.chunks(length));
            let (rice, bits): (Vec<u32>, Vec<u64>) = parts.map(cheapest_rice).unzip();
            Self { order, bits: bits.iter().sum::<u64>() + 4 * bits.len() as u64, rice }
        });
        splits.min_by_key(|split| split.bits).unwrap_or(Self { order: 0, rice: vec![0], bits: u64::MAX / 2 })
    }
}

fn cheapest_rice(part: &[i32]) -> (u32, u64) {
    let cost = |rice: u32| {
        part.iter().map(|value| u64::from(zigzag(*value) >> rice)).sum::<u64>()
            + part.len() as u64 * u64::from(rice + 1)
    };
    let mean = part.iter().map(|value| u64::from(zigzag(*value))).sum::<u64>() / (part.len() as u64).max(1);
    let near = mean.max(1).ilog2().min(HIGHEST_RICE);
    let around = near.saturating_sub(1)..=(near + 1).min(HIGHEST_RICE);
    around.map(|rice| (rice, cost(rice))).min_by_key(|(_, bits)| *bits).unwrap_or((near, 0))
}

fn crc(bytes: &[u8], polynomial: u32, width: u32) -> u32 {
    let top = 1 << (width - 1);
    let mask = (1 << width) - 1;
    bytes.iter().fold(0, |crc, byte| {
        (0..8).fold(crc ^ u32::from(*byte) << (width - 8), |crc, _| {
            (if crc & top == 0 { crc << 1 } else { crc << 1 ^ polynomial }) & mask
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::files::testing::Scratch;

    fn noise(length: usize, loudness: impl Fn(usize) -> f32) -> Vec<f32> {
        let mut seed = 7u32;
        (0..length)
            .map(|at| {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let wave = (at as f32 * 0.05).sin();
                (wave * 0.7 + (seed >> 16) as f32 / 65536.0 * 0.6 - 0.3) * loudness(at)
            })
            .collect()
    }

    fn there_and_back(samples: &[f32]) -> Vec<f32> {
        let folder = Scratch::new();
        let path = folder.join("0001.flac");
        save_flac(&path, Sound { samples, rate: 16000 }).unwrap();
        let (read, rate) = load(&path).unwrap();
        assert_eq!(rate, 16000);
        read
    }

    #[test]
    fn a_recording_comes_back_sample_for_sample_whatever_its_length_and_loudness() {
        for length in [1, 2, 3, 5, 17, 4095, 4096, 4097, 8192, 100_001] {
            for loudness in [0.0, 0.0001, 0.02, 1.0, 40.0] {
                let samples = noise(length, |_| loudness);
                let kept: Vec<f32> = samples.iter().map(|sample| f32::from(as_pcm(*sample)) / 32768.0).collect();
                assert_eq!(there_and_back(&samples), kept, "{length} samples at {loudness}");
            }
        }
    }

    #[test]
    fn speech_with_pauses_takes_well_under_the_space_of_its_samples_and_long_ones_work() {
        let samples = noise(16000 * 60 * 2, |at| if at / 16000 % 3 == 0 { 0.0005 } else { 0.05 });
        let pcm: Vec<i16> = samples.iter().map(|sample| as_pcm(*sample)).collect();
        assert!(flac(&pcm, 16000).len() < samples.len() * 2 * 7 / 10);
        assert_eq!(there_and_back(&samples).len(), samples.len());
    }

    #[test]
    fn sound_past_full_volume_or_that_is_no_number_is_kept_within_what_a_file_can_hold() {
        assert_eq!(there_and_back(&[2.0, -2.0, f32::NAN, 0.5]), [32767.0 / 32768.0, -1.0, 0.0, 0.5]);
    }

    #[test]
    fn a_copy_as_wav_has_the_same_samples() {
        let folder = Scratch::new();
        let samples = noise(5000, |_| 0.4);
        save_flac(&folder.join("a.flac"), Sound { samples: &samples, rate: 16000 }).unwrap();
        copy_as_wav(&folder.join("a.flac"), &folder.join("a.wav")).unwrap();
        assert_eq!(load(&folder.join("a.wav")).unwrap(), load(&folder.join("a.flac")).unwrap());
        assert_eq!(fs::metadata(folder.join("a.wav")).unwrap().len(), 44 + 10_000);
    }

    #[test]
    fn a_wav_with_two_channels_and_other_chunks_is_read_as_their_mean() {
        let folder = Scratch::new();
        let mut wav =
            b"RIFF\0\0\0\0WAVELIST\x03\0\0\0abc\0fmt \x10\0\0\0\x01\0\x02\0\x40\x1f\0\0\0\x7d\0\0\x04\0\x10\0".to_vec();
        wav.extend(b"data\xff\xff\xff\xff");
        wav.extend([16384i16, 0, -32768, -32768].iter().flat_map(|sample| sample.to_le_bytes()));
        fs::write(folder.join("a.wav"), &wav).unwrap();
        assert_eq!(load(&folder.join("a.wav")).unwrap(), (vec![0.25, -1.0], 8000));
        fs::write(folder.join("b.wav"), &wav[..30]).unwrap();
        fs::write(folder.join("c.flac"), &wav).unwrap();
        assert!(load(&folder.join("b.wav")).is_err() && load(&folder.join("c.flac")).is_err());
    }
}
