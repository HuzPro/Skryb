//! Saved meeting playback: mixing `me.flac` and `them.flac` into a streaming 16-bit mono WAV
//! with HTTP byte-range (`200` / `206` / `416`) support.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use crate::error::{ListenError, Result};
use crate::flac::{FlacCursor, flac_info, repair_missing_length};

pub const TRACKS: [&str; 2] = ["me", "them"];
/// A 16-bit mono WAV header length; sample `i` sits at byte `44 + 2 * i`.
pub const WAV_HEADER_BYTES: u64 = 44;
/// Samples read per streaming chunk (~2 seconds at 16 kHz) so memory stays flat.
pub const CHUNK_SAMPLES: usize = 1 << 15;

/// Metadata for a saved meeting's playable FLAC tracks.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Recording {
    pub paths: Vec<PathBuf>,
    pub rate: u32,
    pub samples: u64,
}

impl Recording {
    /// Total byte length of the mixed 16-bit mono WAV stream.
    pub fn wav_size(&self) -> u64 {
        WAV_HEADER_BYTES + 2 * self.samples
    }
}

/// Parsed HTTP `Range` decision for mixed WAV audio streaming.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ByteRange {
    /// Serve the entire WAV (`200 OK`, `Accept-Ranges: bytes`).
    Full { size: u64 },
    /// Serve inclusive byte span `[first, last]` (`206 Partial Content`).
    Partial { first: u64, last: u64, content_length: u64, content_range: String },
    /// Range starts past end or is inverted (`416 Range Not Satisfiable`).
    Unsatisfiable { content_range: String },
}

impl ByteRange {
    pub fn status(&self) -> u16 {
        match self {
            Self::Full { .. } => 200,
            Self::Partial { .. } => 206,
            Self::Unsatisfiable { .. } => 416,
        }
    }
}

/// Parse an HTTP `Range` header (`bytes=a-b` or `bytes=a-`) for a response of `size` bytes.
///
/// Missing, malformed, multi-range, suffix (`bytes=-500`), or non-`bytes` headers return
/// [`ByteRange::Full`] (HTTP 200), matching `skryb/ui/meeting_handlers.py`.
pub fn parse_byte_range(header: &str, size: u64) -> ByteRange {
    let trimmed = header.trim();
    let Some(spec) = trimmed.strip_prefix("bytes=") else {
        return ByteRange::Full { size };
    };
    let Some((start_str, end_str)) = spec.split_once('-') else {
        return ByteRange::Full { size };
    };
    if start_str.is_empty()
        || start_str.len() > 15
        || !start_str.bytes().all(|b| b.is_ascii_digit())
        || end_str.len() > 15
        || !end_str.bytes().all(|b| b.is_ascii_digit())
    {
        return ByteRange::Full { size };
    }
    let Ok(first) = start_str.parse::<u64>() else {
        return ByteRange::Full { size };
    };
    let requested_last = if end_str.is_empty() {
        size.saturating_sub(1)
    } else {
        let Ok(v) = end_str.parse::<u64>() else {
            return ByteRange::Full { size };
        };
        v.min(size.saturating_sub(1))
    };
    if size == 0 || first > requested_last {
        return ByteRange::Unsatisfiable { content_range: format!("bytes */{size}") };
    }
    ByteRange::Partial {
        first,
        last: requested_last,
        content_length: requested_last - first + 1,
        content_range: format!("bytes {first}-{requested_last}/{size}"),
    }
}

/// Mix multiple mono tracks together, padding shorter tracks with silence and clipping to `[-1, 1]`.
pub fn mixed(tracks: &[&[f32]]) -> Vec<f32> {
    let len = tracks.iter().map(|t| t.len()).max().unwrap_or(0);
    let mut together = vec![0.0f32; len];
    for track in tracks {
        for (dst, &sample) in together.iter_mut().zip(track.iter()) {
            *dst += sample;
        }
    }
    for sample in &mut together {
        *sample = sample.clamp(-1.0, 1.0);
    }
    together
}

/// Inspect saved tracks (`me.flac`, `them.flac`) in `folder`, repairing any unclosed crashed FLAC
/// headers in place, verifying a single shared sample rate, and returning the longest sample count.
pub fn recording(folder: &Path) -> Result<Recording> {
    let paths: Vec<PathBuf> = TRACKS
        .iter()
        .map(|name| folder.join(format!("{name}.flac")))
        .filter(|path| path.is_file() && path.metadata().is_ok_and(|m| m.len() > 0))
        .collect();
    if paths.is_empty() {
        return Err(ListenError::NotFound(format!("{} has no recording.", folder.display())));
    }
    let mut valid_paths = Vec::with_capacity(paths.len());
    let mut rates = BTreeSet::new();
    let mut max_samples = 0u64;
    for path in paths {
        let repaired = repair_missing_length(&path)?;
        if repaired == 0 {
            continue;
        }
        let info = flac_info(&path)?;
        rates.insert(info.rate);
        max_samples = max_samples.max(info.samples.unwrap_or(repaired));
        valid_paths.push(path);
    }
    if valid_paths.is_empty() {
        return Err(ListenError::InvalidData(format!("{} has no audio samples.", folder.display())));
    }
    if rates.len() > 1 {
        let sorted: Vec<u32> = rates.into_iter().collect();
        return Err(ListenError::InvalidData(format!(
            "{}'s tracks were recorded at different rates: {sorted:?}.",
            folder.display()
        )));
    }
    let rate = *rates.iter().next().unwrap();
    Ok(Recording { paths: valid_paths, rate, samples: max_samples })
}

/// Standard 44-byte RIFF/WAVE header for 16-bit mono PCM audio.
pub fn wav_header(rate: u32, samples: u64) -> [u8; 44] {
    let data = (2 * samples).min(u64::from(u32::MAX)) as u32;
    let riff_size = data.saturating_add(36);
    let mut out = [0u8; 44];
    out[0..4].copy_from_slice(b"RIFF");
    out[4..8].copy_from_slice(&riff_size.to_le_bytes());
    out[8..12].copy_from_slice(b"WAVE");
    out[12..16].copy_from_slice(b"fmt ");
    out[16..20].copy_from_slice(&16u32.to_le_bytes());
    out[20..22].copy_from_slice(&1u16.to_le_bytes());
    out[22..24].copy_from_slice(&1u16.to_le_bytes());
    out[24..28].copy_from_slice(&rate.to_le_bytes());
    out[28..32].copy_from_slice(&(2 * rate).to_le_bytes());
    out[32..34].copy_from_slice(&2u16.to_le_bytes());
    out[34..36].copy_from_slice(&16u16.to_le_bytes());
    out[36..40].copy_from_slice(b"data");
    out[40..44].copy_from_slice(&data.to_le_bytes());
    out
}

/// Streaming iterator yielding bytes `first..=last` of the mixed 16-bit mono WAV in 32,768-sample chunks.
pub struct WavBytes {
    header_slice: Option<Vec<u8>>,
    cursors: Vec<FlacCursor>,
    begin_audio_byte: u64,
    end_audio_byte: u64,
    next_sample: u64,
    end_sample: u64,
    track_bufs: Vec<Vec<f32>>,
}

/// Open a streaming mixed WAV generator for inclusive byte range `[first, last]`.
pub fn wav_bytes(paths: &[PathBuf], rate: u32, samples: u64, first: u64, last: u64) -> Result<WavBytes> {
    if first > last {
        return Ok(WavBytes {
            header_slice: None,
            cursors: Vec::new(),
            begin_audio_byte: 0,
            end_audio_byte: 0,
            next_sample: 0,
            end_sample: 0,
            track_bufs: Vec::new(),
        });
    }
    let end_exclusive = last.saturating_add(1);
    let header_slice = if first < WAV_HEADER_BYTES {
        let header = wav_header(rate, samples);
        let hi = end_exclusive.min(WAV_HEADER_BYTES) as usize;
        Some(header[first as usize..hi].to_vec())
    } else {
        None
    };

    let begin_audio_byte = first.max(WAV_HEADER_BYTES) - WAV_HEADER_BYTES;
    let end_audio_byte = end_exclusive.saturating_sub(WAV_HEADER_BYTES);
    let (cursors, next_sample, end_sample) = if end_audio_byte > begin_audio_byte {
        let start_sample = begin_audio_byte / 2;
        let stop_sample = end_audio_byte.div_ceil(2);
        let mut cursors = Vec::with_capacity(paths.len());
        for path in paths {
            let mut cursor = FlacCursor::open(path)?;
            cursor.skip_samples(start_sample)?;
            cursors.push(cursor);
        }
        (cursors, start_sample, stop_sample)
    } else {
        (Vec::new(), 0, 0)
    };
    let track_bufs = vec![Vec::new(); cursors.len()];
    Ok(WavBytes { header_slice, cursors, begin_audio_byte, end_audio_byte, next_sample, end_sample, track_bufs })
}

impl Iterator for WavBytes {
    type Item = Result<Vec<u8>>;

    fn next(&mut self) -> Option<Self::Item> {
        if let Some(header) = self.header_slice.take() {
            return Some(Ok(header));
        }
        if self.next_sample >= self.end_sample {
            return None;
        }
        let sample_start = self.next_sample;
        let count = (CHUNK_SAMPLES as u64).min(self.end_sample - sample_start) as usize;
        self.next_sample += count as u64;

        let mut mix = vec![0.0f32; count];
        for (cursor, buf) in self.cursors.iter_mut().zip(self.track_bufs.iter_mut()) {
            if let Err(err) = cursor.read_mono_f32(count, buf) {
                self.next_sample = self.end_sample;
                return Some(Err(err));
            }
            for (dst, &val) in mix.iter_mut().zip(buf.iter()) {
                *dst += val;
            }
        }
        let mut pcm = Vec::with_capacity(count * 2);
        for s in mix {
            let sample = (s.clamp(-1.0, 1.0) * 32767.0) as i16;
            pcm.extend_from_slice(&sample.to_le_bytes());
        }
        let chunk_byte_start = 2 * sample_start;
        let lo = self.begin_audio_byte.saturating_sub(chunk_byte_start) as usize;
        let hi = (self.end_audio_byte - chunk_byte_start).min(pcm.len() as u64) as usize;
        Some(Ok(pcm[lo..hi].to_vec()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::flac::{FlacWriter, write_flac_f32};
    use crate::resample::RATE;
    use std::fs;
    use std::sync::atomic::{AtomicU64, Ordering};

    const FIVE_SECONDS: u64 = 44 + 2 * 5 * RATE as u64;

    fn scratch_dir(tag: &str) -> PathBuf {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "skryb-listen-playback-{tag}-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn collect_wav(rec: &Recording, first: u64, last: u64) -> Vec<u8> {
        let mut out = Vec::new();
        for chunk in wav_bytes(&rec.paths, rec.rate, rec.samples, first, last).unwrap() {
            out.extend_from_slice(&chunk.unwrap());
        }
        out
    }

    fn decode_wav_f32(wav: &[u8]) -> (u32, Vec<f32>) {
        assert!(wav.len() >= 44 && &wav[0..4] == b"RIFF" && &wav[8..12] == b"WAVE");
        let rate = u32::from_le_bytes(wav[24..28].try_into().unwrap());
        let samples =
            wav[44..].chunks_exact(2).map(|b| f32::from(i16::from_le_bytes([b[0], b[1]])) / 32768.0).collect();
        (rate, samples)
    }

    fn make_two_sides(tag: &str) -> PathBuf {
        let dir = scratch_dir(tag);
        let mut them = Vec::with_capacity(5 * RATE as usize);
        let mut me = Vec::with_capacity(5 * RATE as usize);
        for (t, m) in [(0.1f32, 0.0f32), (0.2, 0.01), (0.3, 0.02), (0.4, 0.03), (0.5, 0.04)] {
            them.extend(std::iter::repeat_n(t, RATE as usize));
            me.extend(std::iter::repeat_n(m, RATE as usize));
        }
        write_flac_f32(&dir.join("them.flac"), &them, RATE).unwrap();
        write_flac_f32(&dir.join("me.flac"), &me, RATE).unwrap();
        dir
    }

    #[test]
    fn whole_meeting_plays_as_one_wav_with_both_sides_mixed() {
        let dir = make_two_sides("whole");
        let rec = recording(&dir).unwrap();
        assert_eq!(rec.wav_size(), FIVE_SECONDS);

        let body = collect_wav(&rec, 0, rec.wav_size() - 1);
        assert_eq!(body.len() as u64, FIVE_SECONDS);
        let (rate, audio) = decode_wav_f32(&body);
        assert_eq!(rate, RATE);
        assert_eq!(audio.len(), 5 * RATE as usize);
        let expected = [0.1f32, 0.21, 0.32, 0.43, 0.54];
        for (sec, &want) in expected.iter().enumerate() {
            let slice = &audio[sec * RATE as usize..(sec + 1) * RATE as usize];
            let mean = slice.iter().sum::<f32>() / slice.len() as f32;
            assert!((mean - want).abs() < 2e-3, "sec={sec} mean={mean} want={want}");
        }
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn byte_44_plus_two_per_sample_is_that_moment_and_first_44_bytes_are_wav_header() {
        let dir = make_two_sides("seek");
        let rec = recording(&dir).unwrap();

        let header = collect_wav(&rec, 0, 43);
        assert_eq!(header.len(), 44);
        assert_eq!(&header[0..4], b"RIFF");
        assert_eq!(u32::from_le_bytes(header[4..8].try_into().unwrap()) as u64, FIVE_SECONDS - 8);
        assert_eq!(&header[8..16], b"WAVEfmt ");
        assert_eq!(u32::from_le_bytes(header[24..28].try_into().unwrap()), RATE);
        assert_eq!(&header[36..40], b"data");
        assert_eq!(u32::from_le_bytes(header[40..44].try_into().unwrap()) as u64, 2 * 5 * RATE as u64);

        for (second, level) in [(0.0f64, 0.1f32), (1.0, 0.21), (2.5, 0.32), (3.0, 0.43), (4.0, 0.54), (4.99994, 0.54)] {
            let offset = 44 + 2 * (second * f64::from(RATE)) as u64;
            let range = parse_byte_range(&format!("bytes={offset}-{}", offset + 1), FIVE_SECONDS);
            assert_eq!(
                range,
                ByteRange::Partial {
                    first: offset,
                    last: offset + 1,
                    content_length: 2,
                    content_range: format!("bytes {offset}-{}/{FIVE_SECONDS}", offset + 1),
                }
            );
            let bytes = collect_wav(&rec, offset, offset + 1);
            let value = f32::from(i16::from_le_bytes([bytes[0], bytes[1]])) / 32768.0;
            assert!((value - level).abs() < 2e-3, "second={second} got={value} want={level}");
        }
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn any_byte_range_matches_exact_slice_of_whole_wav() {
        let dir = scratch_dir("ranges");
        let them: Vec<f32> = (0..5 * RATE as usize).map(|i| ((i as f32 / 7.0).sin()) * 0.6).collect();
        let me: Vec<f32> = (0..3 * RATE as usize).map(|i| ((i as f32 / 11.0).cos()) * 0.3).collect();
        write_flac_f32(&dir.join("them.flac"), &them, RATE).unwrap();
        write_flac_f32(&dir.join("me.flac"), &me, RATE).unwrap();

        let rec = recording(&dir).unwrap();
        let whole = collect_wav(&rec, 0, rec.wav_size() - 1);
        let piece = 44 + 2 * CHUNK_SAMPLES as u64;
        let me_ends = 44 + 2 * 3 * RATE as u64;

        for (first, last) in [
            (0, 0),
            (1, 2),
            (43, 44),
            (45, 46),
            (piece - 1, piece + 2),
            (me_ends - 3, me_ends + 2),
            (1, FIVE_SECONDS - 2),
            (FIVE_SECONDS - 1, FIVE_SECONDS - 1),
            (80_001, FIVE_SECONDS - 1),
        ] {
            let slice = collect_wav(&rec, first, last);
            assert_eq!(slice, whole[first as usize..=last as usize], "range {first}-{last}");
        }
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn parse_byte_range_handles_200_206_and_416_semantics() {
        // Open-ended range runs to the end.
        assert_eq!(
            parse_byte_range("bytes=80001-", FIVE_SECONDS),
            ByteRange::Partial {
                first: 80_001,
                last: FIVE_SECONDS - 1,
                content_length: FIVE_SECONDS - 80_001,
                content_range: format!("bytes 80001-{}/{FIVE_SECONDS}", FIVE_SECONDS - 1),
            }
        );
        // Past-the-end clamped to end.
        assert_eq!(
            parse_byte_range(&format!("bytes=100-{}", FIVE_SECONDS + 5000), FIVE_SECONDS),
            ByteRange::Partial {
                first: 100,
                last: FIVE_SECONDS - 1,
                content_length: FIVE_SECONDS - 100,
                content_range: format!("bytes 100-{}/{FIVE_SECONDS}", FIVE_SECONDS - 1),
            }
        );
        // Unsatisfiable -> 416.
        for bad in [
            format!("bytes={FIVE_SECONDS}-"),
            format!("bytes={FIVE_SECONDS}-{}", FIVE_SECONDS + 10),
            "bytes=900000000000-".into(),
            "bytes=50-10".into(),
        ] {
            let parsed = parse_byte_range(&bad, FIVE_SECONDS);
            assert_eq!(parsed.status(), 416, "{bad}");
            assert_eq!(parsed, ByteRange::Unsatisfiable { content_range: format!("bytes */{FIVE_SECONDS}") });
        }
        // Unsupported / blank -> 200 full file.
        for full in ["", "bytes=-500", "bytes=0-1,5-9", "items=0-5", "bytes=abc-", "bytes= 5-9"] {
            let parsed = parse_byte_range(full, FIVE_SECONDS);
            assert_eq!(parsed, ByteRange::Full { size: FIVE_SECONDS }, "{full:?}");
            assert_eq!(parsed.status(), 200);
        }
    }

    #[test]
    fn shorter_side_pads_with_silence_empty_side_is_skipped_and_loud_mix_clips() {
        for (me_sec, them_sec) in [(1, 3), (3, 1)] {
            let dir = scratch_dir("unequal");
            write_flac_f32(&dir.join("me.flac"), &vec![0.3f32; me_sec * RATE as usize], RATE).unwrap();
            write_flac_f32(&dir.join("them.flac"), &vec![0.1f32; them_sec * RATE as usize], RATE).unwrap();
            let rec = recording(&dir).unwrap();
            let (_, audio) = decode_wav_f32(&collect_wav(&rec, 0, rec.wav_size() - 1));
            assert_eq!(audio.len(), 3 * RATE as usize);
            assert!((audio[100] - 0.4).abs() < 2e-3);
            let want_tail = if me_sec > them_sec { 0.3 } else { 0.1 };
            assert!((audio[audio.len() - 100] - want_tail).abs() < 2e-3);
            let _ = fs::remove_dir_all(dir);
        }

        // Empty me.flac skipped, loud tracks clip cleanly to +1.0 without wraparound.
        let dir = scratch_dir("clip");
        fs::write(dir.join("me.flac"), b"").unwrap();
        write_flac_f32(&dir.join("them.flac"), &vec![0.25f32; RATE as usize], RATE).unwrap();
        let rec = recording(&dir).unwrap();
        let (_, audio) = decode_wav_f32(&collect_wav(&rec, 0, rec.wav_size() - 1));
        assert_eq!(audio.len(), RATE as usize);
        assert!((audio[0] - 0.25).abs() < 2e-3);

        write_flac_f32(&dir.join("them.flac"), &vec![0.8f32; RATE as usize], RATE).unwrap();
        write_flac_f32(&dir.join("me.flac"), &vec![0.9f32; RATE as usize], RATE).unwrap();
        let rec = recording(&dir).unwrap();
        let (_, clipped) = decode_wav_f32(&collect_wav(&rec, 0, rec.wav_size() - 1));
        let max = clipped.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let min = clipped.iter().copied().fold(f32::INFINITY, f32::min);
        assert!((max - 1.0).abs() < 1e-3 && min > 0.99);
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn crashed_recording_plays_up_to_where_it_stopped_and_damaged_folders_fail() {
        let dir = scratch_dir("crashed-play");
        let path = dir.join("them.flac");
        let raw_unclosed = {
            let mut writer = FlacWriter::create(&path, RATE).unwrap();
            writer.write_f32(&vec![0.25f32; 3 * RATE as usize]).unwrap();
            writer.flush().unwrap();
            fs::read(&path).unwrap()
        };
        fs::write(&path, raw_unclosed).unwrap();
        let rec = recording(&dir).unwrap();
        let (_, audio) = decode_wav_f32(&collect_wav(&rec, 0, rec.wav_size() - 1));
        assert!(audio.len() > 2 * RATE as usize && audio.len() <= 3 * RATE as usize);
        assert!(audio.iter().all(|&s| (s - 0.25).abs() < 2e-3));
        let _ = fs::remove_dir_all(dir);

        // Missing, empty, garbage, and mismatched sample-rate folders all error.
        let empty = scratch_dir("missing");
        assert!(recording(&empty).is_err());
        fs::write(empty.join("them.flac"), b"").unwrap();
        assert!(recording(&empty).is_err());
        fs::write(empty.join("them.flac"), b"not a flac at all").unwrap();
        assert!(recording(&empty).is_err());
        write_flac_f32(&empty.join("them.flac"), &vec![0.0f32; RATE as usize], RATE).unwrap();
        write_flac_f32(&empty.join("me.flac"), &vec![0.0f32; RATE as usize], 48_000).unwrap();
        assert!(recording(&empty).is_err());
        let _ = fs::remove_dir_all(empty);
    }
}
