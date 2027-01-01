//! Audio extraction from video and audio files: Windows Media Foundation COM for MP4/MOV/MKV/WebM/
//! M4A/WMV/AVI/MP3/AAC/FLAC/WAV, plus pure-Rust Ogg Opus and Ogg Vorbis decoding for voice notes.
//! What is in a file decides who reads it, not its name.

use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::Path;

use lewton::audio::{PreviousWindowRight, read_audio_packet_generic};
use lewton::header::{
    CommentHeader, IdentHeader, SetupHeader, read_header_comment, read_header_ident, read_header_setup,
};
use lewton::samples::InterleavedSamples;
use ogg::PacketReader;
use rusty_opus::multistream::{ChannelLayout, OpusMSDecoder};
use windows::Win32::Media::MediaFoundation::{
    IMFMediaType, IMFSourceReader, MF_MT_AUDIO_NUM_CHANNELS, MF_MT_AUDIO_SAMPLES_PER_SECOND, MF_MT_MAJOR_TYPE,
    MF_MT_SUBTYPE, MF_PD_DURATION, MF_SOURCE_READER_ALL_STREAMS, MF_SOURCE_READER_FIRST_AUDIO_STREAM,
    MF_SOURCE_READER_MEDIASOURCE, MF_SOURCE_READERF_CURRENTMEDIATYPECHANGED, MF_SOURCE_READERF_ENDOFSTREAM,
    MF_SOURCE_READERF_ERROR, MF_VERSION, MFAudioFormat_Float, MFCreateMediaType, MFCreateSourceReaderFromURL,
    MFMediaType_Audio, MFSTARTUP_FULL, MFShutdown, MFStartup,
};
use windows::Win32::System::Com::{COINIT_MULTITHREADED, CoInitializeEx, CoUninitialize};
use windows::core::HSTRING;

use crate::error::{ListenError, Result};
use crate::resample::{RATE, Resampler};

const OGG_EXTENSIONS: [&str; 3] = ["ogg", "oga", "opus"];
const OGG_BLOCK_SAMPLES: usize = 1 << 18;
const PIECE_SECONDS: usize = 5;
const FLOAT_BYTES: usize = 4;
const OPUS_RATE: u32 = 48_000;
const OPUS_MAX_FRAME_48K: usize = 5760;

const HR_NOT_FOUND_1: u32 = 0x8007_0002;
const HR_NOT_FOUND_2: u32 = 0x8007_0003;
const HR_UNSUPPORTED_BYTE_STREAM: u32 = 0xC00D_36C4;
const HR_UNSUPPORTED_SCHEME: u32 = 0xC00D_36C3;
const HR_UNSUPPORTED_FORMAT: u32 = 0xC00D_36E6;
const HR_INVALID_STREAM_NUMBER: u32 = 0xC00D_36B3;
const HR_INVALID_MEDIA_TYPE: u32 = 0xC00D_36B4;
const HR_NO_DECODER: u32 = 0xC00D_5212;

fn is_ogg_extension(path: &Path) -> bool {
    path.extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| OGG_EXTENSIONS.iter().any(|allowed| ext.eq_ignore_ascii_case(allowed)))
}

/// Whether `path` is for the Ogg decoder. Windows knows every other type by its content too.
fn is_ogg(path: &Path) -> bool {
    let mut start = [0u8; 4];
    if File::open(path).and_then(|mut file| file.read_exact(&mut start)).is_ok() && &start == b"OggS" {
        return true;
    }
    // Something may stand before its first page, or it is damaged. Then only the name still tells.
    is_ogg_extension(path) && !windows_opens(path)
}

fn windows_opens(path: &Path) -> bool {
    let Ok(_mf) = MfSession::start() else { return false };
    open_mf_reader(path).is_ok()
}

fn file_name_text(path: &Path) -> String {
    path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| path.display().to_string())
}

fn gone_message(path: &Path) -> String {
    format!("{} isn't there any more. It may have been moved or deleted.", file_name_text(path))
}

fn tip() -> &'static str {
    "MP4, MOV, MKV, WebM, M4A, WMV, AVI, MP3, AAC, FLAC, WAV, OGG and Opus files work."
}

fn unsupported_message(path: &Path) -> String {
    let ext = path.extension().and_then(|e| e.to_str()).map(|e| format!(".{e}")).unwrap_or_else(|| "this".to_owned());
    format!("Skryb can't read {ext} files yet. {}", tip())
}

/// Validate that `path` exists, opens, and contains a decodable audio stream without reading audio.
pub fn check(path: &Path) -> Result<()> {
    if is_ogg(path) {
        let _ = open_ogg(path)?;
        return Ok(());
    }
    let _mf = MfSession::start()?;
    let reader = open_mf_reader(path)?;
    let _ = select_float_audio(&reader, path)?;
    Ok(())
}

/// Decode the entire first audio track of `path` to 16 kHz mono float32.
pub fn decode_audio(
    path: &Path,
    mut progress: impl FnMut(f64),
    mut cancelled: impl FnMut() -> bool,
) -> Result<Vec<f32>> {
    let mut out = Vec::new();
    decode_pieces(path, &mut progress, &mut cancelled, &mut |piece| out.extend_from_slice(&piece))?;
    Ok(out)
}

/// Stream the first audio track of `path` as 16 kHz mono float32 chunks (~5 seconds each),
/// invoking `progress` (`0.0..=1.0`, monotonic) and stopping early if `cancelled` returns `true`.
pub fn decode_pieces(
    path: &Path,
    progress: &mut dyn FnMut(f64),
    cancelled: &mut dyn FnMut() -> bool,
    on_piece: &mut dyn FnMut(Vec<f32>),
) -> Result<()> {
    if is_ogg(path) {
        let ogg_stream = open_ogg(path)?;
        return read_ogg(ogg_stream, progress, cancelled, on_piece);
    }
    let _mf = MfSession::start()?;
    let reader = open_mf_reader(path)?;
    let (rate, channels) = select_float_audio(&reader, path)?;
    let duration = mf_duration(&reader);
    read_mf_all(&reader, rate, channels, duration, progress, cancelled, on_piece)
}

struct VorbisState {
    ident: IdentHeader,
    _comment: CommentHeader,
    setup: SetupHeader,
    pwr: PreviousWindowRight,
}

struct OggFlacStream {
    reader: PacketReader<BufReader<File>>,
    serial: u32,
    buf: Vec<u8>,
    pos: usize,
    eof: bool,
    emitted_any: bool,
}

impl Read for OggFlacStream {
    fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
        if out.is_empty() || self.eof {
            return Ok(0);
        }
        while self.pos >= self.buf.len() {
            match self.reader.read_packet() {
                Ok(Some(pkt)) => {
                    if pkt.stream_serial() != self.serial || pkt.data.is_empty() {
                        continue;
                    }
                    self.buf = pkt.data;
                    self.pos = 0;
                    self.emitted_any = true;
                }
                Ok(None) => {
                    self.eof = true;
                    return Ok(0);
                }
                Err(err) => {
                    self.eof = true;
                    if self.emitted_any {
                        log::warn!("Ogg FLAC stream ended with a damaged page; keeping decoded audio: {err}");
                        return Ok(0);
                    }
                    return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, err.to_string()));
                }
            }
        }
        let n = out.len().min(self.buf.len() - self.pos);
        out[..n].copy_from_slice(&self.buf[self.pos..self.pos + n]);
        self.pos += n;
        Ok(n)
    }
}

enum OggCodec {
    Opus { decoder: OpusMSDecoder, channels: usize, pre_skip: usize, gain: f32, skipped: usize, decoded_48k: u64 },
    Vorbis(Box<VorbisState>),
    Flac(Box<claxon::FlacReader<OggFlacStream>>),
}

struct OpenedOgg {
    reader: Option<PacketReader<BufReader<File>>>,
    serial: u32,
    codec: OggCodec,
    total_frames: Option<u64>,
    file_len: u64,
}

fn ogg_damaged(path: &Path) -> ListenError {
    if !path.is_file() {
        return ListenError::MediaFile(gone_message(path));
    }
    ListenError::MediaFile(format!(
        "Skryb couldn't read the sound in {}. The file may be damaged.",
        file_name_text(path)
    ))
}

fn open_ogg(path: &Path) -> Result<OpenedOgg> {
    if !path.is_file() {
        return Err(ListenError::MediaFile(gone_message(path)));
    }
    let mut file = File::open(path).map_err(|_| ogg_damaged(path))?;
    let file_len = file.metadata().map(|m| m.len()).unwrap_or(0);
    if file_len == 0 {
        return Err(ogg_damaged(path));
    }
    let last_granule = find_last_ogg_granule(&mut file);
    file.seek(SeekFrom::Start(0)).map_err(|_| ogg_damaged(path))?;

    let mut reader = PacketReader::new(BufReader::new(file));
    let first = reader.read_packet().map_err(|_| ogg_damaged(path))?.ok_or_else(|| ogg_damaged(path))?;
    let serial = first.stream_serial();

    if first.data.starts_with(b"OpusHead") {
        let head = &first.data;
        if head.len() < 19 || (head[8] >> 4) != 0 {
            return Err(ogg_damaged(path));
        }
        let channels = usize::from(head[9]);
        if channels == 0 {
            return Err(ogg_damaged(path));
        }
        let pre_skip = usize::from(u16::from_le_bytes([head[10], head[11]]));
        let gain_db = f32::from(i16::from_le_bytes([head[16], head[17]])) / 256.0;
        let gain = 10.0f32.powf(gain_db / 20.0);
        let layout = ChannelLayout::from_opus_head(head).map_err(|_| ogg_damaged(path))?;
        let decoder = OpusMSDecoder::with_layout(OPUS_RATE as i32, layout).map_err(|_| ogg_damaged(path))?;
        // Consume mandatory OpusTags header packet for this stream.
        let tags = next_packet_for_serial(&mut reader, serial).map_err(|_| ogg_damaged(path))?;
        if !tags.data.starts_with(b"OpusTags") {
            return Err(ogg_damaged(path));
        }
        let total_frames = last_granule
            .filter(|&(g_serial, g)| g_serial == serial && g > pre_skip as u64)
            .map(|(_, g)| g - pre_skip as u64);
        return Ok(OpenedOgg {
            reader: Some(reader),
            serial,
            codec: OggCodec::Opus { decoder, channels, pre_skip, gain, skipped: 0, decoded_48k: 0 },
            total_frames,
            file_len,
        });
    }

    if first.data.starts_with(b"\x01vorbis") {
        let ident = read_header_ident(&first.data).map_err(|_| ogg_damaged(path))?;
        let comment_pkt = next_packet_for_serial(&mut reader, serial).map_err(|_| ogg_damaged(path))?;
        let comment = read_header_comment(&comment_pkt.data).map_err(|_| ogg_damaged(path))?;
        let setup_pkt = next_packet_for_serial(&mut reader, serial).map_err(|_| ogg_damaged(path))?;
        let setup = read_header_setup(&setup_pkt.data, ident.audio_channels, (ident.blocksize_0, ident.blocksize_1))
            .map_err(|_| ogg_damaged(path))?;
        let total_frames = last_granule.filter(|&(g_serial, g)| g_serial == serial && g > 0).map(|(_, g)| g);
        return Ok(OpenedOgg {
            reader: Some(reader),
            serial,
            codec: OggCodec::Vorbis(Box::new(VorbisState {
                ident,
                _comment: comment,
                setup,
                pwr: PreviousWindowRight::new(),
            })),
            total_frames,
            file_len,
        });
    }

    // Ogg FLAC mapping 1.0 (`\x7fFLAC`, major 1, minor 0, u16 headers, `fLaC`, STREAMINFO) or mapping 0 (`fLaC`).
    let flac_prefix: Option<Vec<u8>> = if first.data.starts_with(b"\x7fFLAC")
        && first.data.len() >= 13
        && first.data[5] == 1
        && &first.data[9..13] == b"fLaC"
    {
        Some(first.data[9..].to_vec())
    } else if first.data.starts_with(b"fLaC") {
        Some(first.data.clone())
    } else {
        None
    };
    if let Some(buf) = flac_prefix {
        let stream = OggFlacStream { reader, serial, buf, pos: 0, eof: false, emitted_any: false };
        let flac = claxon::FlacReader::new(stream).map_err(|_| ogg_damaged(path))?;
        let info = flac.streaminfo();
        if info.sample_rate == 0 || info.channels == 0 || info.bits_per_sample == 0 || info.bits_per_sample > 32 {
            return Err(ogg_damaged(path));
        }
        let total_frames = info
            .samples
            .filter(|&s| s > 0)
            .or_else(|| last_granule.filter(|&(g_serial, g)| g_serial == serial && g > 0).map(|(_, g)| g));
        return Ok(OpenedOgg { reader: None, serial, codec: OggCodec::Flac(Box::new(flac)), total_frames, file_len });
    }

    Err(ogg_damaged(path))
}

fn next_packet_for_serial(
    reader: &mut PacketReader<BufReader<File>>,
    serial: u32,
) -> std::result::Result<ogg::Packet, ()> {
    loop {
        match reader.read_packet().map_err(|_| ())? {
            Some(pkt) if pkt.stream_serial() == serial => return Ok(pkt),
            Some(_) => continue,
            None => return Err(()),
        }
    }
}

/// Scan the tail of an Ogg file for the final page's `(serial, granule_position)`.
fn find_last_ogg_granule(file: &mut File) -> Option<(u32, u64)> {
    let len = file.seek(SeekFrom::End(0)).ok()?;
    let tail_size = len.min(65_536) as usize;
    file.seek(SeekFrom::End(-(tail_size as i64))).ok()?;
    let mut buf = vec![0u8; tail_size];
    file.read_exact(&mut buf).ok()?;
    // Search backwards for an OggS capture pattern with valid header length (>= 27 bytes).
    for i in (0..=buf.len().saturating_sub(27)).rev() {
        if &buf[i..i + 4] == b"OggS" && buf[i + 4] == 0 {
            let granule = u64::from_le_bytes(buf[i + 6..i + 14].try_into().ok()?);
            let serial = u32::from_le_bytes(buf[i + 14..i + 18].try_into().ok()?);
            if granule != u64::MAX {
                return Some((serial, granule));
            }
        }
    }
    None
}

fn read_ogg(
    mut opened: OpenedOgg,
    progress: &mut dyn FnMut(f64),
    cancelled: &mut dyn FnMut() -> bool,
    on_piece: &mut dyn FnMut(Vec<f32>),
) -> Result<()> {
    let source_rate = match &opened.codec {
        OggCodec::Opus { .. } => OPUS_RATE,
        OggCodec::Vorbis(state) => state.ident.audio_sample_rate,
        OggCodec::Flac(flac) => flac.streaminfo().sample_rate,
    };
    if source_rate == 0 {
        return Err(ListenError::MediaFile("The audio file has an invalid sample rate.".into()));
    }
    let mut resampler = Resampler::new(source_rate);
    let mut mono_buf = Vec::with_capacity(OGG_BLOCK_SAMPLES);
    let mut heard: u64 = 0;
    let mut given: usize = 0;
    let mut last_progress = 0.0f64;

    let mut emit = |mono: &mut Vec<f32>, heard: &mut u64, given: &mut usize, last_progress: &mut f64, frac: f64| {
        if mono.is_empty() {
            return;
        }
        *heard += mono.len() as u64;
        let piece = resampler.process(mono);
        mono.clear();
        *given += piece.len();
        let p = frac.clamp(*last_progress, 1.0);
        *last_progress = p;
        progress(p);
        if !piece.is_empty() {
            on_piece(piece);
        }
    };

    if let OggCodec::Flac(mut flac) = opened.codec {
        let info = flac.streaminfo();
        let ch = info.channels as usize;
        let scale = 1.0f32 / ((1u64 << (info.bits_per_sample - 1)) as f32 * ch as f32);
        let mut block_buf = Vec::new();
        let mut finished_normally = false;
        let mut blocks = flac.blocks();
        while !cancelled() {
            match blocks.read_next_or_eof(block_buf) {
                Ok(Some(block)) => {
                    let frames = block.duration() as usize;
                    for i in 0..frames {
                        let mut sum = 0.0f32;
                        for c in 0..ch {
                            sum += block.sample(c as u32, i as u32) as f32;
                        }
                        mono_buf.push(sum * scale);
                    }
                    block_buf = block.into_buffer();
                    if mono_buf.len() >= OGG_BLOCK_SAMPLES {
                        let frac = match opened.total_frames {
                            Some(total) => (heard + mono_buf.len() as u64) as f64 / total.max(1) as f64,
                            None => 0.0,
                        };
                        emit(&mut mono_buf, &mut heard, &mut given, &mut last_progress, frac);
                    }
                }
                Ok(None) => {
                    finished_normally = true;
                    break;
                }
                Err(err) => {
                    if heard > 0 || !mono_buf.is_empty() {
                        log::warn!("Ogg FLAC ended partway through; keeping decoded audio: {err}");
                        break;
                    }
                    return Err(ListenError::MediaFile(
                        "The audio file stopped partway through. It may be damaged.".into(),
                    ));
                }
            }
        }
        if !mono_buf.is_empty() {
            let frac = if finished_normally { 1.0 } else { last_progress };
            emit(&mut mono_buf, &mut heard, &mut given, &mut last_progress, frac);
        }
        if finished_normally && !cancelled() {
            let tail = resampler.flush();
            if !tail.is_empty() {
                on_piece(tail);
            }
            progress(1.0);
        }
        return Ok(());
    }

    let mut opus_scratch = match &opened.codec {
        OggCodec::Opus { channels, .. } => vec![0.0f32; OPUS_MAX_FRAME_48K * *channels],
        OggCodec::Vorbis(_) | OggCodec::Flac(_) => Vec::new(),
    };
    let reader = opened.reader.as_mut().expect("Opus/Vorbis Ogg streams own a PacketReader");

    let mut finished_normally = false;
    let mut had_opus_error = false;
    while !cancelled() {
        let pkt = match reader.read_packet() {
            Ok(Some(pkt)) => pkt,
            Ok(None) => {
                finished_normally = true;
                break;
            }
            Err(err) => {
                if heard > 0 || !mono_buf.is_empty() {
                    log::warn!("Ogg stream ended partway through with a damaged page; keeping decoded audio: {err}");
                    break;
                }
                return Err(ListenError::MediaFile(
                    "The audio file stopped partway through. It may be damaged.".into(),
                ));
            }
        };
        if pkt.stream_serial() != opened.serial {
            continue;
        }
        match &mut opened.codec {
            OggCodec::Opus { decoder, channels, pre_skip, gain, skipped, decoded_48k } => {
                if pkt.data.is_empty() {
                    continue;
                }
                let Ok(mut samples_per_ch) = decoder.decode(&pkt.data, OPUS_MAX_FRAME_48K, &mut opus_scratch) else {
                    had_opus_error = true;
                    continue;
                };
                *decoded_48k += samples_per_ch as u64;
                // Trim RFC 7845 end padding on the final stream packet when granule position indicates fewer samples.
                let absgp = pkt.absgp_page();
                if pkt.last_in_stream() && absgp != u64::MAX && *decoded_48k > absgp {
                    let excess = (*decoded_48k - absgp) as usize;
                    samples_per_ch = samples_per_ch.saturating_sub(excess);
                    *decoded_48k = absgp;
                }
                let skip_now = (*pre_skip - *skipped).min(samples_per_ch);
                *skipped += skip_now;
                let ch = *channels;
                let scale = *gain / ch as f32;
                for frame in skip_now..samples_per_ch {
                    let base = frame * ch;
                    let sum: f32 = opus_scratch[base..base + ch].iter().sum();
                    mono_buf.push(sum * scale);
                }
            }
            OggCodec::Vorbis(state) => {
                let Ok(decoded) = read_audio_packet_generic::<InterleavedSamples<f32>>(
                    &state.ident,
                    &state.setup,
                    &pkt.data,
                    &mut state.pwr,
                ) else {
                    continue;
                };
                let ch = decoded.channel_count.max(1);
                if ch == 1 {
                    mono_buf.extend_from_slice(&decoded.samples);
                } else {
                    let scale = 1.0 / ch as f32;
                    for frame in decoded.samples.chunks_exact(ch) {
                        mono_buf.push(frame.iter().sum::<f32>() * scale);
                    }
                }
            }
            OggCodec::Flac(_) => unreachable!(),
        }
        if mono_buf.len() >= OGG_BLOCK_SAMPLES {
            let frac = match opened.total_frames {
                Some(total) => (heard + mono_buf.len() as u64) as f64 / total.max(1) as f64,
                None => {
                    let pos = reader.get_mut().stream_position().unwrap_or(0);
                    pos as f64 / opened.file_len.max(1) as f64
                }
            };
            emit(&mut mono_buf, &mut heard, &mut given, &mut last_progress, frac);
        }
    }

    if heard == 0 && mono_buf.is_empty() && had_opus_error {
        return Err(ListenError::MediaFile("The Opus audio stream is damaged.".into()));
    }

    if !mono_buf.is_empty() {
        let frac = if finished_normally {
            1.0
        } else {
            match opened.total_frames {
                Some(total) => (heard + mono_buf.len() as u64) as f64 / total.max(1) as f64,
                None => 1.0,
            }
        };
        emit(&mut mono_buf, &mut heard, &mut given, &mut last_progress, frac);
    } else if finished_normally && last_progress < 1.0 {
        progress(1.0);
    }

    let expected_total = (heard * u64::from(RATE) / u64::from(source_rate)) as usize;
    let remaining = expected_total.saturating_sub(given);
    if remaining > 0 {
        let mut tail = resampler.flush();
        tail.truncate(remaining);
        if !tail.is_empty() {
            on_piece(tail);
        }
    }
    Ok(())
}

struct MfSession {
    com_initialized: bool,
}

impl MfSession {
    fn start() -> Result<Self> {
        // SAFETY: joins COM apartment and starts Media Foundation balanced on Drop.
        let com_hr = unsafe { CoInitializeEx(None, COINIT_MULTITHREADED) };
        let com_initialized = com_hr.is_ok();
        let mf_res = unsafe { MFStartup(MF_VERSION, MFSTARTUP_FULL) };
        if let Err(err) = mf_res {
            if com_initialized {
                unsafe { CoUninitialize() };
            }
            return Err(ListenError::Runtime(format!("Windows Media Foundation couldn't start: {err}")));
        }
        Ok(Self { com_initialized })
    }
}

impl Drop for MfSession {
    fn drop(&mut self) {
        // SAFETY: matches MFStartup and CoInitializeEx in MfSession::start.
        unsafe {
            let _ = MFShutdown();
            if self.com_initialized {
                CoUninitialize();
            }
        }
    }
}

fn open_mf_reader(path: &Path) -> Result<IMFSourceReader> {
    let url = HSTRING::from(path);
    // SAFETY: MFStartup is active and `url` is a valid wide path string.
    unsafe { MFCreateSourceReaderFromURL(&url, None) }.map_err(|err| {
        let code = err.code().0 as u32;
        if code == HR_NOT_FOUND_1 || code == HR_NOT_FOUND_2 {
            ListenError::MediaFile(gone_message(path))
        } else if code == HR_UNSUPPORTED_BYTE_STREAM || code == HR_UNSUPPORTED_SCHEME || code == HR_UNSUPPORTED_FORMAT {
            ListenError::MediaFile(unsupported_message(path))
        } else {
            ListenError::MediaFile(format!("Windows couldn't open {}, error 0x{code:08X}.", file_name_text(path)))
        }
    })
}

fn select_float_audio(reader: &IMFSourceReader, path: &Path) -> Result<(u32, usize)> {
    let res: windows::core::Result<(u32, usize)> = (|| unsafe {
        reader.SetStreamSelection(MF_SOURCE_READER_ALL_STREAMS.0 as u32, false)?;
        reader.SetStreamSelection(MF_SOURCE_READER_FIRST_AUDIO_STREAM.0 as u32, true)?;
        let media_type: IMFMediaType = MFCreateMediaType()?;
        media_type.SetGUID(&MF_MT_MAJOR_TYPE, &MFMediaType_Audio)?;
        media_type.SetGUID(&MF_MT_SUBTYPE, &MFAudioFormat_Float)?;
        reader.SetCurrentMediaType(MF_SOURCE_READER_FIRST_AUDIO_STREAM.0 as u32, None, &media_type)?;
        current_mf_format(reader)
    })();
    res.map_err(|err| {
        let code = err.code().0 as u32;
        if code == HR_INVALID_STREAM_NUMBER {
            ListenError::MediaFile(format!("{} has no sound to transcribe.", file_name_text(path)))
        } else if code == HR_INVALID_MEDIA_TYPE || code == HR_NO_DECODER {
            ListenError::MediaFile(format!("Windows can't play the sound in {}. {}", file_name_text(path), tip()))
        } else {
            ListenError::MediaFile(format!(
                "Windows couldn't read the sound in {}, error 0x{code:08X}.",
                file_name_text(path)
            ))
        }
    })
}

/// # Safety
/// `reader` must have an active audio stream selected.
unsafe fn current_mf_format(reader: &IMFSourceReader) -> windows::core::Result<(u32, usize)> {
    // SAFETY: queries current audio media type rate and channel count.
    unsafe {
        let current = reader.GetCurrentMediaType(MF_SOURCE_READER_FIRST_AUDIO_STREAM.0 as u32)?;
        let rate = current.GetUINT32(&MF_MT_AUDIO_SAMPLES_PER_SECOND)?;
        if rate == 0 {
            return Err(windows::core::Error::from(windows::Win32::Foundation::E_INVALIDARG));
        }
        let channels = (current.GetUINT32(&MF_MT_AUDIO_NUM_CHANNELS)? as usize).max(1);
        Ok((rate, channels))
    }
}

fn mf_duration(reader: &IMFSourceReader) -> f64 {
    // SAFETY: reads optional presentation duration (100 ns units).
    let Ok(prop) = (unsafe { reader.GetPresentationAttribute(MF_SOURCE_READER_MEDIASOURCE.0 as u32, &MF_PD_DURATION) })
    else {
        return 0.0;
    };
    u64::try_from(&prop).map(|ticks| ticks as f64 / 1e7).unwrap_or(0.0)
}

fn read_mf_all(
    reader: &IMFSourceReader,
    mut rate: u32,
    mut channels: usize,
    duration: f64,
    progress: &mut dyn FnMut(f64),
    cancelled: &mut dyn FnMut() -> bool,
    on_piece: &mut dyn FnMut(Vec<f32>),
) -> Result<()> {
    if rate == 0 {
        return Err(ListenError::MediaFile("Windows reported a zero sample rate for the audio.".into()));
    }
    let mut resampler = Resampler::new(rate);
    let mut blocks: Vec<u8> = Vec::new();
    let mut heard = 0.0f64;
    let mut given = 0usize;
    let mut last_progress = 0.0f64;

    let mut convert = |blocks: &mut Vec<u8>,
                       resampler: &mut Resampler,
                       rate: u32,
                       channels: usize,
                       heard: &mut f64,
                       given: &mut usize,
                       last_progress: &mut f64,
                       emit_piece: &mut dyn FnMut(Vec<f32>)| {
        if blocks.is_empty() {
            return;
        }
        let sound = mono_from_f32_bytes(blocks, channels);
        blocks.clear();
        *heard += sound.len() as f64 * f64::from(RATE) / f64::from(rate);
        let piece = resampler.process(&sound);
        *given += piece.len();
        if duration > 0.0 {
            let frac = (*heard / f64::from(RATE) / duration).clamp(*last_progress, 1.0);
            *last_progress = frac;
            progress(frac);
        }
        if !piece.is_empty() {
            emit_piece(piece);
        }
    };

    while !cancelled() {
        let mut flags = 0u32;
        let mut sample = None;
        // SAFETY: reads the next decoded float32 audio sample from the first audio stream.
        unsafe {
            reader.ReadSample(
                MF_SOURCE_READER_FIRST_AUDIO_STREAM.0 as u32,
                0,
                None,
                Some(&mut flags),
                None,
                Some(&mut sample),
            )
        }
        .map_err(|err| {
            ListenError::MediaFile(format!(
                "Windows stopped partway through the file (0x{:08X}). It may be damaged.",
                err.code().0 as u32
            ))
        })?;

        if flags & MF_SOURCE_READERF_ERROR.0 as u32 != 0 {
            return Err(ListenError::MediaFile("Windows stopped partway through the file. It may be damaged.".into()));
        }
        if flags & MF_SOURCE_READERF_CURRENTMEDIATYPECHANGED.0 as u32 != 0 {
            convert(&mut blocks, &mut resampler, rate, channels, &mut heard, &mut given, &mut last_progress, on_piece);
            let target = heard.round() as usize;
            if target > given {
                let mut tail = resampler.flush();
                tail.truncate(target - given);
                if !tail.is_empty() {
                    on_piece(tail);
                }
                given = target;
            }
            (rate, channels) = unsafe { current_mf_format(reader) }
                .map_err(|err| ListenError::Runtime(format!("Couldn't read new audio format: {err}")))?;
            resampler = Resampler::new(rate);
        }
        if let Some(sample) = sample {
            // SAFETY: converts sample to contiguous buffer, locks bytes, copies, and unlocks.
            let raw = unsafe {
                let buffer = sample
                    .ConvertToContiguousBuffer()
                    .map_err(|e| ListenError::Runtime(format!("Couldn't read audio buffer: {e}")))?;
                let mut ptr = std::ptr::null_mut();
                let mut len = 0u32;
                buffer
                    .Lock(&mut ptr, None, Some(&mut len))
                    .map_err(|e| ListenError::Runtime(format!("Couldn't lock audio buffer: {e}")))?;
                let copied = if ptr.is_null() || len == 0 {
                    Vec::new()
                } else {
                    std::slice::from_raw_parts(ptr, len as usize).to_vec()
                };
                let _ = buffer.Unlock();
                copied
            };
            blocks.extend_from_slice(&raw);
            let piece_bytes =
                PIECE_SECONDS.saturating_mul(rate as usize).saturating_mul(channels).saturating_mul(FLOAT_BYTES);
            if blocks.len() >= piece_bytes {
                convert(
                    &mut blocks,
                    &mut resampler,
                    rate,
                    channels,
                    &mut heard,
                    &mut given,
                    &mut last_progress,
                    on_piece,
                );
            }
        }
        if flags & MF_SOURCE_READERF_ENDOFSTREAM.0 as u32 != 0 {
            break;
        }
    }

    convert(&mut blocks, &mut resampler, rate, channels, &mut heard, &mut given, &mut last_progress, on_piece);
    let target = heard.round() as usize;
    if target > given {
        let mut tail = resampler.flush();
        tail.truncate(target - given);
        if !tail.is_empty() {
            on_piece(tail);
        }
    }
    Ok(())
}

fn mono_from_f32_bytes(raw: &[u8], channels: usize) -> Vec<f32> {
    let ch = channels.max(1);
    let floats = raw.len() / 4;
    let frames = floats / ch;
    let mut out = Vec::with_capacity(frames);
    let scale = 1.0 / ch as f32;
    for frame in 0..frames {
        let mut sum = 0.0f32;
        for c in 0..ch {
            let off = (frame * ch + c) * 4;
            sum += f32::from_le_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]]);
        }
        out.push(sum * scale);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use ogg::writing::{PacketWriteEndInfo, PacketWriter};
    use rusty_opus::{Application, OpusEncoder};
    use std::f64::consts::PI;
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    fn scratch_dir(tag: &str) -> PathBuf {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "skryb-listen-media-{tag}-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn fixture(name: &str) -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests").join("fixtures").join(name)
    }

    fn peak_hz(audio: &[f32]) -> f64 {
        let n = 1usize << audio.len().min(RATE as usize).ilog2();
        let mut re: Vec<f64> = audio[..n].iter().map(|&x| f64::from(x)).collect();
        let mut im = vec![0.0f64; n];
        let mut j = 0usize;
        for i in 1..n {
            let mut bit = n >> 1;
            while j & bit != 0 {
                j ^= bit;
                bit >>= 1;
            }
            j ^= bit;
            if i < j {
                re.swap(i, j);
                im.swap(i, j);
            }
        }
        let mut len = 2;
        while len <= n {
            let half = len / 2;
            let step = -2.0 * PI / len as f64;
            for start in (0..n).step_by(len) {
                for k in 0..half {
                    let angle = step * k as f64;
                    let (wr, wi) = (angle.cos(), angle.sin());
                    let u_r = re[start + k];
                    let u_i = im[start + k];
                    let v_r = re[start + k + half] * wr - im[start + k + half] * wi;
                    let v_i = re[start + k + half] * wi + im[start + k + half] * wr;
                    re[start + k] = u_r + v_r;
                    im[start + k] = u_i + v_i;
                    re[start + k + half] = u_r - v_r;
                    im[start + k + half] = u_i - v_i;
                }
            }
            len <<= 1;
        }
        let (best_k, _) =
            (1..n / 2).map(|k| (k, re[k] * re[k] + im[k] * im[k])).max_by(|a, b| a.1.total_cmp(&b.1)).unwrap();
        best_k as f64 * f64::from(RATE) / n as f64
    }

    fn write_wav_pcm16(path: &Path, rate: u32, channels: u16, interleaved: &[f32]) {
        let data_bytes = (interleaved.len() * 2) as u32;
        let frame_bytes = channels * 2;
        let mut out = Vec::with_capacity(44 + data_bytes as usize);
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&(36 + data_bytes).to_le_bytes());
        out.extend_from_slice(b"WAVEfmt ");
        out.extend_from_slice(&16u32.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&channels.to_le_bytes());
        out.extend_from_slice(&rate.to_le_bytes());
        out.extend_from_slice(&(rate * u32::from(frame_bytes)).to_le_bytes());
        out.extend_from_slice(&frame_bytes.to_le_bytes());
        out.extend_from_slice(&16u16.to_le_bytes());
        out.extend_from_slice(b"data");
        out.extend_from_slice(&data_bytes.to_le_bytes());
        for &s in interleaved {
            let pcm = (s.clamp(-1.0, 1.0) * 32767.0) as i16;
            out.extend_from_slice(&pcm.to_le_bytes());
        }
        fs::write(path, out).unwrap();
    }

    fn write_ogg_opus(path: &Path, rate: u32, seconds: usize, freq: f64) {
        let total = rate as usize * seconds;
        let pcm: Vec<f32> =
            (0..total).map(|i| (0.3 * (2.0 * PI * freq * i as f64 / f64::from(rate)).sin()) as f32).collect();
        let mut enc = OpusEncoder::new(rate as i32, 1, Application::Audio).unwrap();
        enc.bitrate_bps = 32_000;
        let frame = rate as usize / 50; // 20 ms
        let pre_skip: u16 = 312;
        let serial = 0x534B_5259u32;

        let mut head = Vec::new();
        head.extend_from_slice(b"OpusHead");
        head.push(1);
        head.push(1);
        head.extend_from_slice(&pre_skip.to_le_bytes());
        head.extend_from_slice(&rate.to_le_bytes());
        head.extend_from_slice(&0i16.to_le_bytes());
        head.push(0);

        let mut tags = Vec::new();
        tags.extend_from_slice(b"OpusTags");
        tags.extend_from_slice(&5u32.to_le_bytes());
        tags.extend_from_slice(b"skryb");
        tags.extend_from_slice(&0u32.to_le_bytes());

        let file = File::create(path).unwrap();
        let mut writer = PacketWriter::new(file);
        writer.write_packet(head, serial, PacketWriteEndInfo::EndPage, 0).unwrap();
        writer.write_packet(tags, serial, PacketWriteEndInfo::EndPage, 0).unwrap();

        let granule_step = (frame as u64 * 48_000) / u64::from(rate);
        let mut granule = 0u64;
        let mut pkt_buf = [0u8; 1500];
        let chunks: Vec<&[f32]> = pcm.chunks_exact(frame).collect();
        for (idx, chunk) in chunks.iter().enumerate() {
            let n = enc.encode(chunk, frame, &mut pkt_buf).unwrap();
            granule += granule_step;
            let info =
                if idx + 1 == chunks.len() { PacketWriteEndInfo::EndStream } else { PacketWriteEndInfo::NormalPacket };
            writer.write_packet(pkt_buf[..n].to_vec(), serial, info, granule).unwrap();
        }
    }

    #[test]
    fn video_mp4_sound_comes_out_as_16_khz_mono() {
        let path = fixture("tone-440hz.mp4");
        check(&path).unwrap();
        let audio = decode_audio(&path, |_| {}, || false).unwrap();
        assert!((audio.len() as f64 / f64::from(RATE) - 2.0).abs() < 0.1);
        assert!((peak_hz(&audio) - 440.0).abs() < 2.0);
    }

    #[test]
    fn stereo_wav_at_another_rate_is_mixed_down_and_resampled_with_monotonic_progress() {
        let dir = scratch_dir("wav-stereo");
        let path = dir.join("تقریر stereo.wav");
        let mut stereo = Vec::with_capacity(44_100 * 3 * 2);
        for i in 0..44_100 * 3 {
            let s = (0.3 * (2.0 * PI * 300.0 * i as f64 / 44_100.0).sin()) as f32;
            stereo.push(s);
            stereo.push(s);
        }
        write_wav_pcm16(&path, 44_100, 2, &stereo);
        let mut shares = Vec::new();
        let audio = decode_audio(&path, |p| shares.push(p), || false).unwrap();
        assert_eq!(audio.len(), 3 * RATE as usize);
        assert!((peak_hz(&audio) - 300.0).abs() < 2.0);
        assert!(!shares.is_empty());
        assert!(shares.windows(2).all(|w| w[0] <= w[1]) && *shares.last().unwrap() <= 1.0);
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn voice_messages_in_opus_and_vorbis_ogg_decode_cleanly() {
        let dir = scratch_dir("ogg");
        for (name, rate) in [("PTT-20261223-WA0007.opus", 48_000u32), ("رسالة صوتية.ogg", 16_000u32)] {
            let path = dir.join(name);
            write_ogg_opus(&path, rate, 4, 300.0);
            check(&path).unwrap();
            let mut shares = Vec::new();
            let audio = decode_audio(&path, |p| shares.push(p), || false).unwrap();
            assert!(
                (audio.len() as i64 - 4 * i64::from(RATE)).abs() < (RATE / 20) as i64,
                "{name}: len={}",
                audio.len()
            );
            assert!((peak_hz(&audio[RATE as usize / 2..]) - 300.0).abs() < 3.0, "{name}");
            assert!(shares.windows(2).all(|w| w[0] <= w[1]));
            assert_eq!(shares.last().copied(), Some(1.0));
        }

        // Ogg Vorbis fixture (44.1 kHz, 2s, 300 Hz).
        let vorbis_path = fixture("tone-300hz-vorbis.ogg");
        check(&vorbis_path).unwrap();
        let mut shares = Vec::new();
        let audio = decode_audio(&vorbis_path, |p| shares.push(p), || false).unwrap();
        assert!((audio.len() as i64 - 2 * i64::from(RATE)).abs() < (RATE / 20) as i64);
        assert!((peak_hz(&audio) - 300.0).abs() < 3.0);
        assert!(shares.windows(2).all(|w| w[0] <= w[1]));
        assert_eq!(shares.last().copied(), Some(1.0));
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn a_file_is_read_by_what_is_in_it_whatever_its_name_says() {
        let dir = scratch_dir("misnamed");
        let tone: Vec<f32> =
            (0..RATE * 2).map(|i| (0.3 * (2.0 * PI * 440.0 * f64::from(i) / f64::from(RATE)).sin()) as f32).collect();
        write_wav_pcm16(&dir.join("wav"), RATE, 1, &tone);
        crate::flac::write_flac_f32(&dir.join("flac"), &tone, RATE).unwrap();
        write_ogg_opus(&dir.join("opus"), 48_000, 2, 440.0);
        fs::copy(fixture("tone-440hz.mp3"), dir.join("mp3")).unwrap();
        fs::copy(fixture("tone-440hz.mp4"), dir.join("mp4")).unwrap();
        for kind in ["wav", "flac", "opus", "mp3", "mp4"] {
            for ending in ["ogg", "opus", "OGA", "mp3", "wav", "flac", "m4a", "mp4", "mkv", "wma"] {
                let path = dir.join(format!("{kind} as.{ending}"));
                fs::copy(dir.join(kind), &path).unwrap();
                check(&path).unwrap_or_else(|error| panic!("{kind} named .{ending}: {error}"));
                let audio = decode_audio(&path, |_| {}, || false).unwrap();
                assert!((audio.len() as f64 / f64::from(RATE) - 2.0).abs() < 0.2, "{kind} named .{ending}");
                assert!((peak_hz(&audio) - 440.0).abs() < 3.0, "{kind} named .{ending}");
            }
        }
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn broken_or_missing_ogg_and_mp4_files_return_plain_errors() {
        let dir = scratch_dir("broken");
        let missing_ogg = dir.join("note.ogg");
        let err = check(&missing_ogg).unwrap_err().to_string();
        assert!(err.contains("note.ogg isn't there any more."), "{err}");

        for content in [b"OggS but not really".as_slice(), b"RIFF but not really", b"ID3 but not really", b""] {
            fs::write(&missing_ogg, content).unwrap();
            for err in [check(&missing_ogg).unwrap_err(), decode_audio(&missing_ogg, |_| {}, || false).unwrap_err()] {
                let err = err.to_string();
                assert!(err.contains("couldn't read the sound in note.ogg"), "{err}");
            }
        }

        let missing_mp4 = dir.join("meeting.mp4");
        let err = check(&missing_mp4).unwrap_err().to_string();
        assert!(err.contains("isn't there any more."), "{err}");

        fs::write(&missing_mp4, b"this is not a video at all").unwrap();
        let err = check(&missing_mp4).unwrap_err().to_string();
        assert!(err.contains("Skryb can't read .mp4 files yet. MP4, MOV, MKV, WebM"), "{err}");
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn cancellation_stops_early_and_long_11025_wav_keeps_its_end() {
        let dir = scratch_dir("cancel");
        let long_wav = dir.join("long.wav");
        write_wav_pcm16(&long_wav, RATE, 1, &vec![0.0f32; RATE as usize * 60]);
        let mut checks = 0usize;
        let partial = decode_audio(
            &long_wav,
            |_| {},
            || {
                checks += 1;
                checks > 3
            },
        )
        .unwrap();
        assert!(partial.len() < RATE as usize * 60);

        let phone_wav = dir.join("phone call.wav");
        write_wav_pcm16(&phone_wav, 11_025, 1, &vec![0.0f32; 11_025 * 60]);
        let full = decode_audio(&phone_wav, |_| {}, || false).unwrap();
        assert_eq!(full.len(), RATE as usize * 60);
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn damaged_trailing_ogg_page_still_delivers_decoded_opus_and_vorbis_audio() {
        let dir = scratch_dir("ogg-damaged-tail");

        // Write realistic multi-page Ogg Opus (one page per 0.5s) for both short (< 5.46s OGG_BLOCK_SAMPLES)
        // and longer (> 5.46s) voice notes, then corrupt/truncate the final page.
        for seconds in [3usize, 8usize] {
            let path = dir.join(format!("voice-{seconds}s.opus"));
            let rate = 48_000u32;
            let total = rate as usize * seconds;
            let pcm: Vec<f32> =
                (0..total).map(|i| (0.3 * (2.0 * PI * 300.0 * i as f64 / f64::from(rate)).sin()) as f32).collect();
            let mut enc = OpusEncoder::new(rate as i32, 1, Application::Audio).unwrap();
            enc.bitrate_bps = 32_000;
            let frame = rate as usize / 50; // 20 ms
            let pre_skip: u16 = 312;
            let serial = 0x534B_5259u32;
            let mut head = Vec::new();
            head.extend_from_slice(b"OpusHead");
            head.push(1);
            head.push(1);
            head.extend_from_slice(&pre_skip.to_le_bytes());
            head.extend_from_slice(&rate.to_le_bytes());
            head.extend_from_slice(&0i16.to_le_bytes());
            head.push(0);
            let mut tags = Vec::new();
            tags.extend_from_slice(b"OpusTags");
            tags.extend_from_slice(&5u32.to_le_bytes());
            tags.extend_from_slice(b"skryb");
            tags.extend_from_slice(&0u32.to_le_bytes());
            {
                let file = File::create(&path).unwrap();
                let mut writer = PacketWriter::new(file);
                writer.write_packet(head, serial, PacketWriteEndInfo::EndPage, 0).unwrap();
                writer.write_packet(tags, serial, PacketWriteEndInfo::EndPage, 0).unwrap();
                let mut granule = 0u64;
                let mut pkt_buf = [0u8; 1500];
                let chunks: Vec<&[f32]> = pcm.chunks_exact(frame).collect();
                for (idx, chunk) in chunks.iter().enumerate() {
                    let n = enc.encode(chunk, frame, &mut pkt_buf).unwrap();
                    granule += frame as u64;
                    let info = if idx + 1 == chunks.len() {
                        PacketWriteEndInfo::EndStream
                    } else if (idx + 1) % 25 == 0 {
                        PacketWriteEndInfo::EndPage
                    } else {
                        PacketWriteEndInfo::NormalPacket
                    };
                    writer.write_packet(pkt_buf[..n].to_vec(), serial, info, granule).unwrap();
                }
            }

            let mut bytes = fs::read(&path).unwrap();
            let keep = bytes.len() - 60;
            bytes.truncate(keep);
            bytes.extend_from_slice(
                b"OggS\x00\x04\x00\x00\x00\x00\x00\x00\x00\x00\x59\x52\x4b\x53\x99\x00\x00\x00\xde\xad\xbe\xef\x01\xff",
            );
            fs::write(&path, &bytes).unwrap();

            let audio =
                decode_audio(&path, |_| {}, || false).expect("damaged trailing Opus page must return decoded sound");
            assert!(
                audio.len() > (seconds - 1) * RATE as usize,
                "lost audio for {seconds}s Opus note: got {} samples",
                audio.len()
            );
            assert!((peak_hz(&audio[RATE as usize / 2..]) - 300.0).abs() < 5.0);
        }

        // Ogg Vorbis followed by a damaged trailing Ogg page must hand over all decoded audio.
        let vorbis_copy = dir.join("damaged-vorbis.ogg");
        let mut vbytes = fs::read(fixture("tone-300hz-vorbis.ogg")).unwrap();
        vbytes.extend_from_slice(
            b"OggS\x00\x04\x00\x00\x00\x00\x00\x00\x00\x00\x01\x00\x00\x00\x99\x00\x00\x00\xba\xad\xf0\x0d\x01\xff",
        );
        fs::write(&vorbis_copy, &vbytes).unwrap();
        let vaudio = decode_audio(&vorbis_copy, |_| {}, || false)
            .expect("damaged trailing Vorbis page must return decoded sound");
        assert!(vaudio.len() > RATE as usize, "lost Vorbis audio: got {} samples", vaudio.len());
        assert!((peak_hz(&vaudio) - 300.0).abs() < 5.0);

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn decodes_ogg_flac_container() {
        let dir = scratch_dir("ogg-flac");
        let raw_flac = dir.join("tone.flac");
        let samples: Vec<f32> = (0..RATE as usize * 2)
            .map(|i| (0.4 * (2.0 * PI * 300.0 * i as f64 / f64::from(RATE)).sin()) as f32)
            .collect();
        crate::flac::write_flac_f32(&raw_flac, &samples, RATE).unwrap();
        let flac_bytes = fs::read(&raw_flac).unwrap();
        assert_eq!(&flac_bytes[..4], b"fLaC");

        // Parse metadata blocks and audio frames from raw FLAC so we can wrap them in standard Ogg FLAC 1.0 mapping.
        let mut pos = 4usize;
        let mut metadata_packets: Vec<Vec<u8>> = Vec::new();
        loop {
            let header = flac_bytes[pos];
            let is_last = (header & 0x80) != 0;
            let len = ((flac_bytes[pos + 1] as usize) << 16)
                | ((flac_bytes[pos + 2] as usize) << 8)
                | (flac_bytes[pos + 3] as usize);
            metadata_packets.push(flac_bytes[pos..pos + 4 + len].to_vec());
            pos += 4 + len;
            if is_last {
                break;
            }
        }
        // Build Ogg FLAC 1.0 first packet: \x7fFLAC + major(1) + minor(0) + num_extra_headers(u16 BE) + fLaC + STREAMINFO.
        let mut first_pkt = Vec::new();
        first_pkt.extend_from_slice(b"\x7fFLAC");
        first_pkt.push(1);
        first_pkt.push(0);
        first_pkt.extend_from_slice(&((metadata_packets.len() - 1) as u16).to_be_bytes());
        first_pkt.extend_from_slice(b"fLaC");
        first_pkt.extend_from_slice(&metadata_packets[0]);

        let ogg_flac = dir.join("tone-flac.oga");
        {
            let file = File::create(&ogg_flac).unwrap();
            let mut writer = PacketWriter::new(file);
            let serial = 0x464C_4143u32;
            writer.write_packet(first_pkt, serial, PacketWriteEndInfo::EndPage, 0).unwrap();
            for meta in &metadata_packets[1..] {
                writer.write_packet(meta.clone(), serial, PacketWriteEndInfo::EndPage, 0).unwrap();
            }
            // Write remaining FLAC audio frames as one Ogg packet (valid for stream reader).
            writer
                .write_packet(flac_bytes[pos..].to_vec(), serial, PacketWriteEndInfo::EndStream, samples.len() as u64)
                .unwrap();
        }

        check(&ogg_flac).expect("Ogg FLAC must pass upfront check");
        let decoded = decode_audio(&ogg_flac, |_| {}, || false).expect("Ogg FLAC must decode cleanly");
        assert_eq!(decoded.len(), samples.len());
        assert!((peak_hz(&decoded) - 300.0).abs() < 5.0, "expected 300 Hz peak, got {}", peak_hz(&decoded));
        let _ = fs::remove_dir_all(dir);
    }
}
