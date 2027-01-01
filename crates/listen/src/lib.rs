//! Meeting audio capture, FLAC streaming and repair, media decoding, video thumbnails, mixed WAV playback,
//! Silero speech detection, and Nemotron-3 speaker diarization.

pub mod capture;
pub mod cpu_diarizer;
pub mod cpu_diarizer_pack;
pub mod diarization;
pub mod error;
pub mod flac;
pub mod media_file;
pub mod playback;
pub mod resample;
pub mod silero;
pub mod thumbnail;

pub use capture::{
    AudioBackend, AudioStream, Capture, CaptureError, OutputState, Track, WindowsAudioBackend, pick_output,
};
pub use cpu_diarizer::{
    CpuDiarizer, CpuDiarizerEngine, CpuLevel, engine_threads, find_cpu_diarizer_dll, validate_diarizer_pack,
};
pub use cpu_diarizer_pack::{
    FullSize, Gguf, PACK_DIRECTORY_NAME, PackWriter, SMALL_DIARIZER_WEIGHTS, is_readable_pack, load_packed, pack,
    pack_weights, packed_once, read_pack_f32, rows_in_8_bits,
};
pub use diarization::{
    ChunkSizes, DiarizerBackend, DiarizerStream, GpuDiarizerEngine, NativeDiarizer, OFFLINE_SIZES, STEP_ROWS,
    SpeakerCache, StreamingFeatures, slaney_mel_filters, speaker_cache_settings,
};
pub use error::{ListenError, Result};
pub use flac::{
    FlacInfo, FlacWriter, as_pcm, flac_info, is_being_written, read_flac_mono_f32, repair_missing_length,
    write_flac_f32,
};
pub use media_file::{check as check_media_file, decode_audio, decode_pieces};
pub use playback::{
    ByteRange, CHUNK_SAMPLES, Recording, TRACKS, WAV_HEADER_BYTES, WavBytes, mixed, parse_byte_range, recording,
    wav_bytes, wav_header,
};
pub use resample::{RATE, Resampler};
pub use silero::{Labeller, ONE_SPEAKER_WARNING, SILENCE, Silero, Vad};
pub use thumbnail::{
    JPEG_QUALITY, LONG_EDGE, THUMBNAIL_JPG, grab_shell_thumbnail, save_shell_thumbnail, save_thumbnail,
};
