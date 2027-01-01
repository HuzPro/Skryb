//! Native Roman Urdu speech-to-text (Whisper-large-v3-turbo) and punctuation restoration.

pub mod error;
pub mod kept;
pub mod mel;
pub mod onnx;
pub mod punctuation;
pub mod roman_urdu;
pub mod safetensors;
pub mod tokenizer;
pub mod whisper;

pub use error::{Result, UrduError};
pub use kept::{DEFAULT_KEEP_DURATION, KeptUrduModel};
pub use mel::{
    ENCODER_WINDOW_FRAMES, ENCODER_WINDOW_SAMPLES, HOP_LENGTH, N_FFT, N_MELS, SAMPLE_RATE, WhisperMel,
    log_mel_features, log_mel_spectrogram, remove_word_loop, split_into_encoder_windows, transcribe_in_windows,
};
pub use onnx::{MAX_ONNX_FILE_BYTES, OnnxDataType, OnnxGraph, OnnxModel, OnnxNode, OnnxTensor};
pub use punctuation::{
    CnnBiLstmPunctuator, MODEL_FP32_FILENAME, MODEL_INT8_FILENAME, PUNCTUATION_MODEL_NAME, PUNCTUATION_MODEL_URL,
    PunctuationBackend, PunctuationStage, UnigramTokenizer, VOCAB_FILENAME, decompress_bzip2, extract_tar_bz2_safely,
    extract_tar_safely, has_terminal_punctuation, model_dir_is_complete,
};
pub use roman_urdu::{heard_language, reads_as_urdu, romanize, urdu_spelling};
pub use safetensors::{DType, MAX_HEADER_BYTES, SafetensorsReader, TensorInfo};
pub use tokenizer::{WhisperGenerationConfig, WhisperTokenizer};
pub use whisper::{
    CrossAttentionCache, DecoderKvCache, NativeRomanUrduAsr, ROMAN_URDU_MODEL_NAME, ROMAN_URDU_REPO_ID,
    ROMAN_URDU_REVISION, ROMAN_URDU_SIZE_MB, RomanUrduBackend, RomanUrduOn, URDU_LANGUAGES, WhisperConfig,
    WhisperEngine, WhisperFile, WhisperModel, roman_urdu_snapshot_dir,
};
