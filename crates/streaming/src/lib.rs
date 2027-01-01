//! Native live streaming speech-to-text pipeline, Parakeet streaming, and cache-aware Nemotron streaming.

pub mod agreement;
pub mod chunker;
pub mod controller;
pub mod engine;
pub mod error;
pub mod fast_conformer;
pub mod mel;
pub mod nemo_reader;
pub mod nemotron;
pub mod parakeet;
pub mod rnnt;
pub mod writer;

pub use agreement::{CommitDecision, LocalAgreementPolicy};
pub use chunker::{AudioChunker, iter_chunks};
pub use controller::{AudioRecorder, LiveStreamingController, OnComplete, StreamCompletion};
pub use engine::{
    AudioSegment, SAMPLE_RATE, StreamingEngine, StreamingSession, StreamingUpdate, TranscriptionResult,
    in_known_letters,
};
pub use error::{Result, StreamingError};
pub use fast_conformer::{
    CausalConvModule, CausalConvSubsampling, ConformerFeedForward, ConvNorm, DEFAULT_ATT_LEFT, DEFAULT_ATT_RIGHT,
    DEFAULT_CONV_KERNEL, DEFAULT_D_FF, DEFAULT_D_MODEL, DEFAULT_N_HEADS, DEFAULT_N_LAYERS, DEFAULT_N_MELS,
    DEFAULT_SUBSAMPLING_CHANNELS, EncoderCache, FastConformerConfig, FastConformerEncoder, FastConformerLayer,
    LayerNorm, Linear, RelPositionMha, causal_subsample_len, chunked_limited_mask, sinusoidal_relative_positions,
};
pub use mel::{CausalLogMel, LogMelConfig, MelSpectrogram, slaney_mel_filterbank, symmetric_hann_window};
pub use nemo_reader::{
    DType, NemoArchive, NemoModelConfig, PyTorchZipCheckpoint, ReadSeek, SentencePieceVocab, SliceReader, TensorData,
    TensorMeta, bf16_to_f32, f16_to_f32, parse_model_config_yaml, parse_pytorch_pickle, remap_state_dict_key,
};
pub use nemotron::{
    NemotronConfig, NemotronModel, NemotronStreamingEngine, NemotronStreamingSession, TokenVocab,
    find_cached_nemotron_nemo, words_committed_text,
};
pub use parakeet::{
    DEFAULT_CADENCE_SECONDS, DEFAULT_MAX_WINDOW_SECONDS, PARAKEET_FRAME_SECONDS, ParakeetDecodeOutput, ParakeetDevice,
    ParakeetFrameDecoder, ParakeetStreamingConfig, ParakeetStreamingEngine, ParakeetStreamingSession, TokenFrame,
    WordSpan, token_frames_to_word_spans,
};
pub use rnnt::{
    DEFAULT_BLANK_ID, DEFAULT_JOINT_HIDDEN, DEFAULT_MAX_SYMBOLS_PER_STEP, DEFAULT_PRED_HIDDEN, DEFAULT_PRED_LAYERS,
    DEFAULT_VOCAB_SIZE, LstmLayer, RnntConfig, RnntDecodeState, RnntJoint, RnntLstmState, RnntPredictionNet,
    rnnt_greedy_decode, rnnt_greedy_walk,
};
pub use writer::{StreamingOutputWriter, TextOutputHandler};
