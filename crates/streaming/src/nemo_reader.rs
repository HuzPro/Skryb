//! Safe pure-Rust `.nemo` tar, YAML, SentencePiece, and PyTorch ZIP/pickle tensor reader.

use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::io::{Cursor, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use flate2::read::{DeflateDecoder, GzDecoder};

use crate::error::{Result, StreamingError};

const TAR_BLOCK: usize = 512;
const MAX_CONFIG_BYTES: usize = 4 * 1024 * 1024;
const MAX_TOKENIZER_BYTES: usize = 64 * 1024 * 1024;
const MAX_PICKLE_BYTES: usize = 64 * 1024 * 1024;
const MAX_TENSOR_BYTES: usize = 512 * 1024 * 1024;
const MAX_TAR_ENTRY_BYTES: u64 = 4 * 1024 * 1024 * 1024;
const MAX_IN_MEMORY_CKPT_BYTES: u64 = 64 * 1024 * 1024;
const MAX_PICKLE_OPS: usize = 2_000_000;
const MAX_PICKLE_STACK: usize = 65_536;
const MAX_PICKLE_DEPTH: usize = 64;
const MAX_PICKLE_NODES: usize = 500_000;
const MAX_ENCODER_LAYERS: usize = 128;
const MAX_PRED_LAYERS: usize = 16;
const INITIAL_READ_CAP: usize = 65_536;

const ZIP_EOCD_SIG: u32 = 0x0605_4b50;
const ZIP64_EOCD_LOCATOR_SIG: u32 = 0x0706_4b50;
const ZIP64_EOCD_SIG: u32 = 0x0606_4b50;
const ZIP_CD_SIG: u32 = 0x0201_4b50;
const ZIP_LFH_SIG: u32 = 0x0403_4b50;
const ZIP_METHOD_STORED: u16 = 0;
const ZIP_METHOD_DEFLATED: u16 = 8;

const PREDICTION_PREFIX: &str = "decoder.prediction.";
const LSTM_PREFIX: &str = "decoder.prediction.dec_rnn.lstm.";
const WORD_BOUNDARY: char = '\u{2581}';

static TEMP_SPOOL_SEQ: AtomicU64 = AtomicU64::new(1);

/// Element data types supported when decoding PyTorch checkpoint storage blobs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DType {
    F32,
    F16,
    BF16,
    F64,
    I64,
    I32,
    I16,
    I8,
    U8,
    Bool,
}

impl DType {
    /// Storage width of one element in bytes.
    pub const fn byte_size(self) -> usize {
        match self {
            Self::F32 | Self::I32 => 4,
            Self::F16 | Self::BF16 | Self::I16 => 2,
            Self::F64 | Self::I64 => 8,
            Self::I8 | Self::U8 | Self::Bool => 1,
        }
    }
}

/// Metadata for a single tensor reconstructed from `data.pkl`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorMeta {
    pub dtype: DType,
    pub storage_key: String,
    pub storage_numel: usize,
    pub storage_offset: usize,
    pub shape: Vec<usize>,
    pub strides: Vec<usize>,
}

impl TensorMeta {
    /// Total number of elements in the tensor.
    pub fn numel(&self) -> Result<usize> {
        self.shape.iter().try_fold(1usize, |acc, &dim| {
            acc.checked_mul(dim).ok_or_else(|| StreamingError::Pickle("tensor shape overflow".to_owned()))
        })
    }
}

/// Decoded float32 tensor with its logical shape.
#[derive(Debug, Clone, PartialEq)]
pub struct TensorData {
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

/// Configuration values extracted from a NeMo `model_config.yaml`.
#[derive(Debug, Clone, PartialEq)]
pub struct NemoModelConfig {
    pub sample_rate: usize,
    pub n_mels: usize,
    pub n_fft: usize,
    pub win_length: usize,
    pub hop_length: usize,
    pub preemph: f32,
    pub log_zero_guard: f32,
    pub normalize: String,
    pub d_model: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub d_ff: usize,
    pub conv_kernel: usize,
    pub subsampling_channels: usize,
    pub att_left: usize,
    pub att_right: usize,
    pub pred_hidden: usize,
    pub pred_layers: usize,
    pub joint_hidden: usize,
    pub vocab_size: usize,
}

impl Default for NemoModelConfig {
    fn default() -> Self {
        Self {
            sample_rate: 16_000,
            n_mels: 128,
            n_fft: 512,
            win_length: 400,
            hop_length: 160,
            preemph: 0.97,
            log_zero_guard: 5.960_464e-8,
            normalize: "NA".to_owned(),
            d_model: 1024,
            n_layers: 24,
            n_heads: 8,
            d_ff: 4096,
            conv_kernel: 9,
            subsampling_channels: 256,
            att_left: 70,
            att_right: 13,
            pred_hidden: 640,
            pred_layers: 2,
            joint_hidden: 640,
            vocab_size: 1024,
        }
    }
}

impl NemoModelConfig {
    /// Validates structural bounds so malformed configs cannot panic or trigger huge allocations.
    pub fn validate(&self) -> Result<()> {
        if self.sample_rate == 0 || self.n_fft == 0 || self.n_mels == 0 || self.win_length == 0 || self.hop_length == 0
        {
            return Err(StreamingError::Model("preprocessor config dimensions must all be non-zero".to_owned()));
        }
        if self.d_model == 0 || self.n_heads == 0 || !self.d_model.is_multiple_of(self.n_heads) {
            return Err(StreamingError::Model(format!(
                "invalid encoder attention dimensions d_model={}, n_heads={}",
                self.d_model, self.n_heads
            )));
        }
        if self.n_layers > MAX_ENCODER_LAYERS {
            return Err(StreamingError::Model(format!(
                "encoder n_layers {} exceeds limit {MAX_ENCODER_LAYERS}",
                self.n_layers
            )));
        }
        if self.pred_layers > MAX_PRED_LAYERS {
            return Err(StreamingError::Model(format!(
                "decoder pred_layers {} exceeds limit {MAX_PRED_LAYERS}",
                self.pred_layers
            )));
        }
        if self.d_ff == 0
            || self.conv_kernel == 0
            || self.subsampling_channels == 0
            || self.pred_hidden == 0
            || self.joint_hidden == 0
            || self.vocab_size == 0
        {
            return Err(StreamingError::Model("model dimensions must be non-zero".to_owned()));
        }
        Ok(())
    }
}

/// Parses the subset of NeMo `model_config.yaml` needed by the native Nemotron engine.
pub fn parse_model_config_yaml(yaml: &str) -> NemoModelConfig {
    let mut cfg = NemoModelConfig::default();
    let mut stack: Vec<(usize, String)> = Vec::new();
    let mut ff_expansion: Option<usize> = None;
    let mut explicit_d_ff: Option<usize> = None;
    let mut window_size_sec: Option<f64> = None;
    let mut window_stride_sec: Option<f64> = None;
    let mut att_block_nums: Vec<usize> = Vec::new();
    let mut att_context_parsed = false;

    for raw_line in yaml.lines() {
        let line = strip_yaml_comment(raw_line);
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let indent = line.len() - line.trim_start_matches(' ').len();

        if trimmed.starts_with('-') {
            while stack.last().is_some_and(|(parent_indent, _)| *parent_indent > indent) {
                stack.pop();
            }
            let top = stack.first().map(|(_, s)| s.as_str()).unwrap_or("");
            let section = stack.last().map(|(_, s)| s.as_str()).unwrap_or("");
            if top == "encoder" && section == "att_context_size" && !att_context_parsed {
                let item = strip_yaml_list_markers(trimmed);
                if item.starts_with('[') {
                    if let Some((left, right)) = parse_att_context_pair(item) {
                        cfg.att_left = left;
                        cfg.att_right = right;
                        att_context_parsed = true;
                    }
                } else if let Some(v) = item.parse::<i64>().ok().filter(|&n| n >= 0) {
                    att_block_nums.push(v as usize);
                    if att_block_nums.len() == 2 {
                        cfg.att_left = att_block_nums[0];
                        cfg.att_right = att_block_nums[1];
                        att_context_parsed = true;
                    }
                }
            }
            continue;
        }

        while stack.last().is_some_and(|(parent_indent, _)| *parent_indent >= indent) {
            stack.pop();
        }
        let Some((raw_key, raw_val)) = trimmed.split_once(':') else {
            continue;
        };
        let key = raw_key.trim().trim_matches(['"', '\'']);
        let val = raw_val.trim();
        if val.is_empty() {
            stack.push((indent, key.to_owned()));
            continue;
        }

        let section = stack.last().map(|(_, s)| s.as_str()).unwrap_or("");
        let top = stack.first().map(|(_, s)| s.as_str()).unwrap_or("");
        let clean = val.trim_matches(['"', '\'']);

        match (top, section, key) {
            (_, "", "sample_rate") | ("preprocessor", _, "sample_rate") => {
                if let Some(v) = parse_usize(clean) {
                    cfg.sample_rate = v;
                }
            }
            ("preprocessor", _, "features") | ("preprocessor", _, "n_mels") => {
                if let Some(v) = parse_usize(clean) {
                    cfg.n_mels = v;
                }
            }
            ("preprocessor", _, "n_fft") => {
                if let Some(v) = parse_usize(clean) {
                    cfg.n_fft = v;
                }
            }
            ("preprocessor", _, "window_size") => {
                window_size_sec = parse_f64(clean);
            }
            ("preprocessor", _, "window_stride") => {
                window_stride_sec = parse_f64(clean);
            }
            ("preprocessor", _, "preemph") => {
                if let Some(v) = parse_f64(clean) {
                    cfg.preemph = v as f32;
                }
            }
            ("preprocessor", _, "log_zero_guard_value") => {
                if let Some(v) = parse_f64(clean) {
                    cfg.log_zero_guard = v as f32;
                }
            }
            ("preprocessor", _, "normalize") => {
                cfg.normalize = clean.to_owned();
            }
            ("encoder", _, "d_model") => {
                if let Some(v) = parse_usize(clean) {
                    cfg.d_model = v;
                }
            }
            ("encoder", _, "n_layers") => {
                if let Some(v) = parse_usize(clean) {
                    cfg.n_layers = v;
                }
            }
            ("encoder", _, "n_heads") => {
                if let Some(v) = parse_usize(clean) {
                    cfg.n_heads = v;
                }
            }
            ("encoder", _, "ff_expansion_factor") => {
                ff_expansion = parse_usize(clean);
            }
            ("encoder", _, "d_ff") => {
                explicit_d_ff = parse_usize(clean);
            }
            ("encoder", _, "conv_kernel_size") => {
                if let Some(v) = parse_usize(clean) {
                    cfg.conv_kernel = v;
                }
            }
            ("encoder", _, "subsampling_conv_channels") => {
                if let Some(v) = parse_usize(clean) {
                    cfg.subsampling_channels = v;
                }
            }
            ("encoder", _, "att_context_size") => {
                if let Some((left, right)) = parse_att_context_pair(clean) {
                    cfg.att_left = left;
                    cfg.att_right = right;
                    att_context_parsed = true;
                }
            }
            ("model_defaults", _, "pred_hidden") | ("decoder", _, "pred_hidden") => {
                if let Some(v) = parse_usize(clean) {
                    cfg.pred_hidden = v;
                }
            }
            ("decoder", _, "pred_rnn_layers") => {
                if let Some(v) = parse_usize(clean) {
                    cfg.pred_layers = v;
                }
            }
            ("model_defaults", _, "joint_hidden") | ("joint", _, "joint_hidden") => {
                if let Some(v) = parse_usize(clean) {
                    cfg.joint_hidden = v;
                }
            }
            ("decoder", _, "vocab_size") | ("joint", _, "num_classes") => {
                if let Some(v) = parse_usize(clean) {
                    cfg.vocab_size = v;
                }
            }
            _ => {}
        }
    }

    if let Some(sec) = window_size_sec
        && sec.is_finite()
        && sec > 0.0
    {
        cfg.win_length = (sec * cfg.sample_rate as f64).round() as usize;
    }
    if let Some(sec) = window_stride_sec
        && sec.is_finite()
        && sec > 0.0
    {
        cfg.hop_length = (sec * cfg.sample_rate as f64).round() as usize;
    }

    if let Some(d_ff) = explicit_d_ff {
        cfg.d_ff = d_ff;
    } else if let Some(mult) = ff_expansion {
        cfg.d_ff = cfg.d_model.checked_mul(mult).unwrap_or(0);
    }
    cfg
}

fn strip_yaml_list_markers(mut s: &str) -> &str {
    loop {
        let trimmed = s.trim_start();
        if let Some(rest) = trimmed.strip_prefix("- ") {
            s = rest;
        } else if let Some(rest) = trimmed.strip_prefix("-\t") {
            s = rest;
        } else {
            return trimmed;
        }
    }
}

fn strip_yaml_comment(line: &str) -> &str {
    let mut in_single = false;
    let mut in_double = false;
    for (idx, ch) in line.char_indices() {
        match ch {
            '\'' if !in_double => in_single = !in_single,
            '"' if !in_single => in_double = !in_double,
            '#' if !in_single && !in_double => return &line[..idx],
            _ => {}
        }
    }
    line
}

fn parse_usize(s: &str) -> Option<usize> {
    s.trim().parse::<usize>().ok()
}

fn parse_f64(s: &str) -> Option<f64> {
    let s = s.trim();
    if let Some((base, exp)) = s.split_once('^')
        && let (Ok(b), Ok(e)) = (base.trim().parse::<f64>(), exp.trim().parse::<i32>())
    {
        return Some(b.powi(e));
    }
    s.parse::<f64>().ok()
}

fn parse_att_context_pair(val: &str) -> Option<(usize, usize)> {
    let trimmed = val.trim();
    let inner = trimmed.trim_start_matches('[').trim_end_matches(']');
    let first_pair = inner.split(']').next().unwrap_or(inner).trim_start_matches('[');
    let mut nums = first_pair.split(',').filter_map(|p| p.trim().parse::<i64>().ok()).filter(|&v| v >= 0);
    let left = usize::try_from(nums.next()?).ok()?;
    let right = usize::try_from(nums.next()?).ok()?;
    Some((left, right))
}

/// Remaps NeMo checkpoint tensor names onto the native Nemotron module layout.
pub fn remap_state_dict_key(key: &str) -> String {
    if key == "preprocessor.featurizer.window" {
        "preprocessor.window".to_owned()
    } else if key == "preprocessor.featurizer.fb" {
        "preprocessor.fb".to_owned()
    } else if key == "decoder.prediction.embed.weight" {
        "decoder.embed.weight".to_owned()
    } else if let Some(tail) = key.strip_prefix(LSTM_PREFIX) {
        format!("decoder.lstm.{tail}")
    } else if key.contains(".conv.batch_norm.") {
        key.replace(".conv.batch_norm.", ".conv.norm.")
    } else if let Some(tail) = key.strip_prefix(PREDICTION_PREFIX) {
        format!("decoder.{tail}")
    } else {
        key.to_owned()
    }
}

/// Pure-Rust SentencePiece piece table parsed from a `.model` protobuf or `.vocab` text file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SentencePieceVocab {
    pieces: Vec<String>,
    control: Vec<bool>,
}

impl SentencePieceVocab {
    /// Parses a SentencePiece `ModelProto` protobuf binary.
    pub fn from_model_proto(bytes: &[u8]) -> Result<Self> {
        let mut pieces = Vec::new();
        let mut control = Vec::new();
        let mut pos = 0;

        while pos < bytes.len() {
            let tag = read_varint(bytes, &mut pos)?;
            let field = tag >> 3;
            let wire_type = tag & 0x07;
            if field == 1 && wire_type == 2 {
                let len = u64_to_usize(read_varint(bytes, &mut pos)?, "SentencePiece piece length")?;
                let end = pos
                    .checked_add(len)
                    .ok_or_else(|| StreamingError::Archive("SentencePiece piece overflow".to_owned()))?;
                if end > bytes.len() {
                    return Err(StreamingError::Archive("truncated SentencePiece piece".to_owned()));
                }
                let (piece, is_ctrl) = parse_sentence_piece(&bytes[pos..end])?;
                pieces.push(piece);
                control.push(is_ctrl);
                pos = end;
            } else {
                skip_proto_field(bytes, &mut pos, wire_type)?;
            }
        }

        if pieces.is_empty() {
            return Err(StreamingError::Archive("SentencePiece model contains no pieces".to_owned()));
        }
        Ok(Self { pieces, control })
    }

    /// Parses a tab-separated SentencePiece `.vocab` text file.
    pub fn from_vocab_text(text: &str) -> Result<Self> {
        let mut pieces = Vec::new();
        let mut control = Vec::new();
        for line in text.lines() {
            if line.is_empty() {
                continue;
            }
            let piece = line.split('\t').next().unwrap_or(line);
            let is_ctrl = matches!(piece, "<s>" | "</s>" | "<pad>");
            pieces.push(piece.to_owned());
            control.push(is_ctrl);
        }
        if pieces.is_empty() {
            return Err(StreamingError::Archive("empty vocab table".to_owned()));
        }
        Ok(Self { pieces, control })
    }

    /// Creates a vocabulary directly from an ordered list of pieces.
    pub fn from_pieces(pieces: Vec<String>) -> Self {
        let control = pieces.iter().map(|p| matches!(p.as_str(), "<s>" | "</s>" | "<pad>")).collect();
        Self { pieces, control }
    }

    /// Number of pieces in the vocabulary.
    pub fn len(&self) -> usize {
        self.pieces.len()
    }

    /// Whether the vocabulary has no pieces.
    pub fn is_empty(&self) -> bool {
        self.pieces.is_empty()
    }

    /// Returns the raw SentencePiece string for `id`.
    pub fn id_to_piece(&self, id: usize) -> Option<&str> {
        self.pieces.get(id).map(String::as_str)
    }

    /// Whether `id` is a control token that decodes to empty output.
    pub fn is_control(&self, id: usize) -> bool {
        self.control.get(id).copied().unwrap_or(false)
    }

    /// Decodes token IDs into trimmed UTF-8 text.
    pub fn decode_ids(&self, ids: &[usize]) -> String {
        let mut raw_bytes: Vec<u8> = Vec::new();
        for &id in ids {
            if self.is_control(id) {
                continue;
            }
            let Some(piece) = self.id_to_piece(id) else {
                continue;
            };
            if let Some(byte) = parse_byte_piece(piece) {
                raw_bytes.push(byte);
            } else {
                for ch in piece.chars() {
                    if ch == WORD_BOUNDARY {
                        raw_bytes.push(b' ');
                    } else {
                        let mut buf = [0u8; 4];
                        raw_bytes.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                    }
                }
            }
        }
        String::from_utf8_lossy(&raw_bytes).trim().to_owned()
    }
}

fn parse_sentence_piece(bytes: &[u8]) -> Result<(String, bool)> {
    let mut pos = 0;
    let mut piece = String::new();
    let mut piece_type = 1u64;
    while pos < bytes.len() {
        let tag = read_varint(bytes, &mut pos)?;
        let field = tag >> 3;
        let wire_type = tag & 0x07;
        match (field, wire_type) {
            (1, 2) => {
                let len = u64_to_usize(read_varint(bytes, &mut pos)?, "piece text length")?;
                let end =
                    pos.checked_add(len).ok_or_else(|| StreamingError::Archive("piece text overflow".to_owned()))?;
                if end > bytes.len() {
                    return Err(StreamingError::Archive("truncated piece text".to_owned()));
                }
                piece = std::str::from_utf8(&bytes[pos..end])
                    .map_err(|_| StreamingError::Archive("invalid UTF-8 in SentencePiece piece".to_owned()))?
                    .to_owned();
                pos = end;
            }
            (3, 0) => {
                piece_type = read_varint(bytes, &mut pos)?;
            }
            _ => skip_proto_field(bytes, &mut pos, wire_type)?,
        }
    }
    Ok((piece, piece_type == 3))
}

fn parse_byte_piece(piece: &str) -> Option<u8> {
    let hex = piece.strip_prefix("<0x")?.strip_suffix('>')?;
    if hex.len() != 2 {
        return None;
    }
    u8::from_str_radix(hex, 16).ok()
}

fn read_varint(bytes: &[u8], pos: &mut usize) -> Result<u64> {
    let mut result = 0u64;
    let mut shift = 0u32;
    for _ in 0..10 {
        let &b =
            bytes.get(*pos).ok_or_else(|| StreamingError::Archive("unexpected EOF in protobuf varint".to_owned()))?;
        *pos += 1;
        result |= ((b & 0x7f) as u64) << shift;
        if b & 0x80 == 0 {
            return Ok(result);
        }
        shift += 7;
    }
    Err(StreamingError::Archive("protobuf varint too long".to_owned()))
}

fn skip_proto_field(bytes: &[u8], pos: &mut usize, wire_type: u64) -> Result<()> {
    match wire_type {
        0 => {
            let _ = read_varint(bytes, pos)?;
            Ok(())
        }
        1 => advance(bytes, pos, 8),
        2 => {
            let len = u64_to_usize(read_varint(bytes, pos)?, "protobuf field length")?;
            advance(bytes, pos, len)
        }
        5 => advance(bytes, pos, 4),
        _ => Err(StreamingError::Archive(format!("unsupported protobuf wire type {wire_type}"))),
    }
}

fn advance(bytes: &[u8], pos: &mut usize, count: usize) -> Result<()> {
    let end =
        pos.checked_add(count).ok_or_else(|| StreamingError::Archive("protobuf field length overflow".to_owned()))?;
    if end > bytes.len() {
        return Err(StreamingError::Archive("truncated protobuf field".to_owned()));
    }
    *pos = end;
    Ok(())
}

/// Safe `.nemo` archive reader exposing config, SentencePiece vocabulary, and remapped checkpoint tensors.
pub struct NemoArchive<R: Read + Seek> {
    config: NemoModelConfig,
    vocab: SentencePieceVocab,
    checkpoint: PyTorchZipCheckpoint<R>,
}

impl NemoArchive<SliceReader<File>> {
    /// Opens an uncompressed or gzipped `.nemo` tar archive on disk without loading the full checkpoint into RAM.
    pub fn open(path: &Path) -> Result<NemoArchive<Box<dyn ReadSeek>>> {
        let mut file = File::open(path)?;
        let mut magic = [0u8; 2];
        let n = file.read(&mut magic)?;
        file.seek(SeekFrom::Start(0))?;
        if n == 2 && magic == [0x1f, 0x8b] {
            let decoder = GzDecoder::new(file);
            return read_nemo_from_stream(decoder, true);
        }

        let entries = scan_tar_entries(&mut file)?;
        let config_bytes = read_tar_slice(&mut file, find_entry(&entries, "model_config.yaml"), MAX_CONFIG_BYTES)?;
        let config = match config_bytes {
            Some(bytes) => {
                let text = std::str::from_utf8(&bytes)
                    .map_err(|_| StreamingError::Archive("model_config.yaml is not valid UTF-8".to_owned()))?;
                parse_model_config_yaml(text)
            }
            None => NemoModelConfig::default(),
        };

        let vocab = load_vocab_from_tar_file(&mut file, &entries)?;
        let ckpt = find_checkpoint_entry(&entries)
            .ok_or_else(|| StreamingError::Archive("model_weights.ckpt not found in .nemo archive".to_owned()))?;
        let slice = SliceReader::new(file, ckpt.data_offset, ckpt.size)?;
        let boxed: Box<dyn ReadSeek> = Box::new(slice);
        let checkpoint = PyTorchZipCheckpoint::open(boxed)?;
        Ok(NemoArchive { config, vocab, checkpoint })
    }
}

/// Combined `Read + Seek` trait object seam for file-backed and memory-backed archives.
pub trait ReadSeek: Read + Seek {}
impl<T: Read + Seek> ReadSeek for T {}

impl NemoArchive<Cursor<Vec<u8>>> {
    /// Opens a `.nemo` archive (raw tar or gzip-compressed tar) from memory.
    pub fn from_bytes(bytes: &[u8]) -> Result<NemoArchive<Box<dyn ReadSeek>>> {
        if bytes.len() >= 2 && bytes[0] == 0x1f && bytes[1] == 0x8b {
            let decoder = GzDecoder::new(Cursor::new(bytes));
            read_nemo_from_stream(decoder, false)
        } else {
            read_nemo_from_stream(Cursor::new(bytes), false)
        }
    }
}

impl<R: Read + Seek> NemoArchive<R> {
    /// Parsed `model_config.yaml` (or defaults when omitted).
    pub fn config(&self) -> &NemoModelConfig {
        &self.config
    }

    /// Bundled SentencePiece vocabulary.
    pub fn vocab(&self) -> &SentencePieceVocab {
        &self.vocab
    }

    /// Remapped tensor metadata table indexed by native Nemotron key names.
    pub fn tensors(&self) -> &HashMap<String, TensorMeta> {
        self.checkpoint.tensors()
    }

    /// Decodes a single remapped tensor into float32 values.
    pub fn read_tensor_f32(&mut self, name: &str) -> Result<TensorData> {
        self.checkpoint.read_tensor_f32(name)
    }

    /// Consumes the archive and returns its config, vocabulary, and checkpoint handle.
    pub fn into_parts(self) -> (NemoModelConfig, SentencePieceVocab, PyTorchZipCheckpoint<R>) {
        (self.config, self.vocab, self.checkpoint)
    }
}

/// A `Read + Seek` window into an underlying file so uncompressed `.nemo` checkpoints need no copy.
pub struct SliceReader<R: Read + Seek> {
    inner: R,
    start: u64,
    len: u64,
    pos: u64,
}

impl<R: Read + Seek> SliceReader<R> {
    fn new(mut inner: R, start: u64, len: u64) -> Result<Self> {
        let end =
            start.checked_add(len).ok_or_else(|| StreamingError::Archive("tar slice offset overflow".to_owned()))?;
        let file_len = inner.seek(SeekFrom::End(0))?;
        if end > file_len {
            return Err(StreamingError::Archive("tar slice extends past end of file".to_owned()));
        }
        inner.seek(SeekFrom::Start(start))?;
        Ok(Self { inner, start, len, pos: 0 })
    }
}

impl<R: Read + Seek> Read for SliceReader<R> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        if self.pos >= self.len {
            return Ok(0);
        }
        let remaining = usize::try_from(self.len - self.pos).unwrap_or(usize::MAX);
        let to_read = buf.len().min(remaining);
        let n = self.inner.read(&mut buf[..to_read])?;
        self.pos += n as u64;
        Ok(n)
    }
}

impl<R: Read + Seek> Seek for SliceReader<R> {
    fn seek(&mut self, style: SeekFrom) -> std::io::Result<u64> {
        let target: i128 = match style {
            SeekFrom::Start(off) => off as i128,
            SeekFrom::End(off) => self.len as i128 + off as i128,
            SeekFrom::Current(off) => self.pos as i128 + off as i128,
        };
        if target < 0 || target > self.len as i128 {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidInput, "seek outside tar slice"));
        }
        let new_pos = target as u64;
        let abs = self
            .start
            .checked_add(new_pos)
            .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidInput, "tar slice seek overflow"))?;
        self.pos = new_pos;
        self.inner.seek(SeekFrom::Start(abs))?;
        Ok(self.pos)
    }
}

/// Self-deleting temporary file spool used for gzip-compressed `.nemo` checkpoints.
struct TempFileReader {
    file: Option<File>,
    path: PathBuf,
}

impl TempFileReader {
    fn create_from_stream<R: Read>(reader: &mut R, size: u64) -> Result<Self> {
        if size > MAX_TAR_ENTRY_BYTES {
            return Err(StreamingError::Archive(format!(
                "checkpoint entry size {size} exceeds limit {MAX_TAR_ENTRY_BYTES}"
            )));
        }
        let pid = std::process::id();
        let mut created = None;
        for _ in 0..64 {
            let seq = TEMP_SPOOL_SEQ.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!("skryb-nemo-{pid}-{seq}.ckpt"));
            match OpenOptions::new().read(true).write(true).create_new(true).open(&path) {
                Ok(file) => {
                    created = Some((file, path));
                    break;
                }
                Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(err) => return Err(StreamingError::Io(err)),
            }
        }
        let (mut file, path) =
            created.ok_or_else(|| StreamingError::Archive("could not allocate temp spool file".to_owned()))?;

        let mut spool = Self { file: Some(file.try_clone()?), path };
        let mut remaining = size;
        let mut buf = [0u8; 65_536];
        while remaining > 0 {
            let want = usize::try_from(remaining.min(buf.len() as u64)).unwrap_or(buf.len());
            let n = reader.read(&mut buf[..want])?;
            if n == 0 {
                return Err(StreamingError::Archive("truncated checkpoint stream".to_owned()));
            }
            file.write_all(&buf[..n])?;
            remaining -= n as u64;
        }
        file.flush()?;
        drop(file);
        spool.seek(SeekFrom::Start(0))?;
        Ok(spool)
    }
}

impl Read for TempFileReader {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        self.file.as_mut().ok_or_else(|| std::io::Error::other("spool file already closed"))?.read(buf)
    }
}

impl Seek for TempFileReader {
    fn seek(&mut self, pos: SeekFrom) -> std::io::Result<u64> {
        self.file.as_mut().ok_or_else(|| std::io::Error::other("spool file already closed"))?.seek(pos)
    }
}

impl Drop for TempFileReader {
    fn drop(&mut self) {
        // Close the Windows file handle before removing the path.
        self.file.take();
        let _ = std::fs::remove_file(&self.path);
    }
}

struct TarEntrySpan {
    name: String,
    data_offset: u64,
    size: u64,
}

fn validate_archive_path(raw: &str) -> Result<String> {
    if raw.contains('\0') {
        return Err(StreamingError::Archive("NUL byte in archive entry name".to_owned()));
    }
    let normalized = raw.replace('\\', "/");
    let stripped = normalized.trim_start_matches("./");
    if stripped.is_empty() || stripped.starts_with('/') {
        return Err(StreamingError::Archive(format!("unsafe archive path: {raw}")));
    }
    let bytes = stripped.as_bytes();
    if bytes.len() >= 2 && bytes[1] == b':' {
        return Err(StreamingError::Archive(format!("drive prefix in archive path: {raw}")));
    }
    for component in stripped.split('/') {
        if component == ".." {
            return Err(StreamingError::Archive(format!("path traversal in archive path: {raw}")));
        }
    }
    Ok(stripped.to_owned())
}

fn read_nemo_from_stream<R: Read>(mut reader: R, spool_ckpt_to_disk: bool) -> Result<NemoArchive<Box<dyn ReadSeek>>> {
    let mut config_bytes: Option<Vec<u8>> = None;
    let mut tokenizer_proto: Option<Vec<u8>> = None;
    let mut tokenizer_vocab: Option<Vec<u8>> = None;
    let mut ckpt_source: Option<Box<dyn ReadSeek>> = None;

    let mut pending_long_name: Option<String> = None;
    let mut pending_pax_path: Option<String> = None;
    let mut pending_pax_size: Option<u64> = None;

    loop {
        let mut header = [0u8; TAR_BLOCK];
        if !read_exact_or_eof(&mut reader, &mut header)? {
            break;
        }
        if header.iter().all(|&b| b == 0) {
            break;
        }
        verify_tar_checksum(&header)?;
        let typeflag = header[156];
        let mut size = parse_tar_size(&header[124..136])?;
        if let Some(pax_size) = pending_pax_size.take() {
            size = pax_size;
        }
        if size > MAX_TAR_ENTRY_BYTES {
            return Err(StreamingError::Archive(format!("tar entry size {size} exceeds limit")));
        }

        let raw_name = parse_tar_name(&header);
        let entry_name = pending_pax_path.take().or_else(|| pending_long_name.take()).unwrap_or(raw_name);

        let padded = round_up_tar(size)?;
        let padding = padded - size;

        match typeflag {
            b'x' | b'g' => {
                let data = read_bounded(&mut reader, size, MAX_CONFIG_BYTES)?;
                skip_bytes(&mut reader, padding)?;
                let (pax_path, pax_size) = parse_pax_records(&data)?;
                if typeflag == b'x' {
                    pending_pax_path = pax_path;
                    pending_pax_size = pax_size;
                }
            }
            b'L' => {
                let data = read_bounded(&mut reader, size, 65_536)?;
                skip_bytes(&mut reader, padding)?;
                let end = data.iter().position(|&b| b == 0).unwrap_or(data.len());
                pending_long_name = Some(
                    std::str::from_utf8(&data[..end])
                        .map_err(|_| StreamingError::Archive("invalid UTF-8 in tar long name".to_owned()))?
                        .to_owned(),
                );
            }
            b'5' => {
                skip_bytes(&mut reader, padded)?;
            }
            b'0' | 0 => {
                let clean = validate_archive_path(&entry_name)?;
                if clean.ends_with("model_config.yaml") {
                    config_bytes = Some(read_bounded(&mut reader, size, MAX_CONFIG_BYTES)?);
                    skip_bytes(&mut reader, padding)?;
                } else if clean.ends_with(".model") {
                    tokenizer_proto = Some(read_bounded(&mut reader, size, MAX_TOKENIZER_BYTES)?);
                    skip_bytes(&mut reader, padding)?;
                } else if clean.ends_with(".vocab") {
                    tokenizer_vocab = Some(read_bounded(&mut reader, size, MAX_TOKENIZER_BYTES)?);
                    skip_bytes(&mut reader, padding)?;
                } else if clean.ends_with("model_weights.ckpt") || clean.ends_with(".ckpt") || clean.ends_with(".pt") {
                    if spool_ckpt_to_disk || size > MAX_IN_MEMORY_CKPT_BYTES {
                        let spool = TempFileReader::create_from_stream(&mut reader, size)?;
                        ckpt_source = Some(Box::new(spool));
                    } else {
                        let mem_limit = usize::try_from(MAX_IN_MEMORY_CKPT_BYTES).unwrap_or(usize::MAX);
                        let bytes = read_bounded(&mut reader, size, mem_limit)?;
                        ckpt_source = Some(Box::new(Cursor::new(bytes)));
                    }
                    skip_bytes(&mut reader, padding)?;
                } else {
                    skip_bytes(&mut reader, padded)?;
                }
            }
            b'1' | b'2' => {
                return Err(StreamingError::Archive("links are not allowed in .nemo archives".to_owned()));
            }
            _ => {
                skip_bytes(&mut reader, padded)?;
            }
        }
    }

    let config = match config_bytes {
        Some(bytes) => {
            let text = std::str::from_utf8(&bytes)
                .map_err(|_| StreamingError::Archive("model_config.yaml is not valid UTF-8".to_owned()))?;
            parse_model_config_yaml(text)
        }
        None => NemoModelConfig::default(),
    };
    let vocab = if let Some(proto) = tokenizer_proto {
        SentencePieceVocab::from_model_proto(&proto)?
    } else if let Some(vocab_raw) = tokenizer_vocab {
        let text = std::str::from_utf8(&vocab_raw)
            .map_err(|_| StreamingError::Archive("vocab file is not valid UTF-8".to_owned()))?;
        SentencePieceVocab::from_vocab_text(text)?
    } else {
        return Err(StreamingError::Archive("SentencePiece tokenizer not found in .nemo archive".to_owned()));
    };
    let ckpt = ckpt_source
        .ok_or_else(|| StreamingError::Archive("model_weights.ckpt not found in .nemo archive".to_owned()))?;
    let checkpoint = PyTorchZipCheckpoint::open(ckpt)?;
    Ok(NemoArchive { config, vocab, checkpoint })
}

fn scan_tar_entries<R: Read + Seek>(reader: &mut R) -> Result<Vec<TarEntrySpan>> {
    let file_len = reader.seek(SeekFrom::End(0))?;
    reader.seek(SeekFrom::Start(0))?;

    let mut entries = Vec::new();
    let mut pending_long_name: Option<String> = None;
    let mut pending_pax_path: Option<String> = None;
    let mut pending_pax_size: Option<u64> = None;

    loop {
        let mut header = [0u8; TAR_BLOCK];
        if !read_exact_or_eof(reader, &mut header)? {
            break;
        }
        if header.iter().all(|&b| b == 0) {
            break;
        }
        verify_tar_checksum(&header)?;
        let typeflag = header[156];
        let mut size = parse_tar_size(&header[124..136])?;
        if let Some(pax_size) = pending_pax_size.take() {
            size = pax_size;
        }
        if size > MAX_TAR_ENTRY_BYTES {
            return Err(StreamingError::Archive(format!("tar entry size {size} exceeds limit")));
        }

        let raw_name = parse_tar_name(&header);
        let entry_name = pending_pax_path.take().or_else(|| pending_long_name.take()).unwrap_or(raw_name);
        let data_offset = reader.stream_position()?;
        let data_end = data_offset
            .checked_add(size)
            .ok_or_else(|| StreamingError::Archive("tar entry offset overflow".to_owned()))?;
        if data_end > file_len {
            return Err(StreamingError::Archive("truncated tar entry extends past EOF".to_owned()));
        }
        let padded = round_up_tar(size)?;
        let next_offset = data_offset
            .checked_add(padded)
            .ok_or_else(|| StreamingError::Archive("tar next offset overflow".to_owned()))?;

        match typeflag {
            b'x' | b'g' => {
                let data = read_bounded(reader, size, MAX_CONFIG_BYTES)?;
                let (pax_path, pax_size) = parse_pax_records(&data)?;
                if typeflag == b'x' {
                    pending_pax_path = pax_path;
                    pending_pax_size = pax_size;
                }
                reader.seek(SeekFrom::Start(next_offset.min(file_len)))?;
            }
            b'L' => {
                let data = read_bounded(reader, size, 65_536)?;
                let end = data.iter().position(|&b| b == 0).unwrap_or(data.len());
                pending_long_name = Some(
                    std::str::from_utf8(&data[..end])
                        .map_err(|_| StreamingError::Archive("invalid UTF-8 in tar long name".to_owned()))?
                        .to_owned(),
                );
                reader.seek(SeekFrom::Start(next_offset.min(file_len)))?;
            }
            b'0' | 0 => {
                let clean = validate_archive_path(&entry_name)?;
                entries.push(TarEntrySpan { name: clean, data_offset, size });
                reader.seek(SeekFrom::Start(next_offset.min(file_len)))?;
            }
            b'1' | b'2' => {
                return Err(StreamingError::Archive("links are not allowed in .nemo archives".to_owned()));
            }
            _ => {
                reader.seek(SeekFrom::Start(next_offset.min(file_len)))?;
            }
        }
    }
    Ok(entries)
}

fn find_entry<'a>(entries: &'a [TarEntrySpan], suffix: &str) -> Option<&'a TarEntrySpan> {
    entries.iter().find(|e| e.name.ends_with(suffix))
}

fn find_checkpoint_entry(entries: &[TarEntrySpan]) -> Option<&TarEntrySpan> {
    find_entry(entries, "model_weights.ckpt")
        .or_else(|| find_entry(entries, ".ckpt"))
        .or_else(|| find_entry(entries, ".pt"))
}

fn read_tar_slice<R: Read + Seek>(
    reader: &mut R,
    entry: Option<&TarEntrySpan>,
    limit: usize,
) -> Result<Option<Vec<u8>>> {
    let Some(entry) = entry else {
        return Ok(None);
    };
    reader.seek(SeekFrom::Start(entry.data_offset))?;
    let buf = read_bounded(reader, entry.size, limit)?;
    Ok(Some(buf))
}

fn load_vocab_from_tar_file<R: Read + Seek>(reader: &mut R, entries: &[TarEntrySpan]) -> Result<SentencePieceVocab> {
    if let Some(proto) = read_tar_slice(reader, find_entry(entries, ".model"), MAX_TOKENIZER_BYTES)? {
        return SentencePieceVocab::from_model_proto(&proto);
    }
    if let Some(vocab) = read_tar_slice(reader, find_entry(entries, ".vocab"), MAX_TOKENIZER_BYTES)? {
        let text = std::str::from_utf8(&vocab)
            .map_err(|_| StreamingError::Archive("vocab file is not valid UTF-8".to_owned()))?;
        return SentencePieceVocab::from_vocab_text(text);
    }
    Err(StreamingError::Archive("SentencePiece tokenizer not found in .nemo archive".to_owned()))
}

fn read_exact_or_eof<R: Read>(reader: &mut R, buf: &mut [u8]) -> Result<bool> {
    let mut filled = 0;
    while filled < buf.len() {
        let n = reader.read(&mut buf[filled..])?;
        if n == 0 {
            if filled == 0 {
                return Ok(false);
            }
            return Err(StreamingError::Archive("truncated tar block".to_owned()));
        }
        filled += n;
    }
    Ok(true)
}

fn read_bounded<R: Read>(reader: &mut R, size: u64, limit: usize) -> Result<Vec<u8>> {
    if size > limit as u64 {
        return Err(StreamingError::Archive(format!("tar entry size {size} exceeds limit {limit}")));
    }
    let expected = u64_to_usize(size, "tar entry size")?;
    let mut buf = Vec::with_capacity(expected.min(INITIAL_READ_CAP));
    reader.by_ref().take(size).read_to_end(&mut buf)?;
    if buf.len() != expected {
        return Err(StreamingError::Archive("truncated tar entry".to_owned()));
    }
    Ok(buf)
}

fn skip_bytes<R: Read>(reader: &mut R, mut remaining: u64) -> Result<()> {
    let mut scratch = [0u8; 4096];
    while remaining > 0 {
        let want = usize::try_from(remaining.min(scratch.len() as u64)).unwrap_or(scratch.len());
        let n = reader.read(&mut scratch[..want])?;
        if n == 0 {
            return Err(StreamingError::Archive("unexpected EOF skipping tar data".to_owned()));
        }
        remaining -= n as u64;
    }
    Ok(())
}

fn round_up_tar(size: u64) -> Result<u64> {
    let rem = size % TAR_BLOCK as u64;
    if rem == 0 {
        Ok(size)
    } else {
        size.checked_add(TAR_BLOCK as u64 - rem)
            .ok_or_else(|| StreamingError::Archive("tar entry alignment overflow".to_owned()))
    }
}

fn verify_tar_checksum(header: &[u8; TAR_BLOCK]) -> Result<()> {
    let stored = parse_tar_octal(&header[148..156])?;
    let mut unsigned_sum = 0u64;
    let mut signed_sum = 0i64;
    for (idx, &b) in header.iter().enumerate() {
        let byte = if (148..156).contains(&idx) { b' ' } else { b };
        unsigned_sum += byte as u64;
        signed_sum += (byte as i8) as i64;
    }
    if stored != unsigned_sum && stored as i64 != signed_sum {
        return Err(StreamingError::Archive("corrupt tar header checksum".to_owned()));
    }
    Ok(())
}

fn parse_tar_name(header: &[u8; TAR_BLOCK]) -> String {
    let name = c_string(&header[0..100]);
    let prefix = c_string(&header[345..500]);
    if prefix.is_empty() { name } else { format!("{prefix}/{name}") }
}

fn c_string(bytes: &[u8]) -> String {
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    String::from_utf8_lossy(&bytes[..end]).into_owned()
}

fn parse_tar_size(field: &[u8]) -> Result<u64> {
    let first = field.first().copied().unwrap_or(0);
    if first & 0x80 != 0 {
        // GNU base-256 positive integers must have bit 7 set and sign/high bits clear (`0x80`).
        if first != 0x80 {
            return Err(StreamingError::Archive("negative or malformed tar base-256 size".to_owned()));
        }
        let mut value = 0u64;
        for &b in &field[1..] {
            value = value
                .checked_mul(256)
                .and_then(|v| v.checked_add(b as u64))
                .ok_or_else(|| StreamingError::Archive("tar base-256 size overflow".to_owned()))?;
        }
        return Ok(value);
    }
    parse_tar_octal(field)
}

fn parse_tar_octal(field: &[u8]) -> Result<u64> {
    let trimmed: Vec<u8> = field.iter().copied().take_while(|&b| b != 0).filter(|&b| b != b' ').collect();
    if trimmed.is_empty() {
        return Ok(0);
    }
    let text =
        std::str::from_utf8(&trimmed).map_err(|_| StreamingError::Archive("non-ASCII tar octal field".to_owned()))?;
    u64::from_str_radix(text, 8).map_err(|_| StreamingError::Archive(format!("invalid tar octal field: {text}")))
}

fn parse_pax_records(data: &[u8]) -> Result<(Option<String>, Option<u64>)> {
    let mut path = None;
    let mut size = None;
    let mut rest = data;
    while !rest.is_empty() {
        let Some(sp) = rest.iter().position(|&b| b == b' ') else {
            return Err(StreamingError::Archive("malformed PAX record header".to_owned()));
        };
        let len_str =
            std::str::from_utf8(&rest[..sp]).map_err(|_| StreamingError::Archive("non-UTF8 PAX length".to_owned()))?;
        let rec_len: usize =
            len_str.parse().map_err(|_| StreamingError::Archive("invalid PAX record length".to_owned()))?;
        let min_len = sp.checked_add(2).ok_or_else(|| StreamingError::Archive("PAX length overflow".to_owned()))?;
        if rec_len < min_len || rec_len > rest.len() {
            return Err(StreamingError::Archive("invalid or truncated PAX record".to_owned()));
        }
        let raw_record = &rest[sp + 1..rec_len];
        let trimmed = raw_record.strip_suffix(b"\n").unwrap_or(raw_record);
        let record = std::str::from_utf8(trimmed)
            .map_err(|_| StreamingError::Archive("invalid UTF-8 in PAX record".to_owned()))?;
        if let Some((k, v)) = record.split_once('=') {
            match k {
                "path" => path = Some(v.to_owned()),
                "size" => {
                    size = Some(v.parse::<u64>().map_err(|_| StreamingError::Archive("invalid PAX size".to_owned()))?);
                }
                _ => {}
            }
        }
        rest = &rest[rec_len..];
    }
    Ok((path, size))
}

#[derive(Debug, Clone)]
struct ZipEntry {
    method: u16,
    crc32: u32,
    compressed_size: u64,
    uncompressed_size: u64,
    local_header_offset: u64,
}

/// Pure-Rust reader for PyTorch ZIP checkpoints (`data.pkl` + `data/<storage_id>`).
pub struct PyTorchZipCheckpoint<R: Read + Seek> {
    reader: R,
    file_len: u64,
    zip_entries: HashMap<String, ZipEntry>,
    storage_prefix: String,
    tensors: HashMap<String, TensorMeta>,
}

impl PyTorchZipCheckpoint<Cursor<Vec<u8>>> {
    /// Opens an in-memory PyTorch `.ckpt`/`.pt` ZIP archive.
    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self> {
        Self::open(Cursor::new(bytes))
    }
}

impl<R: Read + Seek> PyTorchZipCheckpoint<R> {
    /// Opens a PyTorch ZIP checkpoint, validates `data.pkl` with the strict opcode allowlist, and indexes all tensors.
    pub fn open(mut reader: R) -> Result<Self> {
        let (file_len, zip_entries) = parse_zip_central_directory(&mut reader)?;
        let pkl_name = zip_entries
            .keys()
            .find(|name| *name == "data.pkl" || name.ends_with("/data.pkl"))
            .cloned()
            .ok_or_else(|| StreamingError::Archive("data.pkl not found in checkpoint ZIP".to_owned()))?;
        let storage_prefix = pkl_name.strip_suffix("data.pkl").unwrap_or("").to_owned();
        let pkl_entry = zip_entries[&pkl_name].clone();
        let pkl_bytes = read_zip_entry(&mut reader, file_len, &pkl_entry, MAX_PICKLE_BYTES)?;
        let raw_tensors = parse_pytorch_pickle(&pkl_bytes)?;
        let mut tensors = HashMap::with_capacity(raw_tensors.len());
        for (key, meta) in raw_tensors {
            tensors.insert(remap_state_dict_key(&key), meta);
        }
        Ok(Self { reader, file_len, zip_entries, storage_prefix, tensors })
    }

    /// All remapped tensor descriptors found in `data.pkl`.
    pub fn tensors(&self) -> &HashMap<String, TensorMeta> {
        &self.tensors
    }

    /// Decodes a tensor by its remapped key name into float32 values.
    pub fn read_tensor_f32(&mut self, name: &str) -> Result<TensorData> {
        let meta = self
            .tensors
            .get(name)
            .ok_or_else(|| StreamingError::Model(format!("missing checkpoint tensor '{name}'")))?
            .clone();
        self.decode_tensor_meta(&meta)
    }

    /// Decodes a tensor given its metadata descriptor.
    pub fn decode_tensor_meta(&mut self, meta: &TensorMeta) -> Result<TensorData> {
        let numel = meta.numel()?;
        let elem_size = meta.dtype.byte_size();
        let out_bytes = numel
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or_else(|| StreamingError::Archive("tensor output byte size overflow".to_owned()))?;
        if out_bytes > MAX_TENSOR_BYTES {
            return Err(StreamingError::Archive(format!(
                "tensor size {out_bytes} bytes exceeds limit {MAX_TENSOR_BYTES}"
            )));
        }

        let storage_path = format!("{}data/{}", self.storage_prefix, meta.storage_key);
        let entry = self
            .zip_entries
            .get(&storage_path)
            .ok_or_else(|| StreamingError::Archive(format!("missing storage blob '{storage_path}'")))?
            .clone();
        let raw = read_zip_entry(&mut self.reader, self.file_len, &entry, MAX_TENSOR_BYTES)?;

        let total_storage_elems = raw.len() / elem_size;
        if meta.storage_offset > total_storage_elems {
            return Err(StreamingError::Archive(format!(
                "tensor storage_offset {} exceeds blob length {}",
                meta.storage_offset, total_storage_elems
            )));
        }

        let contiguous = is_row_major_contiguous(&meta.shape, &meta.strides);
        if contiguous {
            let end_elem = meta
                .storage_offset
                .checked_add(numel)
                .ok_or_else(|| StreamingError::Archive("tensor element range overflow".to_owned()))?;
            if end_elem > total_storage_elems {
                return Err(StreamingError::Archive(format!(
                    "tensor range {}..{} exceeds storage length {}",
                    meta.storage_offset, end_elem, total_storage_elems
                )));
            }
            let start_byte = meta
                .storage_offset
                .checked_mul(elem_size)
                .ok_or_else(|| StreamingError::Archive("tensor byte start overflow".to_owned()))?;
            let end_byte = end_elem
                .checked_mul(elem_size)
                .ok_or_else(|| StreamingError::Archive("tensor byte end overflow".to_owned()))?;
            let mut data = Vec::with_capacity(numel);
            decode_slice_to_f32(&raw[start_byte..end_byte], meta.dtype, &mut data);
            Ok(TensorData { shape: meta.shape.clone(), data })
        } else {
            validate_strided_bounds(meta, numel, total_storage_elems)?;
            let mut data = Vec::with_capacity(numel);
            decode_strided_to_f32(&raw, meta, total_storage_elems, &mut data)?;
            Ok(TensorData { shape: meta.shape.clone(), data })
        }
    }
}

fn validate_strided_bounds(meta: &TensorMeta, numel: usize, total_storage_elems: usize) -> Result<()> {
    if numel == 0 {
        return Ok(());
    }
    let has_zero_stride_expansion =
        meta.shape.iter().zip(meta.strides.iter()).any(|(&dim, &stride)| dim > 1 && stride == 0);
    if has_zero_stride_expansion && numel > total_storage_elems {
        return Err(StreamingError::Archive("zero-stride tensor expansion exceeds storage length".to_owned()));
    }
    let mut max_idx = meta.storage_offset;
    for (&dim, &stride) in meta.shape.iter().zip(meta.strides.iter()) {
        let span = dim
            .saturating_sub(1)
            .checked_mul(stride)
            .ok_or_else(|| StreamingError::Archive("strided tensor span overflow".to_owned()))?;
        max_idx = max_idx
            .checked_add(span)
            .ok_or_else(|| StreamingError::Archive("strided tensor offset overflow".to_owned()))?;
    }
    if max_idx >= total_storage_elems {
        return Err(StreamingError::Archive(format!(
            "strided tensor max index {max_idx} exceeds storage length {total_storage_elems}"
        )));
    }
    Ok(())
}

fn is_row_major_contiguous(shape: &[usize], strides: &[usize]) -> bool {
    if shape.len() != strides.len() {
        return false;
    }
    let mut expected = 1usize;
    for (&dim, &stride) in shape.iter().rev().zip(strides.iter().rev()) {
        if dim > 1 && stride != expected {
            return false;
        }
        expected = expected.saturating_mul(dim);
    }
    true
}

fn decode_slice_to_f32(bytes: &[u8], dtype: DType, out: &mut Vec<f32>) {
    match dtype {
        DType::F32 => {
            for chunk in bytes.chunks_exact(4) {
                out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
            }
        }
        DType::F16 => {
            for chunk in bytes.chunks_exact(2) {
                out.push(f16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]])));
            }
        }
        DType::BF16 => {
            for chunk in bytes.chunks_exact(2) {
                out.push(bf16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]])));
            }
        }
        DType::F64 => {
            for chunk in bytes.chunks_exact(8) {
                let v = f64::from_le_bytes([
                    chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
                ]);
                out.push(v as f32);
            }
        }
        DType::I64 => {
            for chunk in bytes.chunks_exact(8) {
                let v = i64::from_le_bytes([
                    chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
                ]);
                out.push(v as f32);
            }
        }
        DType::I32 => {
            for chunk in bytes.chunks_exact(4) {
                out.push(i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) as f32);
            }
        }
        DType::I16 => {
            for chunk in bytes.chunks_exact(2) {
                out.push(i16::from_le_bytes([chunk[0], chunk[1]]) as f32);
            }
        }
        DType::I8 => {
            for &b in bytes {
                out.push((b as i8) as f32);
            }
        }
        DType::U8 | DType::Bool => {
            for &b in bytes {
                out.push(b as f32);
            }
        }
    }
}

fn decode_strided_to_f32(raw: &[u8], meta: &TensorMeta, total_storage_elems: usize, out: &mut Vec<f32>) -> Result<()> {
    let elem_size = meta.dtype.byte_size();
    let numel = meta.numel()?;
    if numel == 0 {
        return Ok(());
    }
    let ndim = meta.shape.len();
    let mut coords = vec![0usize; ndim];
    for _ in 0..numel {
        let mut idx = meta.storage_offset;
        for (&coord, &stride) in coords.iter().zip(meta.strides.iter()) {
            let term = coord
                .checked_mul(stride)
                .ok_or_else(|| StreamingError::Archive("strided tensor offset overflow".to_owned()))?;
            idx = idx
                .checked_add(term)
                .ok_or_else(|| StreamingError::Archive("strided tensor offset overflow".to_owned()))?;
        }
        if idx >= total_storage_elems {
            return Err(StreamingError::Archive("strided tensor index out of bounds".to_owned()));
        }
        let off = idx
            .checked_mul(elem_size)
            .ok_or_else(|| StreamingError::Archive("strided tensor byte offset overflow".to_owned()))?;
        decode_slice_to_f32(&raw[off..off + elem_size], meta.dtype, out);
        for d in (0..ndim).rev() {
            coords[d] += 1;
            if coords[d] < meta.shape[d] {
                break;
            }
            coords[d] = 0;
        }
    }
    Ok(())
}

/// Converts IEEE 754 binary16 bits to f32.
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits as u32) & 0x8000) << 16;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let mant = (bits & 0x03ff) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut m = mant;
        let mut e = 127 - 14;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03ff;
        f32::from_bits(sign | (e << 23) | (m << 13))
    } else if exp == 31 {
        let f_mant = if mant == 0 { 0 } else { (mant << 13) | 0x0040_0000 };
        f32::from_bits(sign | 0x7f80_0000 | f_mant)
    } else {
        let f_exp = exp + (127 - 15);
        f32::from_bits(sign | (f_exp << 23) | (mant << 13))
    }
}

/// Converts bfloat16 bits to f32.
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

fn parse_zip_central_directory<R: Read + Seek>(reader: &mut R) -> Result<(u64, HashMap<String, ZipEntry>)> {
    let file_len = reader.seek(SeekFrom::End(0))?;
    if file_len < 22 {
        return Err(StreamingError::Archive("ZIP file too short".to_owned()));
    }
    let search_len = usize::try_from(file_len.min(65_557)).unwrap_or(65_557);
    let search_start = file_len - search_len as u64;
    reader.seek(SeekFrom::Start(search_start))?;
    let mut tail = vec![0u8; search_len];
    reader.read_exact(&mut tail)?;

    let eocd_rel = (0..=tail.len() - 22)
        .rev()
        .find(|&i| read_u32_le(&tail, i) == ZIP_EOCD_SIG)
        .ok_or_else(|| StreamingError::Archive("ZIP end of central directory not found".to_owned()))?;

    let eocd_abs = search_start
        .checked_add(eocd_rel as u64)
        .ok_or_else(|| StreamingError::Archive("ZIP EOCD offset overflow".to_owned()))?;
    let mut cd_entries = read_u16_le(&tail, eocd_rel + 10) as u64;
    let mut cd_size = read_u32_le(&tail, eocd_rel + 12) as u64;
    let mut cd_offset = read_u32_le(&tail, eocd_rel + 16) as u64;

    if cd_entries == 0xffff || cd_size == 0xffff_ffff || cd_offset == 0xffff_ffff {
        if eocd_abs < 20 {
            return Err(StreamingError::Archive("missing ZIP64 locator".to_owned()));
        }
        reader.seek(SeekFrom::Start(eocd_abs - 20))?;
        let mut loc = [0u8; 20];
        reader.read_exact(&mut loc)?;
        if read_u32_le(&loc, 0) != ZIP64_EOCD_LOCATOR_SIG {
            return Err(StreamingError::Archive("invalid ZIP64 EOCD locator signature".to_owned()));
        }
        let z64_offset = read_u64_le(&loc, 8);
        if z64_offset.checked_add(56).is_none_or(|end| end > file_len) {
            return Err(StreamingError::Archive("ZIP64 EOCD out of bounds".to_owned()));
        }
        reader.seek(SeekFrom::Start(z64_offset))?;
        let mut z64 = [0u8; 56];
        reader.read_exact(&mut z64)?;
        if read_u32_le(&z64, 0) != ZIP64_EOCD_SIG {
            return Err(StreamingError::Archive("invalid ZIP64 EOCD signature".to_owned()));
        }
        cd_entries = read_u64_le(&z64, 32);
        cd_size = read_u64_le(&z64, 40);
        cd_offset = read_u64_le(&z64, 48);
    }

    let cd_end = cd_offset
        .checked_add(cd_size)
        .ok_or_else(|| StreamingError::Archive("ZIP central directory offset overflow".to_owned()))?;
    if cd_size > MAX_PICKLE_BYTES as u64 || cd_end > file_len {
        return Err(StreamingError::Archive("invalid ZIP central directory bounds".to_owned()));
    }
    let cd_size_usize = u64_to_usize(cd_size, "ZIP central directory size")?;
    reader.seek(SeekFrom::Start(cd_offset))?;
    let mut cd_buf = vec![0u8; cd_size_usize];
    reader.read_exact(&mut cd_buf)?;

    let mut entries = HashMap::with_capacity(usize::try_from(cd_entries.min(4096)).unwrap_or(4096));
    let mut pos = 0usize;
    for _ in 0..cd_entries {
        if pos.checked_add(46).is_none_or(|end| end > cd_buf.len()) || read_u32_le(&cd_buf, pos) != ZIP_CD_SIG {
            return Err(StreamingError::Archive("corrupt ZIP central directory header".to_owned()));
        }
        let method = read_u16_le(&cd_buf, pos + 10);
        let crc32 = read_u32_le(&cd_buf, pos + 16);
        let mut comp_size = read_u32_le(&cd_buf, pos + 20) as u64;
        let mut uncomp_size = read_u32_le(&cd_buf, pos + 24) as u64;
        let name_len = read_u16_le(&cd_buf, pos + 28) as usize;
        let extra_len = read_u16_le(&cd_buf, pos + 30) as usize;
        let comment_len = read_u16_le(&cd_buf, pos + 32) as usize;
        let mut lfh_offset = read_u32_le(&cd_buf, pos + 42) as u64;

        let name_start = pos + 46;
        let extra_start = name_start
            .checked_add(name_len)
            .ok_or_else(|| StreamingError::Archive("ZIP entry name overflow".to_owned()))?;
        let extra_end = extra_start
            .checked_add(extra_len)
            .ok_or_else(|| StreamingError::Archive("ZIP entry extra overflow".to_owned()))?;
        let next_pos = extra_end
            .checked_add(comment_len)
            .ok_or_else(|| StreamingError::Archive("ZIP entry comment overflow".to_owned()))?;
        if next_pos > cd_buf.len() {
            return Err(StreamingError::Archive("truncated ZIP central directory entry".to_owned()));
        }
        let raw_name = std::str::from_utf8(&cd_buf[name_start..extra_start])
            .map_err(|_| StreamingError::Archive("non-UTF8 ZIP entry name".to_owned()))?;
        let clean = validate_archive_path(raw_name)?;

        if comp_size == 0xffff_ffff || uncomp_size == 0xffff_ffff || lfh_offset == 0xffff_ffff {
            parse_zip64_extra(&cd_buf[extra_start..extra_end], &mut uncomp_size, &mut comp_size, &mut lfh_offset)?;
        }

        entries.insert(
            clean,
            ZipEntry {
                method,
                crc32,
                compressed_size: comp_size,
                uncompressed_size: uncomp_size,
                local_header_offset: lfh_offset,
            },
        );
        pos = next_pos;
    }
    Ok((file_len, entries))
}

fn parse_zip64_extra(extra: &[u8], uncomp_size: &mut u64, comp_size: &mut u64, lfh_offset: &mut u64) -> Result<()> {
    let mut pos = 0usize;
    while pos.checked_add(4).is_some_and(|end| end <= extra.len()) {
        let id = read_u16_le(extra, pos);
        let len = read_u16_le(extra, pos + 2) as usize;
        pos += 4;
        let end = pos
            .checked_add(len)
            .ok_or_else(|| StreamingError::Archive("ZIP64 extra field length overflow".to_owned()))?;
        if end > extra.len() {
            return Err(StreamingError::Archive("truncated ZIP64 extra field".to_owned()));
        }
        if id == 0x0001 {
            let mut cursor = pos;
            if *uncomp_size == 0xffff_ffff && cursor.checked_add(8).is_some_and(|c| c <= end) {
                *uncomp_size = read_u64_le(extra, cursor);
                cursor += 8;
            }
            if *comp_size == 0xffff_ffff && cursor.checked_add(8).is_some_and(|c| c <= end) {
                *comp_size = read_u64_le(extra, cursor);
                cursor += 8;
            }
            if *lfh_offset == 0xffff_ffff && cursor.checked_add(8).is_some_and(|c| c <= end) {
                *lfh_offset = read_u64_le(extra, cursor);
            }
            return Ok(());
        }
        pos = end;
    }
    Ok(())
}

fn read_zip_entry<R: Read + Seek>(reader: &mut R, file_len: u64, entry: &ZipEntry, limit: usize) -> Result<Vec<u8>> {
    if entry.uncompressed_size > limit as u64 {
        return Err(StreamingError::Archive(format!(
            "ZIP entry size {} exceeds limit {limit}",
            entry.uncompressed_size
        )));
    }
    let lfh_end = entry
        .local_header_offset
        .checked_add(30)
        .ok_or_else(|| StreamingError::Archive("ZIP local header offset overflow".to_owned()))?;
    if lfh_end > file_len {
        return Err(StreamingError::Archive("ZIP local header out of bounds".to_owned()));
    }
    reader.seek(SeekFrom::Start(entry.local_header_offset))?;
    let mut lfh = [0u8; 30];
    reader.read_exact(&mut lfh)?;
    if read_u32_le(&lfh, 0) != ZIP_LFH_SIG {
        return Err(StreamingError::Archive("corrupt ZIP local file header".to_owned()));
    }
    let name_len = read_u16_le(&lfh, 26) as u64;
    let extra_len = read_u16_le(&lfh, 28) as u64;
    let data_offset = lfh_end
        .checked_add(name_len)
        .and_then(|o| o.checked_add(extra_len))
        .ok_or_else(|| StreamingError::Archive("ZIP entry data offset overflow".to_owned()))?;
    if data_offset > file_len {
        return Err(StreamingError::Archive("ZIP entry data offset past EOF".to_owned()));
    }
    reader.seek(SeekFrom::Start(data_offset))?;

    let initial_cap = usize::try_from(entry.uncompressed_size.min(INITIAL_READ_CAP as u64)).unwrap_or(INITIAL_READ_CAP);
    let mut out = Vec::with_capacity(initial_cap);
    match entry.method {
        ZIP_METHOD_STORED => {
            let data_end = data_offset
                .checked_add(entry.uncompressed_size)
                .ok_or_else(|| StreamingError::Archive("ZIP stored data range overflow".to_owned()))?;
            if data_end > file_len {
                return Err(StreamingError::Archive("ZIP stored entry truncated past EOF".to_owned()));
            }
            reader.by_ref().take(entry.uncompressed_size).read_to_end(&mut out)?;
        }
        ZIP_METHOD_DEFLATED => {
            if entry.compressed_size > MAX_TAR_ENTRY_BYTES {
                return Err(StreamingError::Archive(format!(
                    "ZIP compressed size {} exceeds limit",
                    entry.compressed_size
                )));
            }
            let comp_end = data_offset
                .checked_add(entry.compressed_size)
                .ok_or_else(|| StreamingError::Archive("ZIP compressed data range overflow".to_owned()))?;
            if comp_end > file_len {
                return Err(StreamingError::Archive("ZIP compressed entry extends past EOF".to_owned()));
            }
            let compressed_stream = reader.by_ref().take(entry.compressed_size);
            let mut decoder = DeflateDecoder::new(compressed_stream);
            let cap_plus_one = (limit as u64).saturating_add(1);
            decoder.by_ref().take(cap_plus_one).read_to_end(&mut out)?;
            if out.len() > limit {
                return Err(StreamingError::Archive("decompressed ZIP entry exceeds limit".to_owned()));
            }
        }
        method => {
            return Err(StreamingError::Archive(format!("unsupported ZIP compression method {method}")));
        }
    }

    if out.len() as u64 != entry.uncompressed_size {
        return Err(StreamingError::Archive("ZIP uncompressed size mismatch".to_owned()));
    }
    if entry.crc32 != 0 && crc32fast::hash(&out) != entry.crc32 {
        return Err(StreamingError::Archive("ZIP CRC-32 checksum mismatch".to_owned()));
    }
    Ok(out)
}

#[derive(Debug, Clone)]
enum PickleGlobal {
    OrderedDict,
    RebuildTensorV2,
    RebuildTensor,
    RebuildParameter,
    TorchSize,
    Storage(DType),
}

#[derive(Debug, Clone)]
struct Pickled {
    val: PickleValue,
    depth: usize,
    nodes: usize,
}

impl Pickled {
    fn leaf(val: PickleValue) -> Self {
        Self { val, depth: 0, nodes: 1 }
    }

    fn container(val: PickleValue, child_max_depth: usize, child_nodes: usize) -> Result<Self> {
        let depth = child_max_depth.saturating_add(1);
        if depth > MAX_PICKLE_DEPTH {
            return Err(StreamingError::Pickle(format!(
                "pickle container nesting depth {depth} exceeds limit {MAX_PICKLE_DEPTH}"
            )));
        }
        let nodes = child_nodes.saturating_add(1);
        Ok(Self { val, depth, nodes })
    }
}

#[derive(Debug, Clone)]
enum PickleValue {
    None,
    Bool,
    Int(i64),
    Float,
    Str(String),
    Bytes,
    Tuple(Vec<Pickled>),
    List(Vec<Pickled>),
    Dict(Vec<(Pickled, Pickled)>),
    Global(PickleGlobal),
    StorageRef { dtype: DType, key: String, numel: usize },
    Tensor(TensorMeta),
    Mark,
}

/// Safely parses a PyTorch `data.pkl` byte stream using a strict opcode and global allowlist.
pub fn parse_pytorch_pickle(bytes: &[u8]) -> Result<HashMap<String, TensorMeta>> {
    let mut vm =
        PickleVm { data: bytes, pos: 0, stack: Vec::with_capacity(256), memo: HashMap::new(), ops: 0, total_nodes: 0 };
    let root = vm.run()?;
    extract_state_dict(root.val, 0)
}

fn extract_state_dict(root: PickleValue, depth: usize) -> Result<HashMap<String, TensorMeta>> {
    if depth > 4 {
        return Err(StreamingError::Pickle("state_dict nesting too deep".to_owned()));
    }
    let PickleValue::Dict(pairs) = root else {
        return Err(StreamingError::Pickle("checkpoint root is not a dictionary".to_owned()));
    };

    let mut out = HashMap::new();
    let mut nested: Option<PickleValue> = None;
    for (k, v) in pairs {
        let PickleValue::Str(key) = k.val else {
            continue;
        };
        if key == "state_dict" && matches!(v.val, PickleValue::Dict(_)) {
            nested = Some(v.val);
        } else if let PickleValue::Tensor(meta) = v.val {
            out.insert(key, meta);
        }
    }
    if out.is_empty()
        && let Some(inner) = nested
    {
        return extract_state_dict(inner, depth + 1);
    }
    Ok(out)
}

struct PickleVm<'a> {
    data: &'a [u8],
    pos: usize,
    stack: Vec<Pickled>,
    memo: HashMap<u32, Pickled>,
    ops: usize,
    total_nodes: usize,
}

impl<'a> PickleVm<'a> {
    fn charge_nodes(&mut self, count: usize) -> Result<()> {
        let next = self
            .total_nodes
            .checked_add(count)
            .ok_or_else(|| StreamingError::Pickle("pickle node budget overflow".to_owned()))?;
        if next > MAX_PICKLE_NODES {
            return Err(StreamingError::Pickle(format!("pickle node budget exceeded ({next} > {MAX_PICKLE_NODES})")));
        }
        self.total_nodes = next;
        Ok(())
    }

    fn push_leaf(&mut self, val: PickleValue) -> Result<()> {
        self.charge_nodes(1)?;
        self.stack.push(Pickled::leaf(val));
        Ok(())
    }

    fn push_tuple(&mut self, items: Vec<Pickled>) -> Result<()> {
        self.charge_nodes(1)?;
        let (max_d, sum_n) =
            items.iter().fold((0usize, 0usize), |(d, n), it| (d.max(it.depth), n.saturating_add(it.nodes)));
        let node = Pickled::container(PickleValue::Tuple(items), max_d, sum_n)?;
        self.stack.push(node);
        Ok(())
    }

    fn push_list(&mut self, items: Vec<Pickled>) -> Result<()> {
        self.charge_nodes(1)?;
        let (max_d, sum_n) =
            items.iter().fold((0usize, 0usize), |(d, n), it| (d.max(it.depth), n.saturating_add(it.nodes)));
        let node = Pickled::container(PickleValue::List(items), max_d, sum_n)?;
        self.stack.push(node);
        Ok(())
    }

    fn push_dict(&mut self, pairs: Vec<(Pickled, Pickled)>) -> Result<()> {
        self.charge_nodes(1)?;
        let (max_d, sum_n) = pairs.iter().fold((0usize, 0usize), |(d, n), (k, v)| {
            (d.max(k.depth).max(v.depth), n.saturating_add(k.nodes).saturating_add(v.nodes))
        });
        let node = Pickled::container(PickleValue::Dict(pairs), max_d, sum_n)?;
        self.stack.push(node);
        Ok(())
    }

    fn run(&mut self) -> Result<Pickled> {
        while self.pos < self.data.len() {
            self.ops += 1;
            if self.ops > MAX_PICKLE_OPS {
                return Err(StreamingError::Pickle("pickle opcode count exceeded limit".to_owned()));
            }
            if self.stack.len() > MAX_PICKLE_STACK {
                return Err(StreamingError::Pickle("pickle stack exceeded limit".to_owned()));
            }
            let op = self.read_u8()?;
            match op {
                0x80 => {
                    let proto = self.read_u8()?;
                    if !(2..=5).contains(&proto) {
                        return Err(StreamingError::UnsafePickle(format!("unsupported pickle protocol {proto}")));
                    }
                }
                0x95 => {
                    let _frame_len = self.read_u64_le()?;
                }
                b'.' => {
                    return self.pop();
                }
                b'(' => self.push_leaf(PickleValue::Mark)?,
                b'0' => {
                    let _ = self.pop()?;
                }
                b'1' => {
                    let _ = self.pop_to_mark()?;
                }
                b'2' => {
                    let top_nodes =
                        self.stack.last().ok_or_else(|| StreamingError::Pickle("DUP on empty stack".to_owned()))?.nodes;
                    self.charge_nodes(top_nodes)?;
                    let top = self.stack.last().unwrap().clone();
                    self.stack.push(top);
                }
                b'N' => self.push_leaf(PickleValue::None)?,
                0x88 | 0x89 => self.push_leaf(PickleValue::Bool)?,
                b'K' => {
                    let v = self.read_u8()? as i64;
                    self.push_leaf(PickleValue::Int(v))?;
                }
                b'M' => {
                    let v = self.read_u16_le()? as i64;
                    self.push_leaf(PickleValue::Int(v))?;
                }
                b'J' => {
                    let v = self.read_i32_le()? as i64;
                    self.push_leaf(PickleValue::Int(v))?;
                }
                b'I' => {
                    let line = self.read_line()?;
                    let val = match line {
                        "01" | "00" => PickleValue::Bool,
                        _ => PickleValue::Int(
                            line.parse::<i64>().map_err(|_| StreamingError::Pickle(format!("invalid INT '{line}'")))?,
                        ),
                    };
                    self.push_leaf(val)?;
                }
                0x8a => {
                    let n = self.read_u8()? as usize;
                    let v = self.read_signed_long(n)?;
                    self.push_leaf(PickleValue::Int(v))?;
                }
                0x8b => {
                    let n = self.read_i32_le()?;
                    if !(0..=16).contains(&n) {
                        return Err(StreamingError::Pickle("invalid LONG4 width".to_owned()));
                    }
                    let v = self.read_signed_long(n as usize)?;
                    self.push_leaf(PickleValue::Int(v))?;
                }
                b'G' => {
                    let _raw = self.read_exact(8)?;
                    self.push_leaf(PickleValue::Float)?;
                }
                b'X' => {
                    let n = u64_to_usize(self.read_u32_le()? as u64, "BINUNICODE length")?;
                    let s = self.read_utf8(n)?;
                    self.push_leaf(PickleValue::Str(s))?;
                }
                0x8c => {
                    let n = self.read_u8()? as usize;
                    let s = self.read_utf8(n)?;
                    self.push_leaf(PickleValue::Str(s))?;
                }
                0x8d => {
                    let n = u64_to_usize(self.read_u64_le()?, "BINUNICODE8 length")?;
                    let s = self.read_utf8(n)?;
                    self.push_leaf(PickleValue::Str(s))?;
                }
                b'S' | b'V' => {
                    let line = self.read_line()?;
                    let unquoted = line.trim_matches(['\'', '"']).to_owned();
                    self.push_leaf(PickleValue::Str(unquoted))?;
                }
                b'B' => {
                    let n = u64_to_usize(self.read_u32_le()? as u64, "BINBYTES length")?;
                    let _raw = self.read_exact(n)?;
                    self.push_leaf(PickleValue::Bytes)?;
                }
                b'C' => {
                    let n = self.read_u8()? as usize;
                    let _raw = self.read_exact(n)?;
                    self.push_leaf(PickleValue::Bytes)?;
                }
                0x8e => {
                    let n = u64_to_usize(self.read_u64_le()?, "BINBYTES8 length")?;
                    let _raw = self.read_exact(n)?;
                    self.push_leaf(PickleValue::Bytes)?;
                }
                b'}' => self.push_dict(Vec::new())?,
                b'd' => {
                    let items = self.pop_to_mark()?;
                    let pairs = chunk_kv_pairs(items)?;
                    self.push_dict(pairs)?;
                }
                b's' => {
                    let val = self.pop()?;
                    let key = self.pop()?;
                    let added_depth = key.depth.max(val.depth).saturating_add(1);
                    let added_nodes = key.nodes.saturating_add(val.nodes);
                    match self.stack.last_mut() {
                        Some(target) if matches!(target.val, PickleValue::Dict(_)) => {
                            let new_depth = target.depth.max(added_depth);
                            if new_depth > MAX_PICKLE_DEPTH {
                                return Err(StreamingError::Pickle("pickle dict nesting depth exceeded".to_owned()));
                            }
                            target.depth = new_depth;
                            target.nodes = target.nodes.saturating_add(added_nodes);
                            if let PickleValue::Dict(pairs) = &mut target.val {
                                pairs.push((key, val));
                            }
                        }
                        _ => return Err(StreamingError::Pickle("SETITEM target is not a dict".to_owned())),
                    }
                }
                b'u' => {
                    let items = self.pop_to_mark()?;
                    let pairs = chunk_kv_pairs(items)?;
                    let (max_d, added_nodes) = pairs.iter().fold((0usize, 0usize), |(d, n), (k, v)| {
                        (d.max(k.depth).max(v.depth), n.saturating_add(k.nodes).saturating_add(v.nodes))
                    });
                    match self.stack.last_mut() {
                        Some(target) if matches!(target.val, PickleValue::Dict(_)) => {
                            if !pairs.is_empty() {
                                let new_depth = target.depth.max(max_d.saturating_add(1));
                                if new_depth > MAX_PICKLE_DEPTH {
                                    return Err(StreamingError::Pickle(
                                        "pickle dict nesting depth exceeded".to_owned(),
                                    ));
                                }
                                target.depth = new_depth;
                                target.nodes = target.nodes.saturating_add(added_nodes);
                            }
                            if let PickleValue::Dict(existing) = &mut target.val {
                                existing.extend(pairs);
                            }
                        }
                        _ => return Err(StreamingError::Pickle("SETITEMS target is not a dict".to_owned())),
                    }
                }
                b']' => self.push_list(Vec::new())?,
                b'l' => {
                    let items = self.pop_to_mark()?;
                    self.push_list(items)?;
                }
                b'a' => {
                    let val = self.pop()?;
                    let added_depth = val.depth.saturating_add(1);
                    let added_nodes = val.nodes;
                    match self.stack.last_mut() {
                        Some(target) if matches!(target.val, PickleValue::List(_)) => {
                            let new_depth = target.depth.max(added_depth);
                            if new_depth > MAX_PICKLE_DEPTH {
                                return Err(StreamingError::Pickle("pickle list nesting depth exceeded".to_owned()));
                            }
                            target.depth = new_depth;
                            target.nodes = target.nodes.saturating_add(added_nodes);
                            if let PickleValue::List(list) = &mut target.val {
                                list.push(val);
                            }
                        }
                        _ => return Err(StreamingError::Pickle("APPEND target is not a list".to_owned())),
                    }
                }
                b'e' => {
                    let items = self.pop_to_mark()?;
                    let (max_d, added_nodes) =
                        items.iter().fold((0usize, 0usize), |(d, n), it| (d.max(it.depth), n.saturating_add(it.nodes)));
                    match self.stack.last_mut() {
                        Some(target) if matches!(target.val, PickleValue::List(_)) => {
                            if !items.is_empty() {
                                let new_depth = target.depth.max(max_d.saturating_add(1));
                                if new_depth > MAX_PICKLE_DEPTH {
                                    return Err(StreamingError::Pickle(
                                        "pickle list nesting depth exceeded".to_owned(),
                                    ));
                                }
                                target.depth = new_depth;
                                target.nodes = target.nodes.saturating_add(added_nodes);
                            }
                            if let PickleValue::List(list) = &mut target.val {
                                list.extend(items);
                            }
                        }
                        _ => return Err(StreamingError::Pickle("APPENDS target is not a list".to_owned())),
                    }
                }
                b')' => self.push_tuple(Vec::new())?,
                b't' => {
                    let items = self.pop_to_mark()?;
                    self.push_tuple(items)?;
                }
                0x85 => {
                    let a = self.pop()?;
                    self.push_tuple(vec![a])?;
                }
                0x86 => {
                    let b = self.pop()?;
                    let a = self.pop()?;
                    self.push_tuple(vec![a, b])?;
                }
                0x87 => {
                    let c = self.pop()?;
                    let b = self.pop()?;
                    let a = self.pop()?;
                    self.push_tuple(vec![a, b, c])?;
                }
                b'p' => {
                    let line = self.read_line()?;
                    let idx: u32 = line.parse().map_err(|_| StreamingError::Pickle("invalid PUT index".to_owned()))?;
                    self.memo_put(idx)?;
                }
                b'q' => {
                    let idx = self.read_u8()? as u32;
                    self.memo_put(idx)?;
                }
                b'r' => {
                    let idx = self.read_u32_le()?;
                    self.memo_put(idx)?;
                }
                0x94 => {
                    let idx = self.memo.len() as u32;
                    self.memo_put(idx)?;
                }
                b'g' => {
                    let line = self.read_line()?;
                    let idx: u32 = line.parse().map_err(|_| StreamingError::Pickle("invalid GET index".to_owned()))?;
                    self.memo_get(idx)?;
                }
                b'h' => {
                    let idx = self.read_u8()? as u32;
                    self.memo_get(idx)?;
                }
                b'j' => {
                    let idx = self.read_u32_le()?;
                    self.memo_get(idx)?;
                }
                b'c' => {
                    let module = self.read_line()?.to_owned();
                    let name = self.read_line()?.to_owned();
                    let global = resolve_allowlisted_global(&module, &name)?;
                    self.push_leaf(PickleValue::Global(global))?;
                }
                0x93 => {
                    let name = expect_str(self.pop()?.val, "STACK_GLOBAL name")?;
                    let module = expect_str(self.pop()?.val, "STACK_GLOBAL module")?;
                    let global = resolve_allowlisted_global(&module, &name)?;
                    self.push_leaf(PickleValue::Global(global))?;
                }
                b'Q' => {
                    let pid = self.pop()?;
                    let storage = parse_persistent_storage(pid.val)?;
                    self.push_leaf(storage)?;
                }
                b'R' => {
                    let args = self.pop()?;
                    let func = self.pop()?;
                    let reduced = apply_allowlisted_reduce(func.val, args.val)?;
                    self.charge_nodes(1)?;
                    self.stack.push(reduced);
                }
                b'b' => {
                    let state = self.pop()?;
                    match (&state.val, self.stack.last().map(|t| &t.val)) {
                        (
                            PickleValue::Dict(_) | PickleValue::None | PickleValue::Tuple(_),
                            Some(PickleValue::Dict(_) | PickleValue::Tensor(_)),
                        ) => {}
                        _ => {
                            return Err(StreamingError::UnsafePickle("disallowed BUILD target or state".to_owned()));
                        }
                    }
                }
                other => {
                    return Err(StreamingError::UnsafePickle(format!("disallowed pickle opcode 0x{other:02x}")));
                }
            }
        }
        Err(StreamingError::Pickle("pickle stream ended without STOP opcode".to_owned()))
    }

    fn read_u8(&mut self) -> Result<u8> {
        let &b =
            self.data.get(self.pos).ok_or_else(|| StreamingError::Pickle("unexpected EOF in pickle".to_owned()))?;
        self.pos += 1;
        Ok(b)
    }

    fn read_exact(&mut self, len: usize) -> Result<&'a [u8]> {
        if len > MAX_PICKLE_BYTES {
            return Err(StreamingError::Pickle("oversized pickle slice".to_owned()));
        }
        let end =
            self.pos.checked_add(len).ok_or_else(|| StreamingError::Pickle("pickle offset overflow".to_owned()))?;
        if end > self.data.len() {
            return Err(StreamingError::Pickle("unexpected EOF in pickle".to_owned()));
        }
        let slice = &self.data[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn read_u16_le(&mut self) -> Result<u16> {
        let b = self.read_exact(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn read_i32_le(&mut self) -> Result<i32> {
        let b = self.read_exact(4)?;
        Ok(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_u32_le(&mut self) -> Result<u32> {
        let b = self.read_exact(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_u64_le(&mut self) -> Result<u64> {
        let b = self.read_exact(8)?;
        Ok(u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]))
    }

    fn read_signed_long(&mut self, n: usize) -> Result<i64> {
        if n == 0 {
            return Ok(0);
        }
        if n > 8 {
            return Err(StreamingError::Pickle("pickle integer exceeds 64 bits".to_owned()));
        }
        let raw = self.read_exact(n)?;
        let sign_extend = if raw[n - 1] & 0x80 != 0 { 0xff } else { 0x00 };
        let mut buf = [sign_extend; 8];
        buf[..n].copy_from_slice(raw);
        Ok(i64::from_le_bytes(buf))
    }

    fn read_line(&mut self) -> Result<&'a str> {
        let start = self.pos;
        let rel = self.data[start..]
            .iter()
            .position(|&b| b == b'\n')
            .ok_or_else(|| StreamingError::Pickle("unterminated pickle line".to_owned()))?;
        self.pos = start + rel + 1;
        let line = &self.data[start..start + rel];
        let trimmed = line.strip_suffix(b"\r").unwrap_or(line);
        std::str::from_utf8(trimmed).map_err(|_| StreamingError::Pickle("non-UTF8 line in pickle".to_owned()))
    }

    fn read_utf8(&mut self, len: usize) -> Result<String> {
        let raw = self.read_exact(len)?;
        std::str::from_utf8(raw)
            .map(str::to_owned)
            .map_err(|_| StreamingError::Pickle("invalid UTF-8 string in pickle".to_owned()))
    }

    fn pop(&mut self) -> Result<Pickled> {
        self.stack.pop().ok_or_else(|| StreamingError::Pickle("pickle stack underflow".to_owned()))
    }

    fn pop_to_mark(&mut self) -> Result<Vec<Pickled>> {
        let mark_pos = self
            .stack
            .iter()
            .rposition(|v| matches!(v.val, PickleValue::Mark))
            .ok_or_else(|| StreamingError::Pickle("pickle MARK not found".to_owned()))?;
        let items = self.stack.split_off(mark_pos + 1);
        self.stack.pop();
        Ok(items)
    }

    fn memo_put(&mut self, idx: u32) -> Result<()> {
        let nodes =
            self.stack.last().ok_or_else(|| StreamingError::Pickle("memo PUT on empty stack".to_owned()))?.nodes;
        self.charge_nodes(nodes)?;
        let top = self.stack.last().unwrap().clone();
        self.memo.insert(idx, top);
        Ok(())
    }

    fn memo_get(&mut self, idx: u32) -> Result<()> {
        let nodes =
            self.memo.get(&idx).ok_or_else(|| StreamingError::Pickle(format!("missing pickle memo key {idx}")))?.nodes;
        self.charge_nodes(nodes)?;
        let val = self.memo.get(&idx).unwrap().clone();
        self.stack.push(val);
        Ok(())
    }
}

fn resolve_allowlisted_global(module: &str, name: &str) -> Result<PickleGlobal> {
    match (module, name) {
        ("collections", "OrderedDict") => Ok(PickleGlobal::OrderedDict),
        ("torch._utils", "_rebuild_tensor_v2") => Ok(PickleGlobal::RebuildTensorV2),
        ("torch._utils", "_rebuild_tensor") => Ok(PickleGlobal::RebuildTensor),
        ("torch._utils", "_rebuild_parameter") | ("torch._utils", "_rebuild_parameter_with_state") => {
            Ok(PickleGlobal::RebuildParameter)
        }
        ("torch", "Size") => Ok(PickleGlobal::TorchSize),
        ("torch", "FloatStorage") => Ok(PickleGlobal::Storage(DType::F32)),
        ("torch", "HalfStorage") => Ok(PickleGlobal::Storage(DType::F16)),
        ("torch", "BFloat16Storage") => Ok(PickleGlobal::Storage(DType::BF16)),
        ("torch", "DoubleStorage") => Ok(PickleGlobal::Storage(DType::F64)),
        ("torch", "LongStorage") => Ok(PickleGlobal::Storage(DType::I64)),
        ("torch", "IntStorage") => Ok(PickleGlobal::Storage(DType::I32)),
        ("torch", "ShortStorage") => Ok(PickleGlobal::Storage(DType::I16)),
        ("torch", "CharStorage") => Ok(PickleGlobal::Storage(DType::I8)),
        ("torch", "ByteStorage") => Ok(PickleGlobal::Storage(DType::U8)),
        ("torch", "BoolStorage") => Ok(PickleGlobal::Storage(DType::Bool)),
        _ => Err(StreamingError::UnsafePickle(format!("disallowed pickle global {module}.{name}"))),
    }
}

fn parse_persistent_storage(pid: PickleValue) -> Result<PickleValue> {
    let PickleValue::Tuple(mut items) = pid else {
        return Err(StreamingError::UnsafePickle("persistent ID is not a storage tuple".to_owned()));
    };
    if items.len() < 5 {
        return Err(StreamingError::Pickle("short storage persistent ID".to_owned()));
    }
    let tag = expect_str(items.remove(0).val, "storage tag")?;
    if tag != "storage" {
        return Err(StreamingError::UnsafePickle(format!("unsupported persistent ID tag '{tag}'")));
    }
    let dtype = match items.remove(0).val {
        PickleValue::Global(PickleGlobal::Storage(dt)) => dt,
        _ => return Err(StreamingError::UnsafePickle("unsupported storage type".to_owned())),
    };
    let key = match items.remove(0).val {
        PickleValue::Str(s) => s,
        PickleValue::Int(i) => i.to_string(),
        _ => return Err(StreamingError::Pickle("invalid storage key".to_owned())),
    };
    let _device = items.remove(0);
    let numel = expect_usize(items.remove(0).val, "storage numel")?;
    Ok(PickleValue::StorageRef { dtype, key, numel })
}

fn apply_allowlisted_reduce(func: PickleValue, args: PickleValue) -> Result<Pickled> {
    let PickleValue::Global(global) = func else {
        return Err(StreamingError::UnsafePickle("REDUCE on non-global callable".to_owned()));
    };
    let PickleValue::Tuple(mut args) = args else {
        return Err(StreamingError::Pickle("REDUCE arguments are not a tuple".to_owned()));
    };
    match global {
        PickleGlobal::OrderedDict => {
            if args.is_empty() {
                return Pickled::container(PickleValue::Dict(Vec::new()), 0, 0);
            }
            if let Some(Pickled { val: PickleValue::List(entries), .. }) = args.pop() {
                let mut pairs = Vec::with_capacity(entries.len());
                let mut max_d = 0usize;
                let mut sum_n = 0usize;
                for item in entries {
                    let PickleValue::Tuple(mut kv) = item.val else {
                        return Err(StreamingError::Pickle("OrderedDict entry is not a pair".to_owned()));
                    };
                    if kv.len() != 2 {
                        return Err(StreamingError::Pickle("OrderedDict entry must have 2 elements".to_owned()));
                    }
                    let val = kv.pop().unwrap();
                    let key = kv.pop().unwrap();
                    max_d = max_d.max(key.depth).max(val.depth);
                    sum_n = sum_n.saturating_add(key.nodes).saturating_add(val.nodes);
                    pairs.push((key, val));
                }
                return Pickled::container(PickleValue::Dict(pairs), max_d, sum_n);
            }
            Pickled::container(PickleValue::Dict(Vec::new()), 0, 0)
        }
        PickleGlobal::TorchSize => {
            if let Some(first) = args.into_iter().next() {
                Ok(first)
            } else {
                Pickled::container(PickleValue::Tuple(Vec::new()), 0, 0)
            }
        }
        PickleGlobal::RebuildTensorV2 | PickleGlobal::RebuildTensor => {
            if args.len() < 4 {
                return Err(StreamingError::Pickle("too few arguments to _rebuild_tensor".to_owned()));
            }
            let storage = args.remove(0).val;
            let offset = expect_usize(args.remove(0).val, "storage_offset")?;
            let shape = expect_usize_seq(args.remove(0).val, "shape")?;
            let strides = expect_usize_seq(args.remove(0).val, "strides")?;
            if shape.len() > MAX_PICKLE_DEPTH || strides.len() != shape.len() {
                return Err(StreamingError::Pickle("invalid tensor rank or strides".to_owned()));
            }
            let PickleValue::StorageRef { dtype, key, numel } = storage else {
                return Err(StreamingError::Pickle("tensor storage argument is not a StorageRef".to_owned()));
            };
            Ok(Pickled::leaf(PickleValue::Tensor(TensorMeta {
                dtype,
                storage_key: key,
                storage_numel: numel,
                storage_offset: offset,
                shape,
                strides,
            })))
        }
        PickleGlobal::RebuildParameter => {
            let Some(first) = args.into_iter().next() else {
                return Err(StreamingError::Pickle("missing tensor in _rebuild_parameter".to_owned()));
            };
            match first.val {
                PickleValue::Tensor(meta) => Ok(Pickled::leaf(PickleValue::Tensor(meta))),
                _ => Err(StreamingError::Pickle("_rebuild_parameter argument is not a tensor".to_owned())),
            }
        }
        PickleGlobal::Storage(_) => {
            Err(StreamingError::UnsafePickle("direct storage constructor call not allowed".to_owned()))
        }
    }
}

fn chunk_kv_pairs(items: Vec<Pickled>) -> Result<Vec<(Pickled, Pickled)>> {
    if !items.len().is_multiple_of(2) {
        return Err(StreamingError::Pickle("odd number of elements in dict construction".to_owned()));
    }
    let mut pairs = Vec::with_capacity(items.len() / 2);
    let mut iter = items.into_iter();
    while let (Some(k), Some(v)) = (iter.next(), iter.next()) {
        pairs.push((k, v));
    }
    Ok(pairs)
}

fn expect_str(val: PickleValue, ctx: &str) -> Result<String> {
    match val {
        PickleValue::Str(s) => Ok(s),
        _ => Err(StreamingError::Pickle(format!("expected string for {ctx}"))),
    }
}

fn expect_usize(val: PickleValue, ctx: &str) -> Result<usize> {
    match val {
        PickleValue::Int(i) if i >= 0 => {
            usize::try_from(i).map_err(|_| StreamingError::Pickle(format!("integer overflow for {ctx}")))
        }
        _ => Err(StreamingError::Pickle(format!("expected non-negative integer for {ctx}"))),
    }
}

fn expect_usize_seq(val: PickleValue, ctx: &str) -> Result<Vec<usize>> {
    let items = match val {
        PickleValue::Tuple(v) | PickleValue::List(v) => v,
        _ => return Err(StreamingError::Pickle(format!("expected tuple/list for {ctx}"))),
    };
    items.into_iter().map(|item| expect_usize(item.val, ctx)).collect()
}

fn u64_to_usize(val: u64, ctx: &str) -> Result<usize> {
    usize::try_from(val).map_err(|_| StreamingError::Archive(format!("{ctx} exceeds platform size")))
}

fn read_u16_le(buf: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([buf[off], buf[off + 1]])
}

fn read_u32_le(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

fn read_u64_le(buf: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        buf[off],
        buf[off + 1],
        buf[off + 2],
        buf[off + 3],
        buf[off + 4],
        buf[off + 5],
        buf[off + 6],
        buf[off + 7],
    ])
}

#[cfg(test)]
pub(crate) mod test_helpers {
    use super::*;
    use flate2::Compression;
    use flate2::write::GzEncoder;
    use std::io::Write;

    pub fn build_sentencepiece_proto(pieces: &[(&str, u64)]) -> Vec<u8> {
        let mut out = Vec::new();
        for &(piece, kind) in pieces {
            let mut item = Vec::new();
            // field 1: string piece
            item.push((1 << 3) | 2);
            push_varint(&mut item, piece.len() as u64);
            item.extend_from_slice(piece.as_bytes());
            // field 3: varint type (wire type 0)
            item.push(3 << 3);
            push_varint(&mut item, kind);

            out.push((1 << 3) | 2);
            push_varint(&mut out, item.len() as u64);
            out.extend_from_slice(&item);
        }
        out
    }

    fn push_varint(out: &mut Vec<u8>, mut val: u64) {
        loop {
            let mut byte = (val & 0x7f) as u8;
            val >>= 7;
            if val != 0 {
                byte |= 0x80;
            }
            out.push(byte);
            if val == 0 {
                break;
            }
        }
    }

    pub fn build_zip(entries: &[(&str, &[u8])]) -> Vec<u8> {
        let mut zip = Vec::new();
        let mut cd = Vec::new();
        for &(name, data) in entries {
            let lfh_offset = zip.len() as u32;
            let crc = crc32fast::hash(data);
            let len = data.len() as u32;
            let name_bytes = name.as_bytes();

            zip.extend_from_slice(&ZIP_LFH_SIG.to_le_bytes());
            zip.extend_from_slice(&20u16.to_le_bytes());
            zip.extend_from_slice(&0u16.to_le_bytes());
            zip.extend_from_slice(&ZIP_METHOD_STORED.to_le_bytes());
            zip.extend_from_slice(&0u16.to_le_bytes());
            zip.extend_from_slice(&0u16.to_le_bytes());
            zip.extend_from_slice(&crc.to_le_bytes());
            zip.extend_from_slice(&len.to_le_bytes());
            zip.extend_from_slice(&len.to_le_bytes());
            zip.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
            zip.extend_from_slice(&0u16.to_le_bytes());
            zip.extend_from_slice(name_bytes);
            zip.extend_from_slice(data);

            cd.extend_from_slice(&ZIP_CD_SIG.to_le_bytes());
            cd.extend_from_slice(&20u16.to_le_bytes());
            cd.extend_from_slice(&20u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&ZIP_METHOD_STORED.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&crc.to_le_bytes());
            cd.extend_from_slice(&len.to_le_bytes());
            cd.extend_from_slice(&len.to_le_bytes());
            cd.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u32.to_le_bytes());
            cd.extend_from_slice(&lfh_offset.to_le_bytes());
            cd.extend_from_slice(name_bytes);
        }

        let cd_offset = zip.len() as u32;
        let cd_size = cd.len() as u32;
        zip.extend_from_slice(&cd);
        zip.extend_from_slice(&ZIP_EOCD_SIG.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&(entries.len() as u16).to_le_bytes());
        zip.extend_from_slice(&(entries.len() as u16).to_le_bytes());
        zip.extend_from_slice(&cd_size.to_le_bytes());
        zip.extend_from_slice(&cd_offset.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip
    }

    pub fn build_tar(entries: &[(&str, &[u8])]) -> Vec<u8> {
        let mut tar = Vec::new();
        for &(name, data) in entries {
            let mut hdr = [0u8; TAR_BLOCK];
            let nb = name.as_bytes();
            hdr[..nb.len()].copy_from_slice(nb);
            hdr[100..107].copy_from_slice(b"0000644");
            let size_oct = format!("{:011o}", data.len());
            hdr[124..135].copy_from_slice(size_oct.as_bytes());
            hdr[156] = b'0';
            hdr[257..263].copy_from_slice(b"ustar\0");
            hdr[263..265].copy_from_slice(b"00");
            hdr[148..156].fill(b' ');
            let sum: u32 = hdr.iter().map(|&b| b as u32).sum();
            let cksum = format!("{sum:06o}\0 ");
            hdr[148..156].copy_from_slice(cksum.as_bytes());
            tar.extend_from_slice(&hdr);
            tar.extend_from_slice(data);
            let rem = data.len() % TAR_BLOCK;
            if rem != 0 {
                tar.resize(tar.len() + (TAR_BLOCK - rem), 0);
            }
        }
        tar.resize(tar.len() + 2 * TAR_BLOCK, 0);
        tar
    }

    pub fn build_tar_gz(entries: &[(&str, &[u8])]) -> Vec<u8> {
        let raw = build_tar(entries);
        let mut enc = GzEncoder::new(Vec::new(), Compression::default());
        enc.write_all(&raw).unwrap();
        enc.finish().unwrap()
    }

    fn push_binunicode(out: &mut Vec<u8>, s: &str) {
        out.push(b'X');
        out.extend_from_slice(&(s.len() as u32).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    }

    fn push_global(out: &mut Vec<u8>, module: &str, name: &str) {
        out.push(b'c');
        out.extend_from_slice(module.as_bytes());
        out.push(b'\n');
        out.extend_from_slice(name.as_bytes());
        out.push(b'\n');
    }

    fn push_int(out: &mut Vec<u8>, v: i32) {
        out.push(b'J');
        out.extend_from_slice(&v.to_le_bytes());
    }

    fn push_usize_tuple(out: &mut Vec<u8>, dims: &[usize]) {
        out.push(b'(');
        for &d in dims {
            push_int(out, d as i32);
        }
        out.push(b't');
    }

    fn row_major_strides(shape: &[usize]) -> Vec<usize> {
        let mut strides = vec![1; shape.len()];
        let mut acc = 1;
        for i in (0..shape.len()).rev() {
            strides[i] = acc;
            acc *= shape[i];
        }
        strides
    }

    pub fn build_pytorch_ckpt(tensors: &[(&str, DType, &[usize], &[u8])], nested_state_dict: bool) -> Vec<u8> {
        let mut pkl = Vec::new();
        pkl.push(0x80);
        pkl.push(2);
        push_global(&mut pkl, "collections", "OrderedDict");
        pkl.push(b')');
        pkl.push(b'R');
        pkl.push(b'(');
        if nested_state_dict {
            push_binunicode(&mut pkl, "state_dict");
            push_global(&mut pkl, "collections", "OrderedDict");
            pkl.push(b')');
            pkl.push(b'R');
            pkl.push(b'(');
        }

        let mut zip_entries: Vec<(String, Vec<u8>)> = Vec::new();
        for (idx, &(name, dtype, shape, raw)) in tensors.iter().enumerate() {
            let storage_key = idx.to_string();
            let storage_name = match dtype {
                DType::F32 => "FloatStorage",
                DType::F16 => "HalfStorage",
                DType::BF16 => "BFloat16Storage",
                DType::F64 => "DoubleStorage",
                DType::I64 => "LongStorage",
                DType::I32 => "IntStorage",
                DType::I16 => "ShortStorage",
                DType::I8 => "CharStorage",
                DType::U8 => "ByteStorage",
                DType::Bool => "BoolStorage",
            };
            let numel: usize = shape.iter().product();
            let strides = row_major_strides(shape);

            push_binunicode(&mut pkl, name);
            push_global(&mut pkl, "torch._utils", "_rebuild_tensor_v2");
            pkl.push(b'(');
            pkl.push(b'(');
            push_binunicode(&mut pkl, "storage");
            push_global(&mut pkl, "torch", storage_name);
            push_binunicode(&mut pkl, &storage_key);
            push_binunicode(&mut pkl, "cpu");
            push_int(&mut pkl, numel as i32);
            pkl.push(b't');
            pkl.push(b'Q');
            push_int(&mut pkl, 0);
            push_usize_tuple(&mut pkl, shape);
            push_usize_tuple(&mut pkl, &strides);
            pkl.push(0x89);
            push_global(&mut pkl, "collections", "OrderedDict");
            pkl.push(b')');
            pkl.push(b'R');
            pkl.push(b't');
            pkl.push(b'R');

            zip_entries.push((format!("archive/data/{storage_key}"), raw.to_vec()));
        }

        pkl.push(b'u');
        if nested_state_dict {
            pkl.push(b'u');
        }
        pkl.push(b'.');

        zip_entries.insert(0, ("archive/data.pkl".to_owned(), pkl));
        let refs: Vec<(&str, &[u8])> = zip_entries.iter().map(|(k, v)| (k.as_str(), v.as_slice())).collect();
        build_zip(&refs)
    }

    pub fn f32_to_f16_bits(v: f32) -> u16 {
        let bits = v.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xff) as i32;
        let mant = bits & 0x007f_ffff;
        if exp == 255 {
            return sign | 0x7c00 | if mant != 0 { 0x0200 } else { 0 };
        }
        let new_exp = exp - 127 + 15;
        if new_exp >= 31 {
            return sign | 0x7c00;
        }
        if new_exp <= 0 {
            if new_exp < -10 {
                return sign;
            }
            let shifted = (mant | 0x0080_0000) >> (14 - new_exp);
            return sign | shifted as u16;
        }
        sign | ((new_exp as u16) << 10) | ((mant >> 13) as u16)
    }

    pub fn f32_to_bf16_bits(v: f32) -> u16 {
        let bits = v.to_bits();
        let rounding = 0x7fff + ((bits >> 16) & 1);
        ((bits.wrapping_add(rounding)) >> 16) as u16
    }
}

#[cfg(test)]
mod tests {
    use super::test_helpers::*;
    use super::*;

    #[test]
    fn remaps_nemo_checkpoint_keys_with_lstm_precedence() {
        assert_eq!(remap_state_dict_key("preprocessor.featurizer.window"), "preprocessor.window");
        assert_eq!(remap_state_dict_key("preprocessor.featurizer.fb"), "preprocessor.fb");
        assert_eq!(remap_state_dict_key("decoder.prediction.embed.weight"), "decoder.embed.weight");
        assert_eq!(remap_state_dict_key("decoder.prediction.dec_rnn.lstm.weight_ih_l0"), "decoder.lstm.weight_ih_l0");
        assert_eq!(
            remap_state_dict_key("encoder.layers.3.conv.batch_norm.weight"),
            "encoder.layers.3.conv.norm.weight"
        );
        assert_eq!(remap_state_dict_key("decoder.prediction.foo.weight"), "decoder.foo.weight");
        assert_eq!(
            remap_state_dict_key("encoder.layers.0.self_attn.linear_q.weight"),
            "encoder.layers.0.self_attn.linear_q.weight"
        );
    }

    #[test]
    fn parses_model_config_yaml_fields_including_block_lists_and_key_order() {
        let yaml = r#"
preprocessor:
  features: 128
  n_fft: 512
  window_size: 0.025
  window_stride: 0.01
  normalize: NA
  preemph: 0.97
  log_zero_guard_value: 2^-24
sample_rate: 8000
model_defaults:
  pred_hidden: 640
  joint_hidden: 640
encoder:
  d_model: 1024
  n_layers: 24
  n_heads: 8
  ff_expansion_factor: 4
  conv_kernel_size: 9
  subsampling_conv_channels: 256
  att_context_size:
  - - 70
    - 13
  - - 70
    - 6
decoder:
  vocab_size: 1024
  pred_rnn_layers: 2
"#;
        let cfg = parse_model_config_yaml(yaml);
        assert_eq!(cfg.sample_rate, 8_000);
        assert_eq!(cfg.win_length, 200);
        assert_eq!(cfg.hop_length, 80);
        assert_eq!(cfg.d_model, 1024);
        assert_eq!(cfg.d_ff, 4096);
        assert_eq!(cfg.att_left, 70);
        assert_eq!(cfg.att_right, 13);
        assert!((cfg.log_zero_guard - 2f32.powi(-24)).abs() < 1e-12);
        assert!(cfg.validate().is_ok());

        let flat_block = "encoder:\n  att_context_size:\n    - 40\n    - 6\n";
        let cfg_flat = parse_model_config_yaml(flat_block);
        assert_eq!((cfg_flat.att_left, cfg_flat.att_right), (40, 6));

        let flow_block = "encoder:\n  att_context_size:\n  - [55, 8]\n  - [55, 1]\n";
        let cfg_flow = parse_model_config_yaml(flow_block);
        assert_eq!((cfg_flow.att_left, cfg_flow.att_right), (55, 8));
    }

    #[test]
    fn decodes_fp32_fp16_and_bf16_tensors_from_nemo_tar_and_tar_gz() {
        let f32_vals = [1.25f32, -2.5, 0.0, 42.0];
        let f32_bytes: Vec<u8> = f32_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let f16_vals = [1.5f32, -0.25, 0.0, 3.0];
        let f16_bytes: Vec<u8> = f16_vals.iter().flat_map(|&v| f32_to_f16_bits(v).to_le_bytes()).collect();
        let bf16_vals = [2.0f32, -1.5, 0.5, 16.0];
        let bf16_bytes: Vec<u8> = bf16_vals.iter().flat_map(|&v| f32_to_bf16_bits(v).to_le_bytes()).collect();

        for nested in [false, true] {
            let ckpt = build_pytorch_ckpt(
                &[
                    ("preprocessor.featurizer.window", DType::F32, &[4], &f32_bytes),
                    ("decoder.prediction.dec_rnn.lstm.weight_ih_l0", DType::F16, &[2, 2], &f16_bytes),
                    ("encoder.layers.0.conv.batch_norm.weight", DType::BF16, &[4], &bf16_bytes),
                ],
                nested,
            );
            let proto = build_sentencepiece_proto(&[("<unk>", 2), ("\u{2581}hello", 1), ("\u{2581}world", 1)]);
            let yaml = b"sample_rate: 16000\nencoder:\n  d_model: 16\n  n_layers: 1\n";

            for archive_bytes in [
                build_tar(&[
                    ("./model_config.yaml", yaml),
                    ("./tokenizer.model", &proto),
                    ("./model_weights.ckpt", &ckpt),
                ]),
                build_tar_gz(&[
                    ("./model_config.yaml", yaml),
                    ("./tokenizer.model", &proto),
                    ("./model_weights.ckpt", &ckpt),
                ]),
            ] {
                let mut archive = NemoArchive::from_bytes(&archive_bytes).unwrap();
                assert_eq!(archive.config().d_model, 16);
                assert_eq!(archive.vocab().decode_ids(&[1, 2]), "hello world");

                let t_f32 = archive.read_tensor_f32("preprocessor.window").unwrap();
                assert_eq!(t_f32.shape, vec![4]);
                assert_eq!(t_f32.data, f32_vals);

                let t_f16 = archive.read_tensor_f32("decoder.lstm.weight_ih_l0").unwrap();
                assert_eq!(t_f16.shape, vec![2, 2]);
                assert_eq!(t_f16.data, f16_vals);

                let t_bf16 = archive.read_tensor_f32("encoder.layers.0.conv.norm.weight").unwrap();
                assert_eq!(t_bf16.shape, vec![4]);
                assert_eq!(t_bf16.data, bf16_vals);
            }
        }
    }

    #[test]
    fn rejects_unsafe_pickle_globals_opcodes_and_exponential_bombs() {
        let mut evil_global = vec![0x80, 2, b'c'];
        evil_global.extend_from_slice(b"os\nsystem\n");
        evil_global.extend_from_slice(b"(X\x02\x00\x00\x00id\x85R.");
        assert!(matches!(parse_pytorch_pickle(&evil_global).unwrap_err(), StreamingError::UnsafePickle(_)));

        let mut evil_path = vec![0x80, 2, b'c'];
        evil_path.extend_from_slice(b"pathlib\nPosixPath\n");
        evil_path.extend_from_slice(b")R.");
        assert!(matches!(parse_pytorch_pickle(&evil_path).unwrap_err(), StreamingError::UnsafePickle(_)));

        let evil_op = vec![0x80, 2, 0x81, b'.'];
        assert!(matches!(parse_pytorch_pickle(&evil_op).unwrap_err(), StreamingError::UnsafePickle(_)));

        // Exponential DUP + TUPLE2 pickle bomb: doubles node count on every iteration.
        let mut bomb = vec![0x80, 2, b')'];
        for _ in 0..32 {
            bomb.push(b'2'); // DUP
            bomb.push(0x86); // TUPLE2
        }
        bomb.push(b'.');
        assert!(matches!(parse_pytorch_pickle(&bomb).unwrap_err(), StreamingError::Pickle(_)));

        // Deep nesting via TUPLE1 chain past MAX_PICKLE_DEPTH.
        let mut deep = vec![0x80, 2, b')'];
        deep.extend(std::iter::repeat_n(0x85u8, MAX_PICKLE_DEPTH + 5));
        deep.push(b'.');
        assert!(matches!(parse_pytorch_pickle(&deep).unwrap_err(), StreamingError::Pickle(_)));
    }

    #[test]
    fn rejects_corrupt_tar_headers_zip_slip_pax_and_base256_edge_cases() {
        let mut bad_tar = build_tar(&[("model_config.yaml", b"sample_rate: 16000\n")]);
        bad_tar[5] ^= 0xff;
        assert!(NemoArchive::from_bytes(&bad_tar).is_err());

        let traversal_tar = build_tar(&[("../escape.ckpt", b"abc")]);
        assert!(NemoArchive::from_bytes(&traversal_tar).is_err());

        let traversal_zip = build_zip(&[("../data.pkl", b"\x80\x02}.")]);
        assert!(PyTorchZipCheckpoint::from_bytes(traversal_zip).is_err());

        // PAX record length smaller than header prefix must not underflow.
        assert!(parse_pax_records(b"1 x=y\n").is_err());
        // PAX record slicing inside a multi-byte UTF-8 character must return Err, not panic.
        assert!(parse_pax_records("7 path=é\n".as_bytes()).is_err());

        // Tar base-256 negative sign bit and overflow must be rejected.
        let neg_base256 = [0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff];
        assert!(parse_tar_size(&neg_base256).is_err());
        let overflow_base256 = [0x80, 0x01, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        assert!(parse_tar_size(&overflow_base256).is_err());
        // Valid 2.4 GiB positive base-256 size must parse accurately.
        let size_2_4_gib: u64 = 2_576_980_377;
        let mut valid_base256 = [0u8; 12];
        valid_base256[0] = 0x80;
        valid_base256[4..12].copy_from_slice(&size_2_4_gib.to_be_bytes());
        assert_eq!(parse_tar_size(&valid_base256).unwrap(), size_2_4_gib);
    }

    #[test]
    fn rejects_zero_stride_tensor_broadcast_bomb_before_allocating() {
        let storage = 1.0f32.to_le_bytes();
        let mut pkl = vec![0x80, 2];
        pkl.extend_from_slice(b"ccollections\nOrderedDict\n)R(X\x04\x00\x00\x00bomb");
        pkl.extend_from_slice(b"ctorch._utils\n_rebuild_tensor_v2\n((");
        pkl.extend_from_slice(b"X\x07\x00\x00\x00storage");
        pkl.extend_from_slice(b"ctorch\nFloatStorage\n");
        pkl.extend_from_slice(b"X\x01\x00\x00\x000X\x03\x00\x00\x00cpuK\x01tQ");
        pkl.extend_from_slice(b"K\x00"); // offset = 0
        // shape = (10_000_000, 10_000_000)
        pkl.push(b'(');
        pkl.push(b'J');
        pkl.extend_from_slice(&10_000_000i32.to_le_bytes());
        pkl.push(b'J');
        pkl.extend_from_slice(&10_000_000i32.to_le_bytes());
        pkl.push(b't');
        // strides = (0, 0)
        pkl.extend_from_slice(b"(K\x00K\x00t");
        pkl.extend_from_slice(b"\x89ccollections\nOrderedDict\n)RtRu.");

        let zip = build_zip(&[("archive/data.pkl", &pkl), ("archive/data/0", &storage)]);
        let mut ckpt = PyTorchZipCheckpoint::from_bytes(zip).unwrap();
        assert!(matches!(ckpt.read_tensor_f32("bomb").unwrap_err(), StreamingError::Archive(_)));
    }

    #[test]
    fn converts_f16_edge_values_accurately() {
        assert_eq!(f16_to_f32(0x0000), 0.0);
        assert!(f16_to_f32(0x8000).is_sign_negative());
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0xbc00), -1.0);
        assert!(f16_to_f32(0x7c00).is_infinite());
        assert!(f16_to_f32(0x7e00).is_nan());
        assert!((f16_to_f32(0x0001) - 2f32.powi(-24)).abs() < 1e-12);
    }
}
