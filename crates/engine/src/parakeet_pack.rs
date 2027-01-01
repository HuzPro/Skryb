//! Packs Parakeet TDT 0.6B (Parakeet Ultra or Phonon 2.5) into `NPK00001` (`parakeet.bin`) and extracts
//! `DecodingHalf` for CPU hotword re-decoding and streaming engines.

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{self, BufWriter, Read, Seek, SeekFrom, Write};
use std::os::windows::fs::FileExt;
use std::path::Path;

use serde_json::Value;

use crate::cpu_pack_file::{LoadError, PackView, slice_as_bytes};
use crate::phonon_weights::{FiveValueRows, PhononWeights};
use crate::safetensors::{SafetensorsCheckpoint, bf16_to_f32, f32_to_bf16};
use crate::whole_file::written_whole;

pub const NPK_MAGIC: &[u8; 8] = b"NPK00001";
pub const NPK_HEADER: usize = 65_536;
const NPK_ALIGN: u64 = 256;
const NPK_ENTRY: usize = 84; // 64s + u64 + u64 + u32
pub const LAYERS: usize = 24;
const BN_EPS: f32 = 1e-5;
pub const PARAKEET_VOCAB_SIZE: usize = 8192;

const PREFIX_RENAMES: [(&str, &str); 6] = [
    ("encoder.subsampling.layers.", "encoder.pre_encode.conv."),
    ("encoder.subsampling.linear.", "encoder.pre_encode.out."),
    ("encoder_projector.", "joint.enc."),
    ("decoder.decoder_projector.", "joint.pred."),
    ("decoder.embedding.", "decoder.embed."),
    ("joint.head.", "joint.joint_net.2."),
];

/// Remaps a HuggingFace `ParakeetForTDT` parameter key to nano-parakeet's name; returns `None` for dropped heads.
pub fn nano_parakeet_key(key: &str) -> Option<String> {
    if key.starts_with("vad_head.") {
        return None;
    }
    for (old, new) in PREFIX_RENAMES {
        if let Some(rest) = key.strip_prefix(old) {
            return Some(format!("{new}{rest}"));
        }
    }
    if key.starts_with("encoder.layers.") {
        let mapped: Vec<&str> = key
            .split('.')
            .map(|seg| match seg {
                "norm" => "batch_norm",
                "q_proj" => "linear_q",
                "k_proj" => "linear_k",
                "v_proj" => "linear_v",
                "o_proj" => "linear_out",
                "relative_k_proj" => "linear_pos",
                "bias_u" => "pos_bias_u",
                "bias_v" => "pos_bias_v",
                other => other,
            })
            .collect();
        return Some(mapped.join("."));
    }
    Some(key.to_owned())
}

/// Abstract weight source under nano-parakeet parameter names (backed by either Safetensors or PhononWeights).
pub trait ParakeetState {
    fn get_f32(&self, nano_name: &str) -> io::Result<Vec<f32>>;
    fn get_five_values(&self, _nano_name: &str) -> io::Result<Option<FiveValueRows>> {
        Ok(None)
    }
    fn vocab_pieces(&self) -> io::Result<Vec<String>>;
}

/// Safetensors checkpoint remapped to nano-parakeet names, with vocabulary from `tokenizer.json`.
pub struct SafetensorsParakeetState {
    ckpt: SafetensorsCheckpoint,
    map: HashMap<String, String>,
    pieces: Vec<String>,
}

impl SafetensorsParakeetState {
    pub fn open(weights_path: &Path, pieces: Option<Vec<String>>) -> io::Result<Self> {
        let ckpt = SafetensorsCheckpoint::open_file(weights_path)?;
        let mut map = HashMap::new();
        for orig in ckpt.names() {
            if let Some(nano) = nano_parakeet_key(orig) {
                map.insert(nano, orig.to_owned());
            }
        }
        let pieces = match pieces {
            Some(p) => p,
            None => load_parakeet_vocab_from_snapshot(weights_path.parent().unwrap_or(Path::new(".")))?,
        };
        Ok(Self { ckpt, map, pieces })
    }
}

impl ParakeetState for SafetensorsParakeetState {
    fn get_f32(&self, nano_name: &str) -> io::Result<Vec<f32>> {
        let orig = self
            .map
            .get(nano_name)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, format!("missing {nano_name}")))?;
        self.ckpt.read_f32(orig)
    }

    fn vocab_pieces(&self) -> io::Result<Vec<String>> {
        Ok(self.pieces.clone())
    }
}

/// Phonon container remapped to nano-parakeet names, preserving compact five-value matrices.
pub struct PhononParakeetState {
    weights: PhononWeights,
    map: HashMap<String, String>,
    pieces: Vec<String>,
}

impl PhononParakeetState {
    pub fn new(weights: PhononWeights, fallback_pieces: Option<Vec<String>>) -> io::Result<Self> {
        let mut map = HashMap::new();
        for orig in weights.names() {
            if let Some(nano) = nano_parakeet_key(orig) {
                map.insert(nano, orig.clone());
            }
        }
        let pieces = weights
            .labels()
            .map(<[String]>::to_vec)
            .or(fallback_pieces)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "missing Parakeet vocabulary labels"))?;
        Ok(Self { weights, map, pieces })
    }
}

impl ParakeetState for PhononParakeetState {
    fn get_f32(&self, nano_name: &str) -> io::Result<Vec<f32>> {
        let orig = self
            .map
            .get(nano_name)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, format!("missing {nano_name}")))?;
        Ok(self.weights.get_f32(orig)?.0)
    }

    fn get_five_values(&self, nano_name: &str) -> io::Result<Option<FiveValueRows>> {
        let orig = self
            .map
            .get(nano_name)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, format!("missing {nano_name}")))?;
        self.weights.five_values(orig)
    }

    fn vocab_pieces(&self) -> io::Result<Vec<String>> {
        Ok(self.pieces.clone())
    }
}

/// Reads the 8,192 SentencePiece vocabulary pieces from a Parakeet snapshot:
/// 1. `tokenizer.model` (SentencePiece protobuf `ModelProto.pieces`; `type == 3` CONTROL pieces mapped to `""`),
/// 2. `tokenizer.json` (either HF BPE object `{ piece: id }` or HF Unigram array `[[piece, score], ...]`),
/// 3. `config.json` `"labels"` array.
pub fn load_parakeet_vocab_from_snapshot(snapshot: &Path) -> io::Result<Vec<String>> {
    let sp_model = snapshot.join("tokenizer.model");
    if sp_model.is_file() {
        let bytes = fs::read(&sp_model)?;
        return parse_sentencepiece_model(&bytes);
    }
    let tok_json = snapshot.join("tokenizer.json");
    if tok_json.is_file() {
        let raw = fs::read_to_string(&tok_json)?;
        return parse_tokenizer_json(&raw);
    }
    let cfg_json = snapshot.join("config.json");
    if cfg_json.is_file() {
        let raw = fs::read_to_string(&cfg_json)?;
        if let Ok(parsed) = serde_json::from_str::<Value>(&raw)
            && let Some(arr) = parsed.get("labels").and_then(Value::as_array)
            && let Some(labels) = arr.iter().map(|v| v.as_str().map(str::to_owned)).collect::<Option<Vec<String>>>()
            && !labels.is_empty()
        {
            return Ok(labels);
        }
    }
    Err(io::Error::new(
        io::ErrorKind::NotFound,
        format!("missing tokenizer.model or tokenizer.json in {}", snapshot.display()),
    ))
}

/// Parses a HuggingFace `tokenizer.json` supporting both BPE object `model.vocab` (`{ piece: id }`)
/// and SentencePiece Unigram array `model.vocab` (`[[piece, score], ...]`).
pub fn parse_tokenizer_json(raw: &str) -> io::Result<Vec<String>> {
    let parsed: Value = serde_json::from_str(raw).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    match &parsed["model"]["vocab"] {
        Value::Object(vocab) => {
            let mut pieces = vec![String::new(); PARAKEET_VOCAB_SIZE];
            for (piece, id) in vocab {
                if let Some(i) = id.as_u64().map(|n| n as usize)
                    && i < pieces.len()
                {
                    pieces[i] = piece.clone();
                }
            }
            Ok(pieces)
        }
        Value::Array(entries) => {
            if entries.is_empty() {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "empty model.vocab array in tokenizer.json"));
            }
            let mut pieces = Vec::with_capacity(entries.len().max(PARAKEET_VOCAB_SIZE));
            for entry in entries {
                let piece =
                    entry.as_array().and_then(|pair| pair.first()).and_then(Value::as_str).ok_or_else(|| {
                        io::Error::new(io::ErrorKind::InvalidData, "invalid Unigram vocab entry in tokenizer.json")
                    })?;
                pieces.push(piece.to_owned());
            }
            Ok(pieces)
        }
        _ => Err(io::Error::new(io::ErrorKind::InvalidData, "tokenizer.json missing model.vocab")),
    }
}

/// Parses a serialized SentencePiece `ModelProto` (`tokenizer.model`), mapping `type == 3` (`CONTROL`)
/// pieces (such as `<s>`, `</s>`, `<pad>` when marked control) to `""` to match `parakeet_pack.py:_vocab()`.
pub fn parse_sentencepiece_model(bytes: &[u8]) -> io::Result<Vec<String>> {
    const TYPE_CONTROL: u64 = 3;

    let mut pieces = Vec::new();
    let mut pos = 0usize;
    while pos < bytes.len() {
        let tag = read_pb_varint(bytes, &mut pos)?;
        let field = tag >> 3;
        let wire = tag & 7;
        if field == 1 && wire == 2 {
            let sub = read_pb_bytes(bytes, &mut pos)?;
            let mut sp_pos = 0usize;
            let mut text = String::new();
            let mut kind: u64 = 1; // NORMAL by default in sentencepiece_model.proto
            while sp_pos < sub.len() {
                let sp_tag = read_pb_varint(sub, &mut sp_pos)?;
                let sp_field = sp_tag >> 3;
                let sp_wire = sp_tag & 7;
                match (sp_field, sp_wire) {
                    (1, 2) => {
                        let raw = read_pb_bytes(sub, &mut sp_pos)?;
                        text = std::str::from_utf8(raw)
                            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?
                            .to_owned();
                    }
                    (3, 0) => {
                        kind = read_pb_varint(sub, &mut sp_pos)?;
                    }
                    _ => skip_pb_field(sub, &mut sp_pos, sp_wire)?,
                }
            }
            if kind == TYPE_CONTROL {
                pieces.push(String::new());
            } else {
                pieces.push(text);
            }
        } else {
            skip_pb_field(bytes, &mut pos, wire)?;
        }
    }
    if pieces.is_empty() {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "tokenizer.model contained no pieces"));
    }
    Ok(pieces)
}

fn read_pb_varint(data: &[u8], pos: &mut usize) -> io::Result<u64> {
    let mut val = 0u64;
    let mut shift = 0u32;
    while *pos < data.len() {
        let byte = data[*pos];
        *pos += 1;
        if shift >= 64 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "protobuf varint overflow"));
        }
        val |= u64::from(byte & 0x7f) << shift;
        if byte & 0x80 == 0 {
            return Ok(val);
        }
        shift += 7;
    }
    Err(io::Error::new(io::ErrorKind::UnexpectedEof, "truncated protobuf varint"))
}

fn read_pb_bytes<'a>(data: &'a [u8], pos: &mut usize) -> io::Result<&'a [u8]> {
    let len = usize::try_from(read_pb_varint(data, pos)?)
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "protobuf length overflow"))?;
    let end =
        pos.checked_add(len).ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "protobuf offset overflow"))?;
    if end > data.len() {
        return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "truncated protobuf length-delimited field"));
    }
    let slice = &data[*pos..end];
    *pos = end;
    Ok(slice)
}

fn skip_pb_field(data: &[u8], pos: &mut usize, wire: u64) -> io::Result<()> {
    match wire {
        0 => {
            let _ = read_pb_varint(data, pos)?;
            Ok(())
        }
        1 => {
            let end = pos.checked_add(8).ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "pb overflow"))?;
            if end > data.len() {
                return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "truncated fixed64"));
            }
            *pos = end;
            Ok(())
        }
        2 => {
            let _ = read_pb_bytes(data, pos)?;
            Ok(())
        }
        5 => {
            let end = pos.checked_add(4).ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "pb overflow"))?;
            if end > data.len() {
                return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "truncated fixed32"));
            }
            *pos = end;
            Ok(())
        }
        other => Err(io::Error::new(io::ErrorKind::InvalidData, format!("unsupported protobuf wire type {other}"))),
    }
}

/// Encodes vocabulary pieces into `(vocab.offsets [N+1] u32, vocab.bytes u8)`.
pub fn encode_vocab(pieces: &[String]) -> (Vec<u32>, Vec<u8>) {
    let mut offsets = Vec::with_capacity(pieces.len() + 1);
    let mut blob = Vec::new();
    for piece in pieces {
        offsets.push(blob.len() as u32);
        blob.extend_from_slice(piece.as_bytes());
    }
    offsets.push(blob.len() as u32);
    (offsets, blob)
}

/// Decodes `(vocab.offsets, vocab.bytes)` back into UTF-8 pieces.
pub fn decode_vocab(offsets: &[u32], blob: &[u8]) -> std::result::Result<Vec<String>, LoadError> {
    if offsets.is_empty() {
        return Err(LoadError::Corrupt("empty vocab.offsets".into()));
    }
    let mut pieces = Vec::with_capacity(offsets.len() - 1);
    for w in offsets.windows(2) {
        let (start, end) = (w[0] as usize, w[1] as usize);
        if start > end || end > blob.len() {
            return Err(LoadError::Corrupt("vocab offset out of range".into()));
        }
        let s = std::str::from_utf8(&blob[start..end]).map_err(|e| LoadError::Corrupt(e.to_string()))?;
        pieces.push(s.to_owned());
    }
    Ok(pieces)
}

/// Prediction net, joint network weights (fp32), and vocabulary pieces for `NativeTdtDecoder` and streaming engines.
#[derive(Clone, Debug)]
pub struct DecodingHalf {
    /// `[8193, 640]`
    pub embed: Vec<f32>,
    /// `[2560, 640]`
    pub lstm0_ih: Vec<f32>,
    /// `[2560, 640]`
    pub lstm0_hh: Vec<f32>,
    /// `[2560]` (sum of `bias_ih + bias_hh`)
    pub lstm0_b: Vec<f32>,
    /// `[2560, 640]`
    pub lstm1_ih: Vec<f32>,
    /// `[2560, 640]`
    pub lstm1_hh: Vec<f32>,
    /// `[2560]` (sum of `bias_ih + bias_hh`)
    pub lstm1_b: Vec<f32>,
    /// `[640, 1024]`
    pub joint_enc_w: Vec<f32>,
    /// `[640]`
    pub joint_enc_b: Vec<f32>,
    /// `[640, 640]`
    pub joint_pred_w: Vec<f32>,
    /// `[640]`
    pub joint_pred_b: Vec<f32>,
    /// `[8198, 640]`
    pub joint_out_w: Vec<f32>,
    /// `[8198]`
    pub joint_out_b: Vec<f32>,
    pub pieces: Vec<String>,
}

/// Reads `DecodingHalf` from an `NPK00001` packed GPU file (`parakeet.bin`).
pub fn decoder_half(packed: &Path) -> std::result::Result<DecodingHalf, LoadError> {
    let mut file = File::open(packed).map_err(LoadError::from_io)?;
    let len = file.metadata().map_err(LoadError::from_io)?.len();
    if len < NPK_HEADER as u64 {
        return Err(LoadError::Corrupt("parakeet.bin shorter than header".into()));
    }
    let mut header = vec![0u8; NPK_HEADER];
    file.read_exact(&mut header).map_err(LoadError::from_io)?;
    if &header[..8] != NPK_MAGIC {
        return Err(LoadError::Corrupt("bad NPK00001 magic".into()));
    }
    let count = u32::from_le_bytes(header[8..12].try_into().unwrap()) as usize;
    let mut entries = HashMap::with_capacity(count);
    for i in 0..count {
        let at = 12 + i * NPK_ENTRY;
        if at + NPK_ENTRY > NPK_HEADER {
            return Err(LoadError::Corrupt("NPK header count exceeds 64 KiB".into()));
        }
        let raw_name = &header[at..at + 64];
        let name_end = raw_name.iter().position(|&b| b == 0).unwrap_or(64);
        let name =
            std::str::from_utf8(&raw_name[..name_end]).map_err(|e| LoadError::Corrupt(e.to_string()))?.to_owned();
        let offset = u64::from_le_bytes(header[at + 64..at + 72].try_into().unwrap());
        let size = u64::from_le_bytes(header[at + 72..at + 80].try_into().unwrap());
        if offset.checked_add(size).is_none_or(|end| end > len) {
            return Err(LoadError::Corrupt(format!("NPK tensor {name} out of bounds")));
        }
        entries.insert(name, (offset, size));
    }

    let read_raw = |name: &str| -> std::result::Result<Vec<u8>, LoadError> {
        let &(off, sz) = entries.get(name).ok_or_else(|| LoadError::Corrupt(format!("missing {name}")))?;
        let mut buf = vec![0u8; sz as usize];
        let mut done = 0;
        while done < buf.len() {
            match file.seek_read(&mut buf[done..], off + done as u64) {
                Ok(0) => return Err(LoadError::Corrupt(format!("truncated {name}"))),
                Ok(n) => done += n,
                Err(e) => return Err(LoadError::from_io(e)),
            }
        }
        Ok(buf)
    };
    decoding_half_from_reader(read_raw)
}

/// Reads `DecodingHalf` from a `PKCPU002` CPU pack (`PackView`).
pub fn decoding_half_from_cpu_pack(view: &PackView) -> std::result::Result<DecodingHalf, LoadError> {
    decoding_half_from_reader(|name| view.read_bytes(name))
}

fn decoding_half_from_reader<F>(read_raw: F) -> std::result::Result<DecodingHalf, LoadError>
where
    F: Fn(&str) -> std::result::Result<Vec<u8>, LoadError>,
{
    let read_bf16 = |name: &str, expected: usize| -> std::result::Result<Vec<f32>, LoadError> {
        let raw = read_raw(name)?;
        if raw.len() != expected * 2 {
            return Err(LoadError::Corrupt(format!("{name} has {} bytes, expected {}", raw.len(), expected * 2)));
        }
        Ok(raw.chunks_exact(2).map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect())
    };
    let read_f32 = |name: &str, expected: usize| -> std::result::Result<Vec<f32>, LoadError> {
        let raw = read_raw(name)?;
        if raw.len() != expected * 4 {
            return Err(LoadError::Corrupt(format!("{name} has {} bytes, expected {}", raw.len(), expected * 4)));
        }
        Ok(raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
    };

    let offsets_raw = read_raw("vocab.offsets")?;
    if !offsets_raw.len().is_multiple_of(4) {
        return Err(LoadError::Corrupt("misaligned vocab.offsets".into()));
    }
    let offsets: Vec<u32> = offsets_raw.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let blob = read_raw("vocab.bytes")?;
    let pieces = decode_vocab(&offsets, &blob)?;

    Ok(DecodingHalf {
        embed: read_bf16("dec.embed", 8193 * 640)?,
        lstm0_ih: read_bf16("lstm0.ih", 2560 * 640)?,
        lstm0_hh: read_bf16("lstm0.hh", 2560 * 640)?,
        lstm0_b: read_f32("lstm0.b", 2560)?,
        lstm1_ih: read_bf16("lstm1.ih", 2560 * 640)?,
        lstm1_hh: read_bf16("lstm1.hh", 2560 * 640)?,
        lstm1_b: read_f32("lstm1.b", 2560)?,
        joint_enc_w: read_bf16("joint.enc.w", 640 * 1024)?,
        joint_enc_b: read_bf16("joint.enc.b", 640)?,
        joint_pred_w: read_bf16("joint.pred.w", 640 * 640)?,
        joint_pred_b: read_bf16("joint.pred.b", 640)?,
        joint_out_w: read_bf16("joint.out.w", 8198 * 640)?,
        joint_out_b: read_bf16("joint.out.b", 8198)?,
        pieces,
    })
}

/// Returns whether `packed` begins with `NPK00001`.
pub fn is_npk_packed(packed: &Path) -> bool {
    let Ok(mut f) = File::open(packed) else { return false };
    let mut magic = [0u8; 8];
    f.read_exact(&mut magic).is_ok() && &magic == NPK_MAGIC
}

/// Packs `state` into an `NPK00001` file (`parakeet.bin`) atomically via `written_whole`.
pub fn pack_state(state: &dyn ParakeetState, out: &Path) -> io::Result<()> {
    pack_state_layers(state, out, LAYERS)
}

pub(crate) fn pack_state_layers(state: &dyn ParakeetState, out: &Path, layers: usize) -> io::Result<()> {
    written_whole(out, |staged| {
        let mut file = BufWriter::with_capacity(1 << 20, File::create(staged)?);
        let mut header = vec![0u8; NPK_HEADER];
        let mut count = 0usize;
        let mut offset = NPK_HEADER as u64;

        let mut push_tensor = |name: &str, bytes: &[u8], is_host: bool| -> io::Result<()> {
            file.seek(SeekFrom::Start(offset))?;
            file.write_all(bytes)?;
            let at = 12 + count * NPK_ENTRY;
            assert!(at + NPK_ENTRY <= NPK_HEADER);
            let nb = name.as_bytes();
            header[at..at + nb.len()].copy_from_slice(nb);
            header[at + 64..at + 72].copy_from_slice(&offset.to_le_bytes());
            header[at + 72..at + 80].copy_from_slice(&(bytes.len() as u64).to_le_bytes());
            header[at + 80..at + 84].copy_from_slice(&u32::from(is_host).to_le_bytes());
            count += 1;
            offset = (offset + bytes.len() as u64).div_ceil(NPK_ALIGN) * NPK_ALIGN;
            Ok(())
        };

        // Front-end convolutions
        let pre = "encoder.pre_encode.";
        for (short, src) in [
            ("sub.conv0", "conv.0"),
            ("sub.dw1", "conv.2"),
            ("sub.pw1", "conv.3"),
            ("sub.dw2", "conv.5"),
            ("sub.pw2", "conv.6"),
        ] {
            let w = to_bf16_vec(&state.get_f32(&format!("{pre}{src}.weight"))?);
            let b = to_bf16_vec(&state.get_f32(&format!("{pre}{src}.bias"))?);
            push_tensor(&format!("{short}.w"), slice_as_bytes(&w), false)?;
            push_tensor(&format!("{short}.b"), slice_as_bytes(&b), false)?;
        }
        let sub_out_raw = state.get_f32(&format!("{pre}out.weight"))?;
        let sub_out = reorder_sub_out(&sub_out_raw);
        let sub_out_bf16 = to_bf16_vec(&sub_out);
        let sub_out_b = to_bf16_vec(&state.get_f32(&format!("{pre}out.bias"))?);
        push_tensor("sub.out.w", slice_as_bytes(&sub_out_bf16), false)?;
        push_tensor("sub.out.b", slice_as_bytes(&sub_out_b), false)?;

        // FastConformer layers
        for i in 0..layers {
            let p = format!("encoder.layers.{i}.");
            let q = format!("L{i}.");
            let bn = format!("{p}conv.batch_norm.");
            let bn_w = state.get_f32(&format!("{bn}weight"))?;
            let bn_b = state.get_f32(&format!("{bn}bias"))?;
            let bn_mean = state.get_f32(&format!("{bn}running_mean"))?;
            let bn_var = state.get_f32(&format!("{bn}running_var"))?;
            let scale: Vec<f32> = bn_w.iter().zip(&bn_var).map(|(&w, &v)| w / (v + BN_EPS).sqrt()).collect();

            let mut qkv = state.get_f32(&format!("{p}self_attn.linear_q.weight"))?;
            qkv.extend_from_slice(&state.get_f32(&format!("{p}self_attn.linear_k.weight"))?);
            qkv.extend_from_slice(&state.get_f32(&format!("{p}self_attn.linear_v.weight"))?);

            let dw_raw = state.get_f32(&format!("{p}conv.depthwise_conv.weight"))?;
            let mut dw_w = vec![0.0_f32; dw_raw.len()];
            for r in 0..1024 {
                for c in 0..9 {
                    dw_w[r * 9 + c] = dw_raw[r * 9 + c] * scale[r];
                }
            }
            let dw_b: Vec<f32> = (0..1024).map(|r| bn_b[r] - bn_mean[r] * scale[r]).collect();

            let bf16_items: [(&str, Vec<f32>); 20] = [
                ("ff1.ln.w", state.get_f32(&format!("{p}norm_feed_forward1.weight"))?),
                ("ff1.ln.b", state.get_f32(&format!("{p}norm_feed_forward1.bias"))?),
                ("ff1.w1", state.get_f32(&format!("{p}feed_forward1.linear1.weight"))?),
                ("ff1.w2", state.get_f32(&format!("{p}feed_forward1.linear2.weight"))?),
                ("ln_att.w", state.get_f32(&format!("{p}norm_self_att.weight"))?),
                ("ln_att.b", state.get_f32(&format!("{p}norm_self_att.bias"))?),
                ("qkv", qkv),
                ("pos", state.get_f32(&format!("{p}self_attn.linear_pos.weight"))?),
                ("u", state.get_f32(&format!("{p}self_attn.pos_bias_u"))?),
                ("v", state.get_f32(&format!("{p}self_attn.pos_bias_v"))?),
                ("out", state.get_f32(&format!("{p}self_attn.linear_out.weight"))?),
                ("ln_conv.w", state.get_f32(&format!("{p}norm_conv.weight"))?),
                ("ln_conv.b", state.get_f32(&format!("{p}norm_conv.bias"))?),
                ("pw1", state.get_f32(&format!("{p}conv.pointwise_conv1.weight"))?),
                ("pw2", state.get_f32(&format!("{p}conv.pointwise_conv2.weight"))?),
                ("ff2.ln.w", state.get_f32(&format!("{p}norm_feed_forward2.weight"))?),
                ("ff2.ln.b", state.get_f32(&format!("{p}norm_feed_forward2.bias"))?),
                ("ff2.w1", state.get_f32(&format!("{p}feed_forward2.linear1.weight"))?),
                ("ff2.w2", state.get_f32(&format!("{p}feed_forward2.linear2.weight"))?),
                ("ln_out.w", state.get_f32(&format!("{p}norm_out.weight"))?),
            ];
            for (suffix, vals) in bf16_items {
                if suffix == "pw2" {
                    push_tensor(&format!("{q}dw.w"), slice_as_bytes(&dw_w), false)?;
                    push_tensor(&format!("{q}dw.b"), slice_as_bytes(&dw_b), false)?;
                }
                let bf = to_bf16_vec(&vals);
                push_tensor(&format!("{q}{suffix}"), slice_as_bytes(&bf), false)?;
            }
            let ln_out_b = to_bf16_vec(&state.get_f32(&format!("{p}norm_out.bias"))?);
            push_tensor(&format!("{q}ln_out.b"), slice_as_bytes(&ln_out_b), false)?;
        }

        // Joint & LSTM decoder tensors
        for (dst, src) in [
            ("joint.enc.w", "joint.enc.weight"),
            ("joint.enc.b", "joint.enc.bias"),
            ("joint.pred.w", "joint.pred.weight"),
            ("joint.pred.b", "joint.pred.bias"),
            ("joint.out.w", "joint.joint_net.2.weight"),
            ("joint.out.b", "joint.joint_net.2.bias"),
            ("dec.embed", "decoder.embed.weight"),
        ] {
            let bf = to_bf16_vec(&state.get_f32(src)?);
            push_tensor(dst, slice_as_bytes(&bf), false)?;
        }
        for layer in [0, 1] {
            let ih = to_bf16_vec(&state.get_f32(&format!("decoder.lstm.weight_ih_l{layer}"))?);
            let hh = to_bf16_vec(&state.get_f32(&format!("decoder.lstm.weight_hh_l{layer}"))?);
            let b_ih = state.get_f32(&format!("decoder.lstm.bias_ih_l{layer}"))?;
            let b_hh = state.get_f32(&format!("decoder.lstm.bias_hh_l{layer}"))?;
            let bias_sum: Vec<f32> = b_ih
                .iter()
                .zip(&b_hh)
                .map(|(&a, &b)| bf16_to_f32(f32_to_bf16(a)) + bf16_to_f32(f32_to_bf16(b)))
                .collect();
            push_tensor(&format!("lstm{layer}.ih"), slice_as_bytes(&ih), false)?;
            push_tensor(&format!("lstm{layer}.hh"), slice_as_bytes(&hh), false)?;
            push_tensor(&format!("lstm{layer}.b"), slice_as_bytes(&bias_sum), false)?;
        }

        // Host vocabulary tensors
        let pieces = state.vocab_pieces()?;
        let (offsets, blob) = encode_vocab(&pieces);
        push_tensor("vocab.offsets", slice_as_bytes(&offsets), true)?;
        push_tensor("vocab.bytes", &blob, true)?;

        header[..8].copy_from_slice(NPK_MAGIC);
        header[8..12].copy_from_slice(&(count as u32).to_le_bytes());
        file.seek(SeekFrom::Start(0))?;
        file.write_all(&header)?;
        file.flush()
    })
}

/// Reorders `sub.out.weight` columns `[c * 16 + f] -> [f * 256 + c]` for channels-last conv output.
pub(crate) fn reorder_sub_out(raw: &[f32]) -> Vec<f32> {
    let cols = 256 * 16;
    let rows = raw.len() / cols;
    let mut out = vec![0.0_f32; raw.len()];
    for r in 0..rows {
        for c in 0..256 {
            for f in 0..16 {
                out[r * cols + f * 256 + c] = raw[r * cols + c * 16 + f];
            }
        }
    }
    out
}

pub(crate) fn to_bf16_vec(values: &[f32]) -> Vec<u16> {
    values.iter().map(|&v| f32_to_bf16(v)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    struct FakeParakeetState {
        tensors: HashMap<String, Vec<f32>>,
        pieces: Vec<String>,
    }

    impl ParakeetState for FakeParakeetState {
        fn get_f32(&self, nano_name: &str) -> io::Result<Vec<f32>> {
            self.tensors.get(nano_name).cloned().ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, nano_name))
        }

        fn vocab_pieces(&self) -> io::Result<Vec<String>> {
            Ok(self.pieces.clone())
        }
    }

    #[test]
    fn hf_keys_remap_to_nano_parakeet_and_drop_vad_head() {
        assert_eq!(nano_parakeet_key("vad_head.weight"), None);
        assert_eq!(
            nano_parakeet_key("encoder.subsampling.layers.0.weight").as_deref(),
            Some("encoder.pre_encode.conv.0.weight")
        );
        assert_eq!(
            nano_parakeet_key("encoder.layers.3.conv.norm.running_var").as_deref(),
            Some("encoder.layers.3.conv.batch_norm.running_var")
        );
        assert_eq!(
            nano_parakeet_key("encoder.layers.3.self_attn.q_proj.weight").as_deref(),
            Some("encoder.layers.3.self_attn.linear_q.weight")
        );
        assert_eq!(nano_parakeet_key("joint.head.bias").as_deref(), Some("joint.joint_net.2.bias"));
    }

    #[test]
    fn decoder_half_round_trips_exact_bf16_weights_and_vocab_from_npk_pack() {
        let mut tensors = HashMap::new();
        let make = |len: usize, seed: usize| -> Vec<f32> {
            (0..len).map(|i| (((i + seed) % 31) as f32 - 15.0) / 8.0).collect()
        };
        for (name, len) in [
            ("encoder.pre_encode.conv.0.weight", 256 * 9),
            ("encoder.pre_encode.conv.0.bias", 256),
            ("encoder.pre_encode.conv.2.weight", 256 * 9),
            ("encoder.pre_encode.conv.2.bias", 256),
            ("encoder.pre_encode.conv.3.weight", 256 * 256),
            ("encoder.pre_encode.conv.3.bias", 256),
            ("encoder.pre_encode.conv.5.weight", 256 * 9),
            ("encoder.pre_encode.conv.5.bias", 256),
            ("encoder.pre_encode.conv.6.weight", 256 * 256),
            ("encoder.pre_encode.conv.6.bias", 256),
            ("encoder.pre_encode.out.weight", 1024 * 4096),
            ("encoder.pre_encode.out.bias", 1024),
        ] {
            tensors.insert(name.to_owned(), vec![0.0; len]);
        }
        tensors.insert("decoder.embed.weight".into(), make(8193 * 640, 1));
        tensors.insert("joint.enc.weight".into(), make(640 * 1024, 2));
        tensors.insert("joint.enc.bias".into(), make(640, 3));
        tensors.insert("joint.pred.weight".into(), make(640 * 640, 4));
        tensors.insert("joint.pred.bias".into(), make(640, 5));
        tensors.insert("joint.joint_net.2.weight".into(), make(8198 * 640, 6));
        tensors.insert("joint.joint_net.2.bias".into(), make(8198, 7));
        for layer in [0, 1] {
            tensors.insert(format!("decoder.lstm.weight_ih_l{layer}"), make(2560 * 640, 10 + layer));
            tensors.insert(format!("decoder.lstm.weight_hh_l{layer}"), make(2560 * 640, 20 + layer));
            tensors.insert(format!("decoder.lstm.bias_ih_l{layer}"), make(2560, 30 + layer));
            tensors.insert(format!("decoder.lstm.bias_hh_l{layer}"), make(2560, 40 + layer));
        }

        let mut pieces: Vec<String> = (0..PARAKEET_VOCAB_SIZE).map(|i| format!("\u{2581}w{i}")).collect();
        pieces[10] = "\u{2581}the".into();

        let dir = std::env::temp_dir().join(format!("skryb-npk-pack-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let out = dir.join("parakeet.bin");

        let state = FakeParakeetState { tensors: tensors.clone(), pieces };
        pack_state_layers(&state, &out, 0).unwrap();
        assert!(is_npk_packed(&out));

        let dec = decoder_half(&out).unwrap();
        assert_eq!(dec.embed, tensors["decoder.embed.weight"]);
        assert_eq!(dec.joint_enc_w, tensors["joint.enc.weight"]);
        assert_eq!(dec.joint_out_b, tensors["joint.joint_net.2.bias"]);
        let expected_b0: Vec<f32> = tensors["decoder.lstm.bias_ih_l0"]
            .iter()
            .zip(&tensors["decoder.lstm.bias_hh_l0"])
            .map(|(a, b)| a + b)
            .collect();
        assert_eq!(dec.lstm0_b, expected_b0);
        assert_eq!(dec.pieces.len(), PARAKEET_VOCAB_SIZE);
        assert_eq!(dec.pieces[10], "\u{2581}the");
        let _ = fs::remove_dir_all(&dir);
    }

    fn pb_varint(mut v: u64, out: &mut Vec<u8>) {
        loop {
            let mut b = (v & 0x7f) as u8;
            v >>= 7;
            if v != 0 {
                b |= 0x80;
            }
            out.push(b);
            if v == 0 {
                break;
            }
        }
    }

    fn pb_sentencepiece(piece: &str, score: f32, kind: Option<u64>) -> Vec<u8> {
        let mut msg = Vec::new();
        msg.push((1 << 3) | 2);
        pb_varint(piece.len() as u64, &mut msg);
        msg.extend_from_slice(piece.as_bytes());
        msg.push((2 << 3) | 5);
        msg.extend_from_slice(&score.to_le_bytes());
        if let Some(k) = kind {
            msg.push(3 << 3);
            pb_varint(k, &mut msg);
        }
        let mut outer = Vec::new();
        outer.push((1 << 3) | 2);
        pb_varint(msg.len() as u64, &mut outer);
        outer.extend_from_slice(&msg);
        outer
    }

    #[test]
    fn loads_vocab_from_sentencepiece_protobuf_unigram_array_and_bpe_object() {
        let dir = std::env::temp_dir().join(format!("skryb-parakeet-vocab-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        // 1. SentencePiece protobuf tokenizer.model blanks out CONTROL (type == 3) tokens.
        let mut proto = Vec::new();
        proto.extend_from_slice(&pb_sentencepiece("<unk>", 0.0, Some(2)));
        proto.extend_from_slice(&pb_sentencepiece("<s>", 0.0, Some(3)));
        proto.extend_from_slice(&pb_sentencepiece("</s>", 0.0, Some(3)));
        proto.extend_from_slice(&pb_sentencepiece("<pad>", 0.0, Some(3)));
        proto.extend_from_slice(&pb_sentencepiece("\u{2581}hello", -1.5, None));
        fs::write(dir.join("tokenizer.model"), &proto).unwrap();
        let sp_pieces = load_parakeet_vocab_from_snapshot(&dir).unwrap();
        assert_eq!(sp_pieces, vec!["<unk>", "", "", "", "\u{2581}hello"]);

        // 2. HF SentencePiece Unigram tokenizer.json array [[piece, score], ...].
        fs::remove_file(dir.join("tokenizer.model")).unwrap();
        fs::write(
            dir.join("tokenizer.json"),
            r#"{"model":{"type":"Unigram","vocab":[["<unk>",0.0],["\u2581world",-2.1]]}}"#,
        )
        .unwrap();
        let uni_pieces = load_parakeet_vocab_from_snapshot(&dir).unwrap();
        assert_eq!(uni_pieces, vec!["<unk>", "\u{2581}world"]);

        // 3. HF BPE tokenizer.json object { piece: id }.
        fs::write(dir.join("tokenizer.json"), r#"{"model":{"type":"BPE","vocab":{"<unk>":0,"\u2581test":5}}}"#)
            .unwrap();
        let bpe_pieces = load_parakeet_vocab_from_snapshot(&dir).unwrap();
        assert_eq!(bpe_pieces.len(), PARAKEET_VOCAB_SIZE);
        assert_eq!(bpe_pieces[0], "<unk>");
        assert_eq!(bpe_pieces[5], "\u{2581}test");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    #[ignore = "reads real Parakeet Ultra and Phonon 2.5 snapshots from APPDATA\\Skryb\\models (read-only)"]
    fn real_parakeet_ultra_and_phonon_snapshots_load_vocab_and_weights() {
        let appdata = std::env::var_os("APPDATA").expect("APPDATA");
        let models = std::path::PathBuf::from(appdata).join("Skryb").join("models");

        // 1. Parakeet Ultra snapshot tokenizer.json matches its existing .npk/parakeet.bin vocab.
        let ultra_snaps = models.join("models--moondream--parakeet-ultra").join("snapshots");
        let ultra = fs::read_dir(&ultra_snaps).unwrap().next().unwrap().unwrap().path();
        let pieces = load_parakeet_vocab_from_snapshot(&ultra).unwrap();
        assert_eq!(pieces.len(), PARAKEET_VOCAB_SIZE);
        assert_eq!(pieces[0], "<unk>");
        assert!(pieces.iter().any(|p| p == "\u{2581}the"));
        let npk = ultra.join(".npk").join("parakeet.bin");
        if npk.is_file() {
            let half = decoder_half(&npk).unwrap();
            assert_eq!(half.pieces.len(), PARAKEET_VOCAB_SIZE);
        }

        // 2. Phonon 2.5 English snapshot loads archive, container, and all 8,192 embedded labels in RAM.
        let phonon_snaps = models.join("models--FermionResearch--Phonon-2.5-English").join("snapshots");
        let phonon = fs::read_dir(&phonon_snaps).unwrap().next().unwrap().unwrap().path();
        let weights = crate::phonon_weights::phonon_weights(&phonon).unwrap();
        assert!(!weights.names().is_empty());
        assert_eq!(weights.labels().map(<[String]>::len), Some(PARAKEET_VOCAB_SIZE));
    }
}
