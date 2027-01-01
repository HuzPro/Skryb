//! Streaming `.safetensors`, sharded checkpoint, and `PKCPU002` weight pack readers.

use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use serde::Deserialize;

use crate::int8_weights::{Int8Weight, f16_to_f32, int8_rows, widen_bf16};
use crate::{OpenVinoError, Result, write_atomic};

const ROWS_AT_A_TIME: usize = 1024;
const PKCPU_MAGIC: &[u8; 8] = b"PKCPU002";
const PKCPU_HEADER: usize = 131_072;
const PKCPU_ENTRY_SIZE: usize = 56;
const PKCPU_MAX_TENSORS: usize = (PKCPU_HEADER - 20) / PKCPU_ENTRY_SIZE;
const PKCPU_ALIGN: usize = 4096;

/// Supported safetensors element types.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SafetensorDtype {
    F32,
    F16,
    Bf16,
    I8,
    I32,
    I64,
    U8,
}

impl SafetensorDtype {
    fn parse(s: &str) -> Result<Self> {
        match s {
            "F32" => Ok(Self::F32),
            "F16" => Ok(Self::F16),
            "BF16" => Ok(Self::Bf16),
            "I8" => Ok(Self::I8),
            "I32" => Ok(Self::I32),
            "I64" => Ok(Self::I64),
            "U8" => Ok(Self::U8),
            other => Err(OpenVinoError::damaged_model(format!("Unsupported safetensors dtype {other}"))),
        }
    }

    pub fn byte_size(self) -> usize {
        match self {
            Self::F32 | Self::I32 => 4,
            Self::F16 | Self::Bf16 => 2,
            Self::I8 | Self::U8 => 1,
            Self::I64 => 8,
        }
    }
}

#[derive(Clone, Debug)]
struct TensorMeta {
    dtype: SafetensorDtype,
    shape: Vec<usize>,
    start: u64,
    end: u64,
}

#[derive(Deserialize)]
struct RawEntry {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [u64; 2],
}

/// Abstract weight provider shared by all OpenVINO graph builders.
pub trait WeightSource {
    fn shape(&self, name: &str) -> Result<Vec<usize>>;
    fn tensor_f32(&self, name: &str) -> Result<(Vec<f32>, Vec<usize>)>;
    fn rows_f32(&self, name: &str, start: usize, stop: usize) -> Result<Vec<f32>>;
    fn bf16_rows(&self, name: &str) -> Result<(Vec<u16>, Vec<usize>)>;
    fn tensor_names(&self) -> Vec<String>;

    /// Quantizes a 2D matrix block-by-block so large vocabularies never materialize a full fp32 copy.
    fn int8_rows(&self, name: &str) -> Result<Int8Weight> {
        let shape = self.shape(name)?;
        if shape.len() == 2 {
            let rows = shape[0];
            let cols = shape[1];
            let mut values = Vec::with_capacity(rows * cols);
            let mut scales = Vec::with_capacity(rows);
            let mut at = 0;
            while at < rows {
                let stop = (at + ROWS_AT_A_TIME).min(rows);
                let block = self.rows_f32(name, at, stop)?;
                let packed = int8_rows(&block, &[stop - at, cols])?;
                values.extend_from_slice(&packed.values);
                scales.extend_from_slice(&packed.scales);
                at = stop;
            }
            return Ok(Int8Weight { values, shape, scales, scale_shape: vec![rows, 1] });
        }
        let (data, shape) = self.tensor_f32(name)?;
        int8_rows(&data, &shape)
    }
}

/// One `.safetensors` file read on demand by byte offset.
#[derive(Debug)]
pub struct Safetensors {
    path: PathBuf,
    data_offset: u64,
    tensors: BTreeMap<String, TensorMeta>,
}

const MAX_SAFETENSORS_HEADER_BYTES: u64 = 100 * 1024 * 1024;

impl Safetensors {
    pub fn open(path: &Path) -> Result<Self> {
        let mut file = File::open(path)?;
        let file_len = file.metadata()?.len();
        if file_len < 8 {
            return Err(OpenVinoError::damaged_model("The safetensors file is truncated."));
        }
        let mut len_buf = [0_u8; 8];
        file.read_exact(&mut len_buf)?;
        let header_len = u64::from_le_bytes(len_buf);
        if header_len > MAX_SAFETENSORS_HEADER_BYTES {
            return Err(OpenVinoError::damaged_model(format!(
                "The safetensors header length ({header_len} bytes) exceeds the 100 MiB safety limit."
            )));
        }
        let data_offset = 8_u64
            .checked_add(header_len)
            .ok_or_else(|| OpenVinoError::damaged_model("The safetensors header length overflows."))?;
        if data_offset > file_len {
            return Err(OpenVinoError::damaged_model("The safetensors header extends past EOF."));
        }
        let mut header_bytes = vec![0_u8; header_len as usize];
        file.read_exact(&mut header_bytes)?;
        let raw_map: BTreeMap<String, serde_json::Value> = serde_json::from_slice(&header_bytes)
            .map_err(|e| OpenVinoError::damaged_model(format!("Invalid safetensors header: {e}")))?;

        let data_len = file_len - data_offset;
        let mut tensors = BTreeMap::new();
        for (name, val) in raw_map {
            if name == "__metadata__" {
                continue;
            }
            let entry: RawEntry = serde_json::from_value(val)
                .map_err(|e| OpenVinoError::damaged_model(format!("Bad tensor entry {name}: {e}")))?;
            let dtype = SafetensorDtype::parse(&entry.dtype)?;
            let [start, end] = entry.data_offsets;
            if start > end || end > data_len {
                return Err(OpenVinoError::damaged_model(format!("Tensor {name} offsets are out of bounds.")));
            }
            let expected_bytes = entry
                .shape
                .iter()
                .try_fold(dtype.byte_size() as u64, |acc, &d| acc.checked_mul(d as u64))
                .ok_or_else(|| OpenVinoError::damaged_model(format!("Tensor {name} shape overflows.")))?;
            if end - start != expected_bytes {
                return Err(OpenVinoError::damaged_model(format!(
                    "Tensor {name} size mismatch: expected {expected_bytes}, got {}",
                    end - start
                )));
            }
            tensors.insert(name, TensorMeta { dtype, shape: entry.shape, start, end });
        }

        Ok(Self { path: path.to_path_buf(), data_offset, tensors })
    }

    pub fn contains(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    fn meta(&self, name: &str) -> Result<&TensorMeta> {
        self.tensors
            .get(name)
            .ok_or_else(|| OpenVinoError::damaged_model(format!("Missing tensor {name} in {}", self.path.display())))
    }

    fn read_slice(&self, rel_start: u64, len: usize) -> Result<Vec<u8>> {
        let mut file = File::open(&self.path)?;
        file.seek(SeekFrom::Start(self.data_offset + rel_start))?;
        let mut buf = vec![0_u8; len];
        file.read_exact(&mut buf)?;
        Ok(buf)
    }
}

impl WeightSource for Safetensors {
    fn shape(&self, name: &str) -> Result<Vec<usize>> {
        Ok(self.meta(name)?.shape.clone())
    }

    fn tensor_f32(&self, name: &str) -> Result<(Vec<f32>, Vec<usize>)> {
        let meta = self.meta(name)?;
        let raw = self.read_slice(meta.start, (meta.end - meta.start) as usize)?;
        Ok((decode_f32(&raw, meta.dtype)?, meta.shape.clone()))
    }

    fn rows_f32(&self, name: &str, start: usize, stop: usize) -> Result<Vec<f32>> {
        let meta = self.meta(name)?;
        if meta.shape.is_empty() {
            return Err(OpenVinoError::damaged_model(format!("Tensor {name} is a scalar, cannot slice rows.")));
        }
        let rows = meta.shape[0];
        let stop = stop.min(rows);
        if start >= stop {
            return Ok(Vec::new());
        }
        let row_elems: usize = meta.shape[1..].iter().copied().product();
        let row_bytes = row_elems * meta.dtype.byte_size();
        let rel_start = meta.start + (start * row_bytes) as u64;
        let raw = self.read_slice(rel_start, (stop - start) * row_bytes)?;
        decode_f32(&raw, meta.dtype)
    }

    fn bf16_rows(&self, name: &str) -> Result<(Vec<u16>, Vec<usize>)> {
        let meta = self.meta(name)?;
        if meta.dtype != SafetensorDtype::Bf16 {
            return Err(OpenVinoError::damaged_model(format!("{name} is {:?}, not BF16", meta.dtype)));
        }
        let raw = self.read_slice(meta.start, (meta.end - meta.start) as usize)?;
        let bits = raw.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
        Ok((bits, meta.shape.clone()))
    }

    fn tensor_names(&self) -> Vec<String> {
        self.tensors.keys().cloned().collect()
    }
}

fn decode_f32(raw: &[u8], dtype: SafetensorDtype) -> Result<Vec<f32>> {
    match dtype {
        SafetensorDtype::F32 => Ok(raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()),
        SafetensorDtype::F16 => Ok(raw.chunks_exact(2).map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect()),
        SafetensorDtype::Bf16 => {
            let bits: Vec<u16> = raw.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
            Ok(widen_bf16(&bits))
        }
        other => Err(OpenVinoError::damaged_model(format!("Cannot widen {other:?} tensor to f32"))),
    }
}

/// Checkpoint split across multiple `.safetensors` shards listed in `model.safetensors.index.json`.
#[derive(Debug)]
pub struct ShardedSafetensors {
    shards: Vec<Safetensors>,
    index: HashMap<String, usize>,
}

impl ShardedSafetensors {
    pub fn open(paths: &[PathBuf]) -> Result<Self> {
        let mut shards = Vec::with_capacity(paths.len());
        let mut index = HashMap::new();
        for (shard_idx, path) in paths.iter().enumerate() {
            let st = Safetensors::open(path)?;
            for name in st.tensor_names() {
                index.insert(name, shard_idx);
            }
            shards.push(st);
        }
        Ok(Self { shards, index })
    }

    fn shard_for(&self, name: &str) -> Result<&Safetensors> {
        let &idx = self
            .index
            .get(name)
            .ok_or_else(|| OpenVinoError::damaged_model(format!("Missing tensor {name} in sharded checkpoint")))?;
        Ok(&self.shards[idx])
    }
}

impl WeightSource for ShardedSafetensors {
    fn shape(&self, name: &str) -> Result<Vec<usize>> {
        self.shard_for(name)?.shape(name)
    }

    fn tensor_f32(&self, name: &str) -> Result<(Vec<f32>, Vec<usize>)> {
        self.shard_for(name)?.tensor_f32(name)
    }

    fn rows_f32(&self, name: &str, start: usize, stop: usize) -> Result<Vec<f32>> {
        self.shard_for(name)?.rows_f32(name, start, stop)
    }

    fn bf16_rows(&self, name: &str) -> Result<(Vec<u16>, Vec<usize>)> {
        self.shard_for(name)?.bf16_rows(name)
    }

    fn tensor_names(&self) -> Vec<String> {
        let mut names: Vec<String> = self.index.keys().cloned().collect();
        names.sort();
        names
    }
}

/// Either a single `.safetensors` file or a sharded checkpoint directory.
#[derive(Debug)]
pub enum Checkpoint {
    Single(Safetensors),
    Sharded(ShardedSafetensors),
}

#[derive(Deserialize)]
struct ShardIndex {
    weight_map: BTreeMap<String, String>,
}

/// Opens `model.safetensors` or the shards referenced by `model.safetensors.index.json`.
pub fn open_checkpoint(snapshot: &Path) -> Result<Checkpoint> {
    let index_path = snapshot.join("model.safetensors.index.json");
    if !index_path.is_file() {
        return Ok(Checkpoint::Single(Safetensors::open(&snapshot.join("model.safetensors"))?));
    }
    let idx: ShardIndex = serde_json::from_str(&fs::read_to_string(&index_path)?)?;
    let mut shard_names: Vec<String> = idx.weight_map.into_values().collect();
    shard_names.sort();
    shard_names.dedup();
    let mut paths = Vec::with_capacity(shard_names.len());
    for shard in shard_names {
        validate_shard_filename(&shard)?;
        paths.push(snapshot.join(shard));
    }
    Ok(Checkpoint::Sharded(ShardedSafetensors::open(&paths)?))
}

fn validate_shard_filename(name: &str) -> Result<()> {
    use std::path::Component;

    if name.is_empty() || name.contains('\0') || name.contains('/') || name.contains('\\') || name.contains(':') {
        return Err(OpenVinoError::damaged_model(format!("Unsafe shard filename in index: {name}")));
    }
    let mut comps = Path::new(name).components();
    match (comps.next(), comps.next()) {
        (Some(Component::Normal(_)), None) => Ok(()),
        _ => Err(OpenVinoError::damaged_model(format!("Shard filename escapes snapshot directory: {name}"))),
    }
}

impl WeightSource for Checkpoint {
    fn shape(&self, name: &str) -> Result<Vec<usize>> {
        match self {
            Self::Single(s) => s.shape(name),
            Self::Sharded(s) => s.shape(name),
        }
    }

    fn tensor_f32(&self, name: &str) -> Result<(Vec<f32>, Vec<usize>)> {
        match self {
            Self::Single(s) => s.tensor_f32(name),
            Self::Sharded(s) => s.tensor_f32(name),
        }
    }

    fn rows_f32(&self, name: &str, start: usize, stop: usize) -> Result<Vec<f32>> {
        match self {
            Self::Single(s) => s.rows_f32(name, start, stop),
            Self::Sharded(s) => s.rows_f32(name, start, stop),
        }
    }

    fn bf16_rows(&self, name: &str) -> Result<(Vec<u16>, Vec<usize>)> {
        match self {
            Self::Single(s) => s.bf16_rows(name),
            Self::Sharded(s) => s.bf16_rows(name),
        }
    }

    fn tensor_names(&self) -> Vec<String> {
        match self {
            Self::Single(s) => s.tensor_names(),
            Self::Sharded(s) => s.tensor_names(),
        }
    }
}

/// In-memory weight store useful for expanded weights and tests.
#[derive(Clone, Debug, Default)]
pub struct MemoryWeights {
    f32_tensors: BTreeMap<String, (Vec<f32>, Vec<usize>)>,
    bf16_tensors: BTreeMap<String, (Vec<u16>, Vec<usize>)>,
}

impl MemoryWeights {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert_f32(&mut self, name: impl Into<String>, shape: Vec<usize>, data: Vec<f32>) {
        self.f32_tensors.insert(name.into(), (data, shape));
    }
}

impl WeightSource for MemoryWeights {
    fn shape(&self, name: &str) -> Result<Vec<usize>> {
        if let Some((_, shape)) = self.f32_tensors.get(name) {
            return Ok(shape.clone());
        }
        if let Some((_, shape)) = self.bf16_tensors.get(name) {
            return Ok(shape.clone());
        }
        Err(OpenVinoError::damaged_model(format!("Missing in-memory tensor {name}")))
    }

    fn tensor_f32(&self, name: &str) -> Result<(Vec<f32>, Vec<usize>)> {
        if let Some((data, shape)) = self.f32_tensors.get(name) {
            return Ok((data.clone(), shape.clone()));
        }
        if let Some((bits, shape)) = self.bf16_tensors.get(name) {
            return Ok((widen_bf16(bits), shape.clone()));
        }
        Err(OpenVinoError::damaged_model(format!("Missing in-memory tensor {name}")))
    }

    fn rows_f32(&self, name: &str, start: usize, stop: usize) -> Result<Vec<f32>> {
        let (data, shape) = self.tensor_f32(name)?;
        if shape.is_empty() {
            return Err(OpenVinoError::damaged_model(format!("Scalar tensor {name} cannot slice rows")));
        }
        let rows = shape[0];
        let stop = stop.min(rows);
        if start >= stop {
            return Ok(Vec::new());
        }
        let row_elems: usize = shape[1..].iter().copied().product();
        Ok(data[start * row_elems..stop * row_elems].to_vec())
    }

    fn bf16_rows(&self, name: &str) -> Result<(Vec<u16>, Vec<usize>)> {
        if let Some((bits, shape)) = self.bf16_tensors.get(name) {
            return Ok((bits.clone(), shape.clone()));
        }
        if let Some((data, shape)) = self.f32_tensors.get(name) {
            let bits = data.iter().map(|&v| crate::int8_weights::f32_to_bf16(v)).collect();
            return Ok((bits, shape.clone()));
        }
        Err(OpenVinoError::damaged_model(format!("Missing in-memory tensor {name}")))
    }

    fn tensor_names(&self) -> Vec<String> {
        let mut names: Vec<String> = self.f32_tensors.keys().chain(self.bf16_tensors.keys()).cloned().collect();
        names.sort();
        names.dedup();
        names
    }
}

/// Writes a `.safetensors` file from typed raw entries (useful for testing and checkpoint tools).
pub fn write_safetensors(path: &Path, entries: &[(&str, &str, &[usize], &[u8])]) -> Result<()> {
    let mut header = serde_json::Map::new();
    let mut offset: u64 = 0;
    for &(name, dtype, shape, bytes) in entries {
        let end = offset + bytes.len() as u64;
        header.insert(
            name.to_owned(),
            serde_json::json!({
                "dtype": dtype,
                "shape": shape,
                "data_offsets": [offset, end],
            }),
        );
        offset = end;
    }
    let header_bytes = serde_json::to_vec(&header)?;
    let mut out = Vec::with_capacity(8 + header_bytes.len() + offset as usize);
    out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&header_bytes);
    for &(_, _, _, bytes) in entries {
        out.extend_from_slice(bytes);
    }
    write_atomic(path, &out)
}

/// Reader for `PKCPU002` packed weight files with CRC-32 header verification.
#[derive(Debug)]
pub struct PackFile {
    path: PathBuf,
    entries: BTreeMap<String, (u64, u64)>,
}

impl PackFile {
    pub fn open(path: &Path) -> Result<Self> {
        let mut file = File::open(path)?;
        let file_len = file.metadata()?.len();
        if file_len < PKCPU_HEADER as u64 {
            return Err(OpenVinoError::damaged_model("Pack file is shorter than its 128 KiB header."));
        }
        let mut header = vec![0_u8; PKCPU_HEADER];
        file.read_exact(&mut header)?;
        if &header[0..8] != PKCPU_MAGIC {
            return Err(OpenVinoError::damaged_model("Pack file has the wrong magic header."));
        }
        let expected_crc = u32::from_le_bytes([
            header[PKCPU_HEADER - 4],
            header[PKCPU_HEADER - 3],
            header[PKCPU_HEADER - 2],
            header[PKCPU_HEADER - 1],
        ]);
        let actual_crc = crc32fast::hash(&header[..PKCPU_HEADER - 4]);
        if actual_crc != expected_crc {
            return Err(OpenVinoError::damaged_model("Pack file header CRC-32 mismatch."));
        }
        let count = u32::from_le_bytes([header[8], header[9], header[10], header[11]]) as usize;
        if count > PKCPU_MAX_TENSORS {
            return Err(OpenVinoError::damaged_model("Pack file tensor count exceeds header capacity."));
        }
        let mut entries = BTreeMap::new();
        for i in 0..count {
            let base = 16 + i * PKCPU_ENTRY_SIZE;
            let raw_name = &header[base..base + 40];
            let end_name = raw_name.iter().position(|&b| b == 0).unwrap_or(40);
            let name = String::from_utf8(raw_name[..end_name].to_vec())
                .map_err(|_| OpenVinoError::damaged_model("Non-UTF8 tensor name in pack header."))?;
            let at = u64::from_le_bytes(header[base + 40..base + 48].try_into().unwrap());
            let size = u64::from_le_bytes(header[base + 48..base + 56].try_into().unwrap());
            if at.checked_add(size).is_none_or(|end| end > file_len) {
                return Err(OpenVinoError::damaged_model(format!("Pack entry {name} extends past EOF.")));
            }
            entries.insert(name, (at, size));
        }
        Ok(Self { path: path.to_path_buf(), entries })
    }

    pub fn contains(&self, name: &str) -> bool {
        self.entries.contains_key(name)
    }

    pub fn raw(&self, name: &str) -> Result<Vec<u8>> {
        let &(at, size) = self
            .entries
            .get(name)
            .ok_or_else(|| OpenVinoError::damaged_model(format!("Missing pack tensor {name}")))?;
        let mut file = File::open(&self.path)?;
        file.seek(SeekFrom::Start(at))?;
        let mut buf = vec![0_u8; size as usize];
        file.read_exact(&mut buf)?;
        Ok(buf)
    }

    pub fn f32_slice(&self, name: &str) -> Result<Vec<f32>> {
        let raw = self.raw(name)?;
        if !raw.len().is_multiple_of(4) {
            return Err(OpenVinoError::damaged_model(format!("Tensor {name} byte length not divisible by 4")));
        }
        Ok(raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
    }

    pub fn i32_slice(&self, name: &str) -> Result<Vec<i32>> {
        let raw = self.raw(name)?;
        if !raw.len().is_multiple_of(4) {
            return Err(OpenVinoError::damaged_model(format!("Tensor {name} byte length not divisible by 4")));
        }
        Ok(raw.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
    }

    /// Unpacks a block-interleaved `PKCPU002` int8 matrix (`name.q`, `name.s`, optional `name.b`) to row-major `[rows, inputs]`.
    pub fn unpacked(&self, name: &str, inputs: usize, gated: bool) -> Result<UnpackedMatrix> {
        if inputs == 0 || !inputs.is_multiple_of(4) {
            return Err(OpenVinoError::damaged_model(format!("Invalid inputs {inputs} for {name}")));
        }
        let q_bytes = self.raw(&format!("{name}.q"))?;
        let s_floats = self.f32_slice(&format!("{name}.s"))?;
        let b_floats =
            if self.contains(&format!("{name}.b")) { Some(self.f32_slice(&format!("{name}.b"))?) } else { None };

        let halves: usize = if gated { 2 } else { 1 };
        let together: usize = 64 / halves;
        let k_steps = inputs / 4;
        let block_u32s = k_steps * halves * together;
        if !q_bytes.len().is_multiple_of(block_u32s * 4) {
            return Err(OpenVinoError::damaged_model(format!("Packed matrix {name}.q has uneven block size")));
        }
        let num_blocks = q_bytes.len() / (block_u32s * 4);
        let total_rows = num_blocks * halves * together;

        let mut rows = vec![0_i8; total_rows * inputs];
        for b in 0..num_blocks {
            for k in 0..k_steps {
                for h in 0..halves {
                    for t in 0..together {
                        let u32_idx = (((b * k_steps) + k) * halves + h) * together + t;
                        let out_row = (h * num_blocks + b) * together + t;
                        let out_col = k * 4;
                        let src = &q_bytes[u32_idx * 4..u32_idx * 4 + 4];
                        for lane in 0..4 {
                            rows[out_row * inputs + out_col + lane] = src[lane] as i8;
                        }
                    }
                }
            }
        }

        let reorder = |vals: &[f32]| -> Result<Vec<f32>> {
            if vals.len() != total_rows {
                return Err(OpenVinoError::damaged_model(format!(
                    "Packed vector for {name} has {} entries, expected {total_rows}",
                    vals.len()
                )));
            }
            let mut out = vec![0.0_f32; total_rows];
            for b in 0..num_blocks {
                for h in 0..halves {
                    for t in 0..together {
                        let src_idx = (b * halves + h) * together + t;
                        let dst_idx = (h * num_blocks + b) * together + t;
                        out[dst_idx] = vals[src_idx];
                    }
                }
            }
            Ok(out)
        };

        let scales = reorder(&s_floats)?;
        let bias = match b_floats {
            Some(ref b) => Some(reorder(b)?),
            None => None,
        };
        Ok((rows, total_rows, scales, bias))
    }
}

/// Unpacked `PKCPU002` matrix: row-major int8 weights, row count, per-row scales, and optional bias.
pub type UnpackedMatrix = (Vec<i8>, usize, Vec<f32>, Option<Vec<f32>>);

/// Writes `PKCPU002` packed weight files with 4096-byte tensor alignment and header CRC-32.
pub struct PackWriter {
    entries: Vec<(String, Vec<u8>)>,
}

impl PackWriter {
    pub fn new() -> Self {
        Self { entries: Vec::new() }
    }

    pub fn tensor_bytes(&mut self, name: impl Into<String>, bytes: Vec<u8>) {
        self.entries.push((name.into(), bytes));
    }

    pub fn tensor_f32(&mut self, name: impl Into<String>, data: &[f32]) {
        let mut bytes = Vec::with_capacity(data.len() * 4);
        for &v in data {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        self.tensor_bytes(name, bytes);
    }

    pub fn tensor_i32(&mut self, name: impl Into<String>, data: &[i32]) {
        let mut bytes = Vec::with_capacity(data.len() * 4);
        for &v in data {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        self.tensor_bytes(name, bytes);
    }

    /// Packs a row-major int8 matrix (`rows`, `scales`, optional `bias`) into `PKCPU002` block order.
    #[allow(clippy::too_many_arguments)]
    pub fn packed_matrix(
        &mut self,
        name: &str,
        rows: &[i8],
        num_rows: usize,
        inputs: usize,
        scales: &[f32],
        bias: Option<&[f32]>,
        gated: bool,
    ) -> Result<()> {
        if !inputs.is_multiple_of(4) || !num_rows.is_multiple_of(64) {
            return Err(OpenVinoError::graph(format!(
                "packed_matrix {name} requires rows % 64 == 0 and inputs % 4 == 0"
            )));
        }
        let halves = if gated { 2 } else { 1 };
        let together = 64 / halves;
        let num_blocks = num_rows / 64;
        let k_steps = inputs / 4;

        let mut q_bytes = vec![0_u8; num_rows * inputs];
        for b in 0..num_blocks {
            for k in 0..k_steps {
                for h in 0..halves {
                    for t in 0..together {
                        let src_row = (h * num_blocks + b) * together + t;
                        let dst_u32 = (((b * k_steps) + k) * halves + h) * together + t;
                        for lane in 0..4 {
                            q_bytes[dst_u32 * 4 + lane] = rows[src_row * inputs + k * 4 + lane] as u8;
                        }
                    }
                }
            }
        }
        let interleave = |vals: &[f32]| -> Vec<f32> {
            let mut out = vec![0.0_f32; num_rows];
            for b in 0..num_blocks {
                for h in 0..halves {
                    for t in 0..together {
                        let src_idx = (h * num_blocks + b) * together + t;
                        let dst_idx = (b * halves + h) * together + t;
                        out[dst_idx] = vals[src_idx];
                    }
                }
            }
            out
        };
        self.tensor_bytes(format!("{name}.q"), q_bytes);
        self.tensor_f32(format!("{name}.s"), &interleave(scales));
        if let Some(b) = bias {
            self.tensor_f32(format!("{name}.b"), &interleave(b));
        }
        Ok(())
    }

    pub fn write_to(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let mut header = vec![0_u8; PKCPU_HEADER];
        header[0..8].copy_from_slice(PKCPU_MAGIC);
        header[8..12].copy_from_slice(&(self.entries.len() as u32).to_le_bytes());

        let mut offsets = Vec::with_capacity(self.entries.len());
        let mut pos = PKCPU_HEADER;
        for (i, (name, bytes)) in self.entries.iter().enumerate() {
            pos = pos.div_ceil(PKCPU_ALIGN) * PKCPU_ALIGN;
            let base = 16 + i * PKCPU_ENTRY_SIZE;
            let name_bytes = name.as_bytes();
            let copy_len = name_bytes.len().min(40);
            header[base..base + copy_len].copy_from_slice(&name_bytes[..copy_len]);
            header[base + 40..base + 48].copy_from_slice(&(pos as u64).to_le_bytes());
            header[base + 48..base + 56].copy_from_slice(&(bytes.len() as u64).to_le_bytes());
            offsets.push(pos);
            pos += bytes.len();
        }
        let crc = crc32fast::hash(&header[..PKCPU_HEADER - 4]);
        header[PKCPU_HEADER - 4..PKCPU_HEADER].copy_from_slice(&crc.to_le_bytes());

        let mut file = File::create(path)?;
        file.write_all(&header)?;
        for (offset, (_, bytes)) in offsets.into_iter().zip(self.entries.iter()) {
            file.seek(SeekFrom::Start(offset as u64))?;
            file.write_all(bytes)?;
        }
        file.flush()?;
        Ok(())
    }
}

impl Default for PackWriter {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::int8_weights::f32_to_bf16;

    fn temp_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("skryb-ov-st-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn safetensors_reads_f32_and_bf16_rows() {
        let dir = temp_dir("basic");
        let path = dir.join("model.safetensors");
        let f32_vals: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let f32_bytes: Vec<u8> = f32_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let bf16_bytes: Vec<u8> = f32_vals.iter().flat_map(|&v| f32_to_bf16(v).to_le_bytes()).collect();
        write_safetensors(&path, &[("w", "F32", &[2, 3], &f32_bytes), ("e", "BF16", &[3, 2], &bf16_bytes)]).unwrap();

        let ckpt = open_checkpoint(&dir).unwrap();
        assert_eq!(ckpt.shape("w").unwrap(), vec![2, 3]);
        assert_eq!(ckpt.rows_f32("w", 1, 2).unwrap(), vec![4.0, 5.0, 6.0]);
        assert_eq!(ckpt.rows_f32("e", 0, 2).unwrap(), vec![1.0, 2.0, 3.0, 4.0]);
        let (bits, shape) = ckpt.bf16_rows("e").unwrap();
        assert_eq!(shape, vec![3, 2]);
        assert_eq!(widen_bf16(&bits), f32_vals);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn pkcpu002_packs_and_unpacks_gated_and_plain_matrices() {
        let dir = temp_dir("pack");
        let path = dir.join("cohere.bin");
        let mut writer = PackWriter::new();
        let rows: Vec<i8> = (0..128 * 8).map(|i| ((i % 127) as i8) - 63).collect();
        let scales: Vec<f32> = (0..128).map(|i| 0.01 * (i + 1) as f32).collect();
        let bias: Vec<f32> = (0..128).map(|i| -0.5 + 0.02 * i as f32).collect();
        writer.packed_matrix("A0.ff1.gu", &rows, 128, 8, &scales, Some(&bias), true).unwrap();
        writer.packed_matrix("A0.att.in", &rows[..64 * 8], 64, 8, &scales[..64], None, false).unwrap();
        writer.write_to(&path).unwrap();

        let pack = PackFile::open(&path).unwrap();
        let (got_q, got_r, got_s, got_b) = pack.unpacked("A0.ff1.gu", 8, true).unwrap();
        assert_eq!(got_r, 128);
        assert_eq!(got_q, rows);
        assert_eq!(got_s, scales);
        assert_eq!(got_b.unwrap(), bias);

        let (got_q2, got_r2, got_s2, got_b2) = pack.unpacked("A0.att.in", 8, false).unwrap();
        assert_eq!(got_r2, 64);
        assert_eq!(got_q2, &rows[..64 * 8]);
        assert_eq!(got_s2, &scales[..64]);
        assert!(got_b2.is_none());
        let _ = fs::remove_dir_all(&dir);
    }
}
