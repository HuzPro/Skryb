//! Safetensors checkpoint reader (`BF16`, `F16`, `F32`, single or sharded) and half-precision conversions.

use std::collections::HashMap;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom};
use std::ops::Deref;
use std::os::windows::fs::{FileExt, OpenOptionsExt};
use std::os::windows::io::AsRawHandle;
use std::path::{Component, Path};
use std::sync::Arc;

use rayon::prelude::*;
use serde_json::Value;
use windows::Win32::Foundation::{CloseHandle, HANDLE};
use windows::Win32::System::Memory::{
    CreateFileMappingW, FILE_MAP_READ, MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile, PAGE_READONLY, UnmapViewOfFile,
};

const LONGEST_HEADER: u64 = 100 << 20;
const FILE_SHARE_READ: u32 = 0x0000_0001;

/// Read-only OS file mapping holding a `FILE_SHARE_READ`-only handle so external writers
/// cannot mutate or truncate the file while slices into the mapping are live.
#[derive(Debug)]
pub struct MappedFile {
    ptr: *const u8,
    len: usize,
    _file: File,
}

// SAFETY: The mapped view is `PAGE_READONLY` / `FILE_MAP_READ` and `_file` prevents external
// writes or truncation for the mapping's lifetime; `UnmapViewOfFile` runs once on final drop.
unsafe impl Send for MappedFile {}
unsafe impl Sync for MappedFile {}

impl Drop for MappedFile {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            // SAFETY: `self.ptr` came from a successful `MapViewOfFile` call.
            unsafe {
                let _ = UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: self.ptr.cast_mut().cast() });
            }
        }
    }
}

impl MappedFile {
    pub fn open(path: &Path) -> io::Result<Option<Arc<Self>>> {
        let file = OpenOptions::new().read(true).share_mode(FILE_SHARE_READ).open(path)?;
        let len_u64 = file.metadata()?.len();
        let Ok(len) = usize::try_from(len_u64) else {
            return Ok(None);
        };
        if len == 0 {
            return Ok(None);
        }
        // SAFETY: `file.as_raw_handle()` is a valid open file handle for the duration of this call.
        let mapping = unsafe { CreateFileMappingW(HANDLE(file.as_raw_handle()), None, PAGE_READONLY, 0, 0, None) }.ok();
        let Some(mapping) = mapping else {
            return Ok(None);
        };
        // SAFETY: `mapping` is a valid section handle created above.
        let view = unsafe { MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0) };
        // SAFETY: Closing the section handle immediately after `MapViewOfFile` keeps the view alive.
        unsafe {
            let _ = CloseHandle(mapping);
        }
        if view.Value.is_null() {
            return Ok(None);
        }
        Ok(Some(Arc::new(Self { ptr: view.Value.cast::<u8>(), len, _file: file })))
    }

    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        // SAFETY: `self.ptr` points to `self.len` immutable mapped bytes for `&self`'s lifetime.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}

/// BF16 weight storage backed by either an owned `Vec<u16>` or a zero-copy read-only file mapping.
#[derive(Debug, Clone)]
pub enum Bf16Buf {
    Owned(Vec<u16>),
    Mapped { mapping: Arc<MappedFile>, byte_offset: usize, len: usize },
}

impl Bf16Buf {
    #[inline]
    pub fn as_slice(&self) -> &[u16] {
        match self {
            Self::Owned(v) => v.as_slice(),
            Self::Mapped { mapping, byte_offset, len } => {
                let bytes = mapping.as_bytes();
                debug_assert!(bytes.as_ptr().wrapping_add(*byte_offset).align_offset(std::mem::align_of::<u16>()) == 0);
                debug_assert!(byte_offset.checked_add(*len * 2).is_some_and(|end| end <= bytes.len()));
                // SAFETY: `read_bf16_buf` verifies little-endian target, 2-byte alignment, and bounds.
                unsafe { std::slice::from_raw_parts(bytes.as_ptr().add(*byte_offset).cast::<u16>(), *len) }
            }
        }
    }
}

impl Deref for Bf16Buf {
    type Target = [u16];

    #[inline]
    fn deref(&self) -> &[u16] {
        self.as_slice()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DType {
    Bf16,
    F16,
    F32,
    F64,
    I64,
    I32,
    I16,
    I8,
    U8,
    Bool,
    F8,
}

impl DType {
    fn parse(tag: &str) -> Option<Self> {
        match tag {
            "BF16" => Some(Self::Bf16),
            "F16" => Some(Self::F16),
            "F32" => Some(Self::F32),
            "F64" => Some(Self::F64),
            "I64" | "U64" => Some(Self::I64),
            "I32" | "U32" => Some(Self::I32),
            "I16" | "U16" => Some(Self::I16),
            "I8" => Some(Self::I8),
            "U8" => Some(Self::U8),
            "BOOL" => Some(Self::Bool),
            "F8_E4M3" | "F8_E5M2" => Some(Self::F8),
            _ => None,
        }
    }

    pub fn elem_bytes(self) -> usize {
        match self {
            Self::F64 | Self::I64 => 8,
            Self::F32 | Self::I32 => 4,
            Self::Bf16 | Self::F16 | Self::I16 => 2,
            Self::I8 | Self::U8 | Self::Bool | Self::F8 => 1,
        }
    }
}

#[derive(Clone, Debug)]
pub struct TensorMeta {
    pub file_idx: usize,
    pub offset: u64,
    pub shape: Vec<usize>,
    pub dtype: DType,
}

impl TensorMeta {
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }
}

/// Read-only view across a single `.safetensors` file or a sharded `model.safetensors.index.json` checkpoint.
pub struct SafetensorsCheckpoint {
    files: Vec<File>,
    mappings: Vec<Option<Arc<MappedFile>>>,
    tensors: HashMap<String, TensorMeta>,
}

impl SafetensorsCheckpoint {
    /// Opens `model.safetensors` or all shards referenced by `model.safetensors.index.json` inside `snapshot`.
    pub fn open_snapshot(snapshot: &Path) -> io::Result<Self> {
        let index = snapshot.join("model.safetensors.index.json");
        if !index.is_file() {
            return Self::open_file(&snapshot.join("model.safetensors"));
        }
        let parsed: Value =
            serde_json::from_slice(&fs::read(index)?).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        let mut names: Vec<String> = parsed["weight_map"]
            .as_object()
            .into_iter()
            .flat_map(|m| m.values())
            .filter_map(|v| v.as_str().map(str::to_owned))
            .collect();
        names.sort_unstable();
        names.dedup();
        let mut ckpt = Self { files: Vec::new(), mappings: Vec::new(), tensors: HashMap::new() };
        for shard in names {
            let mut comps = Path::new(&shard).components();
            let Some(Component::Normal(file_name)) = comps.next() else {
                return Err(invalid(&format!("unsafe shard path {shard}")));
            };
            if comps.next().is_some() || file_name.is_empty() {
                return Err(invalid(&format!("unsafe shard path {shard}")));
            }
            ckpt.add_file(&snapshot.join(file_name))?;
        }
        Ok(ckpt)
    }

    /// Opens a single `.safetensors` file.
    pub fn open_file(path: &Path) -> io::Result<Self> {
        let mut ckpt = Self { files: Vec::new(), mappings: Vec::new(), tensors: HashMap::new() };
        ckpt.add_file(path)?;
        Ok(ckpt)
    }

    fn add_file(&mut self, path: &Path) -> io::Result<()> {
        let mut file = File::open(path)?;
        let mut len_buf = [0u8; 8];
        file.read_exact(&mut len_buf)?;
        let header_len = u64::from_le_bytes(len_buf);
        if header_len > LONGEST_HEADER {
            return Err(invalid("safetensors header too large"));
        }
        let mut raw_header = vec![0u8; header_len as usize];
        file.read_exact(&mut raw_header)?;
        let parsed: Value = serde_json::from_slice(&raw_header).map_err(|e| invalid(&e.to_string()))?;
        let file_len = file.seek(SeekFrom::End(0))?;
        let base = 8 + header_len;
        let file_idx = self.files.len();
        for (name, info) in parsed.as_object().into_iter().flatten().filter(|(k, _)| *k != "__metadata__") {
            let dtype = info["dtype"]
                .as_str()
                .and_then(DType::parse)
                .ok_or_else(|| invalid(&format!("unsupported dtype on {name}")))?;
            let shape: Vec<usize> = info["shape"]
                .as_array()
                .and_then(|a| a.iter().map(|v| v.as_u64().map(|x| x as usize)).collect())
                .ok_or_else(|| invalid(&format!("bad shape on {name}")))?;
            let offsets: Vec<u64> = info["data_offsets"]
                .as_array()
                .and_then(|a| a.iter().map(Value::as_u64).collect())
                .ok_or_else(|| invalid(&format!("bad offsets on {name}")))?;
            let [from, to] = offsets.as_slice() else {
                return Err(invalid(&format!("expected two offsets on {name}")));
            };
            let expected_bytes = shape
                .iter()
                .try_fold(dtype.elem_bytes(), |acc, &d| acc.checked_mul(d))
                .ok_or_else(|| invalid(&format!("shape overflow on {name}")))?;
            if to.checked_sub(*from) != Some(expected_bytes as u64)
                || to.checked_add(base).is_none_or(|end| end > file_len)
            {
                return Err(invalid(&format!("truncated tensor {name}")));
            }
            self.tensors.insert(name.clone(), TensorMeta { file_idx, offset: base + *from, shape, dtype });
        }
        let mapping = MappedFile::open(path).ok().flatten();
        self.files.push(file);
        self.mappings.push(mapping);
        Ok(())
    }

    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.tensors.keys().map(String::as_str)
    }

    pub fn contains(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    pub fn meta(&self, name: &str) -> io::Result<&TensorMeta> {
        self.tensors.get(name).ok_or_else(|| invalid(&format!("missing tensor {name}")))
    }

    pub fn shape(&self, name: &str) -> io::Result<&[usize]> {
        Ok(&self.meta(name)?.shape)
    }

    /// Reads raw BF16 bits as `Vec<u16>`.
    pub fn read_bf16(&self, name: &str) -> io::Result<Vec<u16>> {
        let meta = self.meta(name)?;
        if meta.dtype != DType::Bf16 {
            return Err(invalid(&format!("{name} is {:?}, expected BF16", meta.dtype)));
        }
        let bytes = self.read_raw(meta.file_idx, meta.offset, meta.numel() * 2)?;
        Ok(bytes.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect())
    }

    /// Zero-copy read-only view of a BF16 tensor when backed by a 2-byte-aligned mapping,
    /// falling back to an owned `Vec<u16>` otherwise.
    pub fn read_bf16_buf(&self, name: &str) -> io::Result<Bf16Buf> {
        let meta = self.meta(name)?;
        if meta.dtype != DType::Bf16 {
            return Err(invalid(&format!("{name} is {:?}, expected BF16", meta.dtype)));
        }
        let len = meta.numel();
        let byte_len = len.checked_mul(2).ok_or_else(|| invalid(&format!("byte length overflow on {name}")))?;
        if cfg!(target_endian = "little")
            && let Some(mapping) = self.mappings.get(meta.file_idx).and_then(|m| m.as_ref())
            && let Ok(byte_offset) = usize::try_from(meta.offset)
            && byte_offset.checked_add(byte_len).is_some_and(|end| end <= mapping.as_bytes().len())
            && mapping.as_bytes().as_ptr().wrapping_add(byte_offset).align_offset(std::mem::align_of::<u16>()) == 0
        {
            return Ok(Bf16Buf::Mapped { mapping: Arc::clone(mapping), byte_offset, len });
        }
        self.read_bf16(name).map(Bf16Buf::Owned)
    }

    /// Reads an entire tensor widened to `f32`.
    pub fn read_f32(&self, name: &str) -> io::Result<Vec<f32>> {
        let meta = self.meta(name)?;
        let rows = meta.shape.first().copied().unwrap_or(1);
        self.read_f32_rows(name, 0, rows)
    }

    /// Reads rows `start..stop` along axis 0 widened to `f32`.
    pub fn read_f32_rows(&self, name: &str, start: usize, stop: usize) -> io::Result<Vec<f32>> {
        let meta = self.meta(name)?;
        let total_rows = meta.shape.first().copied().unwrap_or(1);
        let stop = stop.min(total_rows);
        let start = start.min(stop);
        let row_elems = meta
            .shape
            .iter()
            .skip(1)
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| invalid(&format!("shape overflow on {name}")))?;
        let elem_count =
            (stop - start).checked_mul(row_elems).ok_or_else(|| invalid(&format!("row slice overflow on {name}")))?;
        if elem_count == 0 {
            return Ok(Vec::new());
        }
        let byte_start = start
            .checked_mul(row_elems)
            .and_then(|n| n.checked_mul(meta.dtype.elem_bytes()))
            .ok_or_else(|| invalid(&format!("byte offset overflow on {name}")))?;
        let byte_len = elem_count
            .checked_mul(meta.dtype.elem_bytes())
            .ok_or_else(|| invalid(&format!("byte length overflow on {name}")))?;
        let byte_offset = meta
            .offset
            .checked_add(byte_start as u64)
            .ok_or_else(|| invalid(&format!("file offset overflow on {name}")))?;
        let bytes = self.read_raw(meta.file_idx, byte_offset, byte_len)?;
        Ok(match meta.dtype {
            DType::Bf16 => {
                if elem_count >= 65_536 {
                    crate::cpu_pack_file::pack_pool().install(|| {
                        bytes.par_chunks_exact(2).map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect()
                    })
                } else {
                    bytes.chunks_exact(2).map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect()
                }
            }
            DType::F16 => {
                if elem_count >= 65_536 {
                    crate::cpu_pack_file::pack_pool().install(|| {
                        bytes.par_chunks_exact(2).map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect()
                    })
                } else {
                    bytes.chunks_exact(2).map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect()
                }
            }
            DType::F32 => {
                if elem_count >= 65_536 {
                    crate::cpu_pack_file::pack_pool().install(|| {
                        bytes.par_chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
                    })
                } else {
                    bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
                }
            }
            other => return Err(invalid(&format!("{name} is {other:?}, expected float tensor"))),
        })
    }

    fn read_raw(&self, file_idx: usize, offset: u64, len: usize) -> io::Result<Vec<u8>> {
        let mut buf = vec![0u8; len];
        let mut done = 0;
        while done < len {
            match self.files[file_idx].seek_read(&mut buf[done..], offset + done as u64)? {
                0 => return Err(io::Error::from(io::ErrorKind::UnexpectedEof)),
                n => done += n,
            }
        }
        Ok(buf)
    }
}

fn invalid(msg: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg)
}

#[inline]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

/// Round-to-nearest-even `f32 -> bf16`, matching PyTorch `.to(torch.bfloat16)` and `parakeet_pack.bf16`.
#[inline]
pub fn f32_to_bf16(value: f32) -> u16 {
    let bits = value.to_bits();
    if (bits & 0x7fff_ffff) > 0x7f80_0000 {
        return ((bits >> 16) | 0x0040) as u16;
    }
    let rounding_bias = 0x7fff + ((bits >> 16) & 1);
    (bits.wrapping_add(rounding_bias) >> 16) as u16
}

/// Exact IEEE-754 binary16 to `f32`.
#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x1f);
    let frac = u32::from(bits & 0x03ff);
    let out_bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            let val = (frac as f32) * 2.0_f32.powi(-24);
            return if sign != 0 { -val } else { val };
        }
    } else if exp == 31 {
        sign | 0x7f80_0000 | (frac << 13)
    } else {
        sign | ((exp + 112) << 23) | (frac << 13)
    };
    f32::from_bits(out_bits)
}

/// Round-to-nearest-even `f32 -> IEEE-754 binary16`, matching NumPy `astype(np.float16)`.
#[inline]
pub fn f32_to_f16(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp_raw = ((bits >> 23) & 0xff) as i32;
    let frac_raw = bits & 0x007f_ffff;
    if exp_raw == 255 {
        if frac_raw == 0 {
            return sign | 0x7c00;
        }
        return sign | 0x7e00 | ((frac_raw >> 13) as u16);
    }
    let exp = exp_raw - 127;
    if exp > 15 {
        return sign | 0x7c00;
    }
    if exp < -25 {
        return sign;
    }
    let frac = frac_raw | 0x0080_0000;
    let (shift, above) = if exp < -14 { (-1 - exp, 0u32) } else { (13, ((exp + 14) as u32) << 10) };
    let kept = frac >> shift;
    let rest = frac & ((1u32 << shift) - 1);
    let middle = 1u32 << (shift - 1);
    let round_up = rest > middle || (rest == middle && (kept & 1) == 1);
    sign | (above + kept + u32::from(round_up)) as u16
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn half_and_bf16_round_trips_preserve_exact_ieee_values() {
        for bits in 0u16..=u16::MAX {
            if (bits & 0x7c00) == 0x7c00 && (bits & 0x03ff) != 0 {
                continue;
            }
            assert_eq!(f32_to_f16(f16_to_f32(bits)), bits, "f16 round-trip failed for 0x{bits:04x}");
        }
        assert_eq!(f32_to_bf16(1.0), 0x3f80);
        assert_eq!(f32_to_bf16(-1.5), 0xbfc0);
        assert_eq!(bf16_to_f32(f32_to_bf16(0.125)), 0.125);
    }

    #[test]
    fn reads_bf16_f16_and_f32_tensors_from_safetensors() {
        let dir = std::env::temp_dir().join(format!("skryb-st-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let b0 = f32_to_bf16(1.5).to_le_bytes();
        let b1 = f32_to_bf16(-2.0).to_le_bytes();
        let h0 = f32_to_f16(0.5).to_le_bytes();
        let f0 = 3.25_f32.to_le_bytes();
        let header = serde_json::json!({
            "a": {"dtype": "BF16", "shape": [2, 1], "data_offsets": [0, 4]},
            "b": {"dtype": "F16", "shape": [1], "data_offsets": [4, 6]},
            "c": {"dtype": "F32", "shape": [1], "data_offsets": [6, 10]},
        })
        .to_string();
        let mut raw = (header.len() as u64).to_le_bytes().to_vec();
        raw.extend_from_slice(header.as_bytes());
        raw.extend_from_slice(&b0);
        raw.extend_from_slice(&b1);
        raw.extend_from_slice(&h0);
        raw.extend_from_slice(&f0);
        fs::write(dir.join("model.safetensors"), raw).unwrap();

        let ckpt = SafetensorsCheckpoint::open_snapshot(&dir).unwrap();
        assert_eq!(ckpt.read_f32("a").unwrap(), [1.5, -2.0]);
        let mapped = ckpt.read_bf16_buf("a").unwrap();
        assert!(matches!(mapped, Bf16Buf::Mapped { .. }), "expected zero-copy mapped BF16 buffer");
        assert_eq!(mapped.as_slice(), ckpt.read_bf16("a").unwrap().as_slice());
        assert_eq!(ckpt.read_f32_rows("a", 1, 2).unwrap(), [-2.0]);
        assert_eq!(ckpt.read_f32("b").unwrap(), [0.5]);
        assert_eq!(ckpt.read_f32("c").unwrap(), [3.25]);
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn safetensors_rejects_traversal_shards_and_handles_zero_dim_shapes() {
        let dir = std::env::temp_dir().join(format!("skryb-st-edge-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        // Path traversal shard in index.json is rejected.
        fs::write(dir.join("model.safetensors.index.json"), r#"{"weight_map":{"w":"../escape.safetensors"}}"#).unwrap();
        assert!(SafetensorsCheckpoint::open_snapshot(&dir).is_err());

        fs::write(
            dir.join("model.safetensors.index.json"),
            r#"{"weight_map":{"w":"C:\\Windows\\system.safetensors"}}"#,
        )
        .unwrap();
        assert!(SafetensorsCheckpoint::open_snapshot(&dir).is_err());
        fs::remove_file(dir.join("model.safetensors.index.json")).unwrap();

        // 0-dim scalar [] and zero-length [4, 0] tensor both read cleanly without OOB.
        let scalar = 2.5_f32.to_le_bytes();
        let header = serde_json::json!({
            "scalar": {"dtype": "F32", "shape": [], "data_offsets": [0, 4]},
            "empty_cols": {"dtype": "F32", "shape": [4, 0], "data_offsets": [4, 4]},
        })
        .to_string();
        let mut raw = (header.len() as u64).to_le_bytes().to_vec();
        raw.extend_from_slice(header.as_bytes());
        raw.extend_from_slice(&scalar);
        fs::write(dir.join("model.safetensors"), raw).unwrap();

        let ckpt = SafetensorsCheckpoint::open_snapshot(&dir).unwrap();
        assert_eq!(ckpt.read_f32("scalar").unwrap(), [2.5]);
        assert!(ckpt.read_f32("empty_cols").unwrap().is_empty());

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn safetensors_accepts_checkpoints_with_auxiliary_integer_tensors() {
        let dir = std::env::temp_dir().join(format!("skryb-st-int-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let weight = 1.25_f32.to_le_bytes();
        let tracked = 42_i64.to_le_bytes();
        let header = serde_json::json!({
            "weight": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]},
            "conv.batch_norm.num_batches_tracked": {"dtype": "I64", "shape": [], "data_offsets": [4, 12]},
        })
        .to_string();
        let mut raw = (header.len() as u64).to_le_bytes().to_vec();
        raw.extend_from_slice(header.as_bytes());
        raw.extend_from_slice(&weight);
        raw.extend_from_slice(&tracked);
        fs::write(dir.join("model.safetensors"), raw).unwrap();

        let ckpt = SafetensorsCheckpoint::open_snapshot(&dir).unwrap();
        assert_eq!(ckpt.read_f32("weight").unwrap(), [1.25]);
        assert!(ckpt.read_f32("conv.batch_norm.num_batches_tracked").is_err());

        let _ = fs::remove_dir_all(dir);
    }
}
