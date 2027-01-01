//! Bounds-checked Safetensors reader with BF16, F16, and F32 tensor decoding.

use std::collections::HashMap;
use std::fs::File;
use std::io::{Cursor, Read, Seek, SeekFrom};
use std::ops::Deref;
use std::path::Path;
#[cfg(windows)]
use std::sync::Arc;

use crate::error::{Result, UrduError};

#[cfg(windows)]
#[link(name = "kernel32")]
unsafe extern "system" {
    fn CreateFileMappingW(
        h_file: *mut std::ffi::c_void,
        lp_file_mapping_attributes: *const std::ffi::c_void,
        fl_protect: u32,
        dw_maximum_size_high: u32,
        dw_maximum_size_low: u32,
        lp_name: *const u16,
    ) -> *mut std::ffi::c_void;
    fn MapViewOfFile(
        h_file_mapping_object: *mut std::ffi::c_void,
        dw_desired_access: u32,
        dw_file_offset_high: u32,
        dw_file_offset_low: u32,
        dw_number_of_bytes_to_map: usize,
    ) -> *const std::ffi::c_void;
    fn UnmapViewOfFile(lp_base_address: *const std::ffi::c_void) -> i32;
    fn GetCurrentProcess() -> *mut std::ffi::c_void;
    fn PrefetchVirtualMemory(
        h_process: *mut std::ffi::c_void,
        number_of_entries: usize,
        virtual_addresses: *const MemoryRange,
        flags: u32,
    ) -> i32;
    fn CloseHandle(h_object: *mut std::ffi::c_void) -> i32;
}

/// `WIN32_MEMORY_RANGE_ENTRY`.
#[cfg(windows)]
#[repr(C)]
struct MemoryRange {
    start: *const std::ffi::c_void,
    len: usize,
}

#[cfg(windows)]
const PAGE_READONLY: u32 = 0x02;
#[cfg(windows)]
const FILE_MAP_READ: u32 = 0x0004;
#[cfg(windows)]
const FILE_SHARE_READ: u32 = 0x0000_0001;

/// Read-only OS file mapping holding a `FILE_SHARE_READ`-only handle so external writers
/// cannot mutate or truncate the file while slices into the mapping are live.
#[cfg(windows)]
#[derive(Debug)]
pub(crate) struct MappedFile {
    ptr: *const u8,
    len: usize,
    _file: File,
}

#[cfg(windows)]
// SAFETY: The mapped view is `PAGE_READONLY` / `FILE_MAP_READ` and `_file` prevents external
// writes or truncation for the mapping's lifetime; `UnmapViewOfFile` runs once on final drop.
unsafe impl Send for MappedFile {}
#[cfg(windows)]
unsafe impl Sync for MappedFile {}

#[cfg(windows)]
impl Drop for MappedFile {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            // SAFETY: `self.ptr` came from a successful `MapViewOfFile` call.
            unsafe {
                UnmapViewOfFile(self.ptr.cast());
            }
        }
    }
}

#[cfg(windows)]
impl MappedFile {
    fn open(path: &Path) -> std::io::Result<Option<Arc<Self>>> {
        use std::fs::OpenOptions;
        use std::os::windows::fs::OpenOptionsExt;
        use std::os::windows::io::AsRawHandle;

        let file = OpenOptions::new().read(true).share_mode(FILE_SHARE_READ).open(path)?;
        let len_u64 = file.metadata()?.len();
        let Ok(len) = usize::try_from(len_u64) else {
            return Ok(None);
        };
        if len == 0 {
            return Ok(None);
        }
        // SAFETY: `file.as_raw_handle()` is a valid open file handle for the duration of this call.
        let mapping = unsafe {
            CreateFileMappingW(file.as_raw_handle(), std::ptr::null(), PAGE_READONLY, 0, 0, std::ptr::null())
        };
        if mapping.is_null() {
            return Ok(None);
        }
        // SAFETY: `mapping` is a valid non-null section handle created above.
        let view = unsafe { MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0) };
        // SAFETY: Closing the section handle is valid immediately after `MapViewOfFile`; the
        // mapped view stays alive until `UnmapViewOfFile` runs in `Drop`.
        unsafe {
            CloseHandle(mapping);
        }
        if view.is_null() {
            return Ok(None);
        }
        Ok(Some(Arc::new(Self { ptr: view.cast::<u8>(), len, _file: file })))
    }

    /// Has Windows read the whole file in one go. Page by page, as the threads touch it, takes a hard disk far longer.
    fn read_ahead(&self) {
        let all = MemoryRange { start: self.ptr.cast(), len: self.len };
        // SAFETY: the range is this mapping's own view. A refusal only costs speed.
        if unsafe { PrefetchVirtualMemory(GetCurrentProcess(), 1, &raw const all, 0) } == 0 {
            log::debug!("The model isn't read ahead: {}", std::io::Error::last_os_error());
        }
    }

    #[inline]
    fn as_bytes(&self) -> &[u8] {
        // SAFETY: `self.ptr` points to `self.len` immutable mapped bytes for `&self`'s lifetime.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}

/// BF16 weight storage backed by either an owned `Vec<u16>` or a zero-copy read-only file mapping.
#[derive(Debug, Clone)]
pub(crate) enum Bf16Buf {
    Owned(Vec<u16>),
    #[cfg(windows)]
    Mapped {
        mapping: Arc<MappedFile>,
        byte_offset: usize,
        len: usize,
    },
}

impl Bf16Buf {
    #[inline]
    fn as_slice(&self) -> &[u16] {
        match self {
            Self::Owned(v) => v.as_slice(),
            #[cfg(windows)]
            Self::Mapped { mapping, byte_offset, len } => {
                let bytes = mapping.as_bytes();
                debug_assert!(bytes.as_ptr().wrapping_add(*byte_offset).align_offset(std::mem::align_of::<u16>()) == 0);
                debug_assert!(byte_offset.checked_add(*len * 2).is_some_and(|end| end <= bytes.len()));
                // SAFETY: `read_bf16_buf` verifies little-endian target, 2-byte pointer alignment,
                // and that `byte_offset + len * 2 <= bytes.len()` inside the immutable mapping.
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

/// Hard ceiling on a Safetensors JSON header to prevent OOM on crafted files.
pub const MAX_HEADER_BYTES: usize = 100 * 1024 * 1024;

/// Hard ceiling on elements in a single tensor allocation (512M elements).
pub const MAX_TENSOR_ELEMENTS: usize = 512 * 1024 * 1024;

/// Supported Safetensors element data types.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DType {
    Bool,
    U8,
    I8,
    U16,
    I16,
    F16,
    BF16,
    U32,
    I32,
    F32,
    U64,
    I64,
    F64,
}

impl DType {
    /// Parses a Safetensors dtype tag string.
    pub fn parse(tag: &str) -> Result<Self> {
        match tag {
            "BOOL" => Ok(Self::Bool),
            "U8" => Ok(Self::U8),
            "I8" => Ok(Self::I8),
            "U16" => Ok(Self::U16),
            "I16" => Ok(Self::I16),
            "F16" => Ok(Self::F16),
            "BF16" => Ok(Self::BF16),
            "U32" => Ok(Self::U32),
            "I32" => Ok(Self::I32),
            "F32" => Ok(Self::F32),
            "U64" => Ok(Self::U64),
            "I64" => Ok(Self::I64),
            "F64" => Ok(Self::F64),
            other => Err(UrduError::Safetensors(format!("unsupported dtype '{other}'"))),
        }
    }

    /// Canonical Safetensors dtype string.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Bool => "BOOL",
            Self::U8 => "U8",
            Self::I8 => "I8",
            Self::U16 => "U16",
            Self::I16 => "I16",
            Self::F16 => "F16",
            Self::BF16 => "BF16",
            Self::U32 => "U32",
            Self::I32 => "I32",
            Self::F32 => "F32",
            Self::U64 => "U64",
            Self::I64 => "I64",
            Self::F64 => "F64",
        }
    }

    /// Width of one element in bytes.
    pub const fn byte_size(self) -> usize {
        match self {
            Self::Bool | Self::U8 | Self::I8 => 1,
            Self::U16 | Self::I16 | Self::F16 | Self::BF16 => 2,
            Self::U32 | Self::I32 | Self::F32 => 4,
            Self::U64 | Self::I64 | Self::F64 => 8,
        }
    }
}

/// Validated metadata entry for one tensor inside a Safetensors file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorInfo {
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub data_start: u64,
    pub byte_len: usize,
    pub num_elements: usize,
}

enum Source {
    File(File),
    Bytes(Cursor<Vec<u8>>),
    #[cfg(windows)]
    Mapped(Arc<MappedFile>),
}

impl Source {
    fn mapped_slice(&self, offset: u64, len: usize) -> Option<&[u8]> {
        match self {
            #[cfg(windows)]
            Self::Mapped(mapped) => {
                let start = usize::try_from(offset).ok()?;
                let end = start.checked_add(len)?;
                mapped.as_bytes().get(start..end)
            }
            Self::File(_) | Self::Bytes(_) => None,
        }
    }

    fn read_exact_at(&mut self, offset: u64, buf: &mut [u8]) -> std::io::Result<()> {
        if let Some(slice) = self.mapped_slice(offset, buf.len()) {
            buf.copy_from_slice(slice);
            return Ok(());
        }
        match self {
            Self::File(file) => {
                file.seek(SeekFrom::Start(offset))?;
                file.read_exact(buf)
            }
            Self::Bytes(cursor) => {
                cursor.seek(SeekFrom::Start(offset))?;
                cursor.read_exact(buf)
            }
            #[cfg(windows)]
            Self::Mapped(_) => {
                Err(std::io::Error::new(std::io::ErrorKind::UnexpectedEof, "mapped safetensors range out of bounds"))
            }
        }
    }
}

/// Seek-based Safetensors archive reader with strict header and bounds validation.
pub struct SafetensorsReader {
    source: Source,
    tensors: HashMap<String, TensorInfo>,
    metadata: HashMap<String, String>,
}

impl SafetensorsReader {
    /// Opens and validates a Safetensors file on disk without loading tensor bodies.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        #[cfg(windows)]
        if let Ok(Some(mapped)) = MappedFile::open(path) {
            let total_len = mapped.as_bytes().len() as u64;
            return Self::from_source(Source::Mapped(mapped), total_len);
        }
        let file = File::open(path)?;
        let total_len = file.metadata()?.len();
        Self::from_source(Source::File(file), total_len)
    }

    /// Parses and validates a Safetensors buffer in memory.
    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self> {
        let total_len = bytes.len() as u64;
        Self::from_source(Source::Bytes(Cursor::new(bytes)), total_len)
    }

    fn from_source(mut source: Source, total_len: u64) -> Result<Self> {
        if total_len < 8 {
            return Err(UrduError::Safetensors("file shorter than 8-byte header length".to_owned()));
        }
        let mut len_buf = [0u8; 8];
        source.read_exact_at(0, &mut len_buf)?;
        let header_len_u64 = u64::from_le_bytes(len_buf);
        if header_len_u64 == 0 {
            return Err(UrduError::Safetensors("header length is zero".to_owned()));
        }
        if header_len_u64 > MAX_HEADER_BYTES as u64 {
            return Err(UrduError::Safetensors(format!(
                "header length {header_len_u64} exceeds {MAX_HEADER_BYTES}-byte limit"
            )));
        }
        let data_base = 8u64
            .checked_add(header_len_u64)
            .ok_or_else(|| UrduError::Safetensors("header offset overflow".to_owned()))?;
        if data_base > total_len {
            return Err(UrduError::Safetensors(format!(
                "header length {header_len_u64} exceeds file length {total_len}"
            )));
        }

        let header_len = header_len_u64 as usize;
        let root: serde_json::Value = if let Some(header_slice) = source.mapped_slice(8, header_len) {
            serde_json::from_slice(header_slice)
                .map_err(|err| UrduError::Safetensors(format!("invalid JSON header: {err}")))?
        } else {
            let mut header_bytes = vec![0u8; header_len];
            source.read_exact_at(8, &mut header_bytes)?;
            serde_json::from_slice(&header_bytes)
                .map_err(|err| UrduError::Safetensors(format!("invalid JSON header: {err}")))?
        };
        let obj =
            root.as_object().ok_or_else(|| UrduError::Safetensors("header root must be a JSON object".to_owned()))?;

        let data_section_len = total_len - data_base;
        let mut tensors = HashMap::with_capacity(obj.len());
        let mut metadata = HashMap::new();

        for (key, value) in obj {
            if key == "__metadata__" {
                if let Some(meta_obj) = value.as_object() {
                    for (mk, mv) in meta_obj {
                        if let Some(s) = mv.as_str() {
                            metadata.insert(mk.clone(), s.to_owned());
                        }
                    }
                }
                continue;
            }
            let entry = value
                .as_object()
                .ok_or_else(|| UrduError::Safetensors(format!("tensor '{key}' entry must be an object")))?;
            let dtype_str = entry
                .get("dtype")
                .and_then(|v| v.as_str())
                .ok_or_else(|| UrduError::Safetensors(format!("tensor '{key}' missing dtype")))?;
            let dtype = DType::parse(dtype_str)?;

            let shape_arr = entry
                .get("shape")
                .and_then(|v| v.as_array())
                .ok_or_else(|| UrduError::Safetensors(format!("tensor '{key}' missing shape")))?;
            let mut shape = Vec::with_capacity(shape_arr.len());
            let mut num_elements: usize = 1;
            for dim_val in shape_arr {
                let dim_u64 = dim_val
                    .as_u64()
                    .ok_or_else(|| UrduError::Safetensors(format!("tensor '{key}' has invalid shape dimension")))?;
                let dim = usize::try_from(dim_u64)
                    .map_err(|_| UrduError::Safetensors(format!("tensor '{key}' shape dimension overflow")))?;
                num_elements = num_elements
                    .checked_mul(dim)
                    .ok_or_else(|| UrduError::Safetensors(format!("tensor '{key}' element count overflow")))?;
                shape.push(dim);
            }
            if num_elements > MAX_TENSOR_ELEMENTS {
                return Err(UrduError::Safetensors(format!(
                    "tensor '{key}' element count {num_elements} exceeds limit {MAX_TENSOR_ELEMENTS}"
                )));
            }

            let offsets = entry
                .get("data_offsets")
                .and_then(|v| v.as_array())
                .ok_or_else(|| UrduError::Safetensors(format!("tensor '{key}' missing data_offsets")))?;
            if offsets.len() != 2 {
                return Err(UrduError::Safetensors(format!("tensor '{key}' data_offsets must have 2 elements")));
            }
            let start = offsets[0]
                .as_u64()
                .ok_or_else(|| UrduError::Safetensors(format!("tensor '{key}' invalid start offset")))?;
            let end = offsets[1]
                .as_u64()
                .ok_or_else(|| UrduError::Safetensors(format!("tensor '{key}' invalid end offset")))?;
            if start > end {
                return Err(UrduError::Safetensors(format!(
                    "tensor '{key}' has inverted data_offsets [{start}, {end}]"
                )));
            }
            if end > data_section_len {
                return Err(UrduError::Safetensors(format!(
                    "tensor '{key}' end offset {end} exceeds data section length {data_section_len}"
                )));
            }

            let expected_bytes = num_elements
                .checked_mul(dtype.byte_size())
                .ok_or_else(|| UrduError::Safetensors(format!("tensor '{key}' byte length overflow")))?;
            let actual_bytes = end - start;
            if actual_bytes != expected_bytes as u64 {
                return Err(UrduError::Safetensors(format!(
                    "tensor '{key}' byte span {actual_bytes} does not match shape/dtype size {expected_bytes}"
                )));
            }
            let abs_start = data_base
                .checked_add(start)
                .ok_or_else(|| UrduError::Safetensors(format!("tensor '{key}' absolute offset overflow")))?;

            tensors.insert(
                key.clone(),
                TensorInfo { dtype, shape, data_start: abs_start, byte_len: expected_bytes, num_elements },
            );
        }

        Ok(Self { source, tensors, metadata })
    }

    /// Header `__metadata__` map.
    pub fn metadata(&self) -> &HashMap<String, String> {
        &self.metadata
    }

    /// Number of tensors in the archive.
    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    /// Whether the archive contains zero tensors.
    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }

    /// Returns validated metadata for a tensor by name.
    pub fn info(&self, name: &str) -> Result<&TensorInfo> {
        self.tensors.get(name).ok_or_else(|| UrduError::Safetensors(format!("missing tensor '{name}'")))
    }

    /// Whether the archive contains a tensor named `name`.
    pub fn contains(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    /// Iterator over all tensor names.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.tensors.keys().map(String::as_str)
    }

    /// For a caller about to use every tensor.
    pub fn read_ahead(&self) {
        #[cfg(windows)]
        if let Source::Mapped(mapped) = &self.source {
            mapped.read_ahead();
        }
    }

    /// Reads the raw little-endian bytes of `name`.
    pub fn read_raw(&mut self, name: &str) -> Result<(TensorInfo, Vec<u8>)> {
        let info = self.info(name)?.clone();
        let mut buf = vec![0u8; info.byte_len];
        self.source.read_exact_at(info.data_start, &mut buf)?;
        Ok((info, buf))
    }

    /// Reads `name` and validates its shape, decoding BF16, F16, or F32 into `Vec<f32>`.
    pub fn read_f32(&mut self, name: &str, expected_shape: &[usize]) -> Result<Vec<f32>> {
        let info = self.info(name)?.clone();
        if info.shape != expected_shape {
            return Err(UrduError::Safetensors(format!(
                "tensor '{name}' shape {:?} does not match expected {expected_shape:?}",
                info.shape
            )));
        }
        if let Some(raw) = self.source.mapped_slice(info.data_start, info.byte_len) {
            return decode_raw_to_f32(name, info.dtype, raw, info.num_elements);
        }
        let (info, raw) = self.read_raw(name)?;
        decode_raw_to_f32(name, info.dtype, &raw, info.num_elements)
    }

    /// Reads `name` and validates its shape, returning a zero-copy mapped BF16 view when the
    /// archive is memory-mapped and the tensor is aligned little-endian BF16.
    pub(crate) fn read_bf16_buf(&mut self, name: &str, expected_shape: &[usize]) -> Result<Bf16Buf> {
        let info = self.info(name)?.clone();
        if info.shape != expected_shape {
            return Err(UrduError::Safetensors(format!(
                "tensor '{name}' shape {:?} does not match expected {expected_shape:?}",
                info.shape
            )));
        }
        #[cfg(all(windows, target_endian = "little"))]
        if info.dtype == DType::BF16
            && let Source::Mapped(ref mapped) = self.source
            && let Ok(byte_offset) = usize::try_from(info.data_start)
            && info.byte_len == info.num_elements.saturating_mul(2)
            && byte_offset.checked_add(info.byte_len).is_some_and(|end| end <= mapped.as_bytes().len())
            && mapped.as_bytes().as_ptr().wrapping_add(byte_offset).align_offset(std::mem::align_of::<u16>()) == 0
        {
            return Ok(Bf16Buf::Mapped { mapping: Arc::clone(mapped), byte_offset, len: info.num_elements });
        }
        self.read_bf16(name, expected_shape).map(Bf16Buf::Owned)
    }

    /// Reads `name` and validates its shape, returning raw BF16 bits (converting F16/F32 if needed).
    pub fn read_bf16(&mut self, name: &str, expected_shape: &[usize]) -> Result<Vec<u16>> {
        let info = self.info(name)?.clone();
        if info.shape != expected_shape {
            return Err(UrduError::Safetensors(format!(
                "tensor '{name}' shape {:?} does not match expected {expected_shape:?}",
                info.shape
            )));
        }
        #[cfg(target_endian = "little")]
        if info.dtype == DType::BF16 {
            let mut out = vec![0u16; info.num_elements];
            // SAFETY: `u16` has no invalid bit patterns; little-endian matches Safetensors byte order.
            let bytes = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<u8>(), info.byte_len) };
            self.source.read_exact_at(info.data_start, bytes)?;
            return Ok(out);
        }
        if let Some(raw) = self.source.mapped_slice(info.data_start, info.byte_len) {
            return decode_raw_to_bf16(name, info.dtype, raw, info.num_elements);
        }
        let (info, raw) = self.read_raw(name)?;
        decode_raw_to_bf16(name, info.dtype, &raw, info.num_elements)
    }
}

/// Converts a single IEEE-754 bfloat16 bit pattern to `f32`.
#[inline]
pub const fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// Converts `f32` to IEEE-754 bfloat16 with round-to-nearest-even.
#[inline]
pub const fn f32_to_bf16(value: f32) -> u16 {
    let bits = value.to_bits();
    if (bits & 0x7FFF_FFFF) > 0x7F80_0000 {
        return ((bits >> 16) | 0x0040) as u16;
    }
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7FFF + lsb);
    (rounded >> 16) as u16
}

/// Converts an IEEE-754 binary16 bit pattern to `f32` (exact for normals, subnormals, inf, NaN).
#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits as u32) & 0x8000) << 16;
    let exp = ((bits as u32) >> 10) & 0x1F;
    let frac = (bits as u32) & 0x03FF;

    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign);
        }
        let mut mant = frac;
        let mut shift = 0u32;
        while (mant & 0x0400) == 0 {
            mant <<= 1;
            shift += 1;
        }
        let f32_exp = (127 - 14 - shift) << 23;
        let f32_frac = (mant & 0x03FF) << 13;
        return f32::from_bits(sign | f32_exp | f32_frac);
    }
    if exp == 0x1F {
        let f32_frac = if frac == 0 { 0 } else { (frac << 13) | 0x0040_0000 };
        return f32::from_bits(sign | 0x7F80_0000 | f32_frac);
    }
    let f32_exp = (exp + (127 - 15)) << 23;
    let f32_frac = frac << 13;
    f32::from_bits(sign | f32_exp | f32_frac)
}

fn decode_raw_to_f32(name: &str, dtype: DType, raw: &[u8], num_elements: usize) -> Result<Vec<f32>> {
    let mut out = Vec::with_capacity(num_elements);
    match dtype {
        DType::F32 => {
            for chunk in raw.chunks_exact(4) {
                out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
            }
        }
        DType::BF16 => {
            for chunk in raw.chunks_exact(2) {
                out.push(bf16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]])));
            }
        }
        DType::F16 => {
            for chunk in raw.chunks_exact(2) {
                out.push(f16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]])));
            }
        }
        other => {
            return Err(UrduError::Safetensors(format!(
                "tensor '{name}' has dtype {:?}, expected F32/BF16/F16",
                other
            )));
        }
    }
    Ok(out)
}

fn decode_raw_to_bf16(name: &str, dtype: DType, raw: &[u8], num_elements: usize) -> Result<Vec<u16>> {
    let mut out = Vec::with_capacity(num_elements);
    match dtype {
        DType::BF16 => {
            for chunk in raw.chunks_exact(2) {
                out.push(u16::from_le_bytes([chunk[0], chunk[1]]));
            }
        }
        DType::F32 => {
            for chunk in raw.chunks_exact(4) {
                out.push(f32_to_bf16(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]])));
            }
        }
        DType::F16 => {
            for chunk in raw.chunks_exact(2) {
                out.push(f32_to_bf16(f16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]))));
            }
        }
        other => {
            return Err(UrduError::Safetensors(format!(
                "tensor '{name}' has dtype {:?}, expected BF16/F32/F16",
                other
            )));
        }
    }
    Ok(out)
}

/// Serializes named tensors into a valid Safetensors byte buffer.
pub fn encode_safetensors(tensors: &[(&str, DType, &[usize], &[u8])]) -> Vec<u8> {
    let mut header_map = serde_json::Map::new();
    let mut offset: usize = 0;
    for &(name, dtype, shape, data) in tensors {
        let end = offset + data.len();
        let mut entry = serde_json::Map::new();
        entry.insert("dtype".to_owned(), serde_json::Value::String(dtype.as_str().to_owned()));
        entry.insert(
            "shape".to_owned(),
            serde_json::Value::Array(shape.iter().map(|&d| serde_json::Value::from(d as u64)).collect()),
        );
        entry.insert(
            "data_offsets".to_owned(),
            serde_json::Value::Array(vec![serde_json::Value::from(offset as u64), serde_json::Value::from(end as u64)]),
        );
        header_map.insert(name.to_owned(), serde_json::Value::Object(entry));
        offset = end;
    }
    let header_bytes = serde_json::to_vec(&serde_json::Value::Object(header_map)).expect("header serialization");
    let mut out = Vec::with_capacity(8 + header_bytes.len() + offset);
    out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&header_bytes);
    for &(_, _, _, data) in tensors {
        out.extend_from_slice(data);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_bf16_f16_and_f32_tensors() {
        let f32_vals = [1.5f32, -2.25, 0.0, 42.0];
        let bf16_bytes: Vec<u8> = f32_vals.iter().flat_map(|&v| f32_to_bf16(v).to_le_bytes()).collect();
        let f32_bytes: Vec<u8> = f32_vals.iter().flat_map(|&v| v.to_le_bytes()).collect();
        // F16 bits for: 1.5 (0x3E00), -2.0 (0xC000), 0.0 (0x0000), subnormal 2^-24 (0x0001)
        let f16_bits: [u16; 4] = [0x3E00, 0xC000, 0x0000, 0x0001];
        let f16_bytes: Vec<u8> = f16_bits.iter().flat_map(|b| b.to_le_bytes()).collect();

        let blob = encode_safetensors(&[
            ("w_bf16", DType::BF16, &[2, 2], &bf16_bytes),
            ("w_f32", DType::F32, &[4], &f32_bytes),
            ("w_f16", DType::F16, &[4], &f16_bytes),
        ]);
        let mut reader = SafetensorsReader::from_bytes(blob).unwrap();
        assert_eq!(reader.len(), 3);

        assert_eq!(reader.read_f32("w_bf16", &[2, 2]).unwrap(), f32_vals);
        assert_eq!(reader.read_f32("w_f32", &[4]).unwrap(), f32_vals);
        let f16_out = reader.read_f32("w_f16", &[4]).unwrap();
        assert_eq!(f16_out[0], 1.5);
        assert_eq!(f16_out[1], -2.0);
        assert_eq!(f16_out[2], 0.0);
        assert!((f16_out[3] - 2.0f32.powi(-24)).abs() < 1e-12);

        let bf16_back = reader.read_bf16("w_f32", &[4]).unwrap();
        assert_eq!(bf16_back.iter().map(|&b| bf16_to_f32(b)).collect::<Vec<_>>(), f32_vals);
    }

    #[test]
    fn rejects_oversized_header_and_out_of_bounds_offsets() {
        let mut huge_header = Vec::new();
        huge_header.extend_from_slice(&((MAX_HEADER_BYTES as u64) + 1).to_le_bytes());
        huge_header.extend_from_slice(b"{}");
        assert!(SafetensorsReader::from_bytes(huge_header).is_err());

        let header = br#"{"x":{"dtype":"F32","shape":[4],"data_offsets":[0,16]}}"#;
        let mut truncated = Vec::new();
        truncated.extend_from_slice(&(header.len() as u64).to_le_bytes());
        truncated.extend_from_slice(header);
        truncated.extend_from_slice(&[0u8; 8]);
        assert!(SafetensorsReader::from_bytes(truncated).is_err());

        let bad_shape_header = br#"{"x":{"dtype":"F32","shape":[1000000000,1000000000],"data_offsets":[0,4]}}"#;
        let mut overflow = Vec::new();
        overflow.extend_from_slice(&(bad_shape_header.len() as u64).to_le_bytes());
        overflow.extend_from_slice(bad_shape_header);
        overflow.extend_from_slice(&[0u8; 4]);
        assert!(SafetensorsReader::from_bytes(overflow).is_err());

        let inverted_header = br#"{"x":{"dtype":"F32","shape":[1],"data_offsets":[8,4]}}"#;
        let mut inverted = Vec::new();
        inverted.extend_from_slice(&(inverted_header.len() as u64).to_le_bytes());
        inverted.extend_from_slice(inverted_header);
        inverted.extend_from_slice(&[0u8; 16]);
        assert!(SafetensorsReader::from_bytes(inverted).is_err());
    }

    #[cfg(windows)]
    #[test]
    fn mmap_reads_aligned_bf16_zero_copy_and_releases_file_on_drop() {
        let path = std::env::temp_dir().join(format!("skryb-urdu-mmap-aligned-{}.safetensors", std::process::id()));
        let vals = [1.5f32, -2.25, 0.0, 42.0];
        let bf16_bits: Vec<u16> = vals.iter().map(|&v| f32_to_bf16(v)).collect();
        let bf16_bytes: Vec<u8> = bf16_bits.iter().flat_map(|b| b.to_le_bytes()).collect();
        let f32_bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();

        // Pad header length to an even number so the first BF16 tensor starts 2-byte aligned.
        let mut blob = encode_safetensors(&[
            ("w_bf16", DType::BF16, &[2, 2], &bf16_bytes),
            ("w_f32", DType::F32, &[4], &f32_bytes),
        ]);
        let header_len = u64::from_le_bytes(blob[..8].try_into().unwrap()) as usize;
        if !header_len.is_multiple_of(2) {
            let mut padded = Vec::with_capacity(blob.len() + 1);
            padded.extend_from_slice(&((header_len + 1) as u64).to_le_bytes());
            padded.extend_from_slice(&blob[8..8 + header_len]);
            padded.push(b' ');
            padded.extend_from_slice(&blob[8 + header_len..]);
            blob = padded;
        }
        std::fs::write(&path, &blob).unwrap();

        let buf = {
            let mut reader = SafetensorsReader::open(&path).unwrap();
            assert_eq!(reader.read_f32("w_f32", &[4]).unwrap(), vals);
            let buf = reader.read_bf16_buf("w_bf16", &[2, 2]).unwrap();
            assert!(matches!(buf, Bf16Buf::Mapped { .. }), "aligned BF16 tensor should use zero-copy mmap");
            buf
        };
        // Buffer must stay valid after `SafetensorsReader` itself is dropped.
        assert_eq!(&*buf, bf16_bits.as_slice());
        drop(buf);

        // Windows file handle and mapping must both be released so unlink succeeds immediately.
        std::fs::remove_file(&path).expect("mmap file should unlink immediately after drop");
    }

    #[cfg(windows)]
    #[test]
    fn mmap_falls_back_to_owned_when_bf16_offset_is_unaligned() {
        let path = std::env::temp_dir().join(format!("skryb-urdu-mmap-unaligned-{}.safetensors", std::process::id()));
        let vals = [3.0f32, -0.5];
        let bf16_bits: Vec<u16> = vals.iter().map(|&v| f32_to_bf16(v)).collect();
        let bf16_bytes: Vec<u8> = bf16_bits.iter().flat_map(|b| b.to_le_bytes()).collect();

        // Force an even header length followed by a 1-byte U8 tensor so w_bf16 starts at an odd byte offset.
        let mut blob =
            encode_safetensors(&[("pad", DType::U8, &[1], &[7u8]), ("w_bf16", DType::BF16, &[2], &bf16_bytes)]);
        let header_len = u64::from_le_bytes(blob[..8].try_into().unwrap()) as usize;
        if !header_len.is_multiple_of(2) {
            let mut padded = Vec::with_capacity(blob.len() + 1);
            padded.extend_from_slice(&((header_len + 1) as u64).to_le_bytes());
            padded.extend_from_slice(&blob[8..8 + header_len]);
            padded.push(b' ');
            padded.extend_from_slice(&blob[8 + header_len..]);
            blob = padded;
        }
        std::fs::write(&path, &blob).unwrap();

        let mut reader = SafetensorsReader::open(&path).unwrap();
        let buf = reader.read_bf16_buf("w_bf16", &[2]).unwrap();
        assert!(matches!(buf, Bf16Buf::Owned(_)), "unaligned BF16 tensor must fall back to owned Vec<u16>");
        assert_eq!(&*buf, bf16_bits.as_slice());
        drop(reader);
        std::fs::remove_file(&path).unwrap();
    }
}
