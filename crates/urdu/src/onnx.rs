//! Minimal bounds-checked pure-Rust ONNX protobuf wire parser.

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use crate::error::{Result, UrduError};
use crate::safetensors::{bf16_to_f32, f16_to_f32};

/// Hard ceiling on ONNX model file size to prevent OOM on crafted inputs (256 MiB).
pub const MAX_ONNX_FILE_BYTES: usize = 256 * 1024 * 1024;
/// Maximum protobuf nesting depth allowed during parsing.
const MAX_PROTO_DEPTH: usize = 16;
/// Hard ceiling on elements in a single ONNX tensor (64M elements).
pub const MAX_ONNX_TENSOR_ELEMENTS: usize = 64 * 1024 * 1024;

/// ONNX `TensorProto.DataType` enum values.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OnnxDataType {
    Float = 1,
    Uint8 = 2,
    Int8 = 3,
    Uint16 = 4,
    Int16 = 5,
    Int32 = 6,
    Int64 = 7,
    Bool = 9,
    Float16 = 10,
    Double = 11,
    Uint32 = 12,
    Uint64 = 13,
    Bfloat16 = 16,
}

impl OnnxDataType {
    /// Converts a raw ONNX protobuf data_type integer.
    pub fn from_raw(code: u64) -> Result<Self> {
        match code {
            1 => Ok(Self::Float),
            2 => Ok(Self::Uint8),
            3 => Ok(Self::Int8),
            4 => Ok(Self::Uint16),
            5 => Ok(Self::Int16),
            6 => Ok(Self::Int32),
            7 => Ok(Self::Int64),
            9 => Ok(Self::Bool),
            10 => Ok(Self::Float16),
            11 => Ok(Self::Double),
            12 => Ok(Self::Uint32),
            13 => Ok(Self::Uint64),
            16 => Ok(Self::Bfloat16),
            other => Err(UrduError::Onnx(format!("unsupported ONNX tensor data_type {other}"))),
        }
    }

    /// Width of one element in bytes inside `raw_data`.
    pub const fn byte_size(self) -> usize {
        match self {
            Self::Uint8 | Self::Int8 | Self::Bool => 1,
            Self::Uint16 | Self::Int16 | Self::Float16 | Self::Bfloat16 => 2,
            Self::Float | Self::Int32 | Self::Uint32 => 4,
            Self::Int64 | Self::Uint64 | Self::Double => 8,
        }
    }
}

/// Parsed ONNX `TensorProto`.
#[derive(Debug, Clone)]
pub struct OnnxTensor {
    pub name: String,
    pub dims: Vec<usize>,
    pub data_type: OnnxDataType,
    pub raw_data: Vec<u8>,
    pub float_data: Vec<f32>,
    pub int32_data: Vec<i32>,
    pub int64_data: Vec<i64>,
    pub double_data: Vec<f64>,
    pub uint64_data: Vec<u64>,
}

impl OnnxTensor {
    /// Total number of elements implied by `dims` (scalar tensors have `dims == []` and 1 element).
    pub fn num_elements(&self) -> Result<usize> {
        let mut total = 1usize;
        for &d in &self.dims {
            total = total
                .checked_mul(d)
                .ok_or_else(|| UrduError::Onnx(format!("tensor '{}' dimension overflow", self.name)))?;
        }
        if total > MAX_ONNX_TENSOR_ELEMENTS {
            return Err(UrduError::Onnx(format!(
                "tensor '{}' element count {total} exceeds limit {MAX_ONNX_TENSOR_ELEMENTS}",
                self.name
            )));
        }
        Ok(total)
    }

    /// Decodes tensor elements as `f32`, validating element count and byte width.
    pub fn to_f32(&self) -> Result<Vec<f32>> {
        let n = self.num_elements()?;
        if !self.raw_data.is_empty() {
            let expected_bytes = n
                .checked_mul(self.data_type.byte_size())
                .ok_or_else(|| UrduError::Onnx(format!("tensor '{}' byte length overflow", self.name)))?;
            if self.raw_data.len() != expected_bytes {
                return Err(UrduError::Onnx(format!(
                    "tensor '{}' raw_data len {} does not match expected {expected_bytes}",
                    self.name,
                    self.raw_data.len()
                )));
            }
            let mut out = Vec::with_capacity(n);
            match self.data_type {
                OnnxDataType::Float => {
                    for c in self.raw_data.chunks_exact(4) {
                        out.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
                    }
                }
                OnnxDataType::Uint8 => out.extend(self.raw_data.iter().map(|&b| b as f32)),
                OnnxDataType::Int8 => out.extend(self.raw_data.iter().map(|&b| (b as i8) as f32)),
                OnnxDataType::Uint16 => {
                    for c in self.raw_data.chunks_exact(2) {
                        out.push(u16::from_le_bytes([c[0], c[1]]) as f32);
                    }
                }
                OnnxDataType::Int16 => {
                    for c in self.raw_data.chunks_exact(2) {
                        out.push(i16::from_le_bytes([c[0], c[1]]) as f32);
                    }
                }
                OnnxDataType::Int32 => {
                    for c in self.raw_data.chunks_exact(4) {
                        out.push(i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f32);
                    }
                }
                OnnxDataType::Uint32 => {
                    for c in self.raw_data.chunks_exact(4) {
                        out.push(u32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f32);
                    }
                }
                OnnxDataType::Int64 => {
                    for c in self.raw_data.chunks_exact(8) {
                        out.push(i64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]) as f32);
                    }
                }
                OnnxDataType::Uint64 => {
                    for c in self.raw_data.chunks_exact(8) {
                        out.push(u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]) as f32);
                    }
                }
                OnnxDataType::Bool => out.extend(self.raw_data.iter().map(|&b| if b != 0 { 1.0 } else { 0.0 })),
                OnnxDataType::Float16 => {
                    for c in self.raw_data.chunks_exact(2) {
                        out.push(f16_to_f32(u16::from_le_bytes([c[0], c[1]])));
                    }
                }
                OnnxDataType::Bfloat16 => {
                    for c in self.raw_data.chunks_exact(2) {
                        out.push(bf16_to_f32(u16::from_le_bytes([c[0], c[1]])));
                    }
                }
                OnnxDataType::Double => {
                    for c in self.raw_data.chunks_exact(8) {
                        out.push(f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]) as f32);
                    }
                }
            }
            return Ok(out);
        }

        if !self.float_data.is_empty() {
            if self.float_data.len() != n {
                return Err(UrduError::Onnx(format!(
                    "tensor '{}' float_data len {} does not match shape count {n}",
                    self.name,
                    self.float_data.len()
                )));
            }
            return Ok(self.float_data.clone());
        }

        if !self.int32_data.is_empty() {
            if self.int32_data.len() != n {
                return Err(UrduError::Onnx(format!(
                    "tensor '{}' int32_data len {} does not match shape count {n}",
                    self.name,
                    self.int32_data.len()
                )));
            }
            let out = match self.data_type {
                OnnxDataType::Int8 => self.int32_data.iter().map(|&v| (v as i8) as f32).collect(),
                OnnxDataType::Uint8 => self.int32_data.iter().map(|&v| (v as u8) as f32).collect(),
                OnnxDataType::Int16 => self.int32_data.iter().map(|&v| (v as i16) as f32).collect(),
                OnnxDataType::Uint16 => self.int32_data.iter().map(|&v| (v as u16) as f32).collect(),
                OnnxDataType::Bool => self.int32_data.iter().map(|&v| if v != 0 { 1.0 } else { 0.0 }).collect(),
                OnnxDataType::Float16 => self.int32_data.iter().map(|&v| f16_to_f32(v as u16)).collect(),
                OnnxDataType::Bfloat16 => self.int32_data.iter().map(|&v| bf16_to_f32(v as u16)).collect(),
                _ => self.int32_data.iter().map(|&v| v as f32).collect(),
            };
            return Ok(out);
        }

        if !self.int64_data.is_empty() {
            if self.int64_data.len() != n {
                return Err(UrduError::Onnx(format!(
                    "tensor '{}' int64_data len {} does not match shape count {n}",
                    self.name,
                    self.int64_data.len()
                )));
            }
            return Ok(self.int64_data.iter().map(|&v| v as f32).collect());
        }

        if !self.double_data.is_empty() {
            if self.double_data.len() != n {
                return Err(UrduError::Onnx(format!(
                    "tensor '{}' double_data len {} does not match shape count {n}",
                    self.name,
                    self.double_data.len()
                )));
            }
            return Ok(self.double_data.iter().map(|&v| v as f32).collect());
        }

        if !self.uint64_data.is_empty() {
            if self.uint64_data.len() != n {
                return Err(UrduError::Onnx(format!(
                    "tensor '{}' uint64_data len {} does not match shape count {n}",
                    self.name,
                    self.uint64_data.len()
                )));
            }
            let out = match self.data_type {
                OnnxDataType::Uint32 => self.uint64_data.iter().map(|&v| (v as u32) as f32).collect(),
                _ => self.uint64_data.iter().map(|&v| v as f32).collect(),
            };
            return Ok(out);
        }

        if n == 0 {
            return Ok(Vec::new());
        }
        Err(UrduError::Onnx(format!("tensor '{}' has no data payload", self.name)))
    }

    /// Dequantizes a UINT8/INT8 tensor via `(q - zp) * scale` supporting scalar or per-axis-0 parameters.
    pub fn dequantize_to_f32(&self, scale: &[f32], zero_point: &[f32]) -> Result<Vec<f32>> {
        self.dequantize_to_f32_axis(scale, zero_point, 0)
    }

    /// Dequantizes a UINT8/INT8 tensor via `(q - zp) * scale` along `axis` (or scalar when lengths are 1).
    pub fn dequantize_to_f32_axis(&self, scale: &[f32], zero_point: &[f32], axis: usize) -> Result<Vec<f32>> {
        let mut values = self.to_f32()?;
        if scale.len() == 1 && zero_point.len() == 1 {
            let s = scale[0];
            let zp = zero_point[0];
            for v in &mut values {
                *v = (*v - zp) * s;
            }
            return Ok(values);
        }
        let Some(&axis_len) = self.dims.get(axis) else {
            return Err(UrduError::Onnx(format!(
                "tensor '{}' dequantize axis {axis} out of range for dims {:?}",
                self.name, self.dims
            )));
        };
        let scale_ok = scale.len() == 1 || scale.len() == axis_len;
        let zp_ok = zero_point.len() == 1 || zero_point.len() == axis_len;
        if axis_len > 0 && scale_ok && zp_ok {
            let outer: usize = self.dims[..axis].iter().product();
            let inner: usize = self.dims[axis + 1..].iter().product();
            for o in 0..outer {
                for c in 0..axis_len {
                    let s = if scale.len() == 1 { scale[0] } else { scale[c] };
                    let zp = if zero_point.len() == 1 { zero_point[0] } else { zero_point[c] };
                    let base = (o * axis_len + c) * inner;
                    for v in &mut values[base..base + inner] {
                        *v = (*v - zp) * s;
                    }
                }
            }
            return Ok(values);
        }
        Err(UrduError::Onnx(format!(
            "tensor '{}' incompatible dequantize scale/zero_point lengths ({}/{}) for dims {:?} axis {axis}",
            self.name,
            scale.len(),
            zero_point.len(),
            self.dims
        )))
    }
}

/// Typed value of an ONNX `AttributeProto`.
#[derive(Debug, Clone)]
pub enum OnnxAttrValue {
    Float(f32),
    Int(i64),
    String(String),
    Tensor(OnnxTensor),
    Floats(Vec<f32>),
    Ints(Vec<i64>),
    Strings(Vec<String>),
}

/// Parsed ONNX `NodeProto`.
#[derive(Debug, Clone)]
pub struct OnnxNode {
    pub name: String,
    pub op_type: String,
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
    pub attrs: HashMap<String, OnnxAttrValue>,
}

impl OnnxNode {
    /// Returns an integer attribute value by name if present.
    pub fn attr_int(&self, key: &str) -> Option<i64> {
        match self.attrs.get(key) {
            Some(OnnxAttrValue::Int(v)) => Some(*v),
            _ => None,
        }
    }

    /// Returns a string attribute value by name if present.
    pub fn attr_str(&self, key: &str) -> Option<&str> {
        match self.attrs.get(key) {
            Some(OnnxAttrValue::String(v)) => Some(v.as_str()),
            _ => None,
        }
    }

    /// Returns a tensor attribute value by name if present (e.g., `Constant` node value).
    pub fn attr_tensor(&self, key: &str) -> Option<&OnnxTensor> {
        match self.attrs.get(key) {
            Some(OnnxAttrValue::Tensor(t)) => Some(t),
            _ => None,
        }
    }
}

/// Parsed ONNX `GraphProto`.
#[derive(Debug, Clone)]
pub struct OnnxGraph {
    pub name: String,
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
    pub nodes: Vec<OnnxNode>,
    pub initializers: HashMap<String, OnnxTensor>,
}

/// Parsed ONNX `ModelProto`.
#[derive(Debug, Clone)]
pub struct OnnxModel {
    pub ir_version: u64,
    pub metadata_props: HashMap<String, String>,
    pub graph: OnnxGraph,
}

impl OnnxModel {
    /// Reads and parses an ONNX file from disk with size and structural validation.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let meta = fs::metadata(path.as_ref())?;
        if meta.len() > MAX_ONNX_FILE_BYTES as u64 {
            return Err(UrduError::Onnx(format!(
                "ONNX file size {} exceeds {MAX_ONNX_FILE_BYTES}-byte limit",
                meta.len()
            )));
        }
        let bytes = fs::read(path)?;
        Self::from_bytes(&bytes)
    }

    /// Parses an ONNX `ModelProto` from a byte slice.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        if bytes.is_empty() {
            return Err(UrduError::Onnx("empty ONNX buffer".to_owned()));
        }
        if bytes.len() > MAX_ONNX_FILE_BYTES {
            return Err(UrduError::Onnx(format!(
                "ONNX buffer size {} exceeds {MAX_ONNX_FILE_BYTES}-byte limit",
                bytes.len()
            )));
        }
        parse_model_proto(bytes, 0)
    }
}

struct WireReader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> WireReader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn is_eof(&self) -> bool {
        self.pos >= self.buf.len()
    }

    fn read_varint(&mut self) -> Result<u64> {
        let mut result = 0u64;
        let mut shift = 0u32;
        for _ in 0..10 {
            if self.pos >= self.buf.len() {
                return Err(UrduError::Onnx("truncated protobuf varint".to_owned()));
            }
            let b = self.buf[self.pos];
            self.pos += 1;
            result |= ((b & 0x7F) as u64) << shift;
            if (b & 0x80) == 0 {
                return Ok(result);
            }
            shift += 7;
        }
        Err(UrduError::Onnx("malformed protobuf varint (>10 bytes)".to_owned()))
    }

    fn read_bytes(&mut self, len: usize) -> Result<&'a [u8]> {
        let end = self.pos.checked_add(len).ok_or_else(|| UrduError::Onnx("protobuf length overflow".to_owned()))?;
        if end > self.buf.len() {
            return Err(UrduError::Onnx("truncated protobuf length-delimited field".to_owned()));
        }
        let slice = &self.buf[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn read_len_delimited(&mut self) -> Result<&'a [u8]> {
        let len_u64 = self.read_varint()?;
        let len = usize::try_from(len_u64).map_err(|_| UrduError::Onnx("field length overflow".to_owned()))?;
        self.read_bytes(len)
    }

    fn read_fixed32(&mut self) -> Result<[u8; 4]> {
        let b = self.read_bytes(4)?;
        Ok([b[0], b[1], b[2], b[3]])
    }

    fn read_fixed64(&mut self) -> Result<[u8; 8]> {
        let b = self.read_bytes(8)?;
        Ok([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
    }

    fn skip_field(&mut self, wire_type: u64) -> Result<()> {
        match wire_type {
            0 => {
                let _ = self.read_varint()?;
                Ok(())
            }
            1 => {
                let _ = self.read_bytes(8)?;
                Ok(())
            }
            2 => {
                let _ = self.read_len_delimited()?;
                Ok(())
            }
            5 => {
                let _ = self.read_bytes(4)?;
                Ok(())
            }
            other => Err(UrduError::Onnx(format!("unsupported protobuf wire type {other}"))),
        }
    }
}

fn check_depth(depth: usize) -> Result<()> {
    if depth > MAX_PROTO_DEPTH {
        return Err(UrduError::Onnx("protobuf nesting depth exceeded".to_owned()));
    }
    Ok(())
}

fn parse_model_proto(buf: &[u8], depth: usize) -> Result<OnnxModel> {
    check_depth(depth)?;
    let mut r = WireReader::new(buf);
    let mut ir_version = 0u64;
    let mut metadata_props = HashMap::new();
    let mut graph: Option<OnnxGraph> = None;

    while !r.is_eof() {
        let tag = r.read_varint()?;
        let field_num = tag >> 3;
        let wire_type = tag & 7;
        match (field_num, wire_type) {
            (1, 0) => ir_version = r.read_varint()?,
            (7, 2) => {
                let slice = r.read_len_delimited()?;
                graph = Some(parse_graph_proto(slice, depth + 1)?);
            }
            (14, 2) => {
                let slice = r.read_len_delimited()?;
                let (k, v) = parse_string_entry(slice)?;
                metadata_props.insert(k, v);
            }
            _ => r.skip_field(wire_type)?,
        }
    }

    let graph = graph.ok_or_else(|| UrduError::Onnx("ModelProto missing GraphProto".to_owned()))?;
    Ok(OnnxModel { ir_version, metadata_props, graph })
}

fn parse_string_entry(buf: &[u8]) -> Result<(String, String)> {
    let mut r = WireReader::new(buf);
    let mut key = String::new();
    let mut value = String::new();
    while !r.is_eof() {
        let tag = r.read_varint()?;
        match (tag >> 3, tag & 7) {
            (1, 2) => key = String::from_utf8_lossy(r.read_len_delimited()?).into_owned(),
            (2, 2) => value = String::from_utf8_lossy(r.read_len_delimited()?).into_owned(),
            (_, wt) => r.skip_field(wt)?,
        }
    }
    Ok((key, value))
}

fn parse_value_info_name(buf: &[u8]) -> Result<String> {
    let mut r = WireReader::new(buf);
    let mut name = String::new();
    while !r.is_eof() {
        let tag = r.read_varint()?;
        match (tag >> 3, tag & 7) {
            (1, 2) => name = String::from_utf8_lossy(r.read_len_delimited()?).into_owned(),
            (_, wt) => r.skip_field(wt)?,
        }
    }
    Ok(name)
}

fn parse_graph_proto(buf: &[u8], depth: usize) -> Result<OnnxGraph> {
    check_depth(depth)?;
    let mut r = WireReader::new(buf);
    let mut name = String::new();
    let mut inputs = Vec::new();
    let mut outputs = Vec::new();
    let mut nodes = Vec::new();
    let mut initializers = HashMap::new();

    while !r.is_eof() {
        let tag = r.read_varint()?;
        match (tag >> 3, tag & 7) {
            (1, 2) => {
                let slice = r.read_len_delimited()?;
                nodes.push(parse_node_proto(slice, depth + 1)?);
            }
            (2, 2) => name = String::from_utf8_lossy(r.read_len_delimited()?).into_owned(),
            (5, 2) => {
                let slice = r.read_len_delimited()?;
                let tensor = parse_tensor_proto(slice, depth + 1)?;
                initializers.insert(tensor.name.clone(), tensor);
            }
            (11, 2) => inputs.push(parse_value_info_name(r.read_len_delimited()?)?),
            (12, 2) => outputs.push(parse_value_info_name(r.read_len_delimited()?)?),
            (_, wt) => r.skip_field(wt)?,
        }
    }

    Ok(OnnxGraph { name, inputs, outputs, nodes, initializers })
}

fn parse_node_proto(buf: &[u8], depth: usize) -> Result<OnnxNode> {
    check_depth(depth)?;
    let mut r = WireReader::new(buf);
    let mut inputs = Vec::new();
    let mut outputs = Vec::new();
    let mut name = String::new();
    let mut op_type = String::new();
    let mut attrs = HashMap::new();

    while !r.is_eof() {
        let tag = r.read_varint()?;
        match (tag >> 3, tag & 7) {
            (1, 2) => inputs.push(String::from_utf8_lossy(r.read_len_delimited()?).into_owned()),
            (2, 2) => outputs.push(String::from_utf8_lossy(r.read_len_delimited()?).into_owned()),
            (3, 2) => name = String::from_utf8_lossy(r.read_len_delimited()?).into_owned(),
            (4, 2) => op_type = String::from_utf8_lossy(r.read_len_delimited()?).into_owned(),
            (5, 2) => {
                let slice = r.read_len_delimited()?;
                if let Some((aname, aval)) = parse_attribute_proto(slice, depth + 1)? {
                    attrs.insert(aname, aval);
                }
            }
            (_, wt) => r.skip_field(wt)?,
        }
    }

    Ok(OnnxNode { name, op_type, inputs, outputs, attrs })
}

fn parse_attribute_proto(buf: &[u8], depth: usize) -> Result<Option<(String, OnnxAttrValue)>> {
    check_depth(depth)?;
    let mut r = WireReader::new(buf);
    let mut name = String::new();
    let mut attr_type = 0u64;
    let mut f_val = None;
    let mut i_val = None;
    let mut s_val = None;
    let mut t_val = None;
    let mut floats = Vec::new();
    let mut ints = Vec::new();
    let mut strings = Vec::new();

    while !r.is_eof() {
        let tag = r.read_varint()?;
        match (tag >> 3, tag & 7) {
            (1, 2) => name = String::from_utf8_lossy(r.read_len_delimited()?).into_owned(),
            (2, 5) => f_val = Some(f32::from_le_bytes(r.read_fixed32()?)),
            (3, 0) => i_val = Some(r.read_varint()? as i64),
            (4, 2) => s_val = Some(String::from_utf8_lossy(r.read_len_delimited()?).into_owned()),
            (5, 2) => t_val = Some(parse_tensor_proto(r.read_len_delimited()?, depth + 1)?),
            (7, 5) => floats.push(f32::from_le_bytes(r.read_fixed32()?)),
            (7, 2) => {
                let packed = r.read_len_delimited()?;
                if !packed.len().is_multiple_of(4) {
                    return Err(UrduError::Onnx("misaligned packed float attribute".to_owned()));
                }
                for c in packed.chunks_exact(4) {
                    floats.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
                }
            }
            (8, 0) => ints.push(r.read_varint()? as i64),
            (8, 2) => {
                let packed = r.read_len_delimited()?;
                let mut pr = WireReader::new(packed);
                while !pr.is_eof() {
                    ints.push(pr.read_varint()? as i64);
                }
            }
            (9, 2) => strings.push(String::from_utf8_lossy(r.read_len_delimited()?).into_owned()),
            (20, 0) => attr_type = r.read_varint()?,
            (_, wt) => r.skip_field(wt)?,
        }
    }

    let val = match attr_type {
        1 => Some(OnnxAttrValue::Float(f_val.unwrap_or(0.0))),
        2 => Some(OnnxAttrValue::Int(i_val.unwrap_or(0))),
        3 => Some(OnnxAttrValue::String(s_val.unwrap_or_default())),
        4 => t_val.map(OnnxAttrValue::Tensor),
        6 => Some(OnnxAttrValue::Floats(floats)),
        7 => Some(OnnxAttrValue::Ints(ints)),
        8 => Some(OnnxAttrValue::Strings(strings)),
        0 => {
            if let Some(v) = f_val {
                Some(OnnxAttrValue::Float(v))
            } else if let Some(v) = i_val {
                Some(OnnxAttrValue::Int(v))
            } else if let Some(v) = s_val {
                Some(OnnxAttrValue::String(v))
            } else if let Some(v) = t_val {
                Some(OnnxAttrValue::Tensor(v))
            } else if !floats.is_empty() {
                Some(OnnxAttrValue::Floats(floats))
            } else if !ints.is_empty() {
                Some(OnnxAttrValue::Ints(ints))
            } else if !strings.is_empty() {
                Some(OnnxAttrValue::Strings(strings))
            } else {
                None
            }
        }
        _ => None,
    };
    Ok(val.map(|v| (name, v)))
}

fn parse_tensor_proto(buf: &[u8], depth: usize) -> Result<OnnxTensor> {
    check_depth(depth)?;
    let mut r = WireReader::new(buf);
    let mut dims = Vec::new();
    let mut data_type_raw = 0u64;
    let mut name = String::new();
    let mut raw_data = Vec::new();
    let mut float_data = Vec::new();
    let mut int32_data = Vec::new();
    let mut int64_data = Vec::new();
    let mut double_data = Vec::new();
    let mut uint64_data = Vec::new();
    let mut data_location = 0u64;

    while !r.is_eof() {
        let tag = r.read_varint()?;
        match (tag >> 3, tag & 7) {
            (1, 0) => dims.push(parse_dim(r.read_varint()?)?),
            (1, 2) => {
                let packed = r.read_len_delimited()?;
                let mut pr = WireReader::new(packed);
                while !pr.is_eof() {
                    dims.push(parse_dim(pr.read_varint()?)?);
                }
            }
            (2, 0) => data_type_raw = r.read_varint()?,
            (4, 5) => float_data.push(f32::from_le_bytes(r.read_fixed32()?)),
            (4, 2) => {
                let packed = r.read_len_delimited()?;
                if !packed.len().is_multiple_of(4) {
                    return Err(UrduError::Onnx("misaligned packed float_data".to_owned()));
                }
                for c in packed.chunks_exact(4) {
                    float_data.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
                }
            }
            (5, 0) => int32_data.push(r.read_varint()? as i32),
            (5, 2) => {
                let packed = r.read_len_delimited()?;
                let mut pr = WireReader::new(packed);
                while !pr.is_eof() {
                    int32_data.push(pr.read_varint()? as i32);
                }
            }
            (7, 0) => int64_data.push(r.read_varint()? as i64),
            (7, 2) => {
                let packed = r.read_len_delimited()?;
                let mut pr = WireReader::new(packed);
                while !pr.is_eof() {
                    int64_data.push(pr.read_varint()? as i64);
                }
            }
            (8, 2) => name = String::from_utf8_lossy(r.read_len_delimited()?).into_owned(),
            (9, 2) => raw_data = r.read_len_delimited()?.to_vec(),
            (10, 1) => double_data.push(f64::from_le_bytes(r.read_fixed64()?)),
            (10, 2) => {
                let packed = r.read_len_delimited()?;
                if !packed.len().is_multiple_of(8) {
                    return Err(UrduError::Onnx("misaligned packed double_data".to_owned()));
                }
                for c in packed.chunks_exact(8) {
                    double_data.push(f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]));
                }
            }
            (11, 0) => uint64_data.push(r.read_varint()?),
            (11, 2) => {
                let packed = r.read_len_delimited()?;
                let mut pr = WireReader::new(packed);
                while !pr.is_eof() {
                    uint64_data.push(pr.read_varint()?);
                }
            }
            (14, 0) => data_location = r.read_varint()?,
            (_, wt) => r.skip_field(wt)?,
        }
    }

    if data_location == 1 {
        return Err(UrduError::Onnx(format!("tensor '{name}' uses unsupported EXTERNAL data_location")));
    }

    let data_type = OnnxDataType::from_raw(data_type_raw)?;
    let tensor =
        OnnxTensor { name, dims, data_type, raw_data, float_data, int32_data, int64_data, double_data, uint64_data };
    let _ = tensor.num_elements()?;
    Ok(tensor)
}

fn parse_dim(raw: u64) -> Result<usize> {
    let signed = raw as i64;
    if signed < 0 {
        return Err(UrduError::Onnx(format!("negative tensor dimension {signed}")));
    }
    usize::try_from(signed).map_err(|_| UrduError::Onnx("tensor dimension overflow".to_owned()))
}

#[cfg(test)]
pub(crate) mod test_encoder {
    use super::OnnxDataType;

    pub fn push_varint(buf: &mut Vec<u8>, mut val: u64) {
        loop {
            let byte = (val & 0x7F) as u8;
            val >>= 7;
            if val == 0 {
                buf.push(byte);
                break;
            }
            buf.push(byte | 0x80);
        }
    }

    pub fn push_tag(buf: &mut Vec<u8>, field_num: u64, wire_type: u64) {
        push_varint(buf, (field_num << 3) | wire_type);
    }

    pub fn push_bytes(buf: &mut Vec<u8>, field_num: u64, data: &[u8]) {
        push_tag(buf, field_num, 2);
        push_varint(buf, data.len() as u64);
        buf.extend_from_slice(data);
    }

    pub fn encode_tensor_f32(name: &str, dims: &[usize], values: &[f32]) -> Vec<u8> {
        let mut out = Vec::new();
        for &d in dims {
            push_tag(&mut out, 1, 0);
            push_varint(&mut out, d as u64);
        }
        push_tag(&mut out, 2, 0);
        push_varint(&mut out, OnnxDataType::Float as u64);
        push_bytes(&mut out, 8, name.as_bytes());
        let raw: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        push_bytes(&mut out, 9, &raw);
        out
    }

    pub fn encode_attr_int(name: &str, val: i64) -> Vec<u8> {
        let mut out = Vec::new();
        push_bytes(&mut out, 1, name.as_bytes());
        push_tag(&mut out, 3, 0);
        push_varint(&mut out, val as u64);
        push_tag(&mut out, 20, 0);
        push_varint(&mut out, 2);
        out
    }

    pub fn encode_attr_str(name: &str, val: &str) -> Vec<u8> {
        let mut out = Vec::new();
        push_bytes(&mut out, 1, name.as_bytes());
        push_bytes(&mut out, 4, val.as_bytes());
        push_tag(&mut out, 20, 0);
        push_varint(&mut out, 3);
        out
    }

    pub fn encode_node(op_type: &str, inputs: &[&str], outputs: &[&str], attrs: &[Vec<u8>]) -> Vec<u8> {
        let mut out = Vec::new();
        for &inp in inputs {
            push_bytes(&mut out, 1, inp.as_bytes());
        }
        for &o in outputs {
            push_bytes(&mut out, 2, o.as_bytes());
        }
        push_bytes(&mut out, 4, op_type.as_bytes());
        for attr in attrs {
            push_bytes(&mut out, 5, attr);
        }
        out
    }

    pub fn encode_model(metadata: &[(&str, &str)], nodes: &[Vec<u8>], initializers: &[Vec<u8>]) -> Vec<u8> {
        let mut graph = Vec::new();
        for node in nodes {
            push_bytes(&mut graph, 1, node);
        }
        for init in initializers {
            push_bytes(&mut graph, 5, init);
        }

        let mut model = Vec::new();
        push_tag(&mut model, 1, 0);
        push_varint(&mut model, 7);
        push_bytes(&mut model, 7, &graph);
        for &(k, v) in metadata {
            let mut entry = Vec::new();
            push_bytes(&mut entry, 1, k.as_bytes());
            push_bytes(&mut entry, 2, v.as_bytes());
            push_bytes(&mut model, 14, &entry);
        }
        model
    }
}

#[cfg(test)]
mod tests {
    use super::test_encoder::*;
    use super::*;

    #[test]
    fn parses_synthetic_onnx_model_and_dequantizes_weights() {
        let t = encode_tensor_f32("w", &[2, 3], &[1.0, -2.0, 3.5, 4.0, 0.0, -1.5]);
        let node = encode_node("Conv", &["x", "w"], &["y"], &[encode_attr_int("group", 1)]);
        let bytes = encode_model(&[("PERIOD", "2"), ("CAP", "2")], &[node], &[t]);

        let model = OnnxModel::from_bytes(&bytes).unwrap();
        assert_eq!(model.ir_version, 7);
        assert_eq!(model.metadata_props.get("PERIOD").map(String::as_str), Some("2"));
        assert_eq!(model.graph.nodes.len(), 1);
        assert_eq!(model.graph.nodes[0].attr_int("group"), Some(1));
        let w = model.graph.initializers.get("w").unwrap();
        assert_eq!(w.dims, vec![2, 3]);
        assert_eq!(w.to_f32().unwrap(), vec![1.0, -2.0, 3.5, 4.0, 0.0, -1.5]);
    }

    #[test]
    fn rejects_truncated_and_oversized_onnx_buffers() {
        assert!(OnnxModel::from_bytes(&[]).is_err());
        // Truncated varint (MSB set with no continuation byte)
        assert!(OnnxModel::from_bytes(&[0x80]).is_err());
        // Field claiming 1 GiB payload inside 6-byte buffer
        assert!(OnnxModel::from_bytes(&[0x3A, 0x80, 0x80, 0x80, 0x80, 0x04]).is_err());
        // Negative dimension inside TensorProto
        let mut bad_tensor = Vec::new();
        push_tag(&mut bad_tensor, 1, 0);
        push_varint(&mut bad_tensor, (-5i64) as u64);
        push_tag(&mut bad_tensor, 2, 0);
        push_varint(&mut bad_tensor, 1);
        let bad_model = encode_model(&[], &[], &[bad_tensor]);
        assert!(OnnxModel::from_bytes(&bad_model).is_err());
    }

    #[test]
    fn preserves_proto3_default_scalar_attributes() {
        let mut attr_f = Vec::new();
        push_bytes(&mut attr_f, 1, b"alpha");
        push_tag(&mut attr_f, 20, 0);
        push_varint(&mut attr_f, 1);

        let mut attr_i = Vec::new();
        push_bytes(&mut attr_i, 1, b"axis");
        push_tag(&mut attr_i, 20, 0);
        push_varint(&mut attr_i, 2);

        let mut attr_s = Vec::new();
        push_bytes(&mut attr_s, 1, b"mode");
        push_tag(&mut attr_s, 20, 0);
        push_varint(&mut attr_s, 3);

        let node = encode_node("Op", &[], &[], &[attr_f, attr_i, attr_s]);
        let model = OnnxModel::from_bytes(&encode_model(&[], &[node], &[])).unwrap();
        let attrs = &model.graph.nodes[0].attrs;
        assert!(matches!(attrs.get("alpha"), Some(OnnxAttrValue::Float(v)) if *v == 0.0));
        assert_eq!(model.graph.nodes[0].attr_int("axis"), Some(0));
        assert_eq!(model.graph.nodes[0].attr_str("mode"), Some(""));
    }

    #[test]
    fn decodes_fp16_bf16_in_int32_data_and_double_uint64_and_rejects_external() {
        // Float16 bits in int32_data: 1.5 (0x3E00), -2.0 (0xC000)
        let mut fp16_t = Vec::new();
        push_tag(&mut fp16_t, 1, 0);
        push_varint(&mut fp16_t, 2);
        push_tag(&mut fp16_t, 2, 0);
        push_varint(&mut fp16_t, OnnxDataType::Float16 as u64);
        push_tag(&mut fp16_t, 5, 0);
        push_varint(&mut fp16_t, 0x3E00);
        push_tag(&mut fp16_t, 5, 0);
        push_varint(&mut fp16_t, 0xC000);
        push_bytes(&mut fp16_t, 8, b"fp16_i32");

        // Bfloat16 bits in int32_data: 1.5 (0x3FC0), -2.0 (0xC000)
        let mut bf16_t = Vec::new();
        push_tag(&mut bf16_t, 1, 0);
        push_varint(&mut bf16_t, 2);
        push_tag(&mut bf16_t, 2, 0);
        push_varint(&mut bf16_t, OnnxDataType::Bfloat16 as u64);
        push_tag(&mut bf16_t, 5, 0);
        push_varint(&mut bf16_t, 0x3FC0);
        push_tag(&mut bf16_t, 5, 0);
        push_varint(&mut bf16_t, 0xC000);
        push_bytes(&mut bf16_t, 8, b"bf16_i32");

        // double_data (field 10) and uint64_data (field 11)
        let mut dbl_t = Vec::new();
        push_tag(&mut dbl_t, 1, 0);
        push_varint(&mut dbl_t, 2);
        push_tag(&mut dbl_t, 2, 0);
        push_varint(&mut dbl_t, OnnxDataType::Double as u64);
        push_tag(&mut dbl_t, 10, 1);
        dbl_t.extend_from_slice(&2.5f64.to_le_bytes());
        push_tag(&mut dbl_t, 10, 1);
        dbl_t.extend_from_slice(&(-4.25f64).to_le_bytes());
        push_bytes(&mut dbl_t, 8, b"dbl");

        let mut u64_t = Vec::new();
        push_tag(&mut u64_t, 1, 0);
        push_varint(&mut u64_t, 2);
        push_tag(&mut u64_t, 2, 0);
        push_varint(&mut u64_t, OnnxDataType::Uint64 as u64);
        push_tag(&mut u64_t, 11, 0);
        push_varint(&mut u64_t, 7);
        push_tag(&mut u64_t, 11, 0);
        push_varint(&mut u64_t, 19);
        push_bytes(&mut u64_t, 8, b"u64");

        let model = OnnxModel::from_bytes(&encode_model(&[], &[], &[fp16_t, bf16_t, dbl_t, u64_t])).unwrap();
        assert_eq!(model.graph.initializers["fp16_i32"].to_f32().unwrap(), vec![1.5, -2.0]);
        assert_eq!(model.graph.initializers["bf16_i32"].to_f32().unwrap(), vec![1.5, -2.0]);
        assert_eq!(model.graph.initializers["dbl"].to_f32().unwrap(), vec![2.5, -4.25]);
        assert_eq!(model.graph.initializers["u64"].to_f32().unwrap(), vec![7.0, 19.0]);

        // Column-wise per-channel dequantization along axis 1 for [2, 3].
        let q_bytes = encode_tensor_f32("q", &[2, 3], &[10.0, 20.0, 30.0, 12.0, 22.0, 32.0]);
        let q_model = OnnxModel::from_bytes(&encode_model(&[], &[], &[q_bytes])).unwrap();
        let deq =
            q_model.graph.initializers["q"].dequantize_to_f32_axis(&[0.5, 1.0, 2.0], &[10.0, 20.0, 30.0], 1).unwrap();
        assert_eq!(deq, vec![0.0, 0.0, 0.0, 1.0, 2.0, 4.0]);

        // External data_location == 1 must fail explicitly.
        let mut ext_t = encode_tensor_f32("ext", &[1], &[1.0]);
        push_tag(&mut ext_t, 14, 0);
        push_varint(&mut ext_t, 1);
        assert!(OnnxModel::from_bytes(&encode_model(&[], &[], &[ext_t])).is_err());
    }
}
