//! Dynamic `openvino_c.dll` runtime FFI via `LoadLibraryExW` behind a testable trait.

use std::any::Any;
use std::collections::BTreeMap;
use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::os::windows::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::{Arc, Mutex};

use windows::Win32::Foundation::{FreeLibrary, HMODULE};
use windows::Win32::System::LibraryLoader::{
    GetProcAddress, LOAD_LIBRARY_SEARCH_DEFAULT_DIRS, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR, LoadLibraryExW,
};
use windows::core::{HSTRING, PCSTR};

use crate::{OpenVinoError, Result};

/// OpenVINO C API `ov_status_e` return codes.
#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OvStatus {
    Ok = 0,
    GeneralError = -1,
    NotImplemented = -2,
    NetworkNotLoaded = -3,
    ParameterMismatch = -4,
    NotFound = -5,
    OutOfBounds = -6,
    Unexpected = -7,
    RequestBusy = -8,
    ResultNotReady = -9,
    NotAllocated = -10,
    InferNotStarted = -11,
    NetworkNotRead = -12,
    InferCancelled = -13,
    InvalidCParam = -14,
    UnknownCError = -15,
    NotImplementCMethod = -16,
    UnknownException = -17,
}

/// OpenVINO C API `ov_element_type_e` values, matching `openvino/c/ov_common.h`.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ElementType {
    Dynamic = 0,
    Boolean = 1,
    Bf16 = 2,
    F16 = 3,
    F32 = 4,
    F64 = 5,
    I4 = 6,
    I8 = 7,
    I16 = 8,
    I32 = 9,
    I64 = 10,
    U1 = 11,
    U2 = 12,
    U3 = 13,
    U4 = 14,
    U6 = 15,
    U8 = 16,
    U16 = 17,
    U32 = 18,
    U64 = 19,
}

impl ElementType {
    /// Element type token used inside IR v11 `<data element_type="...">` and `destination_type`.
    pub fn ir_type_name(self) -> &'static str {
        match self {
            Self::Dynamic => "dynamic",
            Self::Boolean => "boolean",
            Self::Bf16 => "bf16",
            Self::F16 => "f16",
            Self::F32 => "f32",
            Self::F64 => "f64",
            Self::I4 => "i4",
            Self::I8 => "i8",
            Self::I16 => "i16",
            Self::I32 => "i32",
            Self::I64 => "i64",
            Self::U1 => "u1",
            Self::U2 => "u2",
            Self::U3 => "u3",
            Self::U4 => "u4",
            Self::U6 => "u6",
            Self::U8 => "u8",
            Self::U16 => "u16",
            Self::U32 => "u32",
            Self::U64 => "u64",
        }
    }

    /// Precision attribute token used inside IR v11 `<port precision="...">`.
    pub fn ir_precision(self) -> &'static str {
        match self {
            Self::Dynamic => "UNSPECIFIED",
            Self::Boolean => "BOOL",
            Self::Bf16 => "BF16",
            Self::F16 => "FP16",
            Self::F32 => "FP32",
            Self::F64 => "FP64",
            Self::I4 => "I4",
            Self::I8 => "I8",
            Self::I16 => "I16",
            Self::I32 => "I32",
            Self::I64 => "I64",
            Self::U1 => "U1",
            Self::U2 => "U2",
            Self::U3 => "U3",
            Self::U4 => "U4",
            Self::U6 => "U6",
            Self::U8 => "U8",
            Self::U16 => "U16",
            Self::U32 => "U32",
            Self::U64 => "U64",
        }
    }

    pub fn byte_size(self) -> usize {
        self.checked_byte_size().unwrap_or(1)
    }

    pub fn checked_byte_size(self) -> Option<usize> {
        match self {
            Self::Boolean | Self::I8 | Self::U8 => Some(1),
            Self::Bf16 | Self::F16 | Self::I16 | Self::U16 => Some(2),
            Self::F32 | Self::I32 | Self::U32 => Some(4),
            Self::F64 | Self::I64 | Self::U64 => Some(8),
            Self::Dynamic | Self::I4 | Self::U1 | Self::U2 | Self::U3 | Self::U4 | Self::U6 => None,
        }
    }

    fn from_raw(raw: u32) -> Result<Self> {
        match raw {
            0 => Ok(Self::Dynamic),
            1 => Ok(Self::Boolean),
            2 => Ok(Self::Bf16),
            3 => Ok(Self::F16),
            4 => Ok(Self::F32),
            5 => Ok(Self::F64),
            6 => Ok(Self::I4),
            7 => Ok(Self::I8),
            8 => Ok(Self::I16),
            9 => Ok(Self::I32),
            10 => Ok(Self::I64),
            16 => Ok(Self::U8),
            17 => Ok(Self::U16),
            18 => Ok(Self::U32),
            19 => Ok(Self::U64),
            _ => Err(OpenVinoError::runtime(format!("Unsupported OpenVINO element type code {raw}"))),
        }
    }
}

/// Typed compile or device property value.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum PropertyValue {
    Str(String),
    Int(i64),
}

impl PropertyValue {
    pub fn as_property_string(&self) -> String {
        match self {
            Self::Str(s) => s.clone(),
            Self::Int(n) => n.to_string(),
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s.as_str()),
            Self::Int(_) => None,
        }
    }

    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Self::Int(n) => Some(*n),
            Self::Str(s) => s.parse().ok(),
        }
    }
}

impl From<&str> for PropertyValue {
    fn from(s: &str) -> Self {
        Self::Str(s.to_owned())
    }
}

impl From<String> for PropertyValue {
    fn from(s: String) -> Self {
        Self::Str(s)
    }
}

impl From<i64> for PropertyValue {
    fn from(n: i64) -> Self {
        Self::Int(n)
    }
}

impl From<usize> for PropertyValue {
    fn from(n: usize) -> Self {
        Self::Int(n as i64)
    }
}

/// Owned tensor buffer transferred across the `OpenVinoRuntime` boundary.
#[derive(Clone, Debug, PartialEq)]
pub struct TensorData {
    pub shape: Vec<usize>,
    pub element_type: ElementType,
    pub bytes: Vec<u8>,
}

impl TensorData {
    pub fn zeros(element_type: ElementType, shape: Vec<usize>) -> Self {
        let count: usize = shape.iter().copied().product();
        Self { shape, element_type, bytes: vec![0_u8; count * element_type.byte_size()] }
    }

    pub fn from_f32(shape: Vec<usize>, values: &[f32]) -> Self {
        let mut bytes = Vec::with_capacity(values.len() * 4);
        for &v in values {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        Self { shape, element_type: ElementType::F32, bytes }
    }

    pub fn from_i32(shape: Vec<usize>, values: &[i32]) -> Self {
        let mut bytes = Vec::with_capacity(values.len() * 4);
        for &v in values {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        Self { shape, element_type: ElementType::I32, bytes }
    }

    pub fn from_i64(shape: Vec<usize>, values: &[i64]) -> Self {
        let mut bytes = Vec::with_capacity(values.len() * 8);
        for &v in values {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        Self { shape, element_type: ElementType::I64, bytes }
    }

    pub fn to_f32(&self) -> Result<Vec<f32>> {
        if self.element_type != ElementType::F32 || !self.bytes.len().is_multiple_of(4) {
            return Err(OpenVinoError::runtime(format!("Expected F32 tensor, got {:?}", self.element_type)));
        }
        Ok(self.bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
    }

    pub fn to_i32(&self) -> Result<Vec<i32>> {
        if self.element_type != ElementType::I32 || !self.bytes.len().is_multiple_of(4) {
            return Err(OpenVinoError::runtime(format!("Expected I32 tensor, got {:?}", self.element_type)));
        }
        Ok(self.bytes.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
    }

    pub fn to_i64(&self) -> Result<Vec<i64>> {
        if self.element_type != ElementType::I64 || !self.bytes.len().is_multiple_of(8) {
            return Err(OpenVinoError::runtime(format!("Expected I64 tensor, got {:?}", self.element_type)));
        }
        Ok(self.bytes.chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap())).collect())
    }

    /// Validates that `bytes.len()` matches the exact checked byte size of `shape * element_type`.
    pub fn validate_byte_len(&self) -> Result<usize> {
        let elem_bytes = self.element_type.checked_byte_size().ok_or_else(|| {
            OpenVinoError::runtime(format!("Unsupported host tensor element type {:?}", self.element_type))
        })?;
        let expected = self
            .shape
            .iter()
            .try_fold(elem_bytes, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| OpenVinoError::runtime(format!("Tensor shape {:?} byte size overflows", self.shape)))?;
        if self.bytes.len() != expected {
            return Err(OpenVinoError::runtime(format!(
                "Tensor byte length mismatch for shape {:?} ({:?}): expected {expected} bytes, got {}",
                self.shape,
                self.element_type,
                self.bytes.len()
            )));
        }
        Ok(expected)
    }
}

/// Device- or host-resident tensor handle that can be shared across inference requests.
pub trait OvTensor: Send + Sync {
    fn shape(&self) -> Vec<usize>;
    fn element_type(&self) -> ElementType;
    fn read_bytes(&self) -> Result<Vec<u8>>;
    fn write_bytes(&mut self, bytes: &[u8]) -> Result<()>;
    fn raw_ptr(&self) -> Option<*mut c_void> {
        None
    }
    fn as_any(&self) -> &dyn Any;
}

/// Parsed IR model ready for optional reshaping and compilation.
pub trait OvModel: Send + Sync {
    fn friendly_name(&self) -> String;
    fn clone_model(&self) -> Result<Box<dyn OvModel>>;
    fn reshape(&mut self, shapes: &BTreeMap<String, Vec<i64>>) -> Result<()>;
    fn as_any(&self) -> &dyn Any;
}

/// Device-compiled OpenVINO model.
pub trait OvCompiledModel: Send + Sync {
    fn get_property(&self, key: &str) -> Result<String>;
    fn output_names(&self) -> Result<Vec<String>>;
    fn input_shape(&self, name: &str) -> Result<Vec<usize>>;
    fn create_infer_request(&self) -> Result<Box<dyn OvInferRequest>>;
}

/// Single inference request supporting synchronous, asynchronous, and stateful execution.
pub trait OvInferRequest: Send {
    fn set_tensor(&mut self, name: &str, data: &TensorData) -> Result<()>;
    fn set_input_tensor_by_index(&mut self, idx: usize, data: &TensorData) -> Result<()>;
    fn set_shared_tensor(&mut self, name: &str, tensor: Arc<Mutex<Box<dyn OvTensor>>>) -> Result<()>;
    fn set_shared_output_tensor(&mut self, idx: usize, tensor: Arc<Mutex<Box<dyn OvTensor>>>) -> Result<()>;
    fn get_tensor(&self, name: &str) -> Result<TensorData>;
    fn get_output_tensor_by_index(&self, idx: usize) -> Result<TensorData>;
    fn infer(&mut self) -> Result<()>;
    fn start_async(&mut self) -> Result<()>;
    fn wait(&mut self) -> Result<()>;
    fn reset_state(&mut self) -> Result<()>;
}

/// Runtime abstraction implemented by `DynamicOpenVinoRuntime` (`openvino_c.dll`) and in-process fakes.
pub trait OpenVinoRuntime: Send + Sync {
    fn available_devices(&self) -> Result<Vec<String>>;
    fn get_device_property(&self, device: &str, key: &str) -> Result<String>;
    fn set_device_property(&self, device: &str, properties: &BTreeMap<String, PropertyValue>) -> Result<()>;
    fn read_model(&self, xml_path: &Path) -> Result<Box<dyn OvModel>>;
    fn read_model_from_memory(&self, xml: &str, weights: &[u8]) -> Result<Box<dyn OvModel>>;
    fn compile_model(
        &self,
        model: &dyn OvModel,
        device: &str,
        config: &BTreeMap<String, PropertyValue>,
    ) -> Result<Arc<dyn OvCompiledModel>>;
    fn compile_model_from_file(
        &self,
        xml_path: &Path,
        device: &str,
        config: &BTreeMap<String, PropertyValue>,
    ) -> Result<Arc<dyn OvCompiledModel>>;
    fn create_host_tensor(
        &self,
        device: &str,
        element_type: ElementType,
        shape: &[usize],
    ) -> Result<Arc<Mutex<Box<dyn OvTensor>>>>;
}

/// Telemetry property keys that must never be forwarded to OpenVINO.
const BLOCKED_TELEMETRY_KEYS: &[&str] = &["TELEMETRY", "ENABLE_TELEMETRY", "OPENVINO_TELEMETRY"];

/// Strips any telemetry properties so runtime configuration enforces zero telemetry.
pub fn sanitized_properties(config: &BTreeMap<String, PropertyValue>) -> BTreeMap<String, PropertyValue> {
    config
        .iter()
        .filter(|(k, _)| {
            let upper = k.to_ascii_uppercase();
            !BLOCKED_TELEMETRY_KEYS.iter().any(|blocked| upper.contains(blocked))
        })
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect()
}

#[repr(C)]
struct OvCoreOpaque {
    _private: [u8; 0],
}

#[repr(C)]
struct OvModelOpaque {
    _private: [u8; 0],
}

#[repr(C)]
struct OvCompiledModelOpaque {
    _private: [u8; 0],
}

#[repr(C)]
struct OvInferRequestOpaque {
    _private: [u8; 0],
}

#[repr(C)]
struct OvTensorOpaque {
    _private: [u8; 0],
}

#[repr(C)]
struct OvRemoteContextOpaque {
    _private: [u8; 0],
}

#[repr(C)]
struct OvOutputConstPortOpaque {
    _private: [u8; 0],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct OvShapeC {
    rank: i64,
    dims: *mut i64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct OvDimensionC {
    min: i64,
    max: i64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct OvPartialShapeC {
    rank: OvDimensionC,
    dims: *mut OvDimensionC,
}

#[repr(C)]
struct OvAvailableDevicesC {
    devices: *mut *mut c_char,
    size: usize,
}

#[repr(C)]
struct OvPropertyC {
    key: *const c_char,
    value: *const c_void,
}

type FnCoreCreate = unsafe extern "C" fn(*mut *mut OvCoreOpaque) -> c_int;
type FnCoreFree = unsafe extern "C" fn(*mut OvCoreOpaque);
type FnCoreGetAvailableDevices = unsafe extern "C" fn(*const OvCoreOpaque, *mut OvAvailableDevicesC) -> c_int;
type FnAvailableDevicesFree = unsafe extern "C" fn(*mut OvAvailableDevicesC);
type FnCoreGetProperty =
    unsafe extern "C" fn(*const OvCoreOpaque, *const c_char, *const c_char, *mut *mut c_char) -> c_int;
type FnCoreSetProperties = unsafe extern "C" fn(*const OvCoreOpaque, *const c_char, usize, *const OvPropertyC) -> c_int;
type FnCoreSetPropertyVar = unsafe extern "C" fn(*const OvCoreOpaque, *const c_char, ...) -> c_int;
type FnCoreReadModel =
    unsafe extern "C" fn(*const OvCoreOpaque, *const c_char, *const c_char, *mut *mut OvModelOpaque) -> c_int;
type FnCoreReadModelUnicode =
    unsafe extern "C" fn(*const OvCoreOpaque, *const u16, *const u16, *mut *mut OvModelOpaque) -> c_int;
type FnCoreReadModelFromMemory = unsafe extern "C" fn(
    *const OvCoreOpaque,
    *const c_char,
    usize,
    *const OvTensorOpaque,
    *mut *mut OvModelOpaque,
) -> c_int;
type FnCoreCompileModelProps = unsafe extern "C" fn(
    *const OvCoreOpaque,
    *const OvModelOpaque,
    *const c_char,
    usize,
    *const OvPropertyC,
    *mut *mut OvCompiledModelOpaque,
) -> c_int;
type FnCoreCompileModelVar = unsafe extern "C" fn(
    *const OvCoreOpaque,
    *const OvModelOpaque,
    *const c_char,
    usize,
    *mut *mut OvCompiledModelOpaque,
    ...
) -> c_int;
type FnCoreCompileModelFromFileProps = unsafe extern "C" fn(
    *const OvCoreOpaque,
    *const c_char,
    *const c_char,
    usize,
    *const OvPropertyC,
    *mut *mut OvCompiledModelOpaque,
) -> c_int;
type FnCoreCompileModelFromFileVar = unsafe extern "C" fn(
    *const OvCoreOpaque,
    *const c_char,
    *const c_char,
    usize,
    *mut *mut OvCompiledModelOpaque,
    ...
) -> c_int;
type FnCoreCompileModelFromFileUnicodeProps = unsafe extern "C" fn(
    *const OvCoreOpaque,
    *const u16,
    *const c_char,
    usize,
    *const OvPropertyC,
    *mut *mut OvCompiledModelOpaque,
) -> c_int;
type FnCoreCompileModelFromFileUnicodeVar = unsafe extern "C" fn(
    *const OvCoreOpaque,
    *const u16,
    *const c_char,
    usize,
    *mut *mut OvCompiledModelOpaque,
    ...
) -> c_int;
type FnCoreGetDefaultContext =
    unsafe extern "C" fn(*const OvCoreOpaque, *const c_char, *mut *mut OvRemoteContextOpaque) -> c_int;
type FnRemoteContextCreateHostTensor =
    unsafe extern "C" fn(*const OvRemoteContextOpaque, u32, OvShapeC, *mut *mut OvTensorOpaque) -> c_int;
type FnRemoteContextFree = unsafe extern "C" fn(*mut OvRemoteContextOpaque);

type FnModelFree = unsafe extern "C" fn(*mut OvModelOpaque);
type FnModelReshape =
    unsafe extern "C" fn(*const OvModelOpaque, *const *const c_char, *const OvPartialShapeC, usize) -> c_int;
type FnModelGetFriendlyName = unsafe extern "C" fn(*const OvModelOpaque, *mut *mut c_char) -> c_int;
type FnPartialShapeCreate = unsafe extern "C" fn(i64, *const OvDimensionC, *mut OvPartialShapeC) -> c_int;
type FnPartialShapeFree = unsafe extern "C" fn(*mut OvPartialShapeC);

type FnCompiledModelFree = unsafe extern "C" fn(*mut OvCompiledModelOpaque);
type FnCompiledModelCreateInferRequest =
    unsafe extern "C" fn(*const OvCompiledModelOpaque, *mut *mut OvInferRequestOpaque) -> c_int;
type FnCompiledModelGetProperty =
    unsafe extern "C" fn(*const OvCompiledModelOpaque, *const c_char, *mut *mut c_char) -> c_int;
type FnCompiledModelOutputsSize = unsafe extern "C" fn(*const OvCompiledModelOpaque, *mut usize) -> c_int;
type FnCompiledModelOutputByIndex =
    unsafe extern "C" fn(*const OvCompiledModelOpaque, usize, *mut *mut OvOutputConstPortOpaque) -> c_int;
type FnCompiledModelInputByName =
    unsafe extern "C" fn(*const OvCompiledModelOpaque, *const c_char, *mut *mut OvOutputConstPortOpaque) -> c_int;
type FnPortGetAnyName = unsafe extern "C" fn(*const OvOutputConstPortOpaque, *mut *mut c_char) -> c_int;
type FnConstPortGetShape = unsafe extern "C" fn(*const OvOutputConstPortOpaque, *mut OvShapeC) -> c_int;
type FnOutputConstPortFree = unsafe extern "C" fn(*mut OvOutputConstPortOpaque);

type FnInferRequestFree = unsafe extern "C" fn(*mut OvInferRequestOpaque);
type FnInferRequestInfer = unsafe extern "C" fn(*mut OvInferRequestOpaque) -> c_int;
type FnInferRequestStartAsync = unsafe extern "C" fn(*mut OvInferRequestOpaque) -> c_int;
type FnInferRequestWait = unsafe extern "C" fn(*mut OvInferRequestOpaque) -> c_int;
type FnInferRequestGetTensor =
    unsafe extern "C" fn(*const OvInferRequestOpaque, *const c_char, *mut *mut OvTensorOpaque) -> c_int;
type FnInferRequestSetTensor =
    unsafe extern "C" fn(*mut OvInferRequestOpaque, *const c_char, *const OvTensorOpaque) -> c_int;
type FnInferRequestSetInputByIndex =
    unsafe extern "C" fn(*mut OvInferRequestOpaque, usize, *const OvTensorOpaque) -> c_int;
type FnInferRequestSetOutputByIndex =
    unsafe extern "C" fn(*mut OvInferRequestOpaque, usize, *const OvTensorOpaque) -> c_int;
type FnInferRequestGetOutputByIndex =
    unsafe extern "C" fn(*const OvInferRequestOpaque, usize, *mut *mut OvTensorOpaque) -> c_int;
type FnInferRequestResetState = unsafe extern "C" fn(*mut OvInferRequestOpaque) -> c_int;

type FnTensorCreate = unsafe extern "C" fn(u32, OvShapeC, *mut *mut OvTensorOpaque) -> c_int;
type FnTensorData = unsafe extern "C" fn(*const OvTensorOpaque, *mut *mut c_void) -> c_int;
type FnTensorGetShape = unsafe extern "C" fn(*const OvTensorOpaque, *mut OvShapeC) -> c_int;
type FnTensorGetElementType = unsafe extern "C" fn(*const OvTensorOpaque, *mut u32) -> c_int;
type FnTensorGetByteSize = unsafe extern "C" fn(*const OvTensorOpaque, *mut usize) -> c_int;
type FnTensorFree = unsafe extern "C" fn(*mut OvTensorOpaque);

type FnShapeCreate = unsafe extern "C" fn(i64, *const i64, *mut OvShapeC) -> c_int;
type FnShapeFree = unsafe extern "C" fn(*mut OvShapeC) -> c_int;
type FnOvFree = unsafe extern "C" fn(*const c_char);
type FnOvShutdown = unsafe extern "C" fn();
type FnOvGetErrorInfo = unsafe extern "C" fn(c_int) -> *const c_char;
type FnOvGetLastErrMsg = unsafe extern "C" fn() -> *const c_char;

struct OvApi {
    _module: HMODULE,
    _state_shim: Option<HMODULE>,
    core_create: FnCoreCreate,
    core_free: FnCoreFree,
    core_get_available_devices: FnCoreGetAvailableDevices,
    available_devices_free: FnAvailableDevicesFree,
    core_get_property: FnCoreGetProperty,
    core_set_properties: Option<FnCoreSetProperties>,
    core_set_property: FnCoreSetPropertyVar,
    core_read_model: FnCoreReadModel,
    core_read_model_unicode: Option<FnCoreReadModelUnicode>,
    core_read_model_from_memory: FnCoreReadModelFromMemory,
    core_compile_model_props: Option<FnCoreCompileModelProps>,
    core_compile_model: FnCoreCompileModelVar,
    core_compile_model_from_file_props: Option<FnCoreCompileModelFromFileProps>,
    core_compile_model_from_file: FnCoreCompileModelFromFileVar,
    core_compile_model_from_file_unicode_props: Option<FnCoreCompileModelFromFileUnicodeProps>,
    core_compile_model_from_file_unicode: Option<FnCoreCompileModelFromFileUnicodeVar>,
    core_get_default_context: Option<FnCoreGetDefaultContext>,
    remote_context_create_host_tensor: Option<FnRemoteContextCreateHostTensor>,
    remote_context_free: Option<FnRemoteContextFree>,
    model_free: FnModelFree,
    model_reshape: FnModelReshape,
    model_get_friendly_name: FnModelGetFriendlyName,
    partial_shape_create: FnPartialShapeCreate,
    partial_shape_free: FnPartialShapeFree,
    compiled_model_free: FnCompiledModelFree,
    compiled_model_create_infer_request: FnCompiledModelCreateInferRequest,
    compiled_model_get_property: FnCompiledModelGetProperty,
    compiled_model_outputs_size: FnCompiledModelOutputsSize,
    compiled_model_output_by_index: FnCompiledModelOutputByIndex,
    compiled_model_input_by_name: FnCompiledModelInputByName,
    port_get_any_name: FnPortGetAnyName,
    const_port_get_shape: FnConstPortGetShape,
    output_const_port_free: FnOutputConstPortFree,
    infer_request_free: FnInferRequestFree,
    infer_request_infer: FnInferRequestInfer,
    infer_request_start_async: FnInferRequestStartAsync,
    infer_request_wait: FnInferRequestWait,
    infer_request_get_tensor: FnInferRequestGetTensor,
    infer_request_set_tensor: FnInferRequestSetTensor,
    infer_request_set_input_by_index: FnInferRequestSetInputByIndex,
    infer_request_set_output_by_index: FnInferRequestSetOutputByIndex,
    infer_request_get_output_by_index: FnInferRequestGetOutputByIndex,
    infer_request_reset_state: Option<FnInferRequestResetState>,
    tensor_create: FnTensorCreate,
    tensor_data: FnTensorData,
    tensor_get_shape: FnTensorGetShape,
    tensor_get_element_type: FnTensorGetElementType,
    tensor_get_byte_size: FnTensorGetByteSize,
    tensor_free: FnTensorFree,
    shape_create: FnShapeCreate,
    shape_free: FnShapeFree,
    ov_free: FnOvFree,
    ov_shutdown: Option<FnOvShutdown>,
    ov_get_error_info: Option<FnOvGetErrorInfo>,
    ov_get_last_err_msg: Option<FnOvGetLastErrMsg>,
}

// SAFETY: OpenVINO C API function pointers are process-wide symbols valid while `_module` is loaded.
unsafe impl Send for OvApi {}
unsafe impl Sync for OvApi {}

impl Drop for OvApi {
    fn drop(&mut self) {
        if let Some(shutdown) = self.ov_shutdown {
            unsafe { shutdown() };
        }
        if let Some(shim) = self._state_shim {
            let _ = unsafe { FreeLibrary(shim) };
        }
        let _ = unsafe { FreeLibrary(self._module) };
    }
}

struct ModuleGuard(Option<HMODULE>);

impl ModuleGuard {
    fn new(module: HMODULE) -> Self {
        Self(Some(module))
    }

    fn take(mut self) -> HMODULE {
        self.0.take().expect("ModuleGuard already taken")
    }
}

impl Drop for ModuleGuard {
    fn drop(&mut self) {
        if let Some(module) = self.0.take() {
            let _ = unsafe { FreeLibrary(module) };
        }
    }
}

impl OvApi {
    fn load(dll_path: &Path) -> Result<Self> {
        if !dll_path.is_file() {
            return Err(OpenVinoError::runtime(format!("OpenVINO runtime is missing ({}).", dll_path.display())));
        }
        let flags = LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS;
        let module_raw = unsafe { LoadLibraryExW(&HSTRING::from(dll_path), None, flags) }
            .map_err(|e| OpenVinoError::runtime(format!("{} didn't load: {}", dll_path.display(), e.message())))?;
        let module_guard = ModuleGuard::new(module_raw);

        let shim_guard = dll_path
            .parent()
            .map(|p| p.join("openvino_state_shim.dll"))
            .filter(|p| p.is_file())
            .and_then(|p| unsafe { LoadLibraryExW(&HSTRING::from(p.as_path()), None, flags) }.ok())
            .map(ModuleGuard::new);
        let module = module_raw;
        let state_shim_raw = shim_guard.as_ref().and_then(|g| g.0);

        let reset_state = optional_sym(module, c"ov_infer_request_reset_state")
            .or_else(|| state_shim_raw.and_then(|m| optional_sym(m, c"ov_infer_request_reset_state")));

        // SAFETY: Signatures match official OpenVINO C API 2.0 headers (`openvino/c/*.h`).
        unsafe {
            let api = Self {
                _module: module,
                _state_shim: state_shim_raw,
                core_create: std::mem::transmute::<*const c_void, FnCoreCreate>(require_sym(
                    module,
                    c"ov_core_create",
                )?),
                core_free: std::mem::transmute::<*const c_void, FnCoreFree>(require_sym(module, c"ov_core_free")?),
                core_get_available_devices: std::mem::transmute::<*const c_void, FnCoreGetAvailableDevices>(
                    require_sym(module, c"ov_core_get_available_devices")?,
                ),
                available_devices_free: std::mem::transmute::<*const c_void, FnAvailableDevicesFree>(require_sym(
                    module,
                    c"ov_available_devices_free",
                )?),
                core_get_property: std::mem::transmute::<*const c_void, FnCoreGetProperty>(require_sym(
                    module,
                    c"ov_core_get_property",
                )?),
                core_set_properties: optional_sym(module, c"ov_core_set_properties")
                    .map(|p| std::mem::transmute::<*const c_void, FnCoreSetProperties>(p)),
                core_set_property: std::mem::transmute::<*const c_void, FnCoreSetPropertyVar>(require_sym(
                    module,
                    c"ov_core_set_property",
                )?),
                core_read_model: std::mem::transmute::<*const c_void, FnCoreReadModel>(require_sym(
                    module,
                    c"ov_core_read_model",
                )?),
                core_read_model_unicode: optional_sym(module, c"ov_core_read_model_unicode")
                    .map(|p| std::mem::transmute::<*const c_void, FnCoreReadModelUnicode>(p)),
                core_read_model_from_memory: std::mem::transmute::<*const c_void, FnCoreReadModelFromMemory>(
                    require_sym(module, c"ov_core_read_model_from_memory_buffer")?,
                ),
                core_compile_model_props: optional_sym(module, c"ov_core_compile_model_props")
                    .map(|p| std::mem::transmute::<*const c_void, FnCoreCompileModelProps>(p)),
                core_compile_model: std::mem::transmute::<*const c_void, FnCoreCompileModelVar>(require_sym(
                    module,
                    c"ov_core_compile_model",
                )?),
                core_compile_model_from_file_props: optional_sym(module, c"ov_core_compile_model_from_file_props")
                    .map(|p| std::mem::transmute::<*const c_void, FnCoreCompileModelFromFileProps>(p)),
                core_compile_model_from_file: std::mem::transmute::<*const c_void, FnCoreCompileModelFromFileVar>(
                    require_sym(module, c"ov_core_compile_model_from_file")?,
                ),
                core_compile_model_from_file_unicode_props: optional_sym(
                    module,
                    c"ov_core_compile_model_from_file_unicode_props",
                )
                .map(|p| std::mem::transmute::<*const c_void, FnCoreCompileModelFromFileUnicodeProps>(p)),
                core_compile_model_from_file_unicode: optional_sym(module, c"ov_core_compile_model_from_file_unicode")
                    .map(|p| std::mem::transmute::<*const c_void, FnCoreCompileModelFromFileUnicodeVar>(p)),
                core_get_default_context: optional_sym(module, c"ov_core_get_default_context")
                    .map(|p| std::mem::transmute::<*const c_void, FnCoreGetDefaultContext>(p)),
                remote_context_create_host_tensor: optional_sym(module, c"ov_remote_context_create_host_tensor")
                    .map(|p| std::mem::transmute::<*const c_void, FnRemoteContextCreateHostTensor>(p)),
                remote_context_free: optional_sym(module, c"ov_remote_context_free")
                    .map(|p| std::mem::transmute::<*const c_void, FnRemoteContextFree>(p)),
                model_free: std::mem::transmute::<*const c_void, FnModelFree>(require_sym(module, c"ov_model_free")?),
                model_reshape: std::mem::transmute::<*const c_void, FnModelReshape>(require_sym(
                    module,
                    c"ov_model_reshape",
                )?),
                model_get_friendly_name: std::mem::transmute::<*const c_void, FnModelGetFriendlyName>(require_sym(
                    module,
                    c"ov_model_get_friendly_name",
                )?),
                partial_shape_create: std::mem::transmute::<*const c_void, FnPartialShapeCreate>(require_sym(
                    module,
                    c"ov_partial_shape_create",
                )?),
                partial_shape_free: std::mem::transmute::<*const c_void, FnPartialShapeFree>(require_sym(
                    module,
                    c"ov_partial_shape_free",
                )?),
                compiled_model_free: std::mem::transmute::<*const c_void, FnCompiledModelFree>(require_sym(
                    module,
                    c"ov_compiled_model_free",
                )?),
                compiled_model_create_infer_request: std::mem::transmute::<
                    *const c_void,
                    FnCompiledModelCreateInferRequest,
                >(require_sym(
                    module,
                    c"ov_compiled_model_create_infer_request",
                )?),
                compiled_model_get_property: std::mem::transmute::<*const c_void, FnCompiledModelGetProperty>(
                    require_sym(module, c"ov_compiled_model_get_property")?,
                ),
                compiled_model_outputs_size: std::mem::transmute::<*const c_void, FnCompiledModelOutputsSize>(
                    require_sym(module, c"ov_compiled_model_outputs_size")?,
                ),
                compiled_model_output_by_index: std::mem::transmute::<*const c_void, FnCompiledModelOutputByIndex>(
                    require_sym(module, c"ov_compiled_model_output_by_index")?,
                ),
                compiled_model_input_by_name: std::mem::transmute::<*const c_void, FnCompiledModelInputByName>(
                    require_sym(module, c"ov_compiled_model_input_by_name")?,
                ),
                port_get_any_name: std::mem::transmute::<*const c_void, FnPortGetAnyName>(require_sym(
                    module,
                    c"ov_port_get_any_name",
                )?),
                const_port_get_shape: std::mem::transmute::<*const c_void, FnConstPortGetShape>(require_sym(
                    module,
                    c"ov_const_port_get_shape",
                )?),
                output_const_port_free: std::mem::transmute::<*const c_void, FnOutputConstPortFree>(require_sym(
                    module,
                    c"ov_output_const_port_free",
                )?),
                infer_request_free: std::mem::transmute::<*const c_void, FnInferRequestFree>(require_sym(
                    module,
                    c"ov_infer_request_free",
                )?),
                infer_request_infer: std::mem::transmute::<*const c_void, FnInferRequestInfer>(require_sym(
                    module,
                    c"ov_infer_request_infer",
                )?),
                infer_request_start_async: std::mem::transmute::<*const c_void, FnInferRequestStartAsync>(require_sym(
                    module,
                    c"ov_infer_request_start_async",
                )?),
                infer_request_wait: std::mem::transmute::<*const c_void, FnInferRequestWait>(require_sym(
                    module,
                    c"ov_infer_request_wait",
                )?),
                infer_request_get_tensor: std::mem::transmute::<*const c_void, FnInferRequestGetTensor>(require_sym(
                    module,
                    c"ov_infer_request_get_tensor",
                )?),
                infer_request_set_tensor: std::mem::transmute::<*const c_void, FnInferRequestSetTensor>(require_sym(
                    module,
                    c"ov_infer_request_set_tensor",
                )?),
                infer_request_set_input_by_index: std::mem::transmute::<*const c_void, FnInferRequestSetInputByIndex>(
                    require_sym(module, c"ov_infer_request_set_input_tensor_by_index")?,
                ),
                infer_request_set_output_by_index: std::mem::transmute::<*const c_void, FnInferRequestSetOutputByIndex>(
                    require_sym(module, c"ov_infer_request_set_output_tensor_by_index")?,
                ),
                infer_request_get_output_by_index: std::mem::transmute::<*const c_void, FnInferRequestGetOutputByIndex>(
                    require_sym(module, c"ov_infer_request_get_output_tensor_by_index")?,
                ),
                infer_request_reset_state: reset_state
                    .map(|p| std::mem::transmute::<*const c_void, FnInferRequestResetState>(p)),
                tensor_create: std::mem::transmute::<*const c_void, FnTensorCreate>(require_sym(
                    module,
                    c"ov_tensor_create",
                )?),
                tensor_data: std::mem::transmute::<*const c_void, FnTensorData>(require_sym(
                    module,
                    c"ov_tensor_data",
                )?),
                tensor_get_shape: std::mem::transmute::<*const c_void, FnTensorGetShape>(require_sym(
                    module,
                    c"ov_tensor_get_shape",
                )?),
                tensor_get_element_type: std::mem::transmute::<*const c_void, FnTensorGetElementType>(require_sym(
                    module,
                    c"ov_tensor_get_element_type",
                )?),
                tensor_get_byte_size: std::mem::transmute::<*const c_void, FnTensorGetByteSize>(require_sym(
                    module,
                    c"ov_tensor_get_byte_size",
                )?),
                tensor_free: std::mem::transmute::<*const c_void, FnTensorFree>(require_sym(
                    module,
                    c"ov_tensor_free",
                )?),
                shape_create: std::mem::transmute::<*const c_void, FnShapeCreate>(require_sym(
                    module,
                    c"ov_shape_create",
                )?),
                shape_free: std::mem::transmute::<*const c_void, FnShapeFree>(require_sym(module, c"ov_shape_free")?),
                ov_free: std::mem::transmute::<*const c_void, FnOvFree>(require_sym(module, c"ov_free")?),
                ov_shutdown: optional_sym(module, c"ov_shutdown")
                    .map(|p| std::mem::transmute::<*const c_void, FnOvShutdown>(p)),
                ov_get_error_info: optional_sym(module, c"ov_get_error_info")
                    .map(|p| std::mem::transmute::<*const c_void, FnOvGetErrorInfo>(p)),
                ov_get_last_err_msg: optional_sym(module, c"ov_get_last_err_msg")
                    .map(|p| std::mem::transmute::<*const c_void, FnOvGetLastErrMsg>(p)),
            };
            let _ = module_guard.take();
            if let Some(sg) = shim_guard {
                let _ = sg.take();
            }
            Ok(api)
        }
    }

    fn check(&self, status: c_int, context: &str) -> Result<()> {
        if status == OvStatus::Ok as c_int {
            return Ok(());
        }
        let info = self
            .ov_get_error_info
            .and_then(|f| {
                let p = unsafe { f(status) };
                (!p.is_null()).then(|| unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned())
            })
            .unwrap_or_else(|| format!("status {status}"));
        let detail = self
            .ov_get_last_err_msg
            .and_then(|f| {
                let p = unsafe { f() };
                if p.is_null() {
                    None
                } else {
                    let s = unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned();
                    unsafe { (self.ov_free)(p) };
                    Some(s)
                }
            })
            .unwrap_or_default();
        let message =
            if detail.is_empty() { format!("{context}: {info}") } else { format!("{context}: {info}: {detail}") };
        if message.contains("DEVICE_LOST") || message.contains("CL_OUT_OF_RESOURCES") {
            Err(OpenVinoError::DeviceLost(message))
        } else {
            Err(OpenVinoError::Runtime(message))
        }
    }

    fn take_ov_string(&self, ptr: *mut c_char) -> String {
        if ptr.is_null() {
            return String::new();
        }
        let text = unsafe { CStr::from_ptr(ptr) }.to_string_lossy().into_owned();
        unsafe { (self.ov_free)(ptr) };
        text
    }
}

fn require_sym(module: HMODULE, name: &CStr) -> Result<*const c_void> {
    optional_sym(module, name)
        .ok_or_else(|| OpenVinoError::runtime(format!("openvino_c.dll does not export {}.", name.to_string_lossy())))
}

fn optional_sym(module: HMODULE, name: &CStr) -> Option<*const c_void> {
    unsafe { GetProcAddress(module, PCSTR(name.as_ptr().cast())) }.map(|f| f as *const c_void)
}

fn to_cstring(s: &str) -> Result<CString> {
    CString::new(s).map_err(|_| OpenVinoError::runtime(format!("String contains interior NUL: {s}")))
}

fn to_wide_nul(path: &Path) -> Vec<u16> {
    path.as_os_str().encode_wide().chain(std::iter::once(0)).collect()
}

struct ShapeGuard {
    api: Arc<OvApi>,
    raw: OvShapeC,
}

impl ShapeGuard {
    fn new(api: Arc<OvApi>, dims: &[usize]) -> Result<Self> {
        if dims.is_empty() {
            return Ok(Self { api, raw: OvShapeC { rank: 0, dims: ptr::null_mut() } });
        }
        let dims_i64: Vec<i64> = dims.iter().map(|&d| d as i64).collect();
        let mut raw = OvShapeC { rank: 0, dims: ptr::null_mut() };
        let status = unsafe { (api.shape_create)(dims_i64.len() as i64, dims_i64.as_ptr(), &mut raw) };
        api.check(status, "ov_shape_create")?;
        Ok(Self { api, raw })
    }

    fn from_raw(api: Arc<OvApi>, raw: OvShapeC) -> Self {
        Self { api, raw }
    }

    fn to_dims(&self) -> Vec<usize> {
        if self.raw.rank > 0 && !self.raw.dims.is_null() {
            let slice = unsafe { std::slice::from_raw_parts(self.raw.dims, self.raw.rank as usize) };
            slice.iter().map(|&d| d.max(0) as usize).collect()
        } else {
            Vec::new()
        }
    }
}

impl Drop for ShapeGuard {
    fn drop(&mut self) {
        if !self.raw.dims.is_null() {
            let _ = unsafe { (self.api.shape_free)(&mut self.raw) };
        }
    }
}

struct PartialShapeGuard {
    api: Arc<OvApi>,
    raw: OvPartialShapeC,
}

impl PartialShapeGuard {
    fn new(api: Arc<OvApi>, dims: &[i64]) -> Result<Self> {
        let ov_dims: Vec<OvDimensionC> = dims
            .iter()
            .map(|&d| if d < 0 { OvDimensionC { min: -1, max: -1 } } else { OvDimensionC { min: d, max: d } })
            .collect();
        let mut raw = OvPartialShapeC { rank: OvDimensionC { min: 0, max: 0 }, dims: ptr::null_mut() };
        let st = unsafe { (api.partial_shape_create)(ov_dims.len() as i64, ov_dims.as_ptr(), &mut raw) };
        api.check(st, "ov_partial_shape_create")?;
        Ok(Self { api, raw })
    }
}

impl Drop for PartialShapeGuard {
    fn drop(&mut self) {
        if !self.raw.dims.is_null() {
            unsafe { (self.api.partial_shape_free)(&mut self.raw) };
        }
    }
}

struct RemoteContextGuard {
    _api: Arc<OvApi>,
    raw: *mut OvRemoteContextOpaque,
    free_fn: FnRemoteContextFree,
}

impl Drop for RemoteContextGuard {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe { (self.free_fn)(self.raw) };
        }
    }
}

struct DynamicTensor {
    api: Arc<OvApi>,
    raw: *mut OvTensorOpaque,
    shape: Vec<usize>,
    element_type: ElementType,
}

// SAFETY: Access to DynamicTensor is mediated by `Arc<Mutex<Box<dyn OvTensor>>>` or single-owner transfer.
unsafe impl Send for DynamicTensor {}
unsafe impl Sync for DynamicTensor {}

impl Drop for DynamicTensor {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe { (self.api.tensor_free)(self.raw) };
        }
    }
}

impl DynamicTensor {
    fn from_owned_bytes(api: Arc<OvApi>, data: &TensorData) -> Result<Self> {
        let expected = data.validate_byte_len()?;
        let mut tensor = Self::allocated(api, data.element_type, &data.shape)?;
        if expected > 0 {
            tensor.write_bytes(&data.bytes)?;
        }
        Ok(tensor)
    }

    fn allocated(api: Arc<OvApi>, element_type: ElementType, shape: &[usize]) -> Result<Self> {
        let shape_guard = ShapeGuard::new(Arc::clone(&api), shape)?;
        let mut raw = ptr::null_mut();
        let status = unsafe { (api.tensor_create)(element_type as u32, shape_guard.raw, &mut raw) };
        api.check(status, "ov_tensor_create")?;
        Ok(Self { api, raw, shape: shape.to_vec(), element_type })
    }

    fn read_from_raw(api: &Arc<OvApi>, raw: *const OvTensorOpaque) -> Result<TensorData> {
        let mut elem_raw = 0_u32;
        api.check(unsafe { (api.tensor_get_element_type)(raw, &mut elem_raw) }, "ov_tensor_get_element_type")?;
        let element_type = ElementType::from_raw(elem_raw)?;

        let mut shape_c = OvShapeC { rank: 0, dims: ptr::null_mut() };
        api.check(unsafe { (api.tensor_get_shape)(raw, &mut shape_c) }, "ov_tensor_get_shape")?;
        let shape = ShapeGuard::from_raw(Arc::clone(api), shape_c).to_dims();

        let mut byte_size = 0_usize;
        api.check(unsafe { (api.tensor_get_byte_size)(raw, &mut byte_size) }, "ov_tensor_get_byte_size")?;
        let mut data_ptr = ptr::null_mut();
        api.check(unsafe { (api.tensor_data)(raw, &mut data_ptr) }, "ov_tensor_data")?;
        let bytes = if byte_size == 0 || data_ptr.is_null() {
            Vec::new()
        } else {
            unsafe { std::slice::from_raw_parts(data_ptr.cast::<u8>(), byte_size) }.to_vec()
        };
        Ok(TensorData { shape, element_type, bytes })
    }
}

impl OvTensor for DynamicTensor {
    fn shape(&self) -> Vec<usize> {
        self.shape.clone()
    }

    fn element_type(&self) -> ElementType {
        self.element_type
    }

    fn read_bytes(&self) -> Result<Vec<u8>> {
        Ok(Self::read_from_raw(&self.api, self.raw)?.bytes)
    }

    fn write_bytes(&mut self, bytes: &[u8]) -> Result<()> {
        let mut byte_size = 0_usize;
        self.api
            .check(unsafe { (self.api.tensor_get_byte_size)(self.raw, &mut byte_size) }, "ov_tensor_get_byte_size")?;
        if bytes.len() > byte_size {
            return Err(OpenVinoError::runtime(format!(
                "Cannot write {} bytes into {byte_size}-byte OpenVINO tensor",
                bytes.len()
            )));
        }
        let mut data_ptr = ptr::null_mut();
        self.api.check(unsafe { (self.api.tensor_data)(self.raw, &mut data_ptr) }, "ov_tensor_data")?;
        if !bytes.is_empty() {
            if data_ptr.is_null() {
                return Err(OpenVinoError::runtime("OpenVINO tensor returned null data pointer"));
            }
            unsafe { ptr::copy_nonoverlapping(bytes.as_ptr(), data_ptr.cast::<u8>(), bytes.len()) };
        }
        Ok(())
    }

    fn raw_ptr(&self) -> Option<*mut c_void> {
        Some(self.raw.cast())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

struct CoreHandle {
    api: Arc<OvApi>,
    raw: *mut OvCoreOpaque,
}

// SAFETY: OpenVINO `ov_core_t` is thread-safe for concurrent read/compile calls.
unsafe impl Send for CoreHandle {}
unsafe impl Sync for CoreHandle {}

impl Drop for CoreHandle {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe { (self.api.core_free)(self.raw) };
        }
    }
}

#[derive(Clone)]
enum ModelSource {
    File(PathBuf),
    Memory { xml: String, weights: Arc<Vec<u8>> },
}

struct DynamicModel {
    core: Arc<CoreHandle>,
    raw: *mut OvModelOpaque,
    _weights_tensor: Option<DynamicTensor>,
    source: ModelSource,
    applied_reshapes: Vec<BTreeMap<String, Vec<i64>>>,
}

// SAFETY: Model is owned exclusively or locked when compiled.
unsafe impl Send for DynamicModel {}
unsafe impl Sync for DynamicModel {}

impl Drop for DynamicModel {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe { (self.core.api.model_free)(self.raw) };
        }
    }
}

impl OvModel for DynamicModel {
    fn friendly_name(&self) -> String {
        let mut ptr = ptr::null_mut();
        let status = unsafe { (self.core.api.model_get_friendly_name)(self.raw, &mut ptr) };
        if status == OvStatus::Ok as c_int { self.core.api.take_ov_string(ptr) } else { String::new() }
    }

    fn clone_model(&self) -> Result<Box<dyn OvModel>> {
        let mut cloned = match &self.source {
            ModelSource::File(path) => read_model_file(Arc::clone(&self.core), path)?,
            ModelSource::Memory { xml, weights } => {
                read_model_memory(Arc::clone(&self.core), xml, Arc::clone(weights))?
            }
        };
        for shapes in &self.applied_reshapes {
            cloned.reshape(shapes)?;
        }
        Ok(Box::new(cloned))
    }

    fn reshape(&mut self, shapes: &BTreeMap<String, Vec<i64>>) -> Result<()> {
        if shapes.is_empty() {
            return Ok(());
        }
        let mut c_names = Vec::with_capacity(shapes.len());
        let mut name_ptrs = Vec::with_capacity(shapes.len());
        let mut guards = Vec::with_capacity(shapes.len());
        for (name, dims) in shapes {
            let c_name = to_cstring(name)?;
            name_ptrs.push(c_name.as_ptr());
            c_names.push(c_name);
            guards.push(PartialShapeGuard::new(Arc::clone(&self.core.api), dims)?);
        }
        let raw_shapes: Vec<OvPartialShapeC> = guards.iter().map(|g| g.raw).collect();
        let status = unsafe {
            (self.core.api.model_reshape)(self.raw, name_ptrs.as_ptr(), raw_shapes.as_ptr(), raw_shapes.len())
        };
        drop(guards);
        self.core.api.check(status, "ov_model_reshape")?;
        self.applied_reshapes.push(shapes.clone());
        Ok(())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

struct CompiledModelHandle {
    api: Arc<OvApi>,
    raw: *mut OvCompiledModelOpaque,
}

// SAFETY: `ov_compiled_model_t` is thread-safe for querying properties and creating infer requests.
unsafe impl Send for CompiledModelHandle {}
unsafe impl Sync for CompiledModelHandle {}

impl Drop for CompiledModelHandle {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe { (self.api.compiled_model_free)(self.raw) };
        }
    }
}

struct DynamicCompiledModel {
    inner: Arc<CompiledModelHandle>,
}

impl OvCompiledModel for DynamicCompiledModel {
    fn get_property(&self, key: &str) -> Result<String> {
        let c_key = to_cstring(key)?;
        let mut val_ptr = ptr::null_mut();
        let status =
            unsafe { (self.inner.api.compiled_model_get_property)(self.inner.raw, c_key.as_ptr(), &mut val_ptr) };
        self.inner.api.check(status, "ov_compiled_model_get_property")?;
        Ok(self.inner.api.take_ov_string(val_ptr))
    }

    fn output_names(&self) -> Result<Vec<String>> {
        let mut count = 0_usize;
        let status = unsafe { (self.inner.api.compiled_model_outputs_size)(self.inner.raw, &mut count) };
        self.inner.api.check(status, "ov_compiled_model_outputs_size")?;
        let mut names = Vec::with_capacity(count);
        for i in 0..count {
            let mut port = ptr::null_mut();
            let st = unsafe { (self.inner.api.compiled_model_output_by_index)(self.inner.raw, i, &mut port) };
            self.inner.api.check(st, "ov_compiled_model_output_by_index")?;
            let mut name_ptr = ptr::null_mut();
            let st2 = unsafe { (self.inner.api.port_get_any_name)(port, &mut name_ptr) };
            unsafe { (self.inner.api.output_const_port_free)(port) };
            self.inner.api.check(st2, "ov_port_get_any_name")?;
            names.push(self.inner.api.take_ov_string(name_ptr));
        }
        Ok(names)
    }

    fn input_shape(&self, name: &str) -> Result<Vec<usize>> {
        let c_name = to_cstring(name)?;
        let mut port = ptr::null_mut();
        let st = unsafe { (self.inner.api.compiled_model_input_by_name)(self.inner.raw, c_name.as_ptr(), &mut port) };
        self.inner.api.check(st, "ov_compiled_model_input_by_name")?;
        let mut shape_c = OvShapeC { rank: 0, dims: ptr::null_mut() };
        let st2 = unsafe { (self.inner.api.const_port_get_shape)(port, &mut shape_c) };
        unsafe { (self.inner.api.output_const_port_free)(port) };
        self.inner.api.check(st2, "ov_const_port_get_shape")?;
        let dims = ShapeGuard::from_raw(Arc::clone(&self.inner.api), shape_c).to_dims();
        Ok(dims)
    }

    fn create_infer_request(&self) -> Result<Box<dyn OvInferRequest>> {
        let mut raw = ptr::null_mut();
        let st = unsafe { (self.inner.api.compiled_model_create_infer_request)(self.inner.raw, &mut raw) };
        self.inner.api.check(st, "ov_compiled_model_create_infer_request")?;
        Ok(Box::new(DynamicInferRequest {
            compiled: Arc::clone(&self.inner),
            raw,
            shared_named: BTreeMap::new(),
            shared_outputs: BTreeMap::new(),
        }))
    }
}

struct DynamicInferRequest {
    compiled: Arc<CompiledModelHandle>,
    raw: *mut OvInferRequestOpaque,
    shared_named: BTreeMap<String, Arc<Mutex<Box<dyn OvTensor>>>>,
    shared_outputs: BTreeMap<usize, Arc<Mutex<Box<dyn OvTensor>>>>,
}

// SAFETY: `ov_infer_request_t` is exclusively owned by one thread at a time (`&mut self`).
unsafe impl Send for DynamicInferRequest {}

impl Drop for DynamicInferRequest {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe { (self.compiled.api.infer_request_free)(self.raw) };
        }
    }
}

impl DynamicInferRequest {
    fn raw_checked(&self) -> Result<*mut OvInferRequestOpaque> {
        if self.raw.is_null() {
            Err(OpenVinoError::runtime("OpenVINO infer request handle is null after a failed state reset"))
        } else {
            Ok(self.raw)
        }
    }

    fn bind_shared_tensors(&mut self) -> Result<()> {
        let raw = self.raw_checked()?;
        for (name, handle) in &self.shared_named {
            let guard = handle.lock().map_err(|_| OpenVinoError::runtime("Shared tensor lock poisoned"))?;
            let raw_t =
                guard.raw_ptr().ok_or_else(|| OpenVinoError::runtime("Shared tensor is not backed by OpenVINO"))?;
            let c_name = to_cstring(name)?;
            let st = unsafe { (self.compiled.api.infer_request_set_tensor)(raw, c_name.as_ptr(), raw_t.cast()) };
            self.compiled.api.check(st, "ov_infer_request_set_tensor")?;
        }
        for (&idx, handle) in &self.shared_outputs {
            let guard = handle.lock().map_err(|_| OpenVinoError::runtime("Shared tensor lock poisoned"))?;
            let raw_t = guard
                .raw_ptr()
                .ok_or_else(|| OpenVinoError::runtime("Shared output tensor is not backed by OpenVINO"))?;
            let st = unsafe { (self.compiled.api.infer_request_set_output_by_index)(raw, idx, raw_t.cast()) };
            self.compiled.api.check(st, "ov_infer_request_set_output_tensor_by_index")?;
        }
        Ok(())
    }
}

impl OvInferRequest for DynamicInferRequest {
    fn set_tensor(&mut self, name: &str, data: &TensorData) -> Result<()> {
        let raw = self.raw_checked()?;
        let tensor = DynamicTensor::from_owned_bytes(Arc::clone(&self.compiled.api), data)?;
        let c_name = to_cstring(name)?;
        let st = unsafe { (self.compiled.api.infer_request_set_tensor)(raw, c_name.as_ptr(), tensor.raw) };
        self.compiled.api.check(st, "ov_infer_request_set_tensor")
    }

    fn set_input_tensor_by_index(&mut self, idx: usize, data: &TensorData) -> Result<()> {
        let raw = self.raw_checked()?;
        let tensor = DynamicTensor::from_owned_bytes(Arc::clone(&self.compiled.api), data)?;
        let st = unsafe { (self.compiled.api.infer_request_set_input_by_index)(raw, idx, tensor.raw) };
        self.compiled.api.check(st, "ov_infer_request_set_input_tensor_by_index")
    }

    fn set_shared_tensor(&mut self, name: &str, tensor: Arc<Mutex<Box<dyn OvTensor>>>) -> Result<()> {
        let raw = self.raw_checked()?;
        {
            let guard = tensor.lock().map_err(|_| OpenVinoError::runtime("Shared tensor lock poisoned"))?;
            let raw_t =
                guard.raw_ptr().ok_or_else(|| OpenVinoError::runtime("Shared tensor is not backed by OpenVINO"))?;
            let c_name = to_cstring(name)?;
            let st = unsafe { (self.compiled.api.infer_request_set_tensor)(raw, c_name.as_ptr(), raw_t.cast()) };
            self.compiled.api.check(st, "ov_infer_request_set_tensor")?;
        }
        self.shared_named.insert(name.to_owned(), tensor);
        Ok(())
    }

    fn set_shared_output_tensor(&mut self, idx: usize, tensor: Arc<Mutex<Box<dyn OvTensor>>>) -> Result<()> {
        let raw = self.raw_checked()?;
        {
            let guard = tensor.lock().map_err(|_| OpenVinoError::runtime("Shared tensor lock poisoned"))?;
            let raw_t = guard
                .raw_ptr()
                .ok_or_else(|| OpenVinoError::runtime("Shared output tensor is not backed by OpenVINO"))?;
            let st = unsafe { (self.compiled.api.infer_request_set_output_by_index)(raw, idx, raw_t.cast()) };
            self.compiled.api.check(st, "ov_infer_request_set_output_tensor_by_index")?;
        }
        self.shared_outputs.insert(idx, tensor);
        Ok(())
    }

    fn get_tensor(&self, name: &str) -> Result<TensorData> {
        let raw = self.raw_checked()?;
        let c_name = to_cstring(name)?;
        let mut raw_t = ptr::null_mut();
        let st = unsafe { (self.compiled.api.infer_request_get_tensor)(raw, c_name.as_ptr(), &mut raw_t) };
        self.compiled.api.check(st, "ov_infer_request_get_tensor")?;
        let data = DynamicTensor::read_from_raw(&self.compiled.api, raw_t);
        if !raw_t.is_null() {
            unsafe { (self.compiled.api.tensor_free)(raw_t) };
        }
        data
    }

    fn get_output_tensor_by_index(&self, idx: usize) -> Result<TensorData> {
        let raw = self.raw_checked()?;
        let mut raw_t = ptr::null_mut();
        let st = unsafe { (self.compiled.api.infer_request_get_output_by_index)(raw, idx, &mut raw_t) };
        self.compiled.api.check(st, "ov_infer_request_get_output_tensor_by_index")?;
        let data = DynamicTensor::read_from_raw(&self.compiled.api, raw_t);
        if !raw_t.is_null() {
            unsafe { (self.compiled.api.tensor_free)(raw_t) };
        }
        data
    }

    fn infer(&mut self) -> Result<()> {
        let raw = self.raw_checked()?;
        let st = unsafe { (self.compiled.api.infer_request_infer)(raw) };
        self.compiled.api.check(st, "ov_infer_request_infer")
    }

    fn start_async(&mut self) -> Result<()> {
        let raw = self.raw_checked()?;
        let st = unsafe { (self.compiled.api.infer_request_start_async)(raw) };
        self.compiled.api.check(st, "ov_infer_request_start_async")
    }

    fn wait(&mut self) -> Result<()> {
        let raw = self.raw_checked()?;
        let st = unsafe { (self.compiled.api.infer_request_wait)(raw) };
        self.compiled.api.check(st, "ov_infer_request_wait")
    }

    fn reset_state(&mut self) -> Result<()> {
        if let Some(reset_fn) = self.compiled.api.infer_request_reset_state {
            let raw = self.raw_checked()?;
            let st = unsafe { reset_fn(raw) };
            return self.compiled.api.check(st, "ov_infer_request_reset_state");
        }
        // State reset fallback when `openvino_c.dll` omits `ov_infer_request_reset_state`:
        // release the previous infer request first to halve peak KV-cache allocation.
        let old = std::mem::replace(&mut self.raw, ptr::null_mut());
        if !old.is_null() {
            unsafe { (self.compiled.api.infer_request_free)(old) };
        }
        let mut fresh = ptr::null_mut();
        let st = unsafe { (self.compiled.api.compiled_model_create_infer_request)(self.compiled.raw, &mut fresh) };
        self.compiled.api.check(st, "ov_compiled_model_create_infer_request (state reset)")?;
        self.raw = fresh;
        self.bind_shared_tensors()
    }
}

/// Live OpenVINO runtime backed by a dynamically loaded `openvino_c.dll`.
pub struct DynamicOpenVinoRuntime {
    core: Arc<CoreHandle>,
}

impl DynamicOpenVinoRuntime {
    /// Dynamically loads `openvino_c.dll` and initializes an `ov_core_t` handle.
    pub fn load(dll_path: &Path) -> Result<Self> {
        let api = Arc::new(OvApi::load(dll_path)?);
        let mut core_raw = ptr::null_mut();
        let st = unsafe { (api.core_create)(&mut core_raw) };
        api.check(st, "ov_core_create")?;
        Ok(Self { core: Arc::new(CoreHandle { api, raw: core_raw }) })
    }
}

fn read_model_file(core: Arc<CoreHandle>, xml_path: &Path) -> Result<DynamicModel> {
    let mut raw = ptr::null_mut();
    let status = if let Some(read_unicode) = core.api.core_read_model_unicode {
        let wide_xml = to_wide_nul(xml_path);
        unsafe { read_unicode(core.raw, wide_xml.as_ptr(), ptr::null(), &mut raw) }
    } else {
        let path_str = xml_path
            .to_str()
            .ok_or_else(|| OpenVinoError::runtime(format!("Non-UTF8 model path: {}", xml_path.display())))?;
        let c_path = to_cstring(path_str)?;
        unsafe { (core.api.core_read_model)(core.raw, c_path.as_ptr(), ptr::null(), &mut raw) }
    };
    core.api.check(status, "ov_core_read_model")?;
    Ok(DynamicModel {
        core,
        raw,
        _weights_tensor: None,
        source: ModelSource::File(xml_path.to_path_buf()),
        applied_reshapes: Vec::new(),
    })
}

fn read_model_memory(core: Arc<CoreHandle>, xml: &str, weights: Arc<Vec<u8>>) -> Result<DynamicModel> {
    let weights_tensor = if weights.is_empty() {
        None
    } else {
        let data =
            TensorData { shape: vec![weights.len()], element_type: ElementType::U8, bytes: weights.as_ref().clone() };
        Some(DynamicTensor::from_owned_bytes(Arc::clone(&core.api), &data)?)
    };
    let w_ptr = weights_tensor.as_ref().map_or(ptr::null(), |t| t.raw.cast_const());
    let mut raw = ptr::null_mut();
    let status =
        unsafe { (core.api.core_read_model_from_memory)(core.raw, xml.as_ptr().cast(), xml.len(), w_ptr, &mut raw) };
    core.api.check(status, "ov_core_read_model_from_memory_buffer")?;
    Ok(DynamicModel {
        core,
        raw,
        _weights_tensor: weights_tensor,
        source: ModelSource::Memory { xml: xml.to_owned(), weights },
        applied_reshapes: Vec::new(),
    })
}

macro_rules! dispatch_compile_var {
    ($call:expr, $core:expr, $target:expr, $dev:expr, $out:expr, $pairs:expr) => {{
        let n = $pairs.len();
        let argc = n * 2;
        match n {
            0 => ($call)($core, $target, $dev, 0, $out),
            1 => ($call)($core, $target, $dev, argc, $out, $pairs[0].0.as_ptr(), $pairs[0].1.as_ptr()),
            2 => ($call)(
                $core,
                $target,
                $dev,
                argc,
                $out,
                $pairs[0].0.as_ptr(),
                $pairs[0].1.as_ptr(),
                $pairs[1].0.as_ptr(),
                $pairs[1].1.as_ptr(),
            ),
            3 => ($call)(
                $core,
                $target,
                $dev,
                argc,
                $out,
                $pairs[0].0.as_ptr(),
                $pairs[0].1.as_ptr(),
                $pairs[1].0.as_ptr(),
                $pairs[1].1.as_ptr(),
                $pairs[2].0.as_ptr(),
                $pairs[2].1.as_ptr(),
            ),
            4 => ($call)(
                $core,
                $target,
                $dev,
                argc,
                $out,
                $pairs[0].0.as_ptr(),
                $pairs[0].1.as_ptr(),
                $pairs[1].0.as_ptr(),
                $pairs[1].1.as_ptr(),
                $pairs[2].0.as_ptr(),
                $pairs[2].1.as_ptr(),
                $pairs[3].0.as_ptr(),
                $pairs[3].1.as_ptr(),
            ),
            5 => ($call)(
                $core,
                $target,
                $dev,
                argc,
                $out,
                $pairs[0].0.as_ptr(),
                $pairs[0].1.as_ptr(),
                $pairs[1].0.as_ptr(),
                $pairs[1].1.as_ptr(),
                $pairs[2].0.as_ptr(),
                $pairs[2].1.as_ptr(),
                $pairs[3].0.as_ptr(),
                $pairs[3].1.as_ptr(),
                $pairs[4].0.as_ptr(),
                $pairs[4].1.as_ptr(),
            ),
            6 => ($call)(
                $core,
                $target,
                $dev,
                argc,
                $out,
                $pairs[0].0.as_ptr(),
                $pairs[0].1.as_ptr(),
                $pairs[1].0.as_ptr(),
                $pairs[1].1.as_ptr(),
                $pairs[2].0.as_ptr(),
                $pairs[2].1.as_ptr(),
                $pairs[3].0.as_ptr(),
                $pairs[3].1.as_ptr(),
                $pairs[4].0.as_ptr(),
                $pairs[4].1.as_ptr(),
                $pairs[5].0.as_ptr(),
                $pairs[5].1.as_ptr(),
            ),
            7 => ($call)(
                $core,
                $target,
                $dev,
                argc,
                $out,
                $pairs[0].0.as_ptr(),
                $pairs[0].1.as_ptr(),
                $pairs[1].0.as_ptr(),
                $pairs[1].1.as_ptr(),
                $pairs[2].0.as_ptr(),
                $pairs[2].1.as_ptr(),
                $pairs[3].0.as_ptr(),
                $pairs[3].1.as_ptr(),
                $pairs[4].0.as_ptr(),
                $pairs[4].1.as_ptr(),
                $pairs[5].0.as_ptr(),
                $pairs[5].1.as_ptr(),
                $pairs[6].0.as_ptr(),
                $pairs[6].1.as_ptr(),
            ),
            8 => ($call)(
                $core,
                $target,
                $dev,
                argc,
                $out,
                $pairs[0].0.as_ptr(),
                $pairs[0].1.as_ptr(),
                $pairs[1].0.as_ptr(),
                $pairs[1].1.as_ptr(),
                $pairs[2].0.as_ptr(),
                $pairs[2].1.as_ptr(),
                $pairs[3].0.as_ptr(),
                $pairs[3].1.as_ptr(),
                $pairs[4].0.as_ptr(),
                $pairs[4].1.as_ptr(),
                $pairs[5].0.as_ptr(),
                $pairs[5].1.as_ptr(),
                $pairs[6].0.as_ptr(),
                $pairs[6].1.as_ptr(),
                $pairs[7].0.as_ptr(),
                $pairs[7].1.as_ptr(),
            ),
            9 => ($call)(
                $core,
                $target,
                $dev,
                argc,
                $out,
                $pairs[0].0.as_ptr(),
                $pairs[0].1.as_ptr(),
                $pairs[1].0.as_ptr(),
                $pairs[1].1.as_ptr(),
                $pairs[2].0.as_ptr(),
                $pairs[2].1.as_ptr(),
                $pairs[3].0.as_ptr(),
                $pairs[3].1.as_ptr(),
                $pairs[4].0.as_ptr(),
                $pairs[4].1.as_ptr(),
                $pairs[5].0.as_ptr(),
                $pairs[5].1.as_ptr(),
                $pairs[6].0.as_ptr(),
                $pairs[6].1.as_ptr(),
                $pairs[7].0.as_ptr(),
                $pairs[7].1.as_ptr(),
                $pairs[8].0.as_ptr(),
                $pairs[8].1.as_ptr(),
            ),
            10 => ($call)(
                $core,
                $target,
                $dev,
                argc,
                $out,
                $pairs[0].0.as_ptr(),
                $pairs[0].1.as_ptr(),
                $pairs[1].0.as_ptr(),
                $pairs[1].1.as_ptr(),
                $pairs[2].0.as_ptr(),
                $pairs[2].1.as_ptr(),
                $pairs[3].0.as_ptr(),
                $pairs[3].1.as_ptr(),
                $pairs[4].0.as_ptr(),
                $pairs[4].1.as_ptr(),
                $pairs[5].0.as_ptr(),
                $pairs[5].1.as_ptr(),
                $pairs[6].0.as_ptr(),
                $pairs[6].1.as_ptr(),
                $pairs[7].0.as_ptr(),
                $pairs[7].1.as_ptr(),
                $pairs[8].0.as_ptr(),
                $pairs[8].1.as_ptr(),
                $pairs[9].0.as_ptr(),
                $pairs[9].1.as_ptr(),
            ),
            11 => ($call)(
                $core,
                $target,
                $dev,
                argc,
                $out,
                $pairs[0].0.as_ptr(),
                $pairs[0].1.as_ptr(),
                $pairs[1].0.as_ptr(),
                $pairs[1].1.as_ptr(),
                $pairs[2].0.as_ptr(),
                $pairs[2].1.as_ptr(),
                $pairs[3].0.as_ptr(),
                $pairs[3].1.as_ptr(),
                $pairs[4].0.as_ptr(),
                $pairs[4].1.as_ptr(),
                $pairs[5].0.as_ptr(),
                $pairs[5].1.as_ptr(),
                $pairs[6].0.as_ptr(),
                $pairs[6].1.as_ptr(),
                $pairs[7].0.as_ptr(),
                $pairs[7].1.as_ptr(),
                $pairs[8].0.as_ptr(),
                $pairs[8].1.as_ptr(),
                $pairs[9].0.as_ptr(),
                $pairs[9].1.as_ptr(),
                $pairs[10].0.as_ptr(),
                $pairs[10].1.as_ptr(),
            ),
            12 => ($call)(
                $core,
                $target,
                $dev,
                argc,
                $out,
                $pairs[0].0.as_ptr(),
                $pairs[0].1.as_ptr(),
                $pairs[1].0.as_ptr(),
                $pairs[1].1.as_ptr(),
                $pairs[2].0.as_ptr(),
                $pairs[2].1.as_ptr(),
                $pairs[3].0.as_ptr(),
                $pairs[3].1.as_ptr(),
                $pairs[4].0.as_ptr(),
                $pairs[4].1.as_ptr(),
                $pairs[5].0.as_ptr(),
                $pairs[5].1.as_ptr(),
                $pairs[6].0.as_ptr(),
                $pairs[6].1.as_ptr(),
                $pairs[7].0.as_ptr(),
                $pairs[7].1.as_ptr(),
                $pairs[8].0.as_ptr(),
                $pairs[8].1.as_ptr(),
                $pairs[9].0.as_ptr(),
                $pairs[9].1.as_ptr(),
                $pairs[10].0.as_ptr(),
                $pairs[10].1.as_ptr(),
                $pairs[11].0.as_ptr(),
                $pairs[11].1.as_ptr(),
            ),
            13 => ($call)(
                $core,
                $target,
                $dev,
                argc,
                $out,
                $pairs[0].0.as_ptr(),
                $pairs[0].1.as_ptr(),
                $pairs[1].0.as_ptr(),
                $pairs[1].1.as_ptr(),
                $pairs[2].0.as_ptr(),
                $pairs[2].1.as_ptr(),
                $pairs[3].0.as_ptr(),
                $pairs[3].1.as_ptr(),
                $pairs[4].0.as_ptr(),
                $pairs[4].1.as_ptr(),
                $pairs[5].0.as_ptr(),
                $pairs[5].1.as_ptr(),
                $pairs[6].0.as_ptr(),
                $pairs[6].1.as_ptr(),
                $pairs[7].0.as_ptr(),
                $pairs[7].1.as_ptr(),
                $pairs[8].0.as_ptr(),
                $pairs[8].1.as_ptr(),
                $pairs[9].0.as_ptr(),
                $pairs[9].1.as_ptr(),
                $pairs[10].0.as_ptr(),
                $pairs[10].1.as_ptr(),
                $pairs[11].0.as_ptr(),
                $pairs[11].1.as_ptr(),
                $pairs[12].0.as_ptr(),
                $pairs[12].1.as_ptr(),
            ),
            14 => ($call)(
                $core,
                $target,
                $dev,
                argc,
                $out,
                $pairs[0].0.as_ptr(),
                $pairs[0].1.as_ptr(),
                $pairs[1].0.as_ptr(),
                $pairs[1].1.as_ptr(),
                $pairs[2].0.as_ptr(),
                $pairs[2].1.as_ptr(),
                $pairs[3].0.as_ptr(),
                $pairs[3].1.as_ptr(),
                $pairs[4].0.as_ptr(),
                $pairs[4].1.as_ptr(),
                $pairs[5].0.as_ptr(),
                $pairs[5].1.as_ptr(),
                $pairs[6].0.as_ptr(),
                $pairs[6].1.as_ptr(),
                $pairs[7].0.as_ptr(),
                $pairs[7].1.as_ptr(),
                $pairs[8].0.as_ptr(),
                $pairs[8].1.as_ptr(),
                $pairs[9].0.as_ptr(),
                $pairs[9].1.as_ptr(),
                $pairs[10].0.as_ptr(),
                $pairs[10].1.as_ptr(),
                $pairs[11].0.as_ptr(),
                $pairs[11].1.as_ptr(),
                $pairs[12].0.as_ptr(),
                $pairs[12].1.as_ptr(),
                $pairs[13].0.as_ptr(),
                $pairs[13].1.as_ptr(),
            ),
            15 => ($call)(
                $core,
                $target,
                $dev,
                argc,
                $out,
                $pairs[0].0.as_ptr(),
                $pairs[0].1.as_ptr(),
                $pairs[1].0.as_ptr(),
                $pairs[1].1.as_ptr(),
                $pairs[2].0.as_ptr(),
                $pairs[2].1.as_ptr(),
                $pairs[3].0.as_ptr(),
                $pairs[3].1.as_ptr(),
                $pairs[4].0.as_ptr(),
                $pairs[4].1.as_ptr(),
                $pairs[5].0.as_ptr(),
                $pairs[5].1.as_ptr(),
                $pairs[6].0.as_ptr(),
                $pairs[6].1.as_ptr(),
                $pairs[7].0.as_ptr(),
                $pairs[7].1.as_ptr(),
                $pairs[8].0.as_ptr(),
                $pairs[8].1.as_ptr(),
                $pairs[9].0.as_ptr(),
                $pairs[9].1.as_ptr(),
                $pairs[10].0.as_ptr(),
                $pairs[10].1.as_ptr(),
                $pairs[11].0.as_ptr(),
                $pairs[11].1.as_ptr(),
                $pairs[12].0.as_ptr(),
                $pairs[12].1.as_ptr(),
                $pairs[13].0.as_ptr(),
                $pairs[13].1.as_ptr(),
                $pairs[14].0.as_ptr(),
                $pairs[14].1.as_ptr(),
            ),
            16 => ($call)(
                $core,
                $target,
                $dev,
                argc,
                $out,
                $pairs[0].0.as_ptr(),
                $pairs[0].1.as_ptr(),
                $pairs[1].0.as_ptr(),
                $pairs[1].1.as_ptr(),
                $pairs[2].0.as_ptr(),
                $pairs[2].1.as_ptr(),
                $pairs[3].0.as_ptr(),
                $pairs[3].1.as_ptr(),
                $pairs[4].0.as_ptr(),
                $pairs[4].1.as_ptr(),
                $pairs[5].0.as_ptr(),
                $pairs[5].1.as_ptr(),
                $pairs[6].0.as_ptr(),
                $pairs[6].1.as_ptr(),
                $pairs[7].0.as_ptr(),
                $pairs[7].1.as_ptr(),
                $pairs[8].0.as_ptr(),
                $pairs[8].1.as_ptr(),
                $pairs[9].0.as_ptr(),
                $pairs[9].1.as_ptr(),
                $pairs[10].0.as_ptr(),
                $pairs[10].1.as_ptr(),
                $pairs[11].0.as_ptr(),
                $pairs[11].1.as_ptr(),
                $pairs[12].0.as_ptr(),
                $pairs[12].1.as_ptr(),
                $pairs[13].0.as_ptr(),
                $pairs[13].1.as_ptr(),
                $pairs[14].0.as_ptr(),
                $pairs[14].1.as_ptr(),
                $pairs[15].0.as_ptr(),
                $pairs[15].1.as_ptr(),
            ),
            _ => return Err(OpenVinoError::runtime("Too many OpenVINO properties for variadic call (max 16).")),
        }
    }};
}

fn c_property_pairs(config: &BTreeMap<String, PropertyValue>) -> Result<Vec<(CString, CString)>> {
    let clean = sanitized_properties(config);
    let mut pairs = Vec::with_capacity(clean.len());
    for (k, v) in clean {
        pairs.push((to_cstring(&k)?, to_cstring(&v.as_property_string())?));
    }
    Ok(pairs)
}

impl OpenVinoRuntime for DynamicOpenVinoRuntime {
    fn available_devices(&self) -> Result<Vec<String>> {
        let mut list = OvAvailableDevicesC { devices: ptr::null_mut(), size: 0 };
        let st = unsafe { (self.core.api.core_get_available_devices)(self.core.raw, &mut list) };
        self.core.api.check(st, "ov_core_get_available_devices")?;
        let mut out = Vec::with_capacity(list.size);
        if !list.devices.is_null() {
            let slice = unsafe { std::slice::from_raw_parts(list.devices, list.size) };
            for &ptr in slice {
                if !ptr.is_null() {
                    out.push(unsafe { CStr::from_ptr(ptr) }.to_string_lossy().into_owned());
                }
            }
        }
        unsafe { (self.core.api.available_devices_free)(&mut list) };
        Ok(out)
    }

    fn get_device_property(&self, device: &str, key: &str) -> Result<String> {
        let c_dev = to_cstring(device)?;
        let c_key = to_cstring(key)?;
        let mut val_ptr = ptr::null_mut();
        let st =
            unsafe { (self.core.api.core_get_property)(self.core.raw, c_dev.as_ptr(), c_key.as_ptr(), &mut val_ptr) };
        self.core.api.check(st, "ov_core_get_property")?;
        Ok(self.core.api.take_ov_string(val_ptr))
    }

    fn set_device_property(&self, device: &str, properties: &BTreeMap<String, PropertyValue>) -> Result<()> {
        let pairs = c_property_pairs(properties)?;
        if pairs.is_empty() {
            return Ok(());
        }
        let c_dev = to_cstring(device)?;
        if let Some(set_props) = self.core.api.core_set_properties {
            let props: Vec<OvPropertyC> =
                pairs.iter().map(|(k, v)| OvPropertyC { key: k.as_ptr(), value: v.as_ptr().cast() }).collect();
            let st = unsafe { set_props(self.core.raw, c_dev.as_ptr(), props.len(), props.as_ptr()) };
            return self.core.api.check(st, "ov_core_set_properties");
        }
        for (k, v) in &pairs {
            let st =
                unsafe { (self.core.api.core_set_property)(self.core.raw, c_dev.as_ptr(), k.as_ptr(), v.as_ptr()) };
            self.core.api.check(st, "ov_core_set_property")?;
        }
        Ok(())
    }

    fn read_model(&self, xml_path: &Path) -> Result<Box<dyn OvModel>> {
        Ok(Box::new(read_model_file(Arc::clone(&self.core), xml_path)?))
    }

    fn read_model_from_memory(&self, xml: &str, weights: &[u8]) -> Result<Box<dyn OvModel>> {
        Ok(Box::new(read_model_memory(Arc::clone(&self.core), xml, Arc::new(weights.to_vec()))?))
    }

    fn compile_model(
        &self,
        model: &dyn OvModel,
        device: &str,
        config: &BTreeMap<String, PropertyValue>,
    ) -> Result<Arc<dyn OvCompiledModel>> {
        let dyn_model = model
            .as_any()
            .downcast_ref::<DynamicModel>()
            .ok_or_else(|| OpenVinoError::runtime("Model does not belong to DynamicOpenVinoRuntime"))?;
        let c_dev = to_cstring(device)?;
        let pairs = c_property_pairs(config)?;
        let mut raw = ptr::null_mut();
        let st = if let Some(compile_props) = self.core.api.core_compile_model_props {
            let props: Vec<OvPropertyC> =
                pairs.iter().map(|(k, v)| OvPropertyC { key: k.as_ptr(), value: v.as_ptr().cast() }).collect();
            unsafe {
                compile_props(
                    self.core.raw,
                    dyn_model.raw,
                    c_dev.as_ptr(),
                    props.len(),
                    if props.is_empty() { ptr::null() } else { props.as_ptr() },
                    &mut raw,
                )
            }
        } else {
            unsafe {
                dispatch_compile_var!(
                    self.core.api.core_compile_model,
                    self.core.raw,
                    dyn_model.raw,
                    c_dev.as_ptr(),
                    &mut raw,
                    pairs
                )
            }
        };
        self.core.api.check(st, "ov_core_compile_model")?;
        Ok(Arc::new(DynamicCompiledModel {
            inner: Arc::new(CompiledModelHandle { api: Arc::clone(&self.core.api), raw }),
        }))
    }

    fn compile_model_from_file(
        &self,
        xml_path: &Path,
        device: &str,
        config: &BTreeMap<String, PropertyValue>,
    ) -> Result<Arc<dyn OvCompiledModel>> {
        let c_dev = to_cstring(device)?;
        let pairs = c_property_pairs(config)?;
        let mut raw = ptr::null_mut();
        let st = if let Some(compile_u_props) = self.core.api.core_compile_model_from_file_unicode_props {
            let wide_path = to_wide_nul(xml_path);
            let props: Vec<OvPropertyC> =
                pairs.iter().map(|(k, v)| OvPropertyC { key: k.as_ptr(), value: v.as_ptr().cast() }).collect();
            unsafe {
                compile_u_props(
                    self.core.raw,
                    wide_path.as_ptr(),
                    c_dev.as_ptr(),
                    props.len(),
                    if props.is_empty() { ptr::null() } else { props.as_ptr() },
                    &mut raw,
                )
            }
        } else if let Some(compile_u) = self.core.api.core_compile_model_from_file_unicode {
            let wide_path = to_wide_nul(xml_path);
            unsafe {
                dispatch_compile_var!(compile_u, self.core.raw, wide_path.as_ptr(), c_dev.as_ptr(), &mut raw, pairs)
            }
        } else {
            let path_str = xml_path
                .to_str()
                .ok_or_else(|| OpenVinoError::runtime(format!("Non-UTF8 model path: {}", xml_path.display())))?;
            let c_path = to_cstring(path_str)?;
            if let Some(compile_props) = self.core.api.core_compile_model_from_file_props {
                let props: Vec<OvPropertyC> =
                    pairs.iter().map(|(k, v)| OvPropertyC { key: k.as_ptr(), value: v.as_ptr().cast() }).collect();
                unsafe {
                    compile_props(
                        self.core.raw,
                        c_path.as_ptr(),
                        c_dev.as_ptr(),
                        props.len(),
                        if props.is_empty() { ptr::null() } else { props.as_ptr() },
                        &mut raw,
                    )
                }
            } else {
                unsafe {
                    dispatch_compile_var!(
                        self.core.api.core_compile_model_from_file,
                        self.core.raw,
                        c_path.as_ptr(),
                        c_dev.as_ptr(),
                        &mut raw,
                        pairs
                    )
                }
            }
        };
        self.core.api.check(st, "ov_core_compile_model_from_file")?;
        Ok(Arc::new(DynamicCompiledModel {
            inner: Arc::new(CompiledModelHandle { api: Arc::clone(&self.core.api), raw }),
        }))
    }

    fn create_host_tensor(
        &self,
        device: &str,
        element_type: ElementType,
        shape: &[usize],
    ) -> Result<Arc<Mutex<Box<dyn OvTensor>>>> {
        if device != "CPU"
            && let (Some(get_ctx), Some(create_host), Some(free_ctx)) = (
                self.core.api.core_get_default_context,
                self.core.api.remote_context_create_host_tensor,
                self.core.api.remote_context_free,
            )
        {
            let c_dev = to_cstring(device)?;
            let mut ctx = ptr::null_mut();
            let st = unsafe { get_ctx(self.core.raw, c_dev.as_ptr(), &mut ctx) };
            self.core.api.check(st, "ov_core_get_default_context")?;
            let ctx_guard = RemoteContextGuard { _api: Arc::clone(&self.core.api), raw: ctx, free_fn: free_ctx };
            let shape_guard = ShapeGuard::new(Arc::clone(&self.core.api), shape)?;
            let mut raw = ptr::null_mut();
            let st2 = unsafe { create_host(ctx_guard.raw, element_type as u32, shape_guard.raw, &mut raw) };
            drop(ctx_guard);
            self.core.api.check(st2, "ov_remote_context_create_host_tensor")?;
            return Ok(Arc::new(Mutex::new(Box::new(DynamicTensor {
                api: Arc::clone(&self.core.api),
                raw,
                shape: shape.to_vec(),
                element_type,
            }))));
        }
        let tensor = DynamicTensor::allocated(Arc::clone(&self.core.api), element_type, shape)?;
        Ok(Arc::new(Mutex::new(Box::new(tensor))))
    }
}

/// In-memory `OvTensor` shared across fake inference requests (used in unit tests).
#[derive(Clone, Debug)]
pub struct MemoryOvTensor {
    pub data: TensorData,
}

impl MemoryOvTensor {
    pub fn zeros(element_type: ElementType, shape: Vec<usize>) -> Arc<Mutex<Box<dyn OvTensor>>> {
        Arc::new(Mutex::new(Box::new(Self { data: TensorData::zeros(element_type, shape) })))
    }
}

impl OvTensor for MemoryOvTensor {
    fn shape(&self) -> Vec<usize> {
        self.data.shape.clone()
    }

    fn element_type(&self) -> ElementType {
        self.data.element_type
    }

    fn read_bytes(&self) -> Result<Vec<u8>> {
        Ok(self.data.bytes.clone())
    }

    fn write_bytes(&mut self, bytes: &[u8]) -> Result<()> {
        if bytes.len() > self.data.bytes.len() {
            return Err(OpenVinoError::runtime("Write exceeds MemoryOvTensor capacity"));
        }
        self.data.bytes[..bytes.len()].copy_from_slice(bytes);
        Ok(())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sanitized_properties_drops_telemetry_and_preserves_npu_turbo() {
        let mut props = BTreeMap::new();
        props.insert("NPU_TURBO".to_owned(), PropertyValue::from("YES"));
        props.insert("MODEL_PRIORITY".to_owned(), PropertyValue::from("HIGH"));
        props.insert("ENABLE_TELEMETRY".to_owned(), PropertyValue::from("YES"));
        props.insert("OPENVINO_TELEMETRY_OPT_IN".to_owned(), PropertyValue::from("1"));
        let clean = sanitized_properties(&props);
        assert_eq!(clean.len(), 2);
        assert_eq!(clean["NPU_TURBO"], PropertyValue::from("YES"));
        assert_eq!(clean["MODEL_PRIORITY"], PropertyValue::from("HIGH"));
    }

    #[test]
    fn dynamic_runtime_reports_missing_dll_cleanly() {
        let err = DynamicOpenVinoRuntime::load(Path::new("C:\\nonexistent\\openvino_c.dll")).err().unwrap();
        assert!(err.to_string().contains("missing"));
    }

    #[test]
    fn element_type_maps_to_expected_c_and_ir_codes() {
        assert_eq!(ElementType::F32 as u32, 4);
        assert_eq!(ElementType::F16 as u32, 3);
        assert_eq!(ElementType::I8 as u32, 7);
        assert_eq!(ElementType::I32 as u32, 9);
        assert_eq!(ElementType::I64 as u32, 10);
        assert_eq!(ElementType::F32.ir_type_name(), "f32");
        assert_eq!(ElementType::F32.ir_precision(), "FP32");
        assert_eq!(ElementType::Boolean.ir_type_name(), "boolean");
        assert_eq!(ElementType::Boolean.ir_precision(), "BOOL");
        assert_eq!(ElementType::Dynamic.ir_precision(), "UNSPECIFIED");
    }

    #[test]
    fn tensor_data_validate_byte_len_rejects_mismatches_and_overflow() {
        let ok = TensorData::from_f32(vec![2, 3], &[0.0; 6]);
        assert_eq!(ok.validate_byte_len().unwrap(), 24);
        let scalar = TensorData::from_i64(vec![], &[42]);
        assert_eq!(scalar.validate_byte_len().unwrap(), 8);
        let bad = TensorData { shape: vec![2, 3], element_type: ElementType::F32, bytes: vec![0; 12] };
        assert!(bad.validate_byte_len().is_err());
        let overflow = TensorData { shape: vec![usize::MAX, 2], element_type: ElementType::F32, bytes: Vec::new() };
        assert!(overflow.validate_byte_len().is_err());
        let dyn_t = TensorData { shape: vec![1], element_type: ElementType::Dynamic, bytes: vec![0] };
        assert!(dyn_t.validate_byte_len().is_err());
    }
}
