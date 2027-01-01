//! OpenVINO Cohere Transcribe 2.0 & 2.0 Nano adapter: single-layer ping-pong, `ct_begin`/`ct_finish`/`ct_read`, and background bring-up.

use std::collections::BTreeMap;
use std::ffi::{CStr, c_float, c_int, c_void};
use std::os::windows::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicI32, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;

use windows::Win32::Foundation::{FreeLibrary, HMODULE};
use windows::Win32::System::LibraryLoader::{
    GetProcAddress, LOAD_LIBRARY_SEARCH_DEFAULT_DIRS, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR, LoadLibraryExW,
};
use windows::core::{HSTRING, PCSTR};

use crate::cohere_graph::{CohereLayers, LayerTensor, VERSION, X_SCALE};
use crate::devices::{CPU, GraphVariant, NPU, compared_before, npu_config, saved_as, shown, trusted};
use crate::int8_weights::{f16_slice_to_f32, f32_slice_to_f16};
use crate::runtime::{ElementType, OpenVinoRuntime, OvCompiledModel, OvInferRequest, OvTensor, PropertyValue};
use crate::{OpenVinoError, Result};

/// Fixed row buckets (80 ms each) up to 35 s.
pub const LENGTHS: &[usize] = &[32, 64, 128, 192, 256, 320, 448];
const NANO_MAX_WIDTH: usize = 768;
const SAMPLES_PER_ROW: usize = 1280;

/// Fixed lengths to compile for an encoder of `width`: Nano (`<= 768`) skips 32 rows where 64 is faster on NPU.
pub fn lengths_for(width: usize) -> Vec<usize> {
    if (64..=NANO_MAX_WIDTH).contains(&width) {
        LENGTHS.iter().copied().filter(|&rows| rows >= 64).collect()
    } else {
        LENGTHS.to_vec()
    }
}

/// Exact NPU compile options for Cohere's single-layer ping-pong graph.
pub fn cohere_npu_config() -> BTreeMap<String, PropertyValue> {
    let mut cfg = npu_config();
    cfg.insert("PERFORMANCE_HINT".to_owned(), PropertyValue::from("LATENCY"));
    cfg.insert("NPU_COMPILER_TYPE".to_owned(), PropertyValue::from("PLUGIN"));
    cfg.insert(
        "NPU_COMPILATION_MODE_PARAMS".to_owned(),
        PropertyValue::from("compute-layers-with-higher-precision=RMS"),
    );
    cfg.insert("NPU_COMPILER_DYNAMIC_QUANTIZATION".to_owned(), PropertyValue::from("YES"));
    cfg.insert("NPU_RUN_INFERENCES_SEQUENTIALLY".to_owned(), PropertyValue::from("YES"));
    cfg
}

/// Coordination interface to Cohere's CPU engine (`native/cpu/ct_cpu.c`: `ct_begin`, `ct_finish`, `ct_read`, `ct_listen`).
pub trait CohereCpuBackend: Send + Sync {
    fn listen(&self, samples: &[f32], drop_flag: Option<&AtomicI32>) -> Result<(Vec<f32>, usize)>;
    fn ct_begin(&self, samples: &[f32], x_out: &mut [f32]) -> Result<usize>;
    fn ct_finish(&self, x: &[f32], rows: usize) -> Result<(Vec<f32>, usize)>;
    fn ct_read(&self, tokens: &[i32], start: usize, rows: usize) -> Result<Vec<f32>>;
    fn vocabulary_size(&self) -> usize;
    fn output_width(&self) -> usize;

    /// Opens an independent engine handle for background NPU verification without contending on live dictation.
    fn open_independent(&self) -> Result<Option<Box<dyn CohereCpuBackend>>> {
        Ok(None)
    }
}

type FnCtOpen = unsafe extern "C" fn(*const u16, c_int) -> *mut c_void;
type FnCtClose = unsafe extern "C" fn(*mut c_void);
type FnCtListen = unsafe extern "C" fn(*mut c_void, *const c_float, c_int, *mut c_float, *const c_int) -> c_int;
type FnCtBegin = unsafe extern "C" fn(*mut c_void, *const c_float, c_int, *mut c_float) -> c_int;
type FnCtFinish = unsafe extern "C" fn(*mut c_void, *const c_float, c_int, *mut c_float) -> c_int;
type FnCtRead = unsafe extern "C" fn(*mut c_void, *const c_int, c_int, c_int, c_int, *mut c_float) -> c_int;
type FnCtVocabulary = unsafe extern "C" fn(*mut c_void) -> c_int;

struct CtCpuApi {
    module: HMODULE,
    open: FnCtOpen,
    close: FnCtClose,
    listen: FnCtListen,
    begin: FnCtBegin,
    finish: FnCtFinish,
    read: FnCtRead,
    vocabulary: FnCtVocabulary,
}

unsafe impl Send for CtCpuApi {}
unsafe impl Sync for CtCpuApi {}

impl Drop for CtCpuApi {
    fn drop(&mut self) {
        let _ = unsafe { FreeLibrary(self.module) };
    }
}

struct CtModuleGuard(Option<HMODULE>);

impl Drop for CtModuleGuard {
    fn drop(&mut self) {
        if let Some(m) = self.0.take() {
            let _ = unsafe { FreeLibrary(m) };
        }
    }
}

/// Live `ct_cpu_*.dll` backend implementing `ct_begin`, `ct_finish`, `ct_read`, and `ct_listen`.
pub struct DynamicCtCpuEngine {
    api: Arc<CtCpuApi>,
    handle: Mutex<*mut c_void>,
    dll_path: PathBuf,
    packed_path: PathBuf,
    threads: i32,
    out_width: usize,
    vocab: usize,
}

unsafe impl Send for DynamicCtCpuEngine {}
unsafe impl Sync for DynamicCtCpuEngine {}

impl Drop for DynamicCtCpuEngine {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.handle.lock()
            && !guard.is_null()
        {
            unsafe { (self.api.close)(*guard) };
            *guard = std::ptr::null_mut();
        }
    }
}

impl DynamicCtCpuEngine {
    pub fn open(dll_path: &Path, packed: &Path, threads: i32, out_width: usize) -> Result<Self> {
        if !dll_path.is_file() {
            return Err(OpenVinoError::runtime(format!("Cohere CPU library is missing ({}).", dll_path.display())));
        }
        let flags = LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS;
        let module = unsafe { LoadLibraryExW(&HSTRING::from(dll_path), None, flags) }
            .map_err(|e| OpenVinoError::runtime(format!("{} didn't load: {}", dll_path.display(), e.message())))?;
        let mut module_guard = CtModuleGuard(Some(module));
        let sym = |name: &CStr| -> Result<*const c_void> {
            unsafe { GetProcAddress(module, PCSTR(name.as_ptr().cast())) }
                .map(|f| f as *const c_void)
                .ok_or_else(|| OpenVinoError::runtime(format!("ct_cpu DLL lacks {}", name.to_string_lossy())))
        };
        let api = Arc::new(unsafe {
            CtCpuApi {
                module,
                open: std::mem::transmute::<*const c_void, FnCtOpen>(sym(c"ct_open")?),
                close: std::mem::transmute::<*const c_void, FnCtClose>(sym(c"ct_close")?),
                listen: std::mem::transmute::<*const c_void, FnCtListen>(sym(c"ct_listen")?),
                begin: std::mem::transmute::<*const c_void, FnCtBegin>(sym(c"ct_begin")?),
                finish: std::mem::transmute::<*const c_void, FnCtFinish>(sym(c"ct_finish")?),
                read: std::mem::transmute::<*const c_void, FnCtRead>(sym(c"ct_read")?),
                vocabulary: std::mem::transmute::<*const c_void, FnCtVocabulary>(sym(c"ct_vocabulary")?),
            }
        });
        module_guard.0 = None;
        let wide: Vec<u16> = packed.as_os_str().encode_wide().chain(std::iter::once(0)).collect();
        let handle = unsafe { (api.open)(wide.as_ptr(), threads) };
        if handle.is_null() {
            return Err(OpenVinoError::damaged_model(format!("ct_open failed for {}", packed.display())));
        }
        let vocab_raw = unsafe { (api.vocabulary)(handle) };
        if vocab_raw <= 0 {
            unsafe { (api.close)(handle) };
            return Err(OpenVinoError::damaged_model(format!(
                "ct_vocabulary returned invalid size {vocab_raw} for {}",
                packed.display()
            )));
        }
        Ok(Self {
            api,
            handle: Mutex::new(handle),
            dll_path: dll_path.to_path_buf(),
            packed_path: packed.to_path_buf(),
            threads,
            out_width,
            vocab: vocab_raw as usize,
        })
    }
}

impl CohereCpuBackend for DynamicCtCpuEngine {
    fn listen(&self, samples: &[f32], drop_flag: Option<&AtomicI32>) -> Result<(Vec<f32>, usize)> {
        let max_rows = *LENGTHS.last().unwrap();
        let mut out = vec![0.0_f32; max_rows * self.out_width];
        let drop_ptr = drop_flag.map_or(std::ptr::null(), |f| f.as_ptr().cast_const());
        let handle = self.handle.lock().map_err(|_| OpenVinoError::runtime("ct_cpu lock poisoned"))?;
        let rows =
            unsafe { (self.api.listen)(*handle, samples.as_ptr(), samples.len() as c_int, out.as_mut_ptr(), drop_ptr) };
        if rows < 0 {
            return Err(OpenVinoError::runtime(format!("ct_listen failed with status {rows}")));
        }
        let rows = rows as usize;
        if rows > max_rows {
            return Err(OpenVinoError::runtime(format!(
                "ct_listen returned {rows} rows, exceeding capacity {max_rows}"
            )));
        }
        out.truncate(rows * self.out_width);
        Ok((out, rows))
    }

    fn ct_begin(&self, samples: &[f32], x_out: &mut [f32]) -> Result<usize> {
        let handle = self.handle.lock().map_err(|_| OpenVinoError::runtime("ct_cpu lock poisoned"))?;
        let rows = unsafe { (self.api.begin)(*handle, samples.as_ptr(), samples.len() as c_int, x_out.as_mut_ptr()) };
        if rows < 0 {
            return Err(OpenVinoError::runtime(format!("ct_begin failed with status {rows}")));
        }
        Ok(rows as usize)
    }

    fn ct_finish(&self, x: &[f32], rows: usize) -> Result<(Vec<f32>, usize)> {
        let mut out = vec![0.0_f32; rows * self.out_width];
        let handle = self.handle.lock().map_err(|_| OpenVinoError::runtime("ct_cpu lock poisoned"))?;
        let got = unsafe { (self.api.finish)(*handle, x.as_ptr(), rows as c_int, out.as_mut_ptr()) };
        if got < 0 {
            return Err(OpenVinoError::runtime(format!("ct_finish failed with status {got}")));
        }
        let got = got as usize;
        if got > rows {
            return Err(OpenVinoError::runtime(format!("ct_finish returned {got} rows, exceeding input {rows}")));
        }
        out.truncate(got * self.out_width);
        Ok((out, got))
    }

    fn ct_read(&self, tokens: &[i32], start: usize, rows: usize) -> Result<Vec<f32>> {
        if rows == 0 || rows > tokens.len() {
            return Err(OpenVinoError::runtime(format!(
                "ct_read requires 1 <= rows <= tokens.len() (got rows={rows}, tokens={})",
                tokens.len()
            )));
        }
        let out_len = rows
            .checked_mul(self.vocab)
            .ok_or_else(|| OpenVinoError::runtime("ct_read output buffer size overflow"))?;
        let mut scores = vec![0.0_f32; out_len];
        let handle = self.handle.lock().map_err(|_| OpenVinoError::runtime("ct_cpu lock poisoned"))?;
        let ok = unsafe {
            (self.api.read)(
                *handle,
                tokens.as_ptr(),
                tokens.len() as c_int,
                start as c_int,
                rows as c_int,
                scores.as_mut_ptr(),
            )
        };
        if ok != rows as c_int {
            return Err(OpenVinoError::runtime(format!("ct_read failed: returned {ok}, expected {rows}")));
        }
        Ok(scores)
    }

    fn vocabulary_size(&self) -> usize {
        self.vocab
    }

    fn output_width(&self) -> usize {
        self.out_width
    }

    fn open_independent(&self) -> Result<Option<Box<dyn CohereCpuBackend>>> {
        Ok(Some(Box::new(Self::open(&self.dll_path, &self.packed_path, self.threads, self.out_width)?)))
    }
}

type SharedTensor = Arc<Mutex<Box<dyn OvTensor>>>;
type LayerWeightMap = BTreeMap<String, SharedTensor>;

struct PingPongPass {
    compiled: Arc<dyn OvCompiledModel>,
    tensors: [SharedTensor; 2],
    heard: SharedTensor,
    requests: Vec<Box<dyn OvInferRequest>>,
    rows_capacity: usize,
    width: usize,
    last_len: usize,
    x_f16_buf: Vec<u16>,
    heard_f16_buf: Vec<u16>,
}

impl PingPongPass {
    fn new(
        compiled: Arc<dyn OvCompiledModel>,
        layer_weights: &[LayerWeightMap],
        tensors: [SharedTensor; 2],
        heard: SharedTensor,
        rows_capacity: usize,
        width: usize,
    ) -> Result<Self> {
        let x_f16_buf = vec![0_u16; rows_capacity * width];
        let heard_f16_buf = vec![0_u16; rows_capacity];
        tensors[0].lock().unwrap().write_bytes(&vec![0_u8; rows_capacity * width * 2])?;
        heard.lock().unwrap().write_bytes(&vec![0_u8; rows_capacity * 2])?;

        let mut requests = Vec::with_capacity(layer_weights.len());
        for (at, weights) in layer_weights.iter().enumerate() {
            let mut req = compiled.create_infer_request()?;
            for (name, tensor) in weights {
                req.set_shared_tensor(name, Arc::clone(tensor))?;
            }
            req.set_shared_tensor("x", Arc::clone(&tensors[at % 2]))?;
            req.set_shared_tensor("heard", Arc::clone(&heard))?;
            req.set_shared_output_tensor(0, Arc::clone(&tensors[(at + 1) % 2]))?;
            requests.push(req);
        }
        Ok(Self { compiled, tensors, heard, requests, rows_capacity, width, last_len: 0, x_f16_buf, heard_f16_buf })
    }

    fn run(&mut self, x: &[f32], num_rows: usize) -> Result<Vec<f32>> {
        if num_rows > self.rows_capacity {
            return Err(OpenVinoError::runtime(format!(
                "Cohere pass got {num_rows} rows, capacity is {}",
                self.rows_capacity
            )));
        }
        let scaled: Vec<f32> = x[..num_rows * self.width].iter().map(|&v| v * X_SCALE).collect();
        let f16_in = f32_slice_to_f16(&scaled);
        self.x_f16_buf[..num_rows * self.width].copy_from_slice(&f16_in);
        if num_rows < self.last_len {
            self.x_f16_buf[num_rows * self.width..self.last_len * self.width].fill(0);
        }
        let x_bytes: Vec<u8> = self.x_f16_buf.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.tensors[0].lock().unwrap().write_bytes(&x_bytes)?;

        if num_rows != self.last_len {
            let one_f16 = crate::int8_weights::f32_to_f16(1.0);
            if num_rows > self.last_len {
                self.heard_f16_buf[self.last_len..num_rows].fill(one_f16);
            } else {
                self.heard_f16_buf[num_rows..self.last_len].fill(0);
            }
            let h_bytes: Vec<u8> = self.heard_f16_buf.iter().flat_map(|v| v.to_le_bytes()).collect();
            self.heard.lock().unwrap().write_bytes(&h_bytes)?;
            self.last_len = num_rows;
        }

        for req in &mut self.requests {
            req.start_async()?;
        }
        for req in &mut self.requests {
            req.wait()?;
        }

        let out_slot = self.requests.len() % 2;
        let out_bytes = self.tensors[out_slot].lock().unwrap().read_bytes()?;
        let out_u16: Vec<u16> =
            out_bytes[..num_rows * self.width * 2].chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
        let scale_out = 1.0 / X_SCALE;
        Ok(f16_slice_to_f32(&out_u16).into_iter().map(|v| v * scale_out).collect())
    }
}

/// Cohere encoder layers compiled for one or more fixed row lengths using shared weight host tensors.
pub struct LayersOnNpu {
    runtime: Arc<dyn OpenVinoRuntime>,
    layers: CohereLayers,
    packed_path: PathBuf,
    cache_folder: PathBuf,
    device: String,
    config: BTreeMap<String, PropertyValue>,
    whole: bool,
    layer_weights: Vec<LayerWeightMap>,
    passes: Mutex<BTreeMap<usize, PingPongPass>>,
}

impl LayersOnNpu {
    pub fn new(
        runtime: Arc<dyn OpenVinoRuntime>,
        packed_path: PathBuf,
        cache_folder: PathBuf,
        device: String,
        config: BTreeMap<String, PropertyValue>,
        whole: bool,
    ) -> Result<Self> {
        let layers = CohereLayers::open(&packed_path)?;
        let layer_weights = if whole {
            vec![BTreeMap::new()]
        } else {
            let mut all = Vec::with_capacity(layers.count);
            for l in 0..layers.count {
                let raw = layers.weights(l)?;
                let mut placed = BTreeMap::new();
                for (name, tensor) in raw {
                    let (elem, shape, bytes): (ElementType, Vec<usize>, Vec<u8>) = match tensor {
                        LayerTensor::I8 { shape, data } => {
                            (ElementType::I8, shape, data.into_iter().map(|v| v as u8).collect())
                        }
                        LayerTensor::F32 { shape, data } => {
                            let f16 = f32_slice_to_f16(&data);
                            let b: Vec<u8> = f16.into_iter().flat_map(|v| v.to_le_bytes()).collect();
                            (ElementType::F16, shape, b)
                        }
                    };
                    let host_t = runtime.create_host_tensor(&device, elem, &shape)?;
                    host_t.lock().unwrap().write_bytes(&bytes)?;
                    placed.insert(name, host_t);
                }
                all.push(placed);
            }
            all
        };

        Ok(Self {
            runtime,
            layers,
            packed_path,
            cache_folder,
            device,
            config,
            whole,
            layer_weights,
            passes: Mutex::new(BTreeMap::new()),
        })
    }

    pub fn width(&self) -> usize {
        self.layers.width
    }

    pub fn layer_count(&self) -> usize {
        self.layers.count
    }

    pub fn execution_device(&self) -> String {
        let g = self.passes.lock().unwrap();
        if let Some(pass) = g.values().next()
            && let Ok(reported) = pass.compiled.get_property("EXECUTION_DEVICES")
        {
            return shown(&reported);
        }
        shown(&self.device)
    }

    pub fn saved_blob(&self, rows: usize) -> Result<PathBuf> {
        Ok(self.options(rows)?.1)
    }

    fn options(&self, rows: usize) -> Result<(BTreeMap<String, PropertyValue>, PathBuf)> {
        let variant = GraphVariant::Cohere {
            version: VERSION,
            rows: rows as i64,
            all_layers_count: self.whole.then_some(self.layers.count),
        };
        saved_as(&self.cache_folder, &self.packed_path, &self.device, &self.config, &variant)
    }

    pub fn add(&self, rows: usize) -> Result<()> {
        let all_ids: Option<Vec<usize>> = self.whole.then(|| (0..self.layers.count).collect());
        let ir = self.layers.build_graph(rows, all_ids.as_deref())?;
        let model = self.runtime.read_model_from_memory(&ir.xml, &ir.bin)?;
        let (opts, _) = self.options(rows)?;
        let compiled = self.runtime.compile_model(model.as_ref(), &self.device, &opts)?;

        let t0 = self.runtime.create_host_tensor(&self.device, ElementType::F16, &[1, rows, self.layers.width])?;
        let t1 = self.runtime.create_host_tensor(&self.device, ElementType::F16, &[1, rows, self.layers.width])?;
        let heard = self.runtime.create_host_tensor(&self.device, ElementType::F16, &[1, rows])?;
        let pass = PingPongPass::new(compiled, &self.layer_weights, [t0, t1], heard, rows, self.layers.width)?;
        self.passes.lock().unwrap().insert(rows, pass);
        Ok(())
    }

    pub fn run(&self, x: &[f32], num_rows: usize) -> Result<Vec<f32>> {
        let mut g = self.passes.lock().unwrap();
        let bucket = *g
            .keys()
            .find(|&&r| r >= num_rows)
            .ok_or_else(|| OpenVinoError::runtime(format!("No Cohere NPU length >= {num_rows}")))?;
        g.get_mut(&bucket).unwrap().run(x, num_rows)
    }
}

/// Generates the 120 Hz swelling sawtooth buzz used to verify Cohere NPU vs CPU agreement.
pub fn verification_buzz(rows: usize) -> Vec<f32> {
    let count = (rows * 7 / 8) * SAMPLES_PER_ROW;
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let t = i as f32 / 16_000.0;
        let saw = 2.0 * ((120.0 * t) % 1.0) - 1.0;
        let env = (4.0 * std::f32::consts::PI * t).sin().abs();
        out.push(0.2 * saw * env);
    }
    out
}

struct CohereState {
    layers: Option<Arc<LayersOnNpu>>,
    note: Option<String>,
    disposed: bool,
}

/// Factory resolving the OpenVINO runtime lazily on the background bring-up thread.
pub type RuntimeFactory = Arc<dyn Fn() -> Result<Arc<dyn OpenVinoRuntime>> + Send + Sync>;

/// OpenVINO Cohere adapter serving immediately on CPU while bringing NPU encoder layers up in the background.
pub struct OpenVinoCohereAdapter {
    runtime_factory: RuntimeFactory,
    cpu: Arc<dyn CohereCpuBackend>,
    packed_path: PathBuf,
    cache_folder: PathBuf,
    device: String,
    config: BTreeMap<String, PropertyValue>,
    target_lengths: Vec<usize>,
    state: Arc<Mutex<CohereState>>,
    settled: Arc<AtomicBool>,
    bring_up_thread: Mutex<Option<thread::JoinHandle<()>>>,
}

impl OpenVinoCohereAdapter {
    pub fn new(
        runtime: Arc<dyn OpenVinoRuntime>,
        cpu: Arc<dyn CohereCpuBackend>,
        packed_path: PathBuf,
        cache_folder: PathBuf,
    ) -> Result<Self> {
        Self::with_lazy_runtime(Arc::new(move || Ok(Arc::clone(&runtime))), cpu, packed_path, cache_folder)
    }

    /// Creates an adapter that resolves OpenVINO inside the background bring-up thread so CPU serving
    /// starts immediately even if `openvino_c.dll` is missing or fails to load.
    pub fn with_lazy_runtime(
        runtime_factory: RuntimeFactory,
        cpu: Arc<dyn CohereCpuBackend>,
        packed_path: PathBuf,
        cache_folder: PathBuf,
    ) -> Result<Self> {
        let layers_meta = CohereLayers::open(&packed_path)?;
        let target_lengths = lengths_for(layers_meta.width);
        Ok(Self {
            runtime_factory,
            cpu,
            packed_path,
            cache_folder,
            device: NPU.to_owned(),
            config: cohere_npu_config(),
            target_lengths,
            state: Arc::new(Mutex::new(CohereState { layers: None, note: None, disposed: false })),
            settled: Arc::new(AtomicBool::new(false)),
            bring_up_thread: Mutex::new(None),
        })
    }

    pub fn with_lengths(mut self, lengths: Vec<usize>) -> Self {
        self.target_lengths = lengths;
        self
    }

    /// Starts background NPU bring-up while immediately serving requests via CPU.
    pub fn start_bring_up(&self) {
        let runtime_factory = Arc::clone(&self.runtime_factory);
        let cpu = Arc::clone(&self.cpu);
        let packed = self.packed_path.clone();
        let cache = self.cache_folder.clone();
        let device = self.device.clone();
        let config = self.config.clone();
        let target_lengths = self.target_lengths.clone();
        let state = Arc::clone(&self.state);
        let settled = Arc::clone(&self.settled);

        let handle = thread::Builder::new()
            .name("cohere-npu-bring-up".into())
            .spawn(move || {
                let res = (runtime_factory)().and_then(|runtime| {
                    build_and_verify_layers(
                        runtime,
                        cpu.as_ref(),
                        packed,
                        cache,
                        device,
                        config,
                        &target_lengths,
                        &state,
                    )
                });
                let mut g = state.lock().unwrap();
                if !g.disposed {
                    match res {
                        Ok(Some(layers)) => {
                            g.layers = Some(layers);
                            g.note = None;
                        }
                        Ok(None) => {}
                        Err(err) => {
                            log::warn!("Cohere NPU bring-up failed, staying on CPU: {err}");
                            g.note = Some(format!(
                                "Your NPU couldn't run the model, so your processor took over. {}",
                                err.in_words()
                            ));
                        }
                    }
                }
                settled.store(true, Ordering::Release);
            })
            .ok();
        *self.bring_up_thread.lock().unwrap() = handle;
    }

    pub fn wait_for_bring_up(&self) {
        if let Some(h) = self.bring_up_thread.lock().unwrap().take() {
            let _ = h.join();
        }
    }

    pub fn encoder_device(&self) -> String {
        let g = self.state.lock().unwrap();
        g.layers.as_ref().map_or_else(|| CPU.to_owned(), |l| l.execution_device())
    }

    pub fn device_note(&self) -> Option<String> {
        self.state.lock().unwrap().note.clone()
    }

    /// Runs Cohere's front-end + encoder + back-end, using NPU layers when live and falling back to CPU on error.
    pub fn listen(&self, samples: &[f32], drop_flag: Option<&AtomicI32>) -> Result<(Vec<f32>, usize)> {
        if drop_flag.is_some_and(|f| f.load(Ordering::Relaxed) != 0) {
            return Ok((Vec::new(), 0));
        }
        let layers_opt = self.state.lock().unwrap().layers.clone();
        if let Some(layers) = layers_opt {
            match listen_with_layers(self.cpu.as_ref(), layers.as_ref(), samples, drop_flag) {
                Ok(res) => return Ok(res),
                Err(err) if err.is_device_error() => {
                    log::warn!("Cohere NPU stopped working, falling back to CPU: {err}");
                    let mut g = self.state.lock().unwrap();
                    g.layers = None;
                    g.note = Some(format!("Your NPU stopped working, so your processor took over. {}", err.in_words()));
                }
                Err(err) => return Err(err),
            }
        }
        self.cpu.listen(samples, drop_flag)
    }

    /// Runs decoder step `ct_read` through the CPU engine.
    pub fn read_logits(&self, tokens: &[i32], start: usize, rows: usize) -> Result<Vec<f32>> {
        self.cpu.ct_read(tokens, start, rows)
    }

    pub fn dispose(&self) {
        {
            let mut g = self.state.lock().unwrap();
            g.disposed = true;
            g.layers = None;
            g.note = None;
        }
        self.wait_for_bring_up();
    }
}

fn listen_with_layers(
    cpu: &dyn CohereCpuBackend,
    layers: &LayersOnNpu,
    samples: &[f32],
    drop_flag: Option<&AtomicI32>,
) -> Result<(Vec<f32>, usize)> {
    let max_rows = *LENGTHS.last().unwrap();
    let mut x_buf = vec![0.0_f32; max_rows * layers.width()];
    let rows = cpu.ct_begin(samples, &mut x_buf)?;
    if rows == 0 || drop_flag.is_some_and(|f| f.load(Ordering::Relaxed) != 0) {
        return Ok((Vec::new(), 0));
    }
    let after = layers.run(&x_buf[..rows * layers.width()], rows)?;
    if drop_flag.is_some_and(|f| f.load(Ordering::Relaxed) != 0) {
        return Ok((Vec::new(), 0));
    }
    cpu.ct_finish(&after, rows)
}

#[allow(clippy::too_many_arguments)]
fn build_and_verify_layers(
    runtime: Arc<dyn OpenVinoRuntime>,
    cpu: &dyn CohereCpuBackend,
    packed: PathBuf,
    cache: PathBuf,
    device: String,
    config: BTreeMap<String, PropertyValue>,
    target_lengths: &[usize],
    state: &Arc<Mutex<CohereState>>,
) -> Result<Option<Arc<LayersOnNpu>>> {
    let layers = Arc::new(LayersOnNpu::new(runtime, packed, cache, device, config, false)?);
    for &rows in target_lengths {
        if state.lock().unwrap().disposed {
            return Ok(None);
        }
        let saved = layers.saved_blob(rows)?;
        if !compared_before(&saved) {
            state.lock().unwrap().note = Some(
                "Getting your NPU ready for the first time. Your processor is doing the work until then.".to_owned(),
            );
        }
        layers.add(rows)?;
        let ok = trusted(
            &saved,
            || {
                let buzz = verification_buzz(rows);
                // Open an independent CPU handle beside the live dictation handle when supported.
                let owned = cpu.open_independent()?;
                let verifier: &dyn CohereCpuBackend = owned.as_deref().unwrap_or(cpu);
                let (heard, got_rows) = listen_with_layers(verifier, layers.as_ref(), &buzz, None)?;
                Ok((heard, vec![got_rows, verifier.output_width()]))
            },
            || {
                let buzz = verification_buzz(rows);
                let owned = cpu.open_independent()?;
                let verifier: &dyn CohereCpuBackend = owned.as_deref().unwrap_or(cpu);
                let (heard, got_rows) = verifier.listen(&buzz, None)?;
                Ok((heard, vec![got_rows, verifier.output_width()]))
            },
        )?;
        if !ok {
            return Err(OpenVinoError::runtime("Its results were wrong."));
        }
    }
    if state.lock().unwrap().disposed {
        return Ok(None);
    }
    Ok(Some(layers))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cohere_graph::write_tiny_cohere_pack;
    use crate::runtime::{MemoryOvTensor, OvModel, TensorData};
    use std::any::Any;
    use std::sync::atomic::AtomicUsize;

    struct FakeCohereModel;
    impl OvModel for FakeCohereModel {
        fn friendly_name(&self) -> String {
            "cohere-layers".into()
        }
        fn clone_model(&self) -> Result<Box<dyn OvModel>> {
            Ok(Box::new(Self))
        }
        fn reshape(&mut self, _: &BTreeMap<String, Vec<i64>>) -> Result<()> {
            Ok(())
        }
        fn as_any(&self) -> &dyn Any {
            self
        }
    }

    struct FakeCohereCompiled {
        device: String,
        scale_per_layer: f32,
        broken: Arc<AtomicBool>,
        passes: Arc<AtomicUsize>,
    }

    impl OvCompiledModel for FakeCohereCompiled {
        fn get_property(&self, key: &str) -> Result<String> {
            if key == "EXECUTION_DEVICES" { Ok(self.device.clone()) } else { Ok(String::new()) }
        }
        fn output_names(&self) -> Result<Vec<String>> {
            Ok(vec!["y".into()])
        }
        fn input_shape(&self, _: &str) -> Result<Vec<usize>> {
            Ok(vec![1, 64, 64])
        }
        fn create_infer_request(&self) -> Result<Box<dyn OvInferRequest>> {
            Ok(Box::new(FakePingPongReq {
                scale: self.scale_per_layer,
                broken: Arc::clone(&self.broken),
                passes: Arc::clone(&self.passes),
                x_in: None,
                y_out: None,
            }))
        }
    }

    struct FakePingPongReq {
        scale: f32,
        broken: Arc<AtomicBool>,
        passes: Arc<AtomicUsize>,
        x_in: Option<Arc<Mutex<Box<dyn OvTensor>>>>,
        y_out: Option<Arc<Mutex<Box<dyn OvTensor>>>>,
    }

    impl OvInferRequest for FakePingPongReq {
        fn set_tensor(&mut self, _: &str, _: &TensorData) -> Result<()> {
            Ok(())
        }
        fn set_input_tensor_by_index(&mut self, _: usize, _: &TensorData) -> Result<()> {
            Ok(())
        }
        fn set_shared_tensor(&mut self, name: &str, tensor: Arc<Mutex<Box<dyn OvTensor>>>) -> Result<()> {
            if name == "x" {
                self.x_in = Some(tensor);
            }
            Ok(())
        }
        fn set_shared_output_tensor(&mut self, idx: usize, tensor: Arc<Mutex<Box<dyn OvTensor>>>) -> Result<()> {
            if idx == 0 {
                self.y_out = Some(tensor);
            }
            Ok(())
        }
        fn get_tensor(&self, _: &str) -> Result<TensorData> {
            Err(OpenVinoError::Unsupported("unused".into()))
        }
        fn get_output_tensor_by_index(&self, _: usize) -> Result<TensorData> {
            Err(OpenVinoError::Unsupported("unused".into()))
        }
        fn infer(&mut self) -> Result<()> {
            if self.broken.load(Ordering::Relaxed) {
                return Err(OpenVinoError::DeviceLost("ZE_RESULT_ERROR_DEVICE_LOST".into()));
            }
            self.passes.fetch_add(1, Ordering::Relaxed);
            let in_bytes = self.x_in.as_ref().unwrap().lock().unwrap().read_bytes()?;
            let u16s: Vec<u16> = in_bytes.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
            let scaled: Vec<f32> = f16_slice_to_f32(&u16s).into_iter().map(|v| v * self.scale).collect();
            let out_bytes: Vec<u8> = f32_slice_to_f16(&scaled).into_iter().flat_map(|v| v.to_le_bytes()).collect();
            self.y_out.as_ref().unwrap().lock().unwrap().write_bytes(&out_bytes)?;
            Ok(())
        }
        fn start_async(&mut self) -> Result<()> {
            self.infer()
        }
        fn wait(&mut self) -> Result<()> {
            Ok(())
        }
        fn reset_state(&mut self) -> Result<()> {
            Ok(())
        }
    }

    struct FakeCohereRuntime {
        scale_per_layer: f32,
        broken: Arc<AtomicBool>,
        passes: Arc<AtomicUsize>,
    }

    impl OpenVinoRuntime for FakeCohereRuntime {
        fn available_devices(&self) -> Result<Vec<String>> {
            Ok(vec!["NPU".into(), "CPU".into()])
        }
        fn get_device_property(&self, _: &str, _: &str) -> Result<String> {
            Ok(String::new())
        }
        fn set_device_property(&self, _: &str, _: &BTreeMap<String, PropertyValue>) -> Result<()> {
            Ok(())
        }
        fn read_model(&self, _: &Path) -> Result<Box<dyn OvModel>> {
            Ok(Box::new(FakeCohereModel))
        }
        fn read_model_from_memory(&self, _: &str, _: &[u8]) -> Result<Box<dyn OvModel>> {
            Ok(Box::new(FakeCohereModel))
        }
        fn compile_model(
            &self,
            _: &dyn OvModel,
            device: &str,
            config: &BTreeMap<String, PropertyValue>,
        ) -> Result<Arc<dyn OvCompiledModel>> {
            if let (Some(PropertyValue::Str(dir)), Some(PropertyValue::Int(id))) =
                (config.get("CACHE_DIR"), config.get("CACHE_BLOB_ID"))
            {
                let _ = std::fs::create_dir_all(dir);
                let _ = std::fs::write(Path::new(dir).join(format!("{id}.blob")), b"blob");
            }
            Ok(Arc::new(FakeCohereCompiled {
                device: device.to_owned(),
                scale_per_layer: self.scale_per_layer,
                broken: Arc::clone(&self.broken),
                passes: Arc::clone(&self.passes),
            }))
        }
        fn compile_model_from_file(
            &self,
            p: &Path,
            d: &str,
            c: &BTreeMap<String, PropertyValue>,
        ) -> Result<Arc<dyn OvCompiledModel>> {
            let m = self.read_model(p)?;
            self.compile_model(m.as_ref(), d, c)
        }
        fn create_host_tensor(
            &self,
            _: &str,
            element_type: ElementType,
            shape: &[usize],
        ) -> Result<Arc<Mutex<Box<dyn OvTensor>>>> {
            Ok(MemoryOvTensor::zeros(element_type, shape.to_vec()))
        }
    }

    struct FakeCpuCohere {
        width: usize,
        cpu_calls: AtomicUsize,
    }

    impl CohereCpuBackend for FakeCpuCohere {
        fn listen(&self, samples: &[f32], drop_flag: Option<&AtomicI32>) -> Result<(Vec<f32>, usize)> {
            if drop_flag.is_some_and(|f| f.load(Ordering::Relaxed) != 0) {
                return Ok((Vec::new(), 0));
            }
            self.cpu_calls.fetch_add(1, Ordering::Relaxed);
            let mut x = vec![0.0_f32; LENGTHS.last().unwrap() * self.width];
            let rows = self.ct_begin(samples, &mut x)?;
            // Two layers each multiplying by 2 -> total 4x.
            let doubled: Vec<f32> = x[..rows * self.width].iter().map(|v| v * 4.0).collect();
            self.ct_finish(&doubled, rows)
        }
        fn ct_begin(&self, samples: &[f32], x_out: &mut [f32]) -> Result<usize> {
            let rows = (samples.len() / SAMPLES_PER_ROW).min(*LENGTHS.last().unwrap());
            for r in 0..rows {
                let seg = &samples[r * SAMPLES_PER_ROW..(r + 1) * SAMPLES_PER_ROW];
                let mean = seg.iter().map(|s| s.abs()).sum::<f32>() / SAMPLES_PER_ROW as f32;
                for c in 0..self.width {
                    x_out[r * self.width + c] = mean + (c as f32) * 0.05;
                }
            }
            Ok(rows)
        }
        fn ct_finish(&self, x: &[f32], rows: usize) -> Result<(Vec<f32>, usize)> {
            Ok((x[..rows * self.width].to_vec(), rows))
        }
        fn ct_read(&self, tokens: &[i32], _start: usize, _rows: usize) -> Result<Vec<f32>> {
            Ok(vec![0.5; tokens.len() * 16])
        }
        fn vocabulary_size(&self) -> usize {
            16
        }
        fn output_width(&self) -> usize {
            self.width
        }
    }

    #[test]
    fn nano_skips_32_row_length_while_2b_keeps_it() {
        assert_eq!(lengths_for(768), vec![64, 128, 192, 256, 320, 448]);
        assert_eq!(lengths_for(1280), vec![32, 64, 128, 192, 256, 320, 448]);
    }

    #[test]
    fn cohere_adapter_ping_pongs_across_layers_verifies_on_buzz_and_falls_back_on_loss() {
        let dir = std::env::temp_dir().join(format!("skryb-ov-cohere-rt-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let pack = dir.join("cohere.bin");
        write_tiny_cohere_pack(&pack, 2, 64, 4);

        let broken = Arc::new(AtomicBool::new(false));
        let passes = Arc::new(AtomicUsize::new(0));
        let rt = Arc::new(FakeCohereRuntime {
            scale_per_layer: 2.0,
            broken: Arc::clone(&broken),
            passes: Arc::clone(&passes),
        });
        let cpu = Arc::new(FakeCpuCohere { width: 64, cpu_calls: AtomicUsize::new(0) });

        let adapter =
            OpenVinoCohereAdapter::new(rt, Arc::clone(&cpu) as Arc<dyn CohereCpuBackend>, pack, dir.join(".openvino"))
                .unwrap()
                .with_lengths(vec![64]);

        adapter.start_bring_up();
        adapter.wait_for_bring_up();

        assert_eq!(adapter.encoder_device(), "NPU");
        assert!(adapter.device_note().is_none());

        let before_passes = passes.load(Ordering::Relaxed);
        let audio = vec![0.25_f32; 5 * SAMPLES_PER_ROW];
        let (heard, rows) = adapter.listen(&audio, None).unwrap();
        assert_eq!(rows, 5);
        // 2 layers ping-ponged -> 2 infer calls!
        assert_eq!(passes.load(Ordering::Relaxed), before_passes + 2);
        // Input 0.25 at col 0 -> * 2.0 * 2.0 = 1.0 (modulo fp16 rounding).
        assert!((heard[0] - 1.0).abs() < 0.02);

        // Cancelled recording never touches NPU.
        let drop_flag = AtomicI32::new(1);
        let before_cancel = passes.load(Ordering::Relaxed);
        let (empty, zero_rows) = adapter.listen(&audio, Some(&drop_flag)).unwrap();
        assert_eq!(zero_rows, 0);
        assert!(empty.is_empty());
        assert_eq!(passes.load(Ordering::Relaxed), before_cancel);

        // Mid-session NPU loss falls back cleanly to CPU.
        broken.store(true, Ordering::Relaxed);
        let (recovered, r2) = adapter.listen(&audio, None).unwrap();
        assert_eq!(r2, 5);
        assert!((recovered[0] - 1.0).abs() < 0.02);
        assert_eq!(adapter.encoder_device(), "CPU");
        assert!(adapter.device_note().unwrap().contains("stopped working"));

        adapter.dispose();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn cohere_adapter_serves_on_cpu_when_openvino_runtime_fails_to_load() {
        let dir = std::env::temp_dir().join(format!("skryb-ov-cohere-lazy-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let pack = dir.join("cohere.bin");
        write_tiny_cohere_pack(&pack, 2, 64, 4);

        let cpu = Arc::new(FakeCpuCohere { width: 64, cpu_calls: AtomicUsize::new(0) });
        let adapter = OpenVinoCohereAdapter::with_lazy_runtime(
            Arc::new(|| Err(OpenVinoError::runtime("openvino_c.dll failed to load"))),
            Arc::clone(&cpu) as Arc<dyn CohereCpuBackend>,
            pack,
            dir.join(".openvino"),
        )
        .unwrap()
        .with_lengths(vec![64]);

        adapter.start_bring_up();
        adapter.wait_for_bring_up();

        // CPU serving must still succeed seamlessly and report why NPU did not take over.
        let audio = vec![0.25_f32; 5 * SAMPLES_PER_ROW];
        let (_heard, rows) = adapter.listen(&audio, None).unwrap();
        assert_eq!(rows, 5);
        assert_eq!(adapter.encoder_device(), "CPU");
        assert!(
            adapter.device_note().as_deref().is_some_and(|n| n.contains("processor took over")),
            "expected processor fallback note, got {:?}",
            adapter.device_note()
        );
        adapter.dispose();
        let _ = std::fs::remove_dir_all(&dir);
    }
}
