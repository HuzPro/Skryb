//! `qasr.dll`: hand-written graphics card kernels behind a C interface (native/engine/qasr.h).

use std::ffi::{CStr, CString, c_char, c_float, c_int, c_void};
use std::path::Path;
use std::sync::atomic::AtomicI32;

use windows::Win32::Foundation::HMODULE;
use windows::Win32::System::LibraryLoader::{
    GetProcAddress, LOAD_LIBRARY_SEARCH_DEFAULT_DIRS, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR, LoadLibraryExW,
};
use windows::core::{HSTRING, PCSTR};

use crate::{EngineError, Result};

const TEXT_BYTES: usize = 1 << 20;
pub(crate) const ERROR_BYTES: usize = 1024;
/// More than the engine writes for the longest piece, 45 s at 16 tokens a second and 64 to spare.
const GUESS_TOKENS: usize = 1024;
const ROOM_TO_WORK: i64 = 400 << 20;
/// What the engine answers about a line it can't write beside others.
const ALONE: c_int = -2;

type Load = unsafe extern "C" fn(*const c_char, *mut c_char, c_int) -> *mut c_void;
type HasRoomFor = unsafe extern "C" fn(i64) -> c_int;
type Free = unsafe extern "C" fn(*mut c_void);
type Told = unsafe extern "C" fn(*mut c_void) -> *const c_char;
type TranscribeGuess = unsafe extern "C" fn(
    *mut c_void,
    *const c_float,
    c_int,
    *const c_int,
    c_int,
    *const c_int,
    c_int,
    *mut c_int,
    *mut c_int,
    c_int,
    *const c_int,
    *mut c_char,
    c_int,
) -> c_int;

type LineBegin = unsafe extern "C" fn(
    *mut c_void,
    c_int,
    *const c_float,
    c_int,
    *const c_int,
    c_int,
    *const c_int,
    c_int,
    *mut c_char,
    c_int,
) -> c_int;
type LineNext = unsafe extern "C" fn(*mut c_void, *const c_int, *mut c_int, *mut c_char, c_int) -> c_int;

#[derive(Clone, Copy)]
struct Calls {
    load: Load,
    has_room_for: Option<HasRoomFor>,
    free: Free,
    transcribe_guess: TranscribeGuess,
    line_begin: LineBegin,
    line_next: LineNext,
    lines_free: Free,
    marks: Told,
    stats: Told,
}

/// The engine library. It stays loaded for the life of the process, as its graphics runtime can't be unloaded.
#[derive(Clone, Copy)]
pub struct Library {
    calls: Calls,
    module: HMODULE,
}

// SAFETY: `Library` holds an immutable permanently-loaded DLL module and C function pointers.
unsafe impl Send for Library {}
unsafe impl Sync for Library {}

impl Library {
    pub fn open(dll: &Path) -> Result<Library> {
        if !dll.is_file() {
            return Err(EngineError::new(format!("Part of Skryb is missing ({}). Reinstall Skryb.", dll.display())));
        }
        let flags = LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS;
        let module = unsafe { LoadLibraryExW(&HSTRING::from(dll), None, flags) }
            .map_err(|e| EngineError::gpu(format!("{} didn't load. {}", dll.display(), e.message())))?;
        // SAFETY: the signatures are those of native/engine/qasr.h, which the DLL is built from.
        let calls = unsafe {
            let has_room_for = optional_address(module, c"qasr_has_room_for")
                .map(|p| std::mem::transmute::<*const c_void, HasRoomFor>(p));
            Calls {
                load: std::mem::transmute::<*const c_void, Load>(address(module, c"qasr_load")?),
                has_room_for,
                free: std::mem::transmute::<*const c_void, Free>(address(module, c"qasr_free")?),
                transcribe_guess: std::mem::transmute::<*const c_void, TranscribeGuess>(address(
                    module,
                    c"qasr_transcribe_guess",
                )?),
                line_begin: std::mem::transmute::<*const c_void, LineBegin>(address(module, c"qasr_line_begin")?),
                line_next: std::mem::transmute::<*const c_void, LineNext>(address(module, c"qasr_line_next")?),
                lines_free: std::mem::transmute::<*const c_void, Free>(address(module, c"qasr_lines_free")?),
                marks: std::mem::transmute::<*const c_void, Told>(address(module, c"qasr_punctuation_marks")?),
                stats: std::mem::transmute::<*const c_void, Told>(address(module, c"qasr_stats")?),
            }
        };
        Ok(Library { calls, module })
    }

    /// Whether Windows lets this process allocate `bytes` more graphics memory now.
    /// Older DLLs without `qasr_has_room_for` report `true`.
    pub fn has_room_for(self, bytes: i64) -> bool {
        match self.calls.has_room_for {
            Some(call) => unsafe { call(bytes) != 0 },
            None => true,
        }
    }

    /// Whether the card has room for models of these files' size now, and for what they need while they work.
    pub fn has_room_for_files(self, models: &[&Path]) -> bool {
        let size = |model: &&Path| std::fs::metadata(model).map_or(0, |m| m.len().min(i64::MAX as u64) as i64);
        self.has_room_for(models.iter().map(size).fold(ROOM_TO_WORK, i64::saturating_add))
    }

    pub(crate) fn module(self) -> HMODULE {
        self.module
    }

    /// Resolves the Cohere `ct_*` exports hosted inside the same `qasr.dll` / `qasr_cuda.dll`.
    pub fn cohere(self) -> Result<CohereGpuLib> {
        CohereGpuLib::from_module(self.module)
    }

    /// Puts the packed model on the graphics card.
    pub fn load(self, packed_model: &Path) -> Result<Engine> {
        let path = packed_model.to_str().and_then(|p| CString::new(p).ok());
        let path = path.ok_or_else(|| EngineError::new(format!("{} isn't a usable path.", packed_model.display())))?;
        let mut error = [0_u8; ERROR_BYTES];
        let handle = unsafe { (self.calls.load)(path.as_ptr(), error.as_mut_ptr().cast(), ERROR_BYTES as c_int) };
        if handle.is_null() {
            let why = CStr::from_bytes_until_nul(&error).unwrap_or_default().to_string_lossy();
            return Err(EngineError::gpu(format!("Qwen3-ASR didn't start on your graphics card. {why}")));
        }
        Ok(Engine { calls: self.calls, handle, text: vec![0; TEXT_BYTES] })
    }
}

fn optional_address(module: HMODULE, name: &CStr) -> Option<*const c_void> {
    unsafe { GetProcAddress(module, PCSTR(name.as_ptr().cast())) }.map(|f| f as *const c_void)
}

type CtOpen = unsafe extern "C" fn(*const c_char, *mut c_char, c_int) -> *mut c_void;
type CtListen = unsafe extern "C" fn(*mut c_void, *const c_float, c_int, *mut c_float, *const c_int) -> c_int;
type CtRead = unsafe extern "C" fn(*mut c_void, *const c_int, c_int, c_int, c_int, *mut c_float) -> c_int;
type CtLineListen = unsafe extern "C" fn(*mut c_void, c_int, *const c_float, c_int, *const c_int) -> c_int;
type CtLinesRead = unsafe extern "C" fn(*mut c_void, *const c_int, c_int, *mut c_float) -> c_int;
type CtLinesFree = unsafe extern "C" fn(*mut c_void) -> c_int;
type CtVocabulary = unsafe extern "C" fn(*mut c_void) -> c_int;
type CtError = unsafe extern "C" fn(*mut c_void) -> *const c_char;
type CtClose = unsafe extern "C" fn(*mut c_void);

/// Cohere GPU FFI exports from `qasr.dll` / `qasr_cuda.dll` (`native/engine/cohere.hip`).
#[derive(Clone, Copy)]
pub struct CohereGpuLib {
    open: CtOpen,
    listen: CtListen,
    read: CtRead,
    line_listen: CtLineListen,
    lines_read: CtLinesRead,
    lines_free: CtLinesFree,
    vocabulary: CtVocabulary,
    error: CtError,
    close: CtClose,
}

/// An open Cohere model handle on the graphics card.
pub struct CohereGpuHandle {
    lib: CohereGpuLib,
    handle: *mut c_void,
    vocab: usize,
    hidden: usize,
}

// SAFETY: one call at a time is enforced by `&mut self` (or caller mutex).
unsafe impl Send for CohereGpuHandle {}

impl CohereGpuLib {
    pub fn open_dll(dll: &Path) -> Result<Self> {
        Library::open(dll)?.cohere()
    }

    fn from_module(module: HMODULE) -> Result<Self> {
        unsafe {
            Ok(Self {
                open: std::mem::transmute::<*const c_void, CtOpen>(address(module, c"ct_open")?),
                listen: std::mem::transmute::<*const c_void, CtListen>(address(module, c"ct_listen")?),
                read: std::mem::transmute::<*const c_void, CtRead>(address(module, c"ct_read")?),
                line_listen: std::mem::transmute::<*const c_void, CtLineListen>(address(module, c"ct_line_listen")?),
                lines_read: std::mem::transmute::<*const c_void, CtLinesRead>(address(module, c"ct_lines_read")?),
                lines_free: std::mem::transmute::<*const c_void, CtLinesFree>(address(module, c"ct_lines_free")?),
                vocabulary: std::mem::transmute::<*const c_void, CtVocabulary>(address(module, c"ct_vocabulary")?),
                error: std::mem::transmute::<*const c_void, CtError>(address(module, c"ct_error")?),
                close: std::mem::transmute::<*const c_void, CtClose>(address(module, c"ct_close")?),
            })
        }
    }

    /// Opens `packed` on the GPU. Returns `LoadError::Corrupt` if the DLL reports `"damaged: ..."`.
    pub fn load(self, packed: &Path) -> std::result::Result<CohereGpuHandle, crate::cpu_pack_file::LoadError> {
        let path = packed.to_str().and_then(|p| CString::new(p).ok()).ok_or_else(|| {
            crate::cpu_pack_file::LoadError::System(EngineError::new(format!(
                "{} isn't a usable path.",
                packed.display()
            )))
        })?;
        let mut err = [0_u8; ERROR_BYTES];
        let handle = unsafe { (self.open)(path.as_ptr(), err.as_mut_ptr().cast(), ERROR_BYTES as c_int) };
        if handle.is_null() {
            let why = CStr::from_bytes_until_nul(&err).unwrap_or_default().to_string_lossy().into_owned();
            if why.starts_with("damaged") {
                return Err(crate::cpu_pack_file::LoadError::Corrupt(why));
            }
            return Err(crate::cpu_pack_file::LoadError::System(EngineError::gpu(format!(
                "Cohere Transcribe didn't start on your graphics card. {why}"
            ))));
        }
        let raw_vocab = unsafe { (self.vocabulary)(handle) };
        if raw_vocab <= 0 {
            unsafe { (self.close)(handle) };
            return Err(crate::cpu_pack_file::LoadError::Corrupt(
                "Cohere Transcribe returned invalid vocabulary size".into(),
            ));
        }
        let hidden = crate::cpu_pack_file::PackView::open(packed).and_then(|v| v.read_i32("config")).and_then(|cfg| {
            let h = cfg.get(1).copied().unwrap_or(0);
            if h <= 0 {
                Err(crate::cpu_pack_file::LoadError::Corrupt("invalid Cohere hidden size".into()))
            } else {
                Ok(h as usize)
            }
        });
        let hidden = match hidden {
            Ok(h) => h,
            Err(err) => {
                unsafe { (self.close)(handle) };
                return Err(err);
            }
        };
        Ok(CohereGpuHandle { lib: self, handle, vocab: raw_vocab as usize, hidden })
    }
}

impl CohereGpuHandle {
    pub fn vocabulary(&self) -> usize {
        self.vocab
    }

    pub fn hidden(&self) -> usize {
        self.hidden
    }

    pub fn listen(&mut self, samples: &[f32], out: Option<&mut [f32]>, drop: Option<&AtomicI32>) -> Result<usize> {
        let sample_len = length_of(samples)?;
        let expected_rows = crate::cpu_cohere::cohere_rows_for_samples(samples.len());
        let out_ptr = match out {
            Some(buf) if expected_rows > 0 => {
                let need = expected_rows
                    .checked_mul(self.hidden)
                    .ok_or_else(|| EngineError::new("ct_listen output size overflow"))?;
                if buf.len() < need {
                    return Err(EngineError::new(format!(
                        "ct_listen output buffer too small: got {}, need {need}",
                        buf.len()
                    )));
                }
                buf.as_mut_ptr()
            }
            Some(buf) => buf.as_mut_ptr(),
            None => std::ptr::null_mut(),
        };
        let drop_ptr = drop.map_or(std::ptr::null(), |d| d.as_ptr().cast_const());
        let res = unsafe { (self.lib.listen)(self.handle, samples.as_ptr(), sample_len, out_ptr, drop_ptr) };
        if res < 0 {
            return Err(self.last_error());
        }
        Ok(res as usize)
    }

    pub fn read(&mut self, tokens: &[i32], start: usize, wanted: usize) -> Result<Vec<f32>> {
        const MOST_TOKENS: usize = 512;
        const MOST_SCORED: usize = 64;
        if wanted == 0 || wanted > tokens.len() || wanted > MOST_SCORED {
            return Err(EngineError::new(format!("ct_read invalid wanted={wanted} for {} tokens", tokens.len())));
        }
        if start.checked_add(tokens.len()).is_none_or(|end| end > MOST_TOKENS) {
            return Err(EngineError::new(format!("ct_read range {start}..+{} exceeds {MOST_TOKENS}", tokens.len())));
        }
        for &tok in tokens {
            if tok < 0 || (tok as usize) >= self.vocab {
                return Err(EngineError::new(format!("ct_read token {tok} outside 0..{}", self.vocab)));
            }
        }
        let start_i = c_int::try_from(start).map_err(|_| EngineError::new("ct_read start overflow"))?;
        let wanted_i = c_int::try_from(wanted).map_err(|_| EngineError::new("ct_read wanted overflow"))?;
        let total = wanted.checked_mul(self.vocab).ok_or_else(|| EngineError::new("ct_read output size overflow"))?;
        let mut scores = vec![0.0_f32; total];
        let read = unsafe {
            (self.lib.read)(self.handle, tokens.as_ptr(), length_of(tokens)?, start_i, wanted_i, scores.as_mut_ptr())
        };
        if read < 0 {
            return Err(self.last_error());
        }
        if read as usize != wanted {
            return Err(EngineError::gpu(format!("ct_read took no {} tokens at {start}", tokens.len())));
        }
        Ok(scores)
    }

    /// Returns `Ok(None)` when the card has no memory for batched lines (`-2`).
    pub fn line_listen(&mut self, place: usize, samples: &[f32], drop: &AtomicI32) -> Result<Option<usize>> {
        let place_i = c_int::try_from(place).map_err(|_| EngineError::new("ct_line_listen place overflow"))?;
        let res = unsafe {
            (self.lib.line_listen)(self.handle, place_i, samples.as_ptr(), length_of(samples)?, drop.as_ptr())
        };
        if res == -2 {
            return Ok(None);
        }
        if res < 0 {
            return Err(self.last_error());
        }
        Ok(Some(res as usize))
    }

    /// Reads flattened `[place, token, position]` triples (at most 64 at once).
    pub fn lines_read(&mut self, triples: &[i32], count: usize) -> Result<Vec<f32>> {
        const MOST_TOKENS: i32 = 512;
        const MOST_SCORED: usize = 64;
        if count == 0 || count > MOST_SCORED {
            return Err(EngineError::new(format!("ct_lines_read count {count} outside 1..={MOST_SCORED}")));
        }
        let needed_triples =
            count.checked_mul(3).ok_or_else(|| EngineError::new("ct_lines_read triples size overflow"))?;
        if triples.len() < needed_triples {
            return Err(EngineError::new(format!(
                "ct_lines_read triples too short: got {}, need {needed_triples}",
                triples.len()
            )));
        }
        for triple in triples[..needed_triples].chunks_exact(3) {
            let [place, tok, pos] = [triple[0], triple[1], triple[2]];
            if place < 0 || tok < 0 || (tok as usize) >= self.vocab || !(0..MOST_TOKENS).contains(&pos) {
                return Err(EngineError::new(format!(
                    "ct_lines_read invalid triple [{place}, {tok}, {pos}] for vocab {}",
                    self.vocab
                )));
            }
        }
        let total =
            count.checked_mul(self.vocab).ok_or_else(|| EngineError::new("ct_lines_read output size overflow"))?;
        let mut scores = vec![0.0_f32; total];
        let res = unsafe { (self.lib.lines_read)(self.handle, triples.as_ptr(), count as c_int, scores.as_mut_ptr()) };
        if res < 0 {
            return Err(self.last_error());
        }
        if res as usize != count {
            return Err(EngineError::gpu(format!("ct_lines_read rejected {count} rows")));
        }
        Ok(scores)
    }

    pub fn lines_free(&mut self) -> Result<()> {
        let res = unsafe { (self.lib.lines_free)(self.handle) };
        if res < 0 {
            return Err(self.last_error());
        }
        Ok(())
    }

    fn last_error(&self) -> EngineError {
        let raw = unsafe { (self.lib.error)(self.handle) };
        let why =
            if raw.is_null() { String::new() } else { unsafe { CStr::from_ptr(raw) }.to_string_lossy().into_owned() };
        EngineError::gpu(format!("Cohere Transcribe stopped with an error. {why}"))
    }
}

impl Drop for CohereGpuHandle {
    fn drop(&mut self) {
        unsafe { (self.lib.close)(self.handle) }
    }
}

pub(crate) fn address(module: HMODULE, name: &CStr) -> Result<*const c_void> {
    let found = unsafe { GetProcAddress(module, PCSTR(name.as_ptr().cast())) };
    found
        .map(|f| f as *const c_void)
        .ok_or_else(|| EngineError::new(format!("This qasr.dll is too old: it has no {}.", name.to_string_lossy())))
}

/// A model on the graphics card. Dropping it gives the card's memory back.
pub struct Engine {
    calls: Calls,
    handle: *mut c_void,
    text: Vec<u8>,
}

// SAFETY: the engine takes one call at a time from any thread, which `&mut self` guarantees.
unsafe impl Send for Engine {}

impl Engine {
    /// Reads `samples` between two runs of prompt tokens. `guess` is what the same recording came out as a moment ago,
    /// and becomes what it comes out as now: it makes the call faster and never changes the text. Once `stop` isn't 0
    /// the call ends early, and its text is only good as the next guess.
    pub fn transcribe(
        &mut self,
        samples: &[f32],
        prefix: &[i32],
        suffix: &[i32],
        guess: &mut Vec<i32>,
        stop: &AtomicI32,
    ) -> Result<String> {
        let mut count = guess.len().min(GUESS_TOKENS) as c_int;
        guess.resize(GUESS_TOKENS, 0);
        let length = unsafe {
            (self.calls.transcribe_guess)(
                self.handle,
                samples.as_ptr(),
                length_of(samples)?,
                prefix.as_ptr(),
                length_of(prefix)?,
                suffix.as_ptr(),
                length_of(suffix)?,
                guess.as_mut_ptr(),
                &mut count,
                GUESS_TOKENS as c_int,
                stop.as_ptr(),
                self.text.as_mut_ptr().cast(),
                TEXT_BYTES as c_int,
            )
        };
        guess.truncate(usize::try_from(count).unwrap_or(0));
        self.written(length)
    }

    fn written(&self, length: c_int) -> Result<String> {
        let length = usize::try_from(length).map_err(|_| stopped(&self.text))?;
        Ok(decode(&self.text[..length.min(TEXT_BYTES)]))
    }

    /// Several parts of a recording at once, which takes little longer than one of them.
    pub fn lines(&mut self) -> Lines<'_> {
        Lines { engine: self }
    }

    /// Begins a line beside those under way. It stays there between calls, until it has ended or [`Self::free_lines`].
    pub fn begin_line(&mut self, number: usize, samples: &[f32], prefix: &[i32], suffix: &[i32]) -> Result<Begun> {
        let mut error = [0_u8; ERROR_BYTES];
        let answer = unsafe {
            (self.calls.line_begin)(
                self.handle,
                number as c_int,
                samples.as_ptr(),
                length_of(samples)?,
                prefix.as_ptr(),
                length_of(prefix)?,
                suffix.as_ptr(),
                length_of(suffix)?,
                error.as_mut_ptr().cast(),
                ERROR_BYTES as c_int,
            )
        };
        match answer {
            1 => Ok(Begun::Beside),
            0 => Ok(Begun::Full),
            ALONE => Ok(Begun::Alone),
            _ => Err(stopped(&error)),
        }
    }

    /// Writes on until a line ends: its number, and its text unless it has to be transcribed by itself after all.
    /// `None` once no line is left or `stop` isn't 0. The marks are those of that line until the next call.
    pub fn next_line(&mut self, stop: &AtomicI32) -> Result<Option<(usize, Option<String>)>> {
        let mut number: c_int = -1;
        let length = unsafe {
            (self.calls.line_next)(
                self.handle,
                stop.as_ptr(),
                &mut number,
                self.text.as_mut_ptr().cast(),
                TEXT_BYTES as c_int,
            )
        };
        match usize::try_from(number) {
            Ok(number) if length == ALONE => Ok(Some((number, None))),
            Ok(number) => Ok(Some((number, Some(self.written(length)?)))),
            Err(_) => self.written(length).map(|_| None),
        }
    }

    /// Gives the lines' memory on the card back, whether they have ended or not.
    pub fn free_lines(&mut self) {
        unsafe { (self.calls.lines_free)(self.handle) }
    }

    /// JSON about the full stops of the last text.
    pub fn punctuation_marks(&self) -> &[u8] {
        self.told(self.calls.marks)
    }

    /// JSON timings of the last call.
    pub fn stats(&self) -> &[u8] {
        self.told(self.calls.stats)
    }

    fn told(&self, call: Told) -> &[u8] {
        let said = unsafe { call(self.handle) };
        if said.is_null() { b"" } else { unsafe { CStr::from_ptr(said) }.to_bytes() }
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        unsafe { (self.calls.free)(self.handle) }
    }
}

#[derive(Debug, PartialEq, Eq)]
pub enum Begun {
    Beside,
    /// There is no place for it until another one has ended.
    Full,
    /// It has to be transcribed by itself.
    Alone,
}

/// Lines the engine writes side by side, each as it would alone. Dropping this gives their memory on the card back.
pub struct Lines<'a> {
    pub engine: &'a mut Engine,
}

impl Lines<'_> {
    pub fn begin(&mut self, number: usize, samples: &[f32], prefix: &[i32], suffix: &[i32]) -> Result<Begun> {
        self.engine.begin_line(number, samples, prefix, suffix)
    }

    pub fn next(&mut self, stop: &AtomicI32) -> Result<Option<(usize, Option<String>)>> {
        self.engine.next_line(stop)
    }
}

impl Drop for Lines<'_> {
    fn drop(&mut self) {
        self.engine.free_lines();
    }
}

fn stopped(why: &[u8]) -> EngineError {
    let why = CStr::from_bytes_until_nul(why).unwrap_or_default().to_string_lossy();
    EngineError::gpu(format!("Qwen3-ASR stopped with an error. {why}"))
}

pub(crate) fn length_of<T>(items: &[T]) -> Result<c_int> {
    c_int::try_from(items.len()).map_err(|_| EngineError::new("The recording is too long for one go."))
}

/// The text without the half of a character that an engine stopped at its limit can leave at the end.
fn decode(raw: &[u8]) -> String {
    let text = String::from_utf8_lossy(raw);
    if text.trim_end().ends_with('\u{fffd}') {
        return text.trim_end_matches([' ', '\t', '\r', '\n', '\u{fffd}']).to_owned();
    }
    text.into_owned()
}

/// A model that isn't there, for tests of what is made of a recording before and after it.
#[cfg(test)]
pub(crate) mod stand_in {
    use std::cell::RefCell;
    use std::sync::{Arc, Mutex};

    use super::*;

    /// How many lines are written at once.
    pub const PLACES: usize = 8;

    thread_local! {
        static BEGUN: RefCell<Vec<c_int>> = const { RefCell::new(Vec::new()) };
    }

    /// How many samples each call was given.
    pub type Heard = Arc<Mutex<Vec<usize>>>;

    /// One that says the same of everything it is given. With `side_by_side` it can write lines beside each other, each
    /// of which says its number, and ends the newest first.
    pub fn engine(heard: &Heard, side_by_side: bool) -> Engine {
        BEGUN.with_borrow_mut(Vec::clear);
        let calls = calls(side_by_side);
        Engine { calls, handle: Arc::into_raw(Arc::clone(heard)).cast_mut().cast(), text: vec![0; TEXT_BYTES] }
    }

    /// One that can't load a model.
    pub fn library() -> Library {
        Library { calls: calls(true), module: HMODULE::default() }
    }

    fn calls(side_by_side: bool) -> Calls {
        Calls {
            load: nothing_to_load,
            has_room_for: None,
            free,
            transcribe_guess,
            line_begin: if side_by_side { begin_beside } else { begin_alone },
            line_next,
            lines_free,
            marks: nothing_told,
            stats: nothing_told,
        }
    }

    unsafe extern "C" fn nothing_to_load(_: *const c_char, _: *mut c_char, _: c_int) -> *mut c_void {
        std::ptr::null_mut()
    }

    unsafe extern "C" fn free(heard: *mut c_void) {
        // SAFETY: `engine` made it, and `Engine` frees it once.
        drop(unsafe { Arc::from_raw(heard.cast_const().cast::<Mutex<Vec<usize>>>()) });
    }

    unsafe extern "C" fn nothing_told(_: *mut c_void) -> *const c_char {
        std::ptr::null()
    }

    unsafe extern "C" fn transcribe_guess(
        heard: *mut c_void,
        _: *const c_float,
        samples: c_int,
        _: *const c_int,
        _: c_int,
        _: *const c_int,
        _: c_int,
        _: *mut c_int,
        guess_length: *mut c_int,
        _: c_int,
        _: *const c_int,
        text: *mut c_char,
        _: c_int,
    ) -> c_int {
        const SAID: &[u8] = b"heard";
        // SAFETY: as in `free`, and `Engine::transcribe` has room for far more.
        unsafe {
            (*heard.cast::<Mutex<Vec<usize>>>()).lock().unwrap().push(samples as usize);
            *guess_length = 0;
            std::ptr::copy_nonoverlapping(SAID.as_ptr(), text.cast(), SAID.len());
        }
        SAID.len() as c_int
    }

    unsafe extern "C" fn begin_beside(
        _: *mut c_void,
        number: c_int,
        _: *const c_float,
        _: c_int,
        _: *const c_int,
        _: c_int,
        _: *const c_int,
        _: c_int,
        _: *mut c_char,
        _: c_int,
    ) -> c_int {
        BEGUN.with_borrow_mut(|begun| {
            let has_room = begun.len() < PLACES;
            if has_room {
                begun.push(number);
            }
            c_int::from(has_room)
        })
    }

    unsafe extern "C" fn begin_alone(
        _: *mut c_void,
        _: c_int,
        _: *const c_float,
        _: c_int,
        _: *const c_int,
        _: c_int,
        _: *const c_int,
        _: c_int,
        _: *mut c_char,
        _: c_int,
    ) -> c_int {
        ALONE
    }

    unsafe extern "C" fn line_next(
        _: *mut c_void,
        _: *const c_int,
        number: *mut c_int,
        text: *mut c_char,
        _: c_int,
    ) -> c_int {
        let ended = BEGUN.with_borrow_mut(Vec::pop);
        let said = ended.map(|number| number.to_string()).unwrap_or_default();
        // SAFETY: `Lines::next` passes a number of its own and has room for far more text.
        unsafe {
            *number = ended.unwrap_or(-1);
            std::ptr::copy_nonoverlapping(said.as_ptr(), text.cast(), said.len());
        }
        said.len() as c_int
    }

    unsafe extern "C" fn lines_free(_: *mut c_void) {
        BEGUN.with_borrow_mut(Vec::clear);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_character_cut_in_half_at_the_end_is_left_out() {
        assert_eq!(decode("so weit, größ".as_bytes()), "so weit, größ");
        assert_eq!(decode(&"voilà".as_bytes()[..5]), "voil");
        assert_eq!(decode(b"fine \xe2\x82"), "fine");
        assert_eq!(decode(b""), "");
    }

    #[test]
    fn a_missing_library_is_told_in_words() {
        let error = Library::open(Path::new(r"C:\nowhere\qasr.dll")).err().unwrap();
        assert!(error.message.starts_with("Part of Skryb is missing"));
    }
}
