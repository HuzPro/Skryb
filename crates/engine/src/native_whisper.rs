//! Whisper on the graphics card, as the Urdu model for meetings is one: `wh_*` of `qasr.dll` / `qasr_cuda.dll`
//! (`native/engine/whisper.hip`). `skryb-urdu` makes the sound features, picks the tokens and knows the words.

use std::ffi::{CStr, CString, c_char, c_float, c_int, c_void};
use std::ops::Range;
use std::path::Path;

use crate::qasr::{ERROR_BYTES, Library, address, length_of};
use crate::{EngineError, Result};

/// Numbers in the sound features of 30 s: 128 bands of 3000 frames.
const FEATURES: usize = 128 * 3000;
const TOKENS_AT_ONCE: usize = 8;

type Open = unsafe extern "C" fn(
    *const c_char,
    *const *const c_char,
    *const u64,
    c_int,
    c_int,
    c_int,
    c_int,
    *mut c_char,
    c_int,
) -> *mut c_void;
type Listen = unsafe extern "C" fn(*mut c_void, *const c_float) -> c_int;
type Read = unsafe extern "C" fn(*mut c_void, *const c_int, c_int, c_int, *mut c_float) -> c_int;
type Told = unsafe extern "C" fn(*mut c_void) -> *const c_char;
type Close = unsafe extern "C" fn(*mut c_void);

#[derive(Clone, Copy)]
struct Calls {
    open: Open,
    listen: Listen,
    read: Read,
    error: Told,
    close: Close,
}

/// What a `model.safetensors` holds: its layers, its vocabulary, and where in the file each tensor lies. All in bf16.
pub struct WhisperWeights<'a> {
    pub file: &'a Path,
    pub tensors: &'a [(String, Range<u64>)],
    pub encoder_layers: usize,
    pub decoder_layers: usize,
    pub vocabulary: usize,
}

/// A model on the graphics card. Dropping it gives the card's memory back.
pub struct NativeWhisper {
    calls: Calls,
    handle: *mut c_void,
    vocabulary: usize,
}

// SAFETY: the engine takes one call at a time from any thread, which `&mut self` guarantees.
unsafe impl Send for NativeWhisper {}

impl NativeWhisper {
    pub fn load(library: Library, weights: &WhisperWeights<'_>) -> Result<Self> {
        let module = library.module();
        // SAFETY: the signatures are those of native/engine/whisper.hip, which the DLL is built from.
        let calls = unsafe {
            Calls {
                open: std::mem::transmute::<*const c_void, Open>(address(module, c"wh_open")?),
                listen: std::mem::transmute::<*const c_void, Listen>(address(module, c"wh_listen")?),
                read: std::mem::transmute::<*const c_void, Read>(address(module, c"wh_read")?),
                error: std::mem::transmute::<*const c_void, Told>(address(module, c"wh_error")?),
                close: std::mem::transmute::<*const c_void, Close>(address(module, c"wh_close")?),
            }
        };
        let path = weights.file.to_str().and_then(|p| CString::new(p).ok());
        let path = path.ok_or_else(|| EngineError::new(format!("{} isn't a usable path.", weights.file.display())))?;
        let names = weights.tensors.iter().map(|(name, _)| CString::new(name.as_str()));
        let names = names.collect::<std::result::Result<Vec<_>, _>>().map_err(|_| EngineError::damaged())?;
        let names = names.iter().map(|name| name.as_ptr()).collect::<Vec<_>>();
        let spans = weights.tensors.iter().flat_map(|(_, span)| [span.start, span.end]).collect::<Vec<_>>();
        let count = |n: usize| c_int::try_from(n).map_err(|_| EngineError::damaged());
        let mut error = [0_u8; ERROR_BYTES];
        // SAFETY: `names` and `spans` hold one and two entries for each tensor, and everything outlives the call.
        let handle = unsafe {
            (calls.open)(
                path.as_ptr(),
                names.as_ptr(),
                spans.as_ptr(),
                length_of(&names)?,
                count(weights.encoder_layers)?,
                count(weights.decoder_layers)?,
                count(weights.vocabulary)?,
                error.as_mut_ptr().cast(),
                ERROR_BYTES as c_int,
            )
        };
        if handle.is_null() {
            let why = CStr::from_bytes_until_nul(&error).unwrap_or_default().to_string_lossy();
            return Err(EngineError::gpu(format!("The Urdu model didn't start on your graphics card. {why}")));
        }
        Ok(Self { calls, handle, vocabulary: weights.vocabulary })
    }

    /// Takes in the features of 30 s of sound, band after band.
    pub fn listen(&mut self, features: &[f32]) -> Result<()> {
        if features.len() != FEATURES {
            return Err(EngineError::new(format!("The Urdu model takes {FEATURES} features, not {}.", features.len())));
        }
        // SAFETY: as many features as the engine reads.
        let done = unsafe { (self.calls.listen)(self.handle, features.as_ptr()) };
        self.checked(done)
    }

    /// Reads `tokens` from position `start` on, over whatever was read there before, and gives every token's score for
    /// coming next.
    pub fn read(&mut self, tokens: &[u32], start: usize, scores: &mut Vec<f32>) -> Result<()> {
        scores.resize(self.vocabulary, 0.0);
        for (at, few) in tokens.chunks(TOKENS_AT_ONCE).enumerate() {
            let few = few.iter().map(|&token| c_int::try_from(token).unwrap_or(-1)).collect::<Vec<_>>();
            let start = c_int::try_from(start + at * TOKENS_AT_ONCE).unwrap_or(-1);
            // SAFETY: the engine checks the tokens and their place, and `scores` has room for the vocabulary.
            let done =
                unsafe { (self.calls.read)(self.handle, few.as_ptr(), few.len() as c_int, start, scores.as_mut_ptr()) };
            self.checked(done)?;
        }
        Ok(())
    }

    fn checked(&self, done: c_int) -> Result<()> {
        if done == 0 {
            return Ok(());
        }
        // SAFETY: the engine keeps its last error, as a string that ends.
        let why = unsafe { CStr::from_ptr((self.calls.error)(self.handle)) }.to_string_lossy();
        Err(EngineError::gpu(format!("The Urdu model stopped with an error. {why}")))
    }
}

impl Drop for NativeWhisper {
    fn drop(&mut self) {
        // SAFETY: nothing uses the handle after this.
        unsafe { (self.calls.close)(self.handle) }
    }
}
