//! An `npk_cuda.dll` for a PC without a graphics card, so that the walk (`tests/walk/10_lost_card.py`) can lose one there.
//! It has the processor read, and goes on as an engine does whose card has stopped answering once the file
//! `the-card-is-gone.txt` beside it names the process it runs in. No installer has it.

use std::ffi::{CStr, c_char, c_float, c_int, c_void};
use std::path::Path;

use skryb_engine::cpu_parakeet::CpuParakeetAdapter;
use skryb_engine::speech_engine::{SpeechEngine, TranscribeOptions};
use skryb_place::Place;

const GONE: &str = "the-card-is-gone.txt";
/// As AMD's and NVIDIA's engines say it.
const STOPPED: &str = "hipStreamSynchronize(s): unspecified launch failure";
const NO_CARD: &str = "hipStreamCreate(&s): invalid device";
const NO_MODEL: &str = "cannot open the model";

fn is_gone() -> bool {
    let whose = std::fs::read_to_string(Place::here().beside(GONE)).unwrap_or_default();
    whose.trim() == std::process::id().to_string()
}

/// The pack for the card is in a folder of the model's own, and the one for the processor is in another.
fn open(pack: &Path) -> Result<CpuParakeetAdapter, String> {
    let model = pack.parent().and_then(Path::parent).filter(|_| pack.is_file()).ok_or(NO_MODEL)?;
    if is_gone() {
        return Err(NO_CARD.into());
    }
    let engine = CpuParakeetAdapter::new(model.to_owned());
    engine.load_model().map_err(|error| error.message)?;
    Ok(engine)
}

/// How many bytes of `text` there was room for.
///
/// # Safety
/// `to` has room for `room` bytes.
unsafe fn write(text: &str, to: *mut c_char, room: c_int) -> c_int {
    let length = text.len().min((room as usize).saturating_sub(1));
    // SAFETY: the caller's promise; `length` is less than `room`.
    unsafe {
        std::ptr::copy_nonoverlapping(text.as_ptr(), to.cast(), length);
        *to.add(length) = 0;
    }
    length as c_int
}

/// # Safety
/// As `npk_load` in native/parakeet/npk.h.
#[unsafe(no_mangle)]
unsafe extern "C" fn npk_load(pack: *const c_char, error: *mut c_char, room: c_int) -> *mut c_void {
    // SAFETY: the caller's promise: a path that ends.
    let pack = unsafe { CStr::from_ptr(pack) }.to_string_lossy();
    match open(Path::new(pack.as_ref())) {
        Ok(engine) => Box::into_raw(Box::new(engine)).cast(),
        Err(why) => {
            // SAFETY: the caller's promise: room for `room` bytes.
            unsafe { write(&why, error, room) };
            std::ptr::null_mut()
        }
    }
}

/// # Safety
/// As `npk_transcribe` in native/parakeet/npk.h.
#[unsafe(no_mangle)]
unsafe extern "C" fn npk_transcribe(
    engine: *mut c_void,
    samples: *const c_float,
    count: c_int,
    text: *mut c_char,
    room: c_int,
) -> c_int {
    // SAFETY: the caller's promise: an engine of `npk_load`'s, and `count` samples.
    let (engine, heard) =
        unsafe { (&*engine.cast::<CpuParakeetAdapter>(), std::slice::from_raw_parts(samples, count as usize)) };
    let read = match is_gone() {
        true => Err(STOPPED.to_owned()),
        false => engine.transcribe(heard, &TranscribeOptions::default()).map_err(|error| error.message),
    };
    // SAFETY: the caller's promise: room for `room` bytes.
    unsafe {
        match read {
            Ok(said) => write(&said.text, text, room),
            Err(why) => {
                write(&why, text, room);
                -1
            }
        }
    }
}

#[unsafe(no_mangle)]
extern "C" fn npk_stats(_engine: *mut c_void) -> *const c_char {
    c"{}".as_ptr()
}

/// # Safety
/// As `npk_free` in native/parakeet/npk.h.
#[unsafe(no_mangle)]
unsafe extern "C" fn npk_free(engine: *mut c_void) {
    // SAFETY: the caller's promise: an engine of `npk_load`'s that nobody uses any more.
    drop(unsafe { Box::from_raw(engine.cast::<CpuParakeetAdapter>()) });
}
