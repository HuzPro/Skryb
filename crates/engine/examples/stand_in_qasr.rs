//! A `qasr.dll` that hears nothing and always says the same, for trying Skryb where there is no graphics card.
//! It says what is in `stand-in.txt` beside the program.

use std::ffi::{CStr, c_char, c_float, c_int, c_void};
use std::time::Duration;

const ANYTHING: *mut c_void = std::ptr::without_provenance_mut(1);
/// About what a real one needs for a sentence.
const READING: Duration = Duration::from_millis(150);

/// # Safety
/// As `qasr_load` in native/engine/qasr.h.
#[unsafe(no_mangle)]
unsafe extern "C" fn qasr_load(model: *const c_char, error: *mut c_char, length: c_int) -> *mut c_void {
    const NO_MODEL: &CStr = c"cannot open the model";
    // SAFETY: the caller's promise: a path that ends, and room for `length` bytes.
    unsafe {
        if CStr::from_ptr(model).to_str().is_ok_and(|model| std::path::Path::new(model).is_file()) {
            return ANYTHING;
        }
        let why = NO_MODEL.to_bytes_with_nul();
        if why.len() <= length as usize {
            std::ptr::copy_nonoverlapping(why.as_ptr(), error.cast(), why.len());
        }
    }
    std::ptr::null_mut()
}

#[unsafe(no_mangle)]
extern "C" fn qasr_free(_engine: *mut c_void) {}

#[unsafe(no_mangle)]
extern "C" fn qasr_punctuation_marks(_engine: *mut c_void) -> *const c_char {
    c"[]".as_ptr()
}

#[unsafe(no_mangle)]
extern "C" fn qasr_stats(_engine: *mut c_void) -> *const c_char {
    const SAID: &CStr = c"stand-in";
    SAID.as_ptr()
}

/// # Safety
/// As `qasr_transcribe_guess` in native/engine/qasr.h.
#[unsafe(no_mangle)]
unsafe extern "C" fn qasr_transcribe_guess(
    _engine: *mut c_void,
    samples: *const c_float,
    count: c_int,
    _prefix: *const c_int,
    _prefix_length: c_int,
    _suffix: *const c_int,
    _suffix_length: c_int,
    _guess: *mut c_int,
    guess_length: *mut c_int,
    _guess_room: c_int,
    _stop: *const c_int,
    text: *mut c_char,
    room: c_int,
) -> c_int {
    std::thread::sleep(READING);
    let file = std::env::current_exe().unwrap_or_default().with_file_name("stand-in.txt");
    let said = std::fs::read_to_string(file).unwrap_or_else(|_| "This is what I said.".into());
    // SAFETY: the caller's promise: `count` samples, and room for the text.
    unsafe {
        *guess_length = 0;
        let is_speech = std::slice::from_raw_parts(samples, count as usize).iter().any(|sample| sample.abs() > 0.01);
        let said = if is_speech { said.trim().as_bytes() } else { b"" };
        let length = said.len().min(room as usize);
        std::ptr::copy_nonoverlapping(said.as_ptr(), text.cast(), length);
        length as c_int
    }
}

/// Every part of a recording has to be read by itself.
#[unsafe(no_mangle)]
extern "C" fn qasr_line_begin(
    _engine: *mut c_void,
    _number: c_int,
    _samples: *const c_float,
    _count: c_int,
    _prefix: *const c_int,
    _prefix_length: c_int,
    _suffix: *const c_int,
    _suffix_length: c_int,
    _error: *mut c_char,
    _room: c_int,
) -> c_int {
    const ALONE: c_int = -2;
    ALONE
}

/// # Safety
/// As `qasr_line_next` in native/engine/qasr.h.
#[unsafe(no_mangle)]
unsafe extern "C" fn qasr_line_next(
    _engine: *mut c_void,
    _until: *const c_int,
    number: *mut c_int,
    _text: *mut c_char,
    _room: c_int,
) -> c_int {
    // SAFETY: the caller's promise.
    unsafe { *number = -1 };
    0
}

#[unsafe(no_mangle)]
extern "C" fn qasr_lines_free(_engine: *mut c_void) {}
