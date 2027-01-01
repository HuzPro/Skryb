//! `skryb-check.exe`: runs the version it lies beside, whatever `starts.txt` says. Setup asks it whether a version it has
//! just unpacked can run, and each version tries the graphics card in it, where a driver that crashes takes nothing along.
#![windows_subsystem = "windows"]

use std::ffi::{OsString, c_char, c_int, c_void};
use std::os::windows::ffi::{OsStrExt, OsStringExt};

const LOAD_WITH_ALTERED_SEARCH_PATH: u32 = 0x8;
const CANT_BE_LOADED: i32 = 3;

#[link(name = "kernel32")]
unsafe extern "system" {
    fn LoadLibraryExW(path: *const u16, reserved: *mut c_void, flags: u32) -> *mut c_void;
    fn GetProcAddress(library: *mut c_void, name: *const c_char) -> *const c_void;
}

fn main() {
    std::process::exit(run().unwrap_or(CANT_BE_LOADED));
}

fn run() -> Option<i32> {
    let program = std::env::current_exe().ok()?;
    let path: Vec<u16> = program.with_file_name("skryb_host.dll").as_os_str().encode_wide().chain([0]).collect();
    // SAFETY: the path ends in a zero, and the library stays loaded.
    let host = unsafe { LoadLibraryExW(path.as_ptr(), std::ptr::null_mut(), LOAD_WITH_ALTERED_SEARCH_PATH) };
    if host.is_null() {
        eprintln!("{} can't be loaded: {}", OsString::from_wide(&path).display(), std::io::Error::last_os_error());
        return None;
    }
    // SAFETY: the library is loaded and the name ends in a zero.
    let check = unsafe { GetProcAddress(host, c"skryb_host_check".as_ptr()) };
    if check.is_null() {
        return None;
    }
    // SAFETY: it is this function in src/lib.rs, of the same version.
    let check: extern "C" fn() -> c_int = unsafe { std::mem::transmute(check) };
    Some(check())
}
