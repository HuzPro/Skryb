//! The terminal a program without a window of its own was started from.

use windows::Win32::Foundation::HANDLE;
use windows::Win32::Storage::FileSystem::{FILE_TYPE_UNKNOWN, GetFileType};
use windows::Win32::System::Console::{
    ATTACH_PARENT_PROCESS, AttachConsole, CONSOLE_MODE, GetConsoleMode, GetStdHandle, STD_ERROR_HANDLE,
    STD_INPUT_HANDLE, STD_OUTPUT_HANDLE, SetStdHandle,
};

/// Connects this program to the terminal it was started from. False when there is none.
///
/// Windows points input, output and errors at the terminal then, even those that `cmd` had sent to a file or another
/// program, so those are put back.
pub fn attach_parent_console() -> bool {
    let streams = [STD_INPUT_HANDLE, STD_OUTPUT_HANDLE, STD_ERROR_HANDLE];
    // SAFETY: these only read what this process was started with.
    let given = streams.map(|stream| unsafe { GetStdHandle(stream) }.ok().filter(|handle| is_open(*handle)));
    // SAFETY: fails without a terminal, and nothing changes then.
    if unsafe { AttachConsole(ATTACH_PARENT_PROCESS) }.is_err() {
        return false;
    }
    for (stream, handle) in streams.into_iter().zip(given) {
        if let Some(handle) = handle.filter(|handle| !is_terminal(*handle)) {
            // SAFETY: the handle was given to this process and nobody closes it.
            let _ = unsafe { SetStdHandle(stream, handle) };
        }
    }
    true
}

fn is_open(handle: HANDLE) -> bool {
    // SAFETY: a handle that isn't open is only answered with "unknown".
    !handle.is_invalid() && unsafe { GetFileType(handle) } != FILE_TYPE_UNKNOWN
}

fn is_terminal(handle: HANDLE) -> bool {
    let mut mode = CONSOLE_MODE::default();
    // SAFETY: `mode` is valid for the call.
    unsafe { GetConsoleMode(handle, &mut mode) }.is_ok()
}
