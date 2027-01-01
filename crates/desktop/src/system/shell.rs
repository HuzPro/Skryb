//! Asks Windows to open something, throw something away or end this program.

use std::path::{Path, absolute};

use windows::Win32::System::Threading::{GetCurrentProcess, TerminateProcess};
use windows::Win32::UI::Shell::{
    FO_DELETE, FOF_ALLOWUNDO, FOF_NOCONFIRMATION, FOF_NOERRORUI, FOF_SILENT, FOF_WANTNUKEWARNING, SHFILEOPSTRUCTW,
    SHFileOperationW, ShellExecuteW,
};
use windows::Win32::UI::WindowsAndMessaging::SW_SHOWNORMAL;
use windows::core::{PCWSTR, w};

use crate::win::{join_com, wide};

/// Opens a file, folder or address such as `ms-settings:sound` as a double click would.
pub fn open(target: &str) -> Result<(), String> {
    join_com();
    let name = wide(target);
    // SAFETY: the texts outlive the call.
    let answer = unsafe {
        ShellExecuteW(None, w!("open"), PCWSTR(name.as_ptr()), PCWSTR::null(), PCWSTR::null(), SW_SHOWNORMAL)
    };
    // Anything above 32 is success.
    let code = answer.0.addr();
    if code > 32 { Ok(()) } else { Err(format!("Windows couldn't open {target}, error {code}.")) }
}

/// Fails when it is still there afterwards: in use, refused, or kept when Windows asked.
///
/// Where there is no Recycle Bin (a network drive, a file too big for it) Windows asks before deleting
/// for good.
pub fn move_to_recycle_bin(path: &Path) -> Result<(), String> {
    let name = path.file_name().unwrap_or(path.as_os_str()).to_string_lossy().into_owned();
    let full = absolute(path).map_err(|error| format!("Windows couldn't find {name}. {error}"))?;
    // A list of paths, which an empty one ends.
    let mut from = wide(&full.to_string_lossy());
    from.push(0);
    let mut operation = SHFILEOPSTRUCTW {
        wFunc: FO_DELETE,
        pFrom: PCWSTR(from.as_ptr()),
        fFlags: (FOF_ALLOWUNDO | FOF_NOCONFIRMATION | FOF_SILENT | FOF_NOERRORUI | FOF_WANTNUKEWARNING).0 as u16,
        ..Default::default()
    };
    // SAFETY: the list outlives the call.
    let code = unsafe { SHFileOperationW(&mut operation) };
    if operation.fAnyOperationsAborted.as_bool() {
        return Err(format!("{name} wasn't deleted, because you cancelled it."));
    }
    if code != 0 || path.exists() {
        return Err(format!(
            "Windows couldn't move {name} to the Recycle Bin, error {code:#x}. Close anything that's using it and try again."
        ));
    }
    Ok(())
}

/// Ends this process without running its libraries' shutdown code, where a graphics driver can hang.
pub fn exit_now(code: u32) -> ! {
    // SAFETY: nothing of this process is used afterwards.
    let _ = unsafe { TerminateProcess(GetCurrentProcess(), code) };
    std::process::abort()
}
