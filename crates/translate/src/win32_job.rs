//! Tie child processes to this process's lifetime using a Win32 job object.

use std::io;
use std::sync::Mutex;

use windows::Win32::Foundation::{CloseHandle, HANDLE};
use windows::Win32::System::JobObjects::{
    AssignProcessToJobObject, CreateJobObjectW, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION, JobObjectExtendedLimitInformation, SetInformationJobObject,
};
use windows::Win32::System::Threading::{OpenProcess, PROCESS_SET_QUOTA, PROCESS_TERMINATE};

use crate::unpoisoned;

// Intentionally leaked for the lifetime of the process so Windows closes the job
// handle on exit or crash and terminates every assigned child process.
static APP_JOB: Mutex<Option<usize>> = Mutex::new(None);

/// Put process `pid` in the singleton job that terminates when this process ends.
pub fn bind_to_app_lifetime(pid: u32) -> io::Result<()> {
    let job = app_job()?;
    // SAFETY: `OpenProcess` returns a new handle or an error.
    let process = unsafe { OpenProcess(PROCESS_SET_QUOTA | PROCESS_TERMINATE, false, pid) }.map_err(win_error)?;
    // SAFETY: `job` is kept alive for the process lifetime and `process` is valid until closed below.
    let assigned = unsafe { AssignProcessToJobObject(job, process) };
    // SAFETY: `process` is owned here and closed once.
    let _ = unsafe { CloseHandle(process) };
    assigned.map_err(win_error)
}

fn app_job() -> io::Result<HANDLE> {
    let mut slot = unpoisoned(&APP_JOB);
    if let Some(raw) = *slot {
        return Ok(HANDLE(raw as *mut _));
    }
    // SAFETY: null security attributes and unnamed job object are valid.
    let job = unsafe { CreateJobObjectW(None, None) }.map_err(win_error)?;
    let mut info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION::default();
    info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
    // SAFETY: `info` matches `JobObjectExtendedLimitInformation` and outlives the call.
    let configured = unsafe {
        SetInformationJobObject(
            job,
            JobObjectExtendedLimitInformation,
            (&raw const info).cast(),
            size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
        )
    };
    if let Err(error) = configured {
        // SAFETY: failed setup, so release the unconfigured job handle.
        let _ = unsafe { CloseHandle(job) };
        return Err(win_error(error));
    }
    *slot = Some(job.0 as usize);
    Ok(job)
}

fn win_error(error: windows::core::Error) -> io::Error {
    let code = error.code().0 as u32;
    let raw = if code >> 16 == 0x8007 { (code & 0xffff) as i32 } else { code as i32 };
    io::Error::from_raw_os_error(raw)
}

#[cfg(test)]
mod tests {
    use std::os::windows::process::CommandExt;
    use std::process::{Command, Stdio};

    use super::*;

    const CREATE_NO_WINDOW: u32 = 0x0800_0000;

    #[test]
    fn assigns_a_live_child_process_to_the_singleton_job_and_rejects_invalid_pids() {
        assert!(bind_to_app_lifetime(0).is_err());
        let mut child = Command::new("cmd")
            .args(["/c", "exit 0"])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .creation_flags(CREATE_NO_WINDOW)
            .spawn()
            .unwrap();
        let pid = child.id();
        // Either the child is still alive and joins cleanly, or it exited before OpenProcess.
        let result = bind_to_app_lifetime(pid);
        let _ = child.wait();
        if let Err(error) = result {
            assert!(
                matches!(error.raw_os_error(), Some(87 | 5)),
                "unexpected bind error for short-lived child: {error:?}"
            );
        }
        assert!(app_job().is_ok());
    }
}
