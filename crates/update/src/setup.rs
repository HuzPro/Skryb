//! Starting the downloaded installer on its own, so it outlives this process and starts the new one.

use std::ffi::OsString;
use std::io;
use std::os::windows::process::CommandExt;
use std::path::Path;
use std::process::{Child, Command, Stdio};

const DETACHED_PROCESS: u32 = 0x0000_0008;
const CREATE_NEW_PROCESS_GROUP: u32 = 0x0000_0200;
const CREATE_BREAKAWAY_FROM_JOB: u32 = 0x0100_0000;

/// An installer process that has been started.
pub trait RunningSetup: Send {
    fn has_exited(&mut self) -> bool;
}

impl RunningSetup for Child {
    fn has_exited(&mut self) -> bool {
        !matches!(self.try_wait(), Ok(None))
    }
}

/// Start `installer` silently, waiting for this process to exit once it reports ready.
pub fn run_installer(installer: &Path, log: &Path, progress: &Path) -> Result<Box<dyn RunningSetup>, String> {
    let args = installer_args(std::process::id(), log, progress);
    let flags = DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP;
    let spawn = |creation_flags: u32| {
        Command::new(installer)
            .args(&args)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .creation_flags(creation_flags)
            .spawn()
    };
    let child = match spawn(flags | CREATE_BREAKAWAY_FROM_JOB) {
        Ok(child) => child,
        // A job that forbids breaking away refuses the flag; setup still runs inside the job.
        Err(error) if error.kind() == io::ErrorKind::PermissionDenied => {
            spawn(flags).map_err(|error| io_in_words(&error))?
        }
        Err(error) => return Err(io_in_words(&error)),
    };
    Ok(Box::new(child))
}

fn installer_args(pid: u32, log: &Path, progress: &Path) -> Vec<OsString> {
    let with_path = |prefix: &str, path: &Path| {
        let mut arg = OsString::from(prefix);
        arg.push(path);
        arg
    };
    vec![
        OsString::from("/VERYSILENT"),
        OsString::from("/SUPPRESSMSGBOXES"),
        OsString::from("/NORESTART"),
        OsString::from("/FORCECLOSEAPPLICATIONS"),
        OsString::from("/KEEPSRUNNING"),
        OsString::from(format!("/WAITPID={pid}")),
        with_path("/LOG=", log),
        with_path("/PROGRESSFILE=", progress),
    ]
}

pub(crate) fn io_in_words(error: &io::Error) -> String {
    if let Some(code) = error.raw_os_error() {
        match code {
            39 | 112 => return "The disk is full. Free up some space, then try again.".into(),
            32 | 33 | 1224 => return "Another program is using the file. Close that program, then try again.".into(),
            2 | 3 => return "That file or folder isn't there.".into(),
            5 => return "Windows won't let Skryb run that file.".into(),
            _ => {}
        }
    }
    match error.kind() {
        io::ErrorKind::NotFound => "That file or folder isn't there.".into(),
        io::ErrorKind::PermissionDenied => "Windows won't let Skryb run that file.".into(),
        io::ErrorKind::StorageFull => "The disk is full. Free up some space, then try again.".into(),
        _ => "What went wrong is in Skryb's logs. You can open them in Settings.".into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn installer_is_started_silently_keeping_skryb_running_until_ready() {
        let args = installer_args(4321, Path::new(r"C:\u\install-0.2.0.log"), Path::new(r"C:\u\install-progress.json"));
        let strings: Vec<_> = args.into_iter().map(|arg| arg.to_string_lossy().into_owned()).collect();
        assert_eq!(
            strings,
            [
                "/VERYSILENT",
                "/SUPPRESSMSGBOXES",
                "/NORESTART",
                "/FORCECLOSEAPPLICATIONS",
                "/KEEPSRUNNING",
                "/WAITPID=4321",
                r"/LOG=C:\u\install-0.2.0.log",
                r"/PROGRESSFILE=C:\u\install-progress.json",
            ]
        );
    }
}
