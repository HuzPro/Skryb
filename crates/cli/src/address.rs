//! Where the running app's local HTTP API listens, published for CLI commands and removed on quit.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use serde_json::{Value, json};
use skryb_core::paths::Paths;
use skryb_meetings::files::{delete_patiently, write_atomic_keep_previous};
use windows::Win32::Foundation::{CloseHandle, ERROR_ACCESS_DENIED, STILL_ACTIVE};
use windows::Win32::System::Threading::{GetExitCodeProcess, OpenProcess, PROCESS_QUERY_LIMITED_INFORMATION};

pub const ADDRESS_FILE: &str = "api-address.json";

/// Parsed contents of `api-address.json`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AddressRecord {
    pub port: u16,
    pub token: String,
    pub pid: Option<u32>,
}

/// Path to `api-address.json` under the local data directory.
pub fn address_path(paths: &Paths) -> PathBuf {
    paths.local.join(ADDRESS_FILE)
}

/// Manages `api-address.json` for one running app process.
pub struct AppAddress {
    path: PathBuf,
    pid: u32,
}

impl AppAddress {
    /// Create a publisher bound to `path` and the current process id.
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self::with_pid(path, std::process::id())
    }

    /// Create a publisher bound to `paths.local/api-address.json` and the current process id.
    pub fn for_paths(paths: &Paths) -> Self {
        Self::new(address_path(paths))
    }

    /// Create a publisher bound to `path` and an explicit process id.
    pub fn with_pid(path: impl Into<PathBuf>, pid: u32) -> Self {
        Self { path: path.into(), pid }
    }

    /// Path of the address file managed by this instance.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Atomically write port, token, and PID; logs and ignores I/O failures so startup never aborts.
    pub fn publish(&self, port: u16, token: &str) {
        if let Err(err) = self.try_publish(port, token) {
            log::warn!("Couldn't leave the API's address in {}: {err}", self.path.display());
        }
    }

    /// Atomically write port, token, and PID to the address file.
    pub fn try_publish(&self, port: u16, token: &str) -> io::Result<()> {
        if let Some(parent) = self.path.parent().filter(|p| !p.as_os_str().is_empty()) {
            fs::create_dir_all(parent)?;
        }
        let body = json!({
            "port": port,
            "token": token,
            "pid": self.pid,
        })
        .to_string();
        write_atomic_keep_previous(&self.path, &body, None)
    }

    /// Remove the address file only if it still records this process's PID.
    pub fn dispose(&self) {
        let Some(raw) = read_raw_object(&self.path) else {
            return;
        };
        if raw.get("pid").and_then(Value::as_u64) == Some(u64::from(self.pid)) {
            let _ = delete_patiently(&self.path);
        }
    }
}

/// Read and validate `api-address.json`; returns `None` when missing, malformed, or invalid.
pub(crate) fn read_address(path: &Path) -> Option<AddressRecord> {
    let raw = read_raw_object(path)?;
    let port_u64 = raw.get("port")?.as_u64()?;
    let port = u16::try_from(port_u64).ok().filter(|&p| p > 0)?;
    let token = raw.get("token")?.as_str()?.to_owned();
    let pid = raw.get("pid").and_then(Value::as_u64).and_then(|v| u32::try_from(v).ok()).filter(|&v| v > 0);
    Some(AddressRecord { port, token, pid })
}

fn read_raw_object(path: &Path) -> Option<serde_json::Map<String, Value>> {
    let bytes = fs::read(path).ok()?;
    match serde_json::from_slice::<Value>(&bytes).ok()? {
        Value::Object(map) => Some(map),
        _ => None,
    }
}

/// Report whether a Windows process with `pid` is still running.
pub fn is_pid_alive(pid: u32) -> bool {
    if pid == 0 {
        return false;
    }
    // SAFETY: `OpenProcess` returns a handle closed before this function returns.
    let handle = match unsafe { OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, false, pid) } {
        Ok(handle) => handle,
        Err(err) => {
            return err.code() == ERROR_ACCESS_DENIED.to_hresult();
        }
    };
    let mut exit_code: u32 = 0;
    // SAFETY: `handle` is valid and `exit_code` is writable for the call.
    let queried = unsafe { GetExitCodeProcess(handle, &mut exit_code) };
    // SAFETY: `handle` was opened above and is closed once.
    let _ = unsafe { CloseHandle(handle) };
    queried.is_ok() && exit_code == STILL_ACTIVE.0 as u32
}

#[cfg(test)]
mod tests {
    use std::os::windows::process::CommandExt;
    use std::process::{Command, Stdio};
    use std::sync::atomic::{AtomicU32, Ordering};

    use super::*;

    const CREATE_NO_WINDOW: u32 = 0x0800_0000;

    struct TempDir(PathBuf);

    impl TempDir {
        fn new() -> Self {
            static NEXT: AtomicU32 = AtomicU32::new(0);
            let dir = std::env::temp_dir().join(format!(
                "skryb-cli-addr-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn publish_writes_address_file_and_dispose_removes_it() {
        let dir = TempDir::new();
        let paths = Paths { base: dir.0.join("Roaming").join("Skryb"), local: dir.0.join("Local").join("Skryb") };
        let addr_file = address_path(&paths);
        let address = AppAddress::for_paths(&paths);

        address.publish(51234, "a-token");

        assert_eq!(addr_file, dir.0.join("Local").join("Skryb").join("api-address.json"));
        let saved: Value = serde_json::from_str(&fs::read_to_string(&addr_file).unwrap()).unwrap();
        assert_eq!(saved["port"], 51234);
        assert_eq!(saved["token"], "a-token");
        assert_eq!(saved["pid"], std::process::id());

        address.dispose();
        assert!(!addr_file.exists());
    }

    #[test]
    fn dispose_leaves_address_written_by_another_process() {
        let dir = TempDir::new();
        let addr_file = dir.0.join("api-address.json");
        fs::write(&addr_file, json!({"port": 1, "token": "t", "pid": -1}).to_string()).unwrap();

        AppAddress::new(&addr_file).dispose();

        assert!(addr_file.exists());
    }

    #[test]
    fn publish_ignores_unwritable_parent_path() {
        let dir = TempDir::new();
        let blocked = dir.0.join("Skryb");
        fs::write(&blocked, "a file where the folder should be").unwrap();

        AppAddress::new(blocked.join(ADDRESS_FILE)).publish(51234, "a-token");

        assert!(blocked.is_file());
    }

    #[test]
    fn is_pid_alive_distinguishes_current_and_exited_process() {
        assert!(is_pid_alive(std::process::id()));
        assert!(!is_pid_alive(0));

        let mut child = Command::new("cmd")
            .args(["/c", "exit", "0"])
            .creation_flags(CREATE_NO_WINDOW)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let exited_pid = child.id();
        let _ = child.wait().unwrap();
        assert!(!is_pid_alive(exited_pid));
    }
}
