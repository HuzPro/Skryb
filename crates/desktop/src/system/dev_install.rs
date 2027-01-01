//! Development install helpers: Start Menu shortcut and starting another copy of the launcher.

use std::fs;
use std::io;
use std::os::windows::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use windows::Win32::System::Threading::CREATE_NO_WINDOW;

const CREATE_SHORTCUT_SCRIPT: &str = concat!(
    "$shell = New-Object -ComObject WScript.Shell\n",
    "$shortcut = $shell.CreateShortcut($env:SKRYB_SHORTCUT_PATH)\n",
    "$shortcut.TargetPath = $env:SKRYB_LAUNCHER_PATH\n",
    "$shortcut.WorkingDirectory = Split-Path $env:SKRYB_LAUNCHER_PATH\n",
    "$shortcut.Description = 'Skryb development install'\n",
    "$shortcut.Save()\n",
    "$check = $shell.CreateShortcut($env:SKRYB_SHORTCUT_PATH)\n",
    "[Console]::Out.Write($check.TargetPath)"
);

/// Starts the app again through `launcher`, detached from standard handles.
pub fn start_another_copy(launcher: &Path, args: &[&str]) -> io::Result<u32> {
    let child =
        Command::new(launcher).args(args).stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null()).spawn()?;
    Ok(child.id())
}

/// Creates a Windows `.lnk` shortcut at `destination` pointing to `target`, verifying its target.
pub fn create_shortcut(target: &Path, destination: &Path) -> Result<String, String> {
    let resolved_target = resolve_existing_file(target)?;
    if let Some(parent) = destination.parent() {
        fs::create_dir_all(parent).map_err(|err| format!("Shortcut folder creation failed: {err}"))?;
    }
    let system_root = std::env::var_os("SystemRoot").ok_or_else(|| "SystemRoot is not set".to_owned())?;
    let powershell = PathBuf::from(system_root).join(r"System32\WindowsPowerShell\v1.0\powershell.exe");
    let output = Command::new(powershell)
        .args(["-NoProfile", "-NonInteractive", "-Command", CREATE_SHORTCUT_SCRIPT])
        .env("SKRYB_LAUNCHER_PATH", &resolved_target)
        .env("SKRYB_SHORTCUT_PATH", destination)
        .creation_flags(CREATE_NO_WINDOW.0)
        .output()
        .map_err(|err| format!("Shortcut creation failed: {err}"))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_owned();
        let detail = if stderr.is_empty() { "PowerShell returned no details".to_owned() } else { stderr };
        return Err(format!("Shortcut creation failed: {detail}"));
    }
    if !destination.is_file() {
        return Err(format!("Shortcut was not created: {}", destination.display()));
    }
    let stdout = String::from_utf8_lossy(&output.stdout).trim().to_owned();
    let checked = normalize_path(Path::new(&stdout));
    if checked != normalize_path(&resolved_target) {
        return Err("Shortcut target verification failed".to_owned());
    }
    Ok(format!("Created {}", destination.display()))
}

fn resolve_existing_file(target: &Path) -> Result<PathBuf, String> {
    if !target.is_file() {
        return Err(format!("GUI launcher not found: {}", target.display()));
    }
    Ok(strip_verbatim_prefix(fs::canonicalize(target).unwrap_or_else(|_| target.to_path_buf())))
}

fn normalize_path(path: &Path) -> PathBuf {
    let canonical = fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    PathBuf::from(strip_verbatim_prefix(canonical).to_string_lossy().to_lowercase())
}

fn strip_verbatim_prefix(path: PathBuf) -> PathBuf {
    let raw = path.to_string_lossy();
    if let Some(stripped) = raw.strip_prefix(r"\\?\") { PathBuf::from(stripped) } else { path }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn create_shortcut_rejects_missing_launcher() {
        let tmp = std::env::temp_dir().join(format!("skryb-dev-install-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();
        assert!(create_shortcut(&tmp.join("missing.exe"), &tmp.join("test.lnk")).is_err());
        let _ = fs::remove_dir_all(&tmp);
    }
}
