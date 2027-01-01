//! `skryb.exe` has no window or terminal of its own, so what it says has to find its way to whoever started it.

use std::fs;
use std::os::windows::process::CommandExt;
use std::path::PathBuf;
use std::process::Command;

const CREATE_NO_WINDOW: u32 = 0x0800_0000;

struct Folder(PathBuf);

impl Folder {
    fn new(name: &str) -> Self {
        let folder = std::env::temp_dir().join(format!("skryb-terminal-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&folder);
        fs::create_dir_all(&folder).unwrap();
        Self(folder)
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn what_it_says_goes_to_the_file_or_program_that_cmd_sends_it_to() {
    let folder = Folder::new("cmd");
    let skryb = env!("CARGO_BIN_EXE_skryb");
    let cmd = |line: String| {
        // The quotes around the whole line are for cmd, which takes the outermost ones away.
        let ran = Command::new("cmd").raw_arg(format!("/d /s /c \"{line}\"")).creation_flags(CREATE_NO_WINDOW).output();
        ran.unwrap()
    };
    let file = folder.0.join("said.txt");
    let ran = cmd(format!("\"{skryb}\" --no-such-option 2> \"{}\"", file.display()));
    assert_eq!(ran.status.code(), Some(2));
    assert!(fs::read_to_string(&file).unwrap().contains("--no-such-option"));
    let piped = cmd(format!("\"{skryb}\" --no-such-option 2>&1 | findstr no-such"));
    assert!(String::from_utf8_lossy(&piped.stdout).contains("--no-such-option"));
}

#[test]
fn the_folder_from_when_it_was_called_voicetotext_is_moved_before_anything_is_written() {
    let folder = Folder::new("old-name");
    let (roaming, local) = (folder.0.join("Roaming"), folder.0.join("Local"));
    let (old, other) = (roaming.join("VoiceToText"), folder.0.join("other"));
    for made in [&old, &local, &other] {
        fs::create_dir_all(made).unwrap();
    }
    fs::write(old.join("config.json"), r#"{"transcription": {"language": "ur"}}"#).unwrap();
    fs::write(other.join("config.json"), r#"{"transcription": {"language": "ar"}}"#).unwrap();
    let ran = Command::new(env!("CARGO_BIN_EXE_skryb"))
        .arg("--import-from")
        .arg(&other)
        .env("APPDATA", &roaming)
        .env("LOCALAPPDATA", &local)
        .env_remove("SKRYB_HOME")
        .creation_flags(CREATE_NO_WINDOW)
        .output()
        .unwrap();
    assert!(ran.status.success(), "{}", String::from_utf8_lossy(&ran.stderr));
    assert!(!old.exists());
    let settings = fs::read_to_string(roaming.join("Skryb").join("config.json")).unwrap();
    assert!(settings.contains("ur"), "the settings that were there already are replaced: {settings}");
}
