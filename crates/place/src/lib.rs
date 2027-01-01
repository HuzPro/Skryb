//! Where the files of this version of Skryb are, and the programs that start it.
//!
//! ```text
//! {app}\python\Skryb.exe, skryb-cli.exe   what shortcuts, the taskbar and agents start (native/host/skryb.c)
//! {app}\starts.txt                        the folder those two run, and the one before the last update
//! {app}\0.43.0\skryb_host.dll             all of one version, run in the process of the program that loads it
//! {app}\0.43.0\skryb-check.exe            runs the version it lies in, whatever starts.txt says
//! ```
//!
//! So the program of this process is in no version's folder, and what belongs to this version is found from the file this
//! code is in. In a checkout that is the program itself.

use std::os::windows::ffi::OsStringExt;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use windows::Win32::Foundation::HMODULE;
use windows::Win32::System::LibraryLoader::{
    GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, GetModuleFileNameW,
    GetModuleHandleExW,
};
use windows::core::PCWSTR;

/// The folder of the two programs. Shortcuts, the taskbar and agents have it written down, so it keeps its name.
pub const PROGRAMS: &str = "python";
pub const SKRYB: &str = "Skryb.exe";
pub const IN_A_TERMINAL: &str = "skryb-cli.exe";
/// A folder with this in it is a version of Skryb.
pub const HOST: &str = "skryb_host.dll";
pub const CHECK: &str = "skryb-check.exe";
/// Where the two programs look for the window of the version that asks for it.
pub const WINDOW: &str = r"Lib\site-packages\skryb\ui-bin\skryb_ui.dll";
const UNINSTALLER: &str = "unins000.exe";
const LONGEST_PATH: usize = 32768;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Place {
    code: PathBuf,
}

impl Place {
    /// Of the version that is running.
    pub fn here() -> &'static Self {
        static HERE: OnceLock<Place> = OnceLock::new();
        HERE.get_or_init(|| Self::of(file_of_this_code().or_else(|| std::env::current_exe().ok()).unwrap_or_default()))
    }

    /// Of the version whose code is in the file `code`.
    pub fn of(code: impl Into<PathBuf>) -> Self {
        Self { code: code.into() }
    }

    /// Where everything lies that comes with this version.
    pub fn folder(&self) -> &Path {
        self.code.parent().unwrap_or(Path::new(""))
    }

    pub fn beside(&self, name: &str) -> PathBuf {
        self.folder().join(name)
    }

    /// The folder of this version, unless this is a checkout.
    pub fn version(&self) -> Option<&Path> {
        self.code.file_name().filter(|name| name.eq_ignore_ascii_case(HOST)).map(|_| self.folder())
    }

    /// The folder Skryb is installed in, with this version in it.
    pub fn app(&self) -> Option<&Path> {
        self.version().and_then(Path::parent)
    }

    /// Whether setup put it here, so that setup can replace it.
    pub fn is_installed(&self) -> bool {
        self.app().is_some_and(|app| app.join(UNINSTALLER).is_file())
    }

    /// What starts Skryb, whichever version that is by then.
    pub fn program(&self) -> PathBuf {
        self.app().map_or_else(|| self.code.clone(), |app| app.join(PROGRAMS).join(SKRYB))
    }

    /// The same for a terminal or an agent.
    pub fn terminal_program(&self) -> PathBuf {
        self.app().map_or_else(|| self.beside(IN_A_TERMINAL), |app| app.join(PROGRAMS).join(IN_A_TERMINAL))
    }

    /// What runs this version and no other.
    pub fn own_program(&self) -> PathBuf {
        self.version().map_or_else(|| self.code.clone(), |version| version.join(CHECK))
    }
}

fn file_of_this_code() -> Option<PathBuf> {
    let mut module = HMODULE::default();
    let flags = GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT;
    let here = PCWSTR(file_of_this_code as *const () as *const u16);
    // SAFETY: with these flags the "name" is an address inside the module, which stays loaded while this runs.
    unsafe { GetModuleHandleExW(flags, here, &mut module) }.ok()?;
    let mut path = vec![0u16; LONGEST_PATH];
    // SAFETY: `path` is as long as the call is told.
    let length = unsafe { GetModuleFileNameW(Some(module), &mut path) } as usize;
    (length > 0 && length < path.len()).then(|| std::ffi::OsString::from_wide(&path[..length]).into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_installed_version_is_started_by_programs_outside_its_folder() {
        let place = Place::of(r"C:\Apps\Skryb\0.43.0\skryb_host.dll");
        assert_eq!(place.version(), Some(Path::new(r"C:\Apps\Skryb\0.43.0")));
        assert_eq!(place.app(), Some(Path::new(r"C:\Apps\Skryb")));
        assert_eq!(place.program(), Path::new(r"C:\Apps\Skryb\python\Skryb.exe"));
        assert_eq!(place.terminal_program(), Path::new(r"C:\Apps\Skryb\python\skryb-cli.exe"));
        assert_eq!(place.own_program(), Path::new(r"C:\Apps\Skryb\0.43.0\skryb-check.exe"));
        assert!(!place.is_installed());
    }

    #[test]
    fn in_a_checkout_the_program_is_all_there_is() {
        let place = Place::of(r"D:\target\debug\skryb.exe");
        assert_eq!((place.version(), place.app()), (None, None));
        assert_eq!([place.program(), place.own_program()], [r"D:\target\debug\skryb.exe"; 2].map(PathBuf::from));
        assert_eq!(place.terminal_program(), Path::new(r"D:\target\debug\skryb-cli.exe"));
    }

    #[test]
    fn this_code_is_found_in_the_program_that_runs_these_tests() {
        assert_eq!(Place::here().program(), std::env::current_exe().unwrap());
    }
}
