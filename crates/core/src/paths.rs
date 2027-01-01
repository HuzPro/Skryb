//! Where everything Skryb keeps is.

use std::io;
use std::path::{Path, PathBuf};

use skryb_place::Place;

/// One folder in place of both of Skryb's own, for tests and trials.
pub const HOME_ENV: &str = "SKRYB_HOME";
/// The same beside the program, for a copy that shares nothing with another Skryb on this PC.
const HOME_BESIDE: &str = "home";

#[derive(Clone, Debug)]
pub struct Paths {
    /// Settings, words, names and models.
    pub base: PathBuf,
    /// What stays on this machine.
    pub local: PathBuf,
}

impl Paths {
    /// Skryb's folders under `%APPDATA%` and `%LOCALAPPDATA%`, or for both `SKRYB_HOME` or the `home` beside the program.
    pub fn from_env() -> io::Result<Self> {
        let folder = |name: &str| std::env::var_os(name).filter(|value| !value.is_empty()).map(PathBuf::from);
        if let Some(home) = folder(HOME_ENV) {
            return Ok(Self::at(home));
        }
        if let Some(home) = home_beside(Place::here()) {
            return Ok(Self::at(home));
        }
        let missing = || io::Error::new(io::ErrorKind::NotFound, "Windows doesn't say where APPDATA is");
        let roaming = folder("APPDATA").ok_or_else(missing)?;
        let local = folder("LOCALAPPDATA")
            .or_else(|| std::env::home_dir().map(|home| home.join("AppData").join("Local")))
            .ok_or_else(missing)?;
        Ok(Self { base: roaming.join("Skryb"), local: local.join("Skryb") })
    }

    pub fn at(home: impl Into<PathBuf>) -> Self {
        let home = home.into();
        Self { base: home.clone(), local: home }
    }

    /// Whether this copy keeps to itself, away from the folders every other Skryb shares.
    pub fn is_own_home(&self) -> bool {
        self.base == self.local
    }

    pub fn config(&self) -> PathBuf {
        self.base.join("config.json")
    }

    pub fn models(&self) -> PathBuf {
        self.base.join("models")
    }

    pub fn dictionary(&self) -> PathBuf {
        self.base.join("dictionary.json")
    }

    pub fn people(&self) -> PathBuf {
        self.base.join("people.json")
    }

    pub fn rule_counts(&self) -> PathBuf {
        self.base.join("rule_counts.json")
    }

    pub fn updates(&self) -> PathBuf {
        self.local.join("updates")
    }

    pub fn history_index(&self) -> PathBuf {
        self.local.join("cache").join("history-index-v1.json")
    }

    pub fn prompts(&self) -> PathBuf {
        self.local.join("cache").join("prompts-v1.json")
    }

    /// The folder history is kept in: the configured one when it can be used, else Skryb's own. Made if need be.
    pub fn diagnostics(&self, configured: &str) -> io::Result<PathBuf> {
        let configured = crate::words::strip(configured);
        if !configured.is_empty() {
            let folder = expanded(configured);
            match std::fs::create_dir_all(&folder) {
                Ok(()) => return Ok(folder),
                Err(error) => log::warn!("Diagnostics folder '{}' is unusable: {error}", folder.display()),
            }
        }
        let own = self.base.join("diagnostics");
        std::fs::create_dir_all(&own)?;
        Ok(own)
    }
}

fn home_beside(place: &Place) -> Option<PathBuf> {
    Some(place.beside(HOME_BESIDE)).filter(|home| home.is_dir())
}

pub(crate) fn expanded(folder: &str) -> PathBuf {
    match (folder.strip_prefix('~'), std::env::home_dir()) {
        (Some(rest), Some(home)) if rest.is_empty() || rest.starts_with(['/', '\\']) => {
            tidy(&home.join(rest.trim_start_matches(['/', '\\'])))
        }
        _ => tidy(Path::new(folder)),
    }
}

/// `folder` written the way Windows shows it, with no doubled or trailing separators.
pub(crate) fn tidy(folder: &Path) -> PathBuf {
    folder.components().collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::files::testing::Scratch;

    #[test]
    fn history_goes_to_the_chosen_folder_and_to_skrybs_own_when_that_one_is_unusable() {
        let home = Scratch::new();
        let paths = Paths::at(&*home);
        let own = home.join("diagnostics");
        assert_eq!(paths.diagnostics("  ").unwrap(), own);
        let chosen = home.join("Größe ✓").join("logs");
        assert_eq!(paths.diagnostics(&format!(" {} ", chosen.display())).unwrap(), chosen);
        assert!(chosen.is_dir());
        std::fs::write(home.join("a file"), "").unwrap();
        assert_eq!(paths.diagnostics(home.join("a file").to_str().unwrap()).unwrap(), own);
    }

    #[test]
    fn a_copy_with_a_home_beside_it_keeps_everything_there() {
        let folder = Scratch::new();
        let copy = Place::of(folder.join("skryb.exe"));
        assert_eq!(home_beside(&copy), None);
        std::fs::write(folder.join("home"), "").unwrap();
        assert_eq!(home_beside(&copy), None);
        std::fs::remove_file(folder.join("home")).unwrap();
        std::fs::create_dir(folder.join("home")).unwrap();
        assert_eq!(home_beside(&copy), Some(folder.join("home")));
        assert!(Paths::at(folder.join("home")).is_own_home());
    }

    #[test]
    fn a_folder_is_shown_with_windows_separators() {
        assert_eq!(tidy(Path::new("D:/Notes//work/")).to_str(), Some(r"D:\Notes\work"));
        assert_eq!(tidy(Path::new(r"D:\")).to_str(), Some(r"D:\"));
    }
}
