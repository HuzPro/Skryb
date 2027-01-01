//! The skin of the moment: the look picked in Settings, as Windows' own switches let it show.

use windows::Win32::Graphics::Gdi::{
    COLOR_HIGHLIGHT, COLOR_HIGHLIGHTTEXT, COLOR_WINDOW, COLOR_WINDOWTEXT, GetSysColor, SYS_COLOR_INDEX,
};
use windows::Win32::System::Registry::{HKEY_CURRENT_USER, RRF_RT_REG_DWORD, RegGetValueW};
use windows::Win32::UI::Accessibility::{HCF_HIGHCONTRASTON, HIGHCONTRASTW};
use windows::Win32::UI::WindowsAndMessaging::{
    SPI_GETCLIENTAREAANIMATION, SPI_GETHIGHCONTRAST, SYSTEM_PARAMETERS_INFO_ACTION, SystemParametersInfoW,
};
use windows::core::{BOOL, PCWSTR, w};

use crate::skin::{Colourway, ContrastColours, PillSkin, Rgb, Theme};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Appearance {
    /// Light or dark as Windows' setting for apps is.
    #[default]
    System,
    Light,
    Dark,
}

/// What Settings says about the pill's looks.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Look {
    pub theme: Theme,
    /// The theme's own colourway without one.
    pub colourway: Option<Colourway>,
    pub appearance: Appearance,
}

impl Look {
    /// From the saved `ui.theme`, that theme's `ui.colourways` entry and `ui.appearance`. Missing
    /// or unknown words count as the ones the app starts with.
    pub fn from_saved(theme: &str, colourway: &str, appearance: &str) -> Look {
        Look {
            theme: Theme::named(theme),
            colourway: Colourway::named(colourway),
            appearance: match appearance {
                "light" => Appearance::Light,
                "dark" => Appearance::Dark,
                _ => Appearance::System,
            },
        }
    }

    pub(crate) fn skin(self, windows: &WindowsLook) -> PillSkin {
        let dark = match self.appearance {
            Appearance::System => windows.apps_are_dark,
            Appearance::Light => false,
            Appearance::Dark => true,
        };
        let skin = PillSkin { still: !windows.animates, ..PillSkin::new(self.theme, dark, self.colourway) };
        match windows.contrast {
            Some(colours) => skin.in_contrast(colours),
            None if windows.is_transparent => skin,
            None => skin.without_glass(),
        }
    }
}

/// The Windows settings the pill follows.
#[derive(Clone, Copy, Debug)]
pub(crate) struct WindowsLook {
    pub apps_are_dark: bool,
    pub is_transparent: bool,
    pub animates: bool,
    pub contrast: Option<ContrastColours>,
}

impl WindowsLook {
    /// Settings Windows doesn't tell count as the ones it ships with.
    pub fn now() -> WindowsLook {
        WindowsLook {
            apps_are_dark: personalised(w!("AppsUseLightTheme")) == Some(0),
            is_transparent: personalised(w!("EnableTransparency")) != Some(0),
            animates: animates(),
            contrast: contrast_colours(),
        }
    }
}

fn personalised(name: PCWSTR) -> Option<u32> {
    let mut value = 0u32;
    let mut size = size_of::<u32>() as u32;
    // SAFETY: Windows writes at most `size` bytes to `value`.
    let answer = unsafe {
        RegGetValueW(
            HKEY_CURRENT_USER,
            w!(r"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize"),
            name,
            RRF_RT_REG_DWORD,
            None,
            Some((&raw mut value).cast()),
            Some(&mut size),
        )
    };
    answer.is_ok().then_some(value)
}

fn animates() -> bool {
    let mut enabled = BOOL::from(true);
    ask(SPI_GETCLIENTAREAANIMATION, 0, &mut enabled);
    enabled.as_bool()
}

fn contrast_colours() -> Option<ContrastColours> {
    let size = size_of::<HIGHCONTRASTW>() as u32;
    let mut contrast = HIGHCONTRASTW { cbSize: size, ..Default::default() };
    let is_on = ask(SPI_GETHIGHCONTRAST, size, &mut contrast) && contrast.dwFlags.contains(HCF_HIGHCONTRASTON);
    is_on.then(|| ContrastColours {
        window: system_colour(COLOR_WINDOW),
        text: system_colour(COLOR_WINDOWTEXT),
        highlight: system_colour(COLOR_HIGHLIGHT),
        highlight_text: system_colour(COLOR_HIGHLIGHTTEXT),
    })
}

fn ask<T>(question: SYSTEM_PARAMETERS_INFO_ACTION, size: u32, answer: &mut T) -> bool {
    // SAFETY: each question above is asked with the structure Windows fills in for it.
    unsafe { SystemParametersInfoW(question, size, Some((&raw mut *answer).cast()), Default::default()) }.is_ok()
}

fn system_colour(index: SYS_COLOR_INDEX) -> Rgb {
    // SAFETY: takes any index.
    let colour = unsafe { GetSysColor(index) };
    [colour as u8, (colour >> 8) as u8, (colour >> 16) as u8]
}

#[cfg(test)]
mod tests {
    use super::*;

    const USUAL: WindowsLook =
        WindowsLook { apps_are_dark: true, is_transparent: true, animates: true, contrast: None };
    const DESERT: ContrastColours = ContrastColours {
        window: [255, 250, 239],
        text: [61, 61, 61],
        highlight: [144, 57, 9],
        highlight_text: [255, 245, 227],
    };

    #[test]
    fn the_pill_is_light_or_dark_as_windows_is_unless_settings_picks_one() {
        let look = |appearance| Look::from_saved("paper", "plum", appearance);
        let paper = |dark| PillSkin::new(Theme::Paper, dark, Some(Colourway::Plum));
        let light_windows = WindowsLook { apps_are_dark: false, ..USUAL };

        assert_eq!(look("system").skin(&USUAL), paper(true));
        assert_eq!(look("system").skin(&light_windows), paper(false));
        assert_eq!(look("light").skin(&USUAL), paper(false));
        assert_eq!(look("dark").skin(&light_windows), paper(true));
        assert_eq!(look("Dusk ✓").skin(&USUAL), paper(true));
    }

    #[test]
    fn glass_is_solid_while_windows_transparency_effects_are_off() {
        let look = Look::from_saved("glass", "", "");
        let solid = WindowsLook { is_transparent: false, ..USUAL };

        assert!(look.skin(&USUAL).glass);
        assert!(!look.skin(&solid).glass);
        assert_eq!(look.skin(&solid).fill_alpha, 250);
    }

    #[test]
    fn a_contrast_themes_colours_win_over_every_theme() {
        for theme in ["default", "glass", "material", "paper"] {
            let windows = WindowsLook { contrast: Some(DESERT), is_transparent: false, ..USUAL };
            let skin = Look::from_saved(theme, "ink", "dark").skin(&windows);

            assert_eq!((skin.fill, skin.label), (DESERT.window, DESERT.text));
            assert!(skin.contrast && !skin.glass);
        }
    }

    #[test]
    fn without_windows_animation_effects_the_pill_keeps_still() {
        let calm = WindowsLook { animates: false, ..USUAL };

        assert!(Look::default().skin(&calm).still);
        assert!(!Look::default().skin(&USUAL).still);
    }

    #[test]
    fn windows_itself_answers_every_question() {
        let windows = WindowsLook::now();

        Look::default().skin(&windows);
    }
}
