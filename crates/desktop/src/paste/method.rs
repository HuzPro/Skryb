//! Which keys put the text into the program in front.

use skryb_core::settings::{PasteMethod, program_name};

/// Terminals that send Ctrl+V to the shell as a raw ^V, by how their name starts: Alacritty's
/// portable download has its version in it. mintty is Git Bash, MSYS2 and Cygwin.
const AUTOMATIC: [(&str, PasteMethod); 4] = [
    ("mintty", PasteMethod::ShiftInsert),
    ("putty", PasteMethod::ShiftInsert),
    ("alacritty", PasteMethod::CtrlShiftV),
    ("wezterm-gui", PasteMethod::CtrlShiftV),
];

/// The user's choice for `process`, else the automatic one, else none.
pub fn paste_rule_for(process: &str, chosen: &[(String, PasteMethod)]) -> Option<PasteMethod> {
    let name = program_name(process);
    chosen
        .iter()
        .find(|(program, _)| *program == name)
        .map(|(_, method)| *method)
        .or_else(|| AUTOMATIC.iter().find(|(start, _)| name.starts_with(start)).map(|(_, method)| *method))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn terminals_get_their_own_keys_and_a_choice_wins_over_that() {
        let chosen = [("putty.exe".to_owned(), PasteMethod::Type), ("game.exe".to_owned(), PasteMethod::CtrlV)];
        for (process, method) in [
            ("mintty.exe", Some(PasteMethod::ShiftInsert)),
            (" MinTTY ", Some(PasteMethod::ShiftInsert)),
            ("Alacritty-v0.15.1-portable.exe", Some(PasteMethod::CtrlShiftV)),
            ("wezterm-gui.exe", Some(PasteMethod::CtrlShiftV)),
            ("wezterm.exe", None),
            ("putty.exe", Some(PasteMethod::Type)),
            ("Game", Some(PasteMethod::CtrlV)),
            ("notepad.exe", None),
            ("", None),
        ] {
            assert_eq!(paste_rule_for(process, &chosen), method, "{process}");
        }
    }
}
