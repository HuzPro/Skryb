//! Plays the four sounds, then two that cut each other off.

mod support;

use std::time::Duration;

use skryb_desktop::sounds::{Cue, DEFAULT_VOLUME, Sounds};

fn main() {
    support::print_log();
    let sounds = Sounds::new().expect("sound thread");
    for cue in [Cue::Start, Cue::Stop, Cue::Ready, Cue::Warning] {
        println!("{cue:?}");
        sounds.play(cue, DEFAULT_VOLUME);
        std::thread::sleep(Duration::from_secs(1));
    }
    sounds.play(Cue::Warning, DEFAULT_VOLUME);
    std::thread::sleep(Duration::from_millis(40));
    sounds.play(Cue::Start, DEFAULT_VOLUME);
    std::thread::sleep(Duration::from_secs(1));
}
