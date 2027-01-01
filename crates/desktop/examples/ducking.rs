//! Turns every other app down to a fifth for five seconds, then back up.

mod support;

use std::time::Duration;

use skryb_desktop::ducking::Ducking;

fn main() {
    support::print_log();
    let notes = std::env::temp_dir().join("skryb-example-lowered-volumes.json");
    let ducking = Ducking::new(notes);
    ducking.duck(0.2);
    std::thread::sleep(Duration::from_secs(5));
    ducking.restore();
    std::thread::sleep(Duration::from_secs(1));
    ducking.dispose();
}
