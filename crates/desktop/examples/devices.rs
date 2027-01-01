//! Lists the microphones Windows has, without opening any, and says how long that took.

use std::time::Instant;

use skryb_desktop::microphone::devices::{connected, is_bluetooth, label_of};

fn main() {
    for _ in 0..3 {
        let started = Instant::now();
        let devices = connected();
        println!("listed {} in {:?}", devices.len(), started.elapsed());
        for device in devices {
            println!("{}\t{}\t{}\t{}", device.name, device.label, device.endpoint, is_bluetooth(&device.name));
        }
    }
    println!("default\t{}", label_of(""));
}
