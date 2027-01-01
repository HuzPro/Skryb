//! Records for three seconds and says how it went. `microphone [name] [seconds]`

mod support;

use std::sync::mpsc::channel;
use std::time::{Duration, Instant};

use skryb_desktop::microphone::{Listener, Microphone};

fn main() {
    support::print_log();
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let name = arguments.first().cloned().unwrap_or_default();
    let seconds = arguments.get(1).and_then(|seconds| seconds.parse().ok()).unwrap_or(3);
    let microphone = Microphone::new().expect("microphone thread");
    microphone.get_ready(&[], &name);
    std::thread::sleep(Duration::from_secs(1));
    for take in 1..=3 {
        let (blocks, received) = channel();
        let started = Instant::now();
        let on_frame = Box::new(move |block: &[f32]| {
            let _ = blocks.send((Instant::now(), block.len()));
        });
        let on_sound = Box::new(move || println!("first sound after {:?}", started.elapsed()));
        match microphone.start(&[], &name, Some(Listener { on_sound, on_frame })) {
            Ok(opened) => println!("take {take}: {opened:?} after {:?}", started.elapsed()),
            Err(error) => return println!("{error:?}"),
        }
        microphone.watch(true, Box::new(|trouble| println!("{trouble:?}")));
        println!("sound: {} after {:?}", microphone.wait_for_sound(Duration::from_secs(1)), started.elapsed());
        for _ in 0..seconds * 4 {
            std::thread::sleep(Duration::from_millis(250));
            println!("level {:.4}", microphone.level());
        }
        let stopping = Instant::now();
        let samples = microphone.stop(true).unwrap_or_default();
        let blocks: Vec<_> = received.try_iter().collect();
        println!(
            "stopped in {:?}: {} samples, {:.3} s; {} blocks, the first of {:?} after {:?}",
            stopping.elapsed(),
            samples.len(),
            samples.len() as f64 / 16_000.0,
            blocks.len(),
            blocks.first().map(|(_, length)| length),
            blocks.first().map(|(at, _)| *at - started),
        );
    }
}
