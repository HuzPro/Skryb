//! Tries the helpers around the program: start it twice, and the second asks the first to answer.
//! Also keeps the PC awake for ten seconds (see `powercfg /requests`) and throws a file away.

mod support;

use std::time::Duration;

use skryb_desktop::system::{LaunchSignal, SingleInstance, StayAwake, move_to_recycle_bin, stay_at_full_speed};

fn main() {
    support::print_log();
    let names = [r"Local\Skryb-example", r"Local\Skryb-example-launched-again", r"Local\Skryb-example-launch-answered"];
    let mut signal = LaunchSignal::new(names[1], names[2]).expect("events");
    let Some(_instance) = SingleInstance::acquire(names[0], Duration::ZERO).expect("mutex") else {
        return println!("The first copy answered: {}", signal.ask(Duration::from_secs(5)));
    };
    let answer = LaunchSignal::new(names[1], names[2]).expect("events");
    signal
        .when_asked(move || {
            println!("Launched again.");
            answer.answer();
        })
        .expect("waiting");
    println!("full speed: {:?}", stay_at_full_speed());

    let file = std::env::temp_dir().join("Skryb example – für den Papierkorb.txt");
    std::fs::write(&file, "nothing").expect("written");
    println!("recycle bin: {:?}", move_to_recycle_bin(&file));
    println!("a file that isn't there: {:?}", move_to_recycle_bin(&file));

    let awake = StayAwake::new("Skryb is recording what you say.");
    awake.hold(true);
    std::thread::sleep(Duration::from_secs(10));
    awake.hold(false);
}
