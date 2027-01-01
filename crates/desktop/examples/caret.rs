//! Says what stands around the caret in the window in front, five times in ten seconds. Only lengths
//! are printed; `caret text` prints the text.

mod support;

use std::sync::Arc;
use std::time::{Duration, Instant};

use skryb_desktop::caret::{CaretReader, text_field_focused};
use skryb_desktop::foreground::foreground_process;
use skryb_desktop::paste::PasteMemory;

fn main() {
    support::print_log();
    let shows_text = std::env::args().any(|argument| argument == "text");
    let reader = CaretReader::new(Arc::new(PasteMemory::new())).expect("reader");
    for _ in 0..5 {
        std::thread::sleep(Duration::from_secs(2));
        let started = Instant::now();
        let caret = reader.read();
        let read_in = started.elapsed();
        println!("{}: {caret} in {read_in:?}, takes text: {}", foreground_process(), text_field_focused(false));
        if shows_text {
            println!("{caret:?}");
        }
    }
}
