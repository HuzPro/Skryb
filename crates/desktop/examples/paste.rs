//! After three seconds, pastes into the window in front: two dictations in a row, then takes the
//! second back, pastes it again and copies it. `paste reliable` waits for the app to read each one,
//! `paste type` types them, `paste clipboard` leaves them on the clipboard.

mod support;

use std::sync::Arc;
use std::time::{Duration, Instant};

use skryb_core::settings::{OutputMode, PasteMethod};
use skryb_desktop::foreground::foreground_process;
use skryb_desktop::paste::{Delivery, DeliverySettings, Dictation, PasteMemory};

fn main() {
    support::print_log();
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let asks = |name: &str| arguments.iter().any(|argument| argument == name);
    std::thread::sleep(Duration::from_secs(3));
    let settings = DeliverySettings {
        mode: if asks("clipboard") { OutputMode::ClipboardOnly } else { OutputMode::DirectPaste },
        paste_methods: if asks("type") { vec![(foreground_process(), PasteMethod::Type)] } else { vec![] },
        reliable_paste: asks("reliable"),
        keep_out_of_history: false,
    };
    let started = Instant::now();
    let on_event = move |event| println!("{:?}: {event:?}", started.elapsed());
    let delivery = Delivery::start(Arc::new(PasteMemory::new()), move || settings.clone(), on_event).expect("thread");
    for text in ["Grüße aus 東京 😀.\nA second line. ", "And another one. "] {
        let _ = delivery.deliver(Dictation { text: text.into(), raw: text.trim().to_lowercase(), secret: false });
    }
    std::thread::sleep(Duration::from_secs(3));
    delivery.undo_last();
    delivery.paste_last();
    std::thread::sleep(Duration::from_secs(2));
    delivery.restore_raw();
    std::thread::sleep(Duration::from_secs(2));
    delivery.copy_last();
}
