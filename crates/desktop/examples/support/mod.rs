//! Prints what the library logs.

struct Print;

impl log::Log for Print {
    fn enabled(&self, _: &log::Metadata) -> bool {
        true
    }
    fn log(&self, record: &log::Record) {
        println!("  [{} {}] {}", record.level(), record.target(), record.args());
    }
    fn flush(&self) {}
}

pub fn print_log() {
    log::set_max_level(log::LevelFilter::Debug);
    log::set_logger(&Print).expect("the only logger");
}
