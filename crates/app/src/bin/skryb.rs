//! Skryb as a checkout runs it.
#![windows_subsystem = "windows"]

fn main() {
    std::process::exit(skryb_app::start(false, None));
}
