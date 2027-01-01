//! Skryb's commands for terminals and agents, as a checkout runs them.

fn main() {
    std::process::exit(skryb_app::start(true, None));
}
