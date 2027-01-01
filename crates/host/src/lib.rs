//! `skryb_host.dll`: one version of Skryb, as `Skryb.exe` and `skryb-cli.exe` run it (native/host/skryb.c).

use std::ffi::{c_int, c_void};

/// What the two programs call on their main thread, and exit with. `console` is 1 for `skryb-cli.exe`.
///
/// The arguments are read from Windows. `started` is Windows' performance counter as the program began.
#[unsafe(no_mangle)]
pub extern "C" fn skryb_host_run(_argc: c_int, _argv: *const c_void, console: c_int, started: i64) -> c_int {
    skryb_app::start(console != 0, Some(started))
}

/// What `skryb-check.exe` calls.
#[unsafe(no_mangle)]
pub extern "C" fn skryb_host_check() -> c_int {
    skryb_app::check()
}
