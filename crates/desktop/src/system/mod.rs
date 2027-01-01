//! Small helpers around the program itself.

pub mod dev_install;
mod instance;
mod power;
mod screen;
mod shell;
mod terminal;

pub use crate::tray::app_icon::{self, ICO_SIZES, app_icon_bytes, repaint_app_icon};
pub use instance::{
    ANSWER_WAIT, LaunchSignal, LockOutcome, RESTART_WAIT, RunningCopy, SingleInstance, take_instance_lock,
};
pub use power::{StayAwake, stay_at_full_speed};
pub use screen::{become_dpi_aware, monitor_scale, primary_monitor_scale};
pub use shell::{exit_now, move_to_recycle_bin, open};
pub use terminal::attach_parent_console;
