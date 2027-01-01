//! Command-line interface, local API discovery, and MCP server for Skryb.

pub mod address;
pub mod cli;
pub mod mcp;
pub mod running_app;

#[cfg(test)]
mod tests;

pub use address::{ADDRESS_FILE, AddressRecord, AppAddress, address_path, is_pid_alive};
pub use cli::{
    DICTATE_ACTIONS, FILE_LANGUAGES, INTERRUPTED, is_cli_command, run_cli, run_cli_with_io, run_dictate,
    run_dictate_with_io, speak_utf8,
};
pub use mcp::{HANDSHAKE_VERSIONS, INSTRUCTIONS, MODERN_VERSIONS, McpServer, frame, run_mcp, serve, tools_schema};
pub use running_app::{
    DEFAULT_TIMEOUT, NOT_RUNNING, POLL_INTERVAL, RunningApp, RunningAppError, transcribe, transcribe_with,
};
pub use skryb_core::paths::Paths as Home;
