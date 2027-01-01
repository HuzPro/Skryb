//! Puts dictations into the window in front and gives the clipboard back.

mod clipboard;
mod courier;
mod delivery;
mod memory;
mod method;
mod receipts;

pub use courier::{DeliveryEvent, DeliverySettings, Dictation, Failure};
pub use delivery::{Delivered, Delivery};
#[cfg(test)]
pub(crate) use memory::tests;
pub use memory::{CONTEXT_CHARS, PasteMemory};
pub use method::paste_rule_for;
