//! What happens in the app, sent to every open window as it happens.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex};

use serde::Serialize;

use crate::unpoisoned;

pub(super) type Frame = Arc<[u8]>;

#[derive(Default)]
pub(super) struct Hub {
    clients: Mutex<Vec<Client>>,
    next: AtomicU64,
}

struct Client {
    id: u64,
    frames: Sender<Frame>,
}

/// One window's events, until the hub closes.
pub(super) struct Stream {
    id: u64,
    pub frames: Receiver<Frame>,
}

impl Hub {
    pub fn connect(&self) -> Stream {
        let (sender, frames) = mpsc::channel();
        let id = self.next.fetch_add(1, Ordering::Relaxed);
        unpoisoned(&self.clients).push(Client { id, frames: sender });
        Stream { id, frames }
    }

    /// Returns whether that was the last one.
    pub fn disconnect(&self, stream: &Stream) -> bool {
        let mut clients = unpoisoned(&self.clients);
        clients.retain(|client| client.id != stream.id);
        clients.is_empty()
    }

    pub fn clients(&self) -> usize {
        unpoisoned(&self.clients).len()
    }

    pub fn close(&self) {
        unpoisoned(&self.clients).clear();
    }

    pub fn publish(&self, name: &str, data: &impl Serialize) {
        if self.clients() == 0 {
            return;
        }
        let frame = frame(name, data);
        for client in &*unpoisoned(&self.clients) {
            let _ = client.frames.send(Arc::clone(&frame));
        }
    }
}

pub(super) fn frame(name: &str, data: &impl Serialize) -> Frame {
    let mut frame = format!("event: {name}\ndata: ").into_bytes();
    if let Err(error) = serde_json::to_writer(&mut frame, data) {
        log::error!("The event {name} can't be sent whole: {error}");
    }
    frame.extend(b"\n\n");
    frame.into()
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn every_window_gets_every_event_in_order_until_the_end() {
        let hub = Hub::default();
        hub.publish("app", &json!({"missed": true}));
        let (one, other) = (hub.connect(), hub.connect());
        for number in 0..3 {
            hub.publish("meter", &json!({"level": number, "text": "é\n"}));
        }
        assert!(!hub.disconnect(&other));
        hub.publish("quit", &json!({}));
        hub.close();
        let got: Vec<String> = one.frames.iter().map(|frame| String::from_utf8(frame.to_vec()).unwrap()).collect();
        assert_eq!(got.len(), 4);
        assert_eq!(got[0], "event: meter\ndata: {\"level\":0,\"text\":\"é\\n\"}\n\n");
        assert_eq!(got[3], "event: quit\ndata: {}\n\n");
        assert_eq!(other.frames.iter().count(), 3);
        assert_eq!(hub.clients(), 0);
        assert!(hub.disconnect(&one));
    }
}
