//! Detects a cold model file on a slow hard disk and reads it sequentially without starving other disk I/O.

use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::path::Path;
use std::time::Instant;

const AT_ONCE: usize = 4 << 20;
const TRIED: usize = 5;

/// Reads `file` sequentially when its measured cold read time is at least `slow_seconds`.
/// Calls `on_remaining(seconds_left)` before each 4 MiB chunk; returns early if `on_remaining` returns `false`.
/// Returns `Ok(true)` if the file finished reading (or was already fast), `Ok(false)` if cancelled.
pub fn read_from_a_slow_disk(
    file: &Path,
    slow_seconds: f64,
    mut on_remaining: impl FnMut(f64) -> bool,
) -> io::Result<bool> {
    let size = file.metadata()?.len();
    if size == 0 {
        return Ok(true);
    }
    let mut raw = File::open(file)?;
    let mut room = vec![0u8; AT_ONCE.min(size as usize)];
    let mut tried = Vec::with_capacity(TRIED);
    for number in 0..TRIED {
        let place = size * number as u64 / TRIED as u64;
        tried.push(seconds_to_read(&mut raw, place, &mut room)?);
    }
    tried.sort_by(f64::total_cmp);
    let seconds = tried[TRIED / 2] * (size as f64 / AT_ONCE as f64);
    if seconds < slow_seconds {
        return Ok(true);
    }
    log::info!(
        "{} is on a slow disk and not in memory. Reading it takes about {:.0} s.",
        file.file_name().and_then(|n| n.to_str()).unwrap_or_default(),
        seconds
    );
    let mut place = 0u64;
    while place < size {
        let remaining = seconds * ((size - place) as f64 / size as f64);
        if !on_remaining(remaining) {
            return Ok(false);
        }
        let _ = seconds_to_read(&mut raw, place, &mut room)?;
        place = place.saturating_add(AT_ONCE as u64);
    }
    Ok(true)
}

fn seconds_to_read(raw: &mut File, place: u64, room: &mut [u8]) -> io::Result<f64> {
    let began = Instant::now();
    raw.seek(SeekFrom::Start(place))?;
    let mut read = 0;
    while read < room.len() {
        match raw.read(&mut room[read..])? {
            0 => break,
            n => read += n,
        }
    }
    Ok(began.elapsed().as_secs_f64())
}

#[cfg(test)]
mod tests {
    use std::fs;

    use super::*;

    #[test]
    fn fast_file_skips_slow_disk_streaming_and_zero_threshold_streams_progress() {
        let path = std::env::temp_dir().join(format!("skryb-slow-disk-{}.bin", std::process::id()));
        fs::write(&path, vec![1u8; 64 * 1024]).unwrap();

        let mut fast_steps = 0;
        assert!(
            read_from_a_slow_disk(&path, 60.0, |_| {
                fast_steps += 1;
                true
            })
            .unwrap()
        );
        assert_eq!(fast_steps, 0);

        let mut reported = Vec::new();
        assert!(
            read_from_a_slow_disk(&path, 0.0, |rem| {
                reported.push(rem);
                true
            })
            .unwrap()
        );
        assert_eq!(reported.len(), 1);
        assert!(reported[0] >= 0.0);

        let _ = fs::remove_file(path);
    }
}
