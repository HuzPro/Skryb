//! Fixed-cadence audio framing and tail flushing for live streaming.

use crate::engine::{AudioSegment, SAMPLE_RATE};

/// Accumulates 16 kHz mono PCM frames into fixed-size chunks with tail flush.
#[derive(Debug, Clone)]
pub struct AudioChunker {
    chunk_samples: usize,
    buffer: Vec<f32>,
}

impl AudioChunker {
    /// Creates a chunker emitting frames of `chunk_seconds` at `sample_rate`.
    pub fn new(sample_rate: usize, chunk_seconds: f64) -> Self {
        let chunk_samples = ((chunk_seconds * sample_rate as f64) as usize).max(1);
        Self::from_samples(chunk_samples)
    }

    /// Creates a chunker emitting frames of `chunk_seconds` at 16 kHz.
    pub fn for_seconds(chunk_seconds: f64) -> Self {
        Self::new(SAMPLE_RATE, chunk_seconds)
    }

    /// Creates a chunker with an explicit sample count per emitted frame.
    pub fn from_samples(chunk_samples: usize) -> Self {
        let chunk_samples = chunk_samples.max(1);
        Self { chunk_samples, buffer: Vec::with_capacity(chunk_samples) }
    }

    /// Number of samples in each complete chunk.
    pub fn chunk_samples(&self) -> usize {
        self.chunk_samples
    }

    /// Number of buffered samples waiting for the next full chunk.
    pub fn pending_len(&self) -> usize {
        self.buffer.len()
    }

    /// Appends incoming audio and returns every complete chunk now ready.
    pub fn push(&mut self, samples: &[f32]) -> Vec<Vec<f32>> {
        if samples.is_empty() {
            return Vec::new();
        }
        self.buffer.extend_from_slice(samples);
        let mut chunks = Vec::new();
        let mut consumed = 0;
        while self.buffer.len() - consumed >= self.chunk_samples {
            let end = consumed + self.chunk_samples;
            chunks.push(self.buffer[consumed..end].to_vec());
            consumed = end;
        }
        if consumed > 0 {
            self.buffer.drain(..consumed);
        }
        chunks
    }

    /// Emits any remaining partial tail frame and clears the buffer.
    pub fn flush(&mut self) -> Option<Vec<f32>> {
        if self.buffer.is_empty() {
            return None;
        }
        Some(std::mem::take(&mut self.buffer))
    }

    /// Drops buffered samples without emitting them.
    pub fn reset(&mut self) {
        self.buffer.clear();
    }
}

/// Slices `audio` into fixed-length frames, with a shorter final frame if needed.
pub fn iter_chunks(audio: &AudioSegment, chunk_seconds: f64) -> impl Iterator<Item = &[f32]> {
    let chunk_samples = ((chunk_seconds * audio.sample_rate as f64) as usize).max(1);
    audio.data.chunks(chunk_samples)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accumulates_partial_frames_and_flushes_tail() {
        let mut chunker = AudioChunker::from_samples(4);
        assert!(chunker.push(&[1.0, 2.0]).is_empty());
        assert_eq!(chunker.pending_len(), 2);

        let ready = chunker.push(&[3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]);
        assert_eq!(ready, vec![vec![1.0, 2.0, 3.0, 4.0], vec![5.0, 6.0, 7.0, 8.0]]);
        assert_eq!(chunker.pending_len(), 1);

        assert_eq!(chunker.flush(), Some(vec![9.0]));
        assert_eq!(chunker.flush(), None);
        assert_eq!(chunker.pending_len(), 0);
    }

    #[test]
    fn iter_chunks_slices_fixed_windows_plus_short_tail() {
        let audio = AudioSegment::new((0..25).map(|i| i as f32).collect(), 10);
        let lens: Vec<usize> = iter_chunks(&audio, 1.0).map(<[f32]>::len).collect();
        assert_eq!(lens, vec![10, 10, 5]);
    }
}
