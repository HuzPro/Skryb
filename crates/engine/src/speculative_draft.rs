//! Speculative decoding drafts: follows another transcript of the same audio token by token.

/// Tracks another transcript's token ids as the real output grows.
pub struct Draft {
    tokens: Vec<i32>,
    cursor: usize,
    output: Vec<i32>,
}

impl Draft {
    pub fn new(tokens: Vec<i32>) -> Self {
        Self { tokens, cursor: 0, output: Vec::new() }
    }

    /// Up to `limit` tokens the draft expects next.
    pub fn propose(&self, limit: usize) -> Vec<i32> {
        let end = (self.cursor + limit).min(self.tokens.len());
        self.tokens[self.cursor..end].to_vec()
    }

    /// Takes in tokens the decoder has written and realigns the cursor.
    pub fn advance(&mut self, tokens: &[i32]) {
        for &token in tokens {
            self.output.push(token);
            self.cursor = self.next_cursor(token);
        }
    }

    fn next_cursor(&self, token: i32) -> usize {
        let cursor = self.cursor;
        if cursor < self.tokens.len() && self.tokens[cursor] == token {
            return cursor + 1;
        }
        for n in [3_usize, 2, 1] {
            if self.output.len() < n || self.tokens.len() < n {
                continue;
            }
            let tail = &self.output[self.output.len() - n..];
            let lo = cursor.saturating_sub(4);
            let hi = (self.tokens.len() - n).min(cursor + 8);
            if lo > hi {
                continue;
            }
            let best =
                (lo..=hi).filter(|&i| &self.tokens[i..i + n] == tail).min_by_key(|&i| (i + n - 1).abs_diff(cursor));
            if let Some(found) = best {
                return found + n;
            }
        }
        (cursor + 1).min(self.tokens.len())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn draft_realigns_after_insertion_deletion_and_substitution() {
        let mut draft = Draft::new(vec![10, 20, 30, 40, 50, 60]);
        assert_eq!(draft.propose(3), [10, 20, 30]);
        draft.advance(&[10, 99, 20, 30]);
        assert_eq!(draft.propose(3), [40, 50, 60]);

        let mut deleted = Draft::new(vec![1, 2, 3, 4, 5, 6]);
        deleted.advance(&[1, 3, 4]);
        assert_eq!(deleted.propose(2), [5, 6]);

        let mut substituted = Draft::new(vec![1, 2, 3, 4]);
        substituted.advance(&[1, 99]);
        assert_eq!(substituted.propose(2), [3, 4]);
    }
}
