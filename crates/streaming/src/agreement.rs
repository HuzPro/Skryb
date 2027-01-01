//! LocalAgreement-2 prefix stabilizer for re-decoded streaming hypotheses.

/// Outcome of observing one word hypothesis in `LocalAgreementPolicy`.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct CommitDecision {
    pub newly_committed: Vec<String>,
    pub tentative: Vec<String>,
}

/// Commits only the longest prefix agreed on by two consecutive hypotheses.
#[derive(Debug, Clone, Default)]
pub struct LocalAgreementPolicy {
    prev_words: Vec<String>,
    committed: Vec<String>,
}

impl LocalAgreementPolicy {
    /// Creates an empty agreement tracker.
    pub fn new() -> Self {
        Self::default()
    }

    /// Feeds the latest whole-window word hypothesis and returns what stabilized.
    pub fn observe<S: AsRef<str>>(&mut self, hypothesis_words: &[S]) -> CommitDecision {
        let agreed_len = common_prefix_length(&self.prev_words, hypothesis_words);
        let newly_committed = if agreed_len > self.committed.len() {
            hypothesis_words[self.committed.len()..agreed_len].iter().map(|w| w.as_ref().to_owned()).collect()
        } else {
            Vec::new()
        };
        self.committed.extend(newly_committed.iter().cloned());
        let tentative = if hypothesis_words.len() > self.committed.len() {
            hypothesis_words[self.committed.len()..].iter().map(|w| w.as_ref().to_owned()).collect()
        } else {
            Vec::new()
        };
        self.prev_words = hypothesis_words.iter().map(|w| w.as_ref().to_owned()).collect();
        CommitDecision { newly_committed, tentative }
    }

    /// Commits every word remaining after the committed prefix when the stream ends.
    pub fn flush<S: AsRef<str>>(&mut self, final_words: &[S]) -> CommitDecision {
        let newly_committed = if final_words.len() > self.committed.len() {
            final_words[self.committed.len()..].iter().map(|w| w.as_ref().to_owned()).collect()
        } else {
            Vec::new()
        };
        self.committed.extend(newly_committed.iter().cloned());
        self.prev_words = final_words.iter().map(|w| w.as_ref().to_owned()).collect();
        CommitDecision { newly_committed, tentative: Vec::new() }
    }

    /// Words locked in so far, never retracted.
    pub fn committed_words(&self) -> &[String] {
        &self.committed
    }

    /// Clears all previous and committed state.
    pub fn reset(&mut self) {
        self.prev_words.clear();
        self.committed.clear();
    }
}

fn common_prefix_length<S: AsRef<str>>(left: &[String], right: &[S]) -> usize {
    left.iter().zip(right.iter()).take_while(|(a, b)| a.as_str() == b.as_ref()).count()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn commits_nothing_on_first_hypothesis() {
        let mut policy = LocalAgreementPolicy::new();
        let decision = policy.observe(&["testing", "one"]);
        assert!(decision.newly_committed.is_empty());
        assert_eq!(decision.tentative, vec!["testing", "one"]);
        assert!(policy.committed_words().is_empty());
    }

    #[test]
    fn commits_prefix_agreed_by_two_hypotheses() {
        let mut policy = LocalAgreementPolicy::new();
        policy.observe(&["testing", "one", "two"]);
        let decision = policy.observe(&["testing", "one", "three"]);
        assert_eq!(decision.newly_committed, vec!["testing", "one"]);
        assert_eq!(decision.tentative, vec!["three"]);
        assert_eq!(policy.committed_words(), ["testing", "one"]);
    }

    #[test]
    fn commits_incrementally_as_hypotheses_grow() {
        let mut policy = LocalAgreementPolicy::new();
        policy.observe(&["one"]);
        policy.observe(&["one", "two"]);
        let decision = policy.observe(&["one", "two", "three"]);
        assert_eq!(policy.committed_words(), ["one", "two"]);
        assert_eq!(decision.tentative, vec!["three"]);
    }

    #[test]
    fn keeps_divergent_tail_tentative() {
        let mut policy = LocalAgreementPolicy::new();
        policy.observe(&["the", "quick", "brown"]);
        let decision = policy.observe(&["the", "slow", "green"]);
        assert_eq!(decision.newly_committed, vec!["the"]);
        assert_eq!(decision.tentative, vec!["slow", "green"]);
    }

    #[test]
    fn holds_unstable_word_until_spelling_settles() {
        let mut policy = LocalAgreementPolicy::new();
        policy.observe(&["please", "recogni"]);
        let decision = policy.observe(&["please", "recognize", "speech"]);
        assert_eq!(decision.newly_committed, vec!["please"]);
        assert!(!policy.committed_words().iter().any(|w| w == "recognize"));
    }

    #[test]
    fn never_retracts_committed_words() {
        let mut policy = LocalAgreementPolicy::new();
        policy.observe(&["one", "two"]);
        policy.observe(&["one", "two"]);
        policy.observe(&["one"]);
        assert_eq!(policy.committed_words(), ["one", "two"]);
    }

    #[test]
    fn flush_commits_remaining_words() {
        let mut policy = LocalAgreementPolicy::new();
        policy.observe(&["one", "two", "x"]);
        policy.observe(&["one", "two", "three"]);
        let decision = policy.flush(&["one", "two", "three", "four"]);
        assert_eq!(decision.newly_committed, vec!["three", "four"]);
        assert!(decision.tentative.is_empty());
        assert_eq!(policy.committed_words(), ["one", "two", "three", "four"]);
    }
}
