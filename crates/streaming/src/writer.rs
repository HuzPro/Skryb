//! Append-only word-count delta writer with optional streaming text cleanup and secrecy metadata.

use std::sync::Arc;

use skryb_text::{Processed, StreamingPipeline};

/// Sink receiving incremental text deltas as committed words arrive.
pub trait TextOutputHandler: Send + Sync {
    /// Emits one incremental text delta to the active destination.
    fn output(&self, text: &str);

    /// Emits one incremental text delta with password-box secrecy metadata.
    fn output_with_secret(&self, text: &str, _secret: bool) {
        self.output(text);
    }
}

/// Emits growing committed transcripts as append-only whole-word deltas.
pub struct StreamingOutputWriter {
    output: Arc<dyn TextOutputHandler>,
    emitted_word_count: usize,
    emitted_any_visible: bool,
    pipeline: Option<StreamingPipeline>,
    language: Option<String>,
    secret: bool,
}

impl StreamingOutputWriter {
    /// Creates a writer forwarding append-only word deltas to `output`.
    pub fn new(output: Arc<dyn TextOutputHandler>) -> Self {
        Self {
            output,
            emitted_word_count: 0,
            emitted_any_visible: false,
            pipeline: None,
            language: None,
            secret: false,
        }
    }

    /// Attaches a `StreamingPipeline` whose cross-chunk glue state runs on each delta.
    pub fn with_pipeline(mut self, pipeline: StreamingPipeline) -> Self {
        self.pipeline = Some(pipeline);
        self
    }

    /// Sets the explicit speech language hint passed into `StreamingPipeline`.
    pub fn with_language(mut self, language: Option<String>) -> Self {
        self.language = language;
        self
    }

    /// Marks whether the active target is a password box so sinks skip history and clipboard logs.
    pub fn set_secret(&mut self, secret: bool) {
        self.secret = secret;
    }

    /// Whether the active target is flagged as a password box.
    pub fn is_secret(&self) -> bool {
        self.secret
    }

    /// Replaces the streaming text pipeline without resetting word count.
    pub fn set_pipeline(&mut self, pipeline: Option<StreamingPipeline>) {
        self.pipeline = pipeline;
    }

    /// Emits any newly committed words past `emitted_word_count`.
    pub fn emit(&mut self, committed_text: &str) -> Option<Processed> {
        let words: Vec<&str> = committed_text.split_whitespace().collect();
        if words.len() <= self.emitted_word_count {
            return None;
        }
        let new_words = &words[self.emitted_word_count..];
        let leads_the_line = !self.emitted_any_visible;
        self.emitted_word_count = words.len();

        let delta = delta_for(new_words, leads_the_line);
        if let Some(pipeline) = self.pipeline.as_mut() {
            let processed = pipeline.process_with_language(&delta, self.language.as_deref());
            if !processed.text.is_empty() {
                self.emitted_any_visible = true;
                self.output.output_with_secret(&processed.text, self.secret);
            }
            Some(processed)
        } else {
            self.emitted_any_visible = true;
            self.output.output_with_secret(&delta, self.secret);
            Some(Processed { text: delta, rules_fired: Vec::new(), suggestions: Vec::new() })
        }
    }

    /// Swaps the output destination without forgetting words already emitted.
    pub fn set_output(&mut self, output: Arc<dyn TextOutputHandler>) {
        self.output = output;
    }

    /// Resets emitted word count, pipeline glue state, and secrecy flag for a new run.
    pub fn reset(&mut self) {
        self.emitted_word_count = 0;
        self.emitted_any_visible = false;
        self.secret = false;
        if let Some(pipeline) = self.pipeline.as_mut() {
            pipeline.reset();
        }
    }

    /// Number of words emitted so far in the current session.
    pub fn emitted_word_count(&self) -> usize {
        self.emitted_word_count
    }
}

fn delta_for(new_words: &[&str], leads_the_line: bool) -> String {
    let suffix = new_words.join(" ");
    if leads_the_line { suffix } else { format!(" {suffix}") }
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use serde_json::json;
    use skryb_text::Pipeline;

    use super::*;

    #[derive(Default)]
    struct RecordingOutput {
        outputs: Mutex<Vec<String>>,
        secret_flags: Mutex<Vec<bool>>,
    }

    impl RecordingOutput {
        fn outputs(&self) -> Vec<String> {
            self.outputs.lock().unwrap().clone()
        }

        fn secret_flags(&self) -> Vec<bool> {
            self.secret_flags.lock().unwrap().clone()
        }

        fn joined(&self) -> String {
            self.outputs().concat()
        }
    }

    impl TextOutputHandler for RecordingOutput {
        fn output(&self, text: &str) {
            self.outputs.lock().unwrap().push(text.to_owned());
        }

        fn output_with_secret(&self, text: &str, secret: bool) {
            self.secret_flags.lock().unwrap().push(secret);
            self.output(text);
        }
    }

    #[test]
    fn emits_full_text_on_first_emit() {
        let out = Arc::new(RecordingOutput::default());
        let mut writer = StreamingOutputWriter::new(out.clone());
        writer.emit("Testing");
        assert_eq!(out.outputs(), vec!["Testing"]);
    }

    #[test]
    fn emits_only_the_new_suffix_on_growth() {
        let out = Arc::new(RecordingOutput::default());
        let mut writer = StreamingOutputWriter::new(out.clone());
        writer.emit("Testing");
        writer.emit("Testing one two");
        assert_eq!(out.outputs(), vec!["Testing", " one two"]);
    }

    #[test]
    fn keeps_leading_space_in_delta() {
        let out = Arc::new(RecordingOutput::default());
        let mut writer = StreamingOutputWriter::new(out.clone());
        writer.emit("hello");
        writer.emit("hello world");
        assert_eq!(out.outputs().last().map(String::as_str), Some(" world"));
    }

    #[test]
    fn emits_nothing_when_committed_is_unchanged() {
        let out = Arc::new(RecordingOutput::default());
        let mut writer = StreamingOutputWriter::new(out.clone());
        writer.emit("Testing");
        writer.emit("Testing");
        assert_eq!(out.outputs(), vec!["Testing"]);
    }

    #[test]
    fn restarts_from_empty_after_reset() {
        let out = Arc::new(RecordingOutput::default());
        let mut writer = StreamingOutputWriter::new(out.clone());
        writer.emit("first");
        writer.reset();
        writer.emit("second");
        assert_eq!(out.outputs(), vec!["first", "second"]);
    }

    #[test]
    fn ignores_shorter_non_prefix_string() {
        let out = Arc::new(RecordingOutput::default());
        let mut writer = StreamingOutputWriter::new(out.clone());
        writer.emit("hello world");
        writer.emit("hello");
        assert_eq!(out.outputs(), vec!["hello world"]);
    }

    #[test]
    fn emits_nothing_for_empty_committed() {
        let out = Arc::new(RecordingOutput::default());
        let mut writer = StreamingOutputWriter::new(out.clone());
        writer.emit("");
        assert!(out.outputs().is_empty());
    }

    #[test]
    fn appends_new_word_when_earlier_word_is_repunctuated() {
        let out = Arc::new(RecordingOutput::default());
        let mut writer = StreamingOutputWriter::new(out.clone());
        writer.emit("Testing");
        writer.emit("Testing one");
        writer.emit("Testing one two,");
        writer.emit("Testing. one two, three.");
        assert_eq!(out.outputs().last().map(String::as_str), Some(" three."));
    }

    #[test]
    fn does_not_repaste_earlier_words_on_repunctuation() {
        let out = Arc::new(RecordingOutput::default());
        let mut writer = StreamingOutputWriter::new(out.clone());
        writer.emit("Testing one two,");
        writer.emit("Testing. one two, three.");
        assert_eq!(out.joined(), "Testing one two, three.");
    }

    #[test]
    fn typed_output_equals_final_for_whole_word_growth() {
        let out = Arc::new(RecordingOutput::default());
        let mut writer = StreamingOutputWriter::new(out.clone());
        for snapshot in ["", "this", "this is", "this is being", "this is being typed"] {
            writer.emit(snapshot);
        }
        assert_eq!(out.joined(), "this is being typed");
    }

    #[test]
    fn cannot_extend_a_growing_last_word() {
        let out = Arc::new(RecordingOutput::default());
        let mut writer = StreamingOutputWriter::new(out.clone());
        writer.emit("the iss");
        writer.emit("the issue");
        assert_eq!(out.joined(), "the iss");
    }

    #[test]
    fn keeps_its_place_when_output_is_swapped() {
        let first = Arc::new(RecordingOutput::default());
        let second = Arc::new(RecordingOutput::default());
        let mut writer = StreamingOutputWriter::new(first.clone());
        writer.emit("hello");
        writer.set_output(second.clone());
        writer.emit("hello world");
        assert_eq!(first.outputs(), vec!["hello"]);
        assert_eq!(second.outputs(), vec![" world"]);
    }

    #[test]
    fn integrates_streaming_pipeline_glue_next_across_deltas() {
        let dictionary = json!({
            "version": 2,
            "options": { "remove_fillers": true },
            "rules": [
                {
                    "type": "literal",
                    "spoken": ["slash "],
                    "replacement": "/",
                    "enabled": true
                }
            ]
        });
        let pipeline = Pipeline::new(&dictionary, &serde_json::Value::Null).streaming();
        let out = Arc::new(RecordingOutput::default());
        let mut writer = StreamingOutputWriter::new(out.clone()).with_pipeline(pipeline);

        writer.emit("slash");
        writer.emit("slash home");

        assert_eq!(out.joined(), "/home");
    }

    #[test]
    fn stripping_initial_filler_does_not_prepend_space_to_first_real_word() {
        let dictionary = json!({
            "version": 2,
            "options": { "cleanup": true, "remove_fillers": true },
            "rules": []
        });
        let pipeline = Pipeline::new(&dictionary, &serde_json::Value::Null).streaming();
        let out = Arc::new(RecordingOutput::default());
        let mut writer = StreamingOutputWriter::new(out.clone()).with_pipeline(pipeline);

        writer.emit("um");
        writer.emit("um hello");
        writer.emit("um hello world");

        assert_eq!(out.outputs(), vec!["hello", " world"]);
        assert_eq!(out.joined(), "hello world");
    }

    #[test]
    fn password_box_still_delivers_text_while_forwarding_secret_flag() {
        let out = Arc::new(RecordingOutput::default());
        let mut writer = StreamingOutputWriter::new(out.clone());
        writer.set_secret(true);
        writer.emit("correct horse");
        writer.emit("correct horse battery");

        assert_eq!(out.joined(), "correct horse battery");
        assert_eq!(out.secret_flags(), vec![true, true]);
    }
}
