//! Meeting storage, crash-safe transcripts, corrections, search, segmentation, and export formats.

pub mod files;
pub mod formats;
pub mod journal;
pub mod query;
pub mod segmenter;
pub mod storage;
mod text_match;
pub mod time;
pub mod transcript;

#[cfg(test)]
mod tests;

pub use formats::{FORMATS, Format, render, render_by_name};
pub use journal::{JOURNAL, ReadTranscriptError, TRANSCRIPT_JSON};
pub use query::{
    DEFAULT_PAGE_CHARS, Hit, HitField, Line, MATCH_END, MATCH_START, MAX_PAGE_CHARS, MIN_PAGE_CHARS, Meeting,
    MeetingLibrary, NOTES_MAX_BYTES, NOTES_MD, Note, PREVIOUS_SUMMARY_MD, Page, QueryError, SUMMARY_MAX_BYTES,
    SUMMARY_MD, clock, line_text, page_of, parse_notes, read_meeting, read_notes, read_summary, select_lines, snippet,
    transcript_page, write_notes,
};
pub use segmenter::{AudioBuffer, SAMPLE_RATE, SILENCE, Segment, Segmenter, SegmenterConfig};
pub use storage::{
    LANGUAGES, MeetingSettings, MeetingSummary, MeetingSummaryCache, THUMBNAIL_JPG, default_meetings_folder,
    default_meetings_folder_with, folder_safe, list_meetings, meeting_folder, new_meeting_folder, rename_meeting,
};
pub use time::MeetingDateTime;
pub use transcript::{
    English, Entry, Event, FILES_EVERY_SECONDS, MERGE_GAP_SECONDS, Publish, TRANSCRIPT_MD, Transcript, TranscriptError,
    Translation, default_label, extra_speaker_names, has_arabic, is_arabic, is_arabic_letter, is_echo, is_speaker_key,
};
