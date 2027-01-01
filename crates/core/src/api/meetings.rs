//! The Meetings window's endpoints: start and stop, a file to transcribe, the live meeting, and the saved ones.
//!
//! Live meeting lines, names, and status reach the window as `meeting` server events. A saved meeting is read
//! from its folder once and kept so corrections, names, and English translations all land in one copy.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime};

use serde_json::{Value, json};
use skryb_listen::is_being_written;
use skryb_listen::playback::{ByteRange, TRACKS, parse_byte_range, recording as open_recording, wav_bytes};
use skryb_meetings::{
    Format, Meeting, MeetingSummaryCache, THUMBNAIL_JPG, TRANSCRIPT_JSON, Transcript, TranscriptError, is_speaker_key,
    journal, meeting_folder, read_meeting, rename_meeting, render,
};

use super::http::{Refusal, Reply, Request};
use super::{Answer, Api, read};
use crate::models::MeetingModels;
use crate::unpoisoned;
use crate::words::{in_words, strip};

const SPEAKER_NAME_CHARS: usize = 60;
const STILL_RECORDING: &str = "This meeting is still being recorded or transcribed. Stop it first.";
const RECORDING_ELSEWHERE: &str = "Another Skryb is still recording or transcribing this meeting. Stop it there first.";
const SUMMARIZING: &str = "Skryb is still writing this meeting's summary. Rename the meeting once that's done.";
const MISSING_MEETING: &str = "That meeting isn't in your meetings folder any more.";
const FILE_LANGUAGES: [&str; 3] = ["en", "ur", "ar"];
const MAX_KEPT_TRANSCRIPTS: usize = 8;
/// A program that writes lines adds the next one sooner than this.
const LONGEST_LINE: Duration = Duration::from_secs(300);

/// The transcripts opened last, the latest at the end.
#[derive(Default)]
struct KeptTranscripts(Vec<Transcript>);

impl KeptTranscripts {
    fn keep(&mut self, transcript: &Transcript) {
        self.0.retain(|kept| !kept.is_same(transcript));
        self.0.push(transcript.clone());
        while self.0.len() > MAX_KEPT_TRANSCRIPTS {
            let Some(oldest) = self.0.iter().position(Transcript::is_idle) else { break };
            self.0.remove(oldest);
        }
    }

    /// Lets go of every one that can be read again without losing an undo step or a change under way.
    fn rest(&mut self) {
        self.0.retain(|kept| !kept.is_idle());
        self.0.shrink_to_fit();
    }
}

pub(super) struct MeetingState {
    cache: Arc<MeetingSummaryCache>,
    kept: Mutex<KeptTranscripts>,
    since: SystemTime,
}

impl MeetingState {
    pub(super) fn new(cache_path: PathBuf) -> Self {
        Self {
            cache: Arc::new(MeetingSummaryCache::new(Some(cache_path))),
            kept: Mutex::default(),
            since: SystemTime::now(),
        }
    }

    pub(super) fn warm_cache_in_background(&self, folder: PathBuf) {
        let cache = Arc::clone(&self.cache);
        let _ = std::thread::Builder::new().name("meetings-index-warm".into()).spawn(move || {
            cache.warm_from_disk(&folder);
        });
    }

    pub(super) fn rest(&self) {
        unpoisoned(&self.kept).rest();
    }

    /// Whether another program, such as the Python Skryb, is still at work on the meeting in `folder`.
    fn is_live_elsewhere(&self, folder: &Path) -> bool {
        // The sound of a file is all there long before its last line. A journal older than this app is what a crash left.
        let adds_lines = || {
            journal::last_added(folder)
                .is_some_and(|at| at > self.since && at.elapsed().is_ok_and(|quiet| quiet < LONGEST_LINE))
        };
        TRACKS.iter().any(|track| is_being_written(&folder.join(format!("{track}.flac")))) || adds_lines()
    }
}

fn parse_line_id(raw: &str) -> i64 {
    if (1..=15).contains(&raw.len()) && raw.bytes().all(|b| b.is_ascii_digit()) {
        raw.parse::<i64>().unwrap_or(-1)
    } else {
        -1
    }
}

impl Api {
    pub(super) fn meetings_folder(&self) -> PathBuf {
        PathBuf::from(self.core.settings().meetings.folder)
    }

    pub(super) fn meeting_models_for<'a>(
        &'a self,
        language: &'a str,
        dictation_model: &'a str,
        hardware: Option<&'a crate::models::HardwareProfile>,
        descriptors: &'a [crate::models::EngineDescriptor],
        models_dir: &'a Path,
    ) -> MeetingModels<'a> {
        MeetingModels {
            language,
            dictation_model,
            hardware,
            has_cpu_diarizer: self.host.has_cpu_diarizer(),
            models_dir,
            descriptors,
        }
    }

    pub(super) fn route_meetings(&self, method: &str, path: &[&str], request: &Request) -> Option<Answer> {
        Some(match (method, path) {
            ("GET", ["meetings"]) => self.meetings_overview(),
            ("GET", ["meetings", "live"]) => Reply::json(&json!({"meeting": self.host.live_meeting()})),
            ("POST", ["meetings", "start"]) => self.meetings_start(),
            ("POST", ["meetings", "stop"]) => self.meetings_stop(),
            ("POST", ["meetings", "files"]) => self.meetings_transcribe_file(request),
            ("POST", ["meetings", "models", "download"]) => self.meetings_download_models(),
            ("POST", ["meetings", "folder", "open"]) => self.meetings_open_folder(),
            ("GET", ["meetings", id]) => self.meetings_read(id),
            ("GET", ["meetings", id, "thumbnail"]) => self.meetings_thumbnail(id),
            ("GET", ["meetings", id, "audio.wav"]) => self.meetings_audio(id, request),
            ("GET", ["meetings", id, "text"]) => self.meetings_text(id),
            ("POST", ["meetings", id, "export"]) => self.meetings_export(id, request),
            ("POST", ["meetings", id, "english"]) => self.meetings_request_english(id),
            ("POST", ["meetings", id, "rename"]) => self.meetings_rename_speaker(id, request),
            ("POST", ["meetings", id, "name"]) => self.meetings_rename_meeting(id, request),
            ("DELETE", ["meetings", id]) => self.meetings_delete(id),
            ("POST", ["meetings", id, "open"]) => self.meetings_open(id),
            ("POST", ["meetings", id, "lines", entry_id, "text"]) => self.meetings_edit_line(id, entry_id, request),
            ("POST", ["meetings", id, "lines", entry_id, "revert"]) => self.meetings_revert_line(id, entry_id),
            ("DELETE", ["meetings", id, "lines", entry_id]) => self.meetings_delete_line(id, entry_id),
            ("POST", ["meetings", id, "lines", entry_id, "speaker"]) => self.meetings_move_line(id, entry_id, request),
            ("POST", ["meetings", id, "lines", entry_id, "join"]) => self.meetings_join_line(id, entry_id),
            ("POST", ["meetings", id, "replace"]) => self.meetings_replace(id, request),
            ("POST", ["meetings", id, "speakers", "merge"]) => self.meetings_merge_speakers(id, request),
            ("POST", ["meetings", id, "undo"]) => self.meetings_undo(id),
            _ => return None,
        })
    }

    fn meetings_overview(&self) -> Answer {
        let settings = self.core.settings();
        let active_model = self.active_dictation_model();
        let hardware = self.host.hardware_profile();
        let descriptors = self.host.engine_descriptors();
        let models_dir = self.core.paths.models();
        let catalog = self.meeting_models_for(
            &settings.meetings.language,
            &active_model,
            hardware.as_ref(),
            &descriptors,
            &models_dir,
        );
        let (models_ready, models) = catalog.overview(|name| self.download_shown(name));
        let folder = PathBuf::from(&settings.meetings.folder);
        let meetings: Vec<Value> = self.meetings.cache.list_meetings(&folder).iter().map(|s| s.to_json()).collect();
        Reply::json(&json!({
            "recording": self.host.meeting_recording(),
            "folder": settings.meetings.folder,
            "models_ready": models_ready,
            "models": models,
            "meetings": meetings,
        }))
    }

    fn meetings_start(&self) -> Answer {
        self.host.start_meeting().map_err(|err| Refusal::new(400, err))?;
        Reply::accepted()
    }

    fn meetings_stop(&self) -> Answer {
        let host = Arc::clone(&self.host);
        std::thread::Builder::new().name("meeting-stop".into()).spawn(move || host.stop_meeting())?;
        Reply::accepted()
    }

    fn meetings_transcribe_file(&self, request: &Request) -> Answer {
        let (path_text, language) = read(request, "Say which file to transcribe and in which language.", |body| {
            Ok((strip(body.text("path")?).to_owned(), body.text("language")?.to_owned()))
        })?;
        let path = PathBuf::from(&path_text);
        if !path.is_absolute() || !path.is_file() {
            let name = path.file_name().and_then(|n| n.to_str()).filter(|n| !n.is_empty()).unwrap_or("That file");
            return Err(Refusal::new(400, format!("{name} isn't there any more.")));
        }
        if !FILE_LANGUAGES.contains(&language.as_str()) {
            return Err(Refusal::new(400, "Pick English, Urdu or Arabic for the file."));
        }
        self.host.transcribe_meeting_file(path, language).map_err(|err| Refusal::new(400, err))?;
        Reply::accepted()
    }

    fn meetings_download_models(&self) -> Answer {
        let settings = self.core.settings();
        let active_model = self.active_dictation_model();
        let hardware = self.host.hardware_profile();
        let descriptors = self.host.engine_descriptors();
        let models_dir = self.core.paths.models();
        let catalog = self.meeting_models_for(
            &settings.meetings.language,
            &active_model,
            hardware.as_ref(),
            &descriptors,
            &models_dir,
        );
        let missing = catalog.models_to_download();
        for model in &missing {
            self.refuse_until_licensed(model.name)?;
        }
        let names: Vec<&'static str> = missing.iter().map(|m| m.name).collect();
        if !self.host.download_meeting_models(&names) {
            for model in missing {
                self.downloads.start(model);
            }
        }
        Reply::accepted()
    }

    fn meetings_open_folder(&self) -> Answer {
        let folder = self.meetings_folder();
        if let Err(err) = fs::create_dir_all(&folder) {
            return Err(Refusal::new(400, format!("Couldn't create {}. {}", folder.display(), in_words(&err))));
        }
        self.host.open_folder(&folder);
        Reply::done()
    }

    fn meetings_read(&self, id: &str) -> Answer {
        let transcript = self.meeting_transcript(id)?;
        Reply::json(&transcript.view())
    }

    fn meetings_thumbnail(&self, id: &str) -> Answer {
        let folder = self.meeting_folder_for(id)?;
        let picture = own_meeting_file(&folder, &folder.join(THUMBNAIL_JPG))
            .ok_or_else(|| Refusal::new(404, "This meeting has no thumbnail."))?;
        let jpeg = fs::read(&picture).map_err(|_| Refusal::new(404, "This meeting has no thumbnail."))?;
        Ok(Reply::bytes(200, "image/jpeg", jpeg))
    }

    fn meetings_text(&self, id: &str) -> Answer {
        let meeting = self.read_written_meeting(id)?;
        Reply::json(&json!({"text": render(&meeting, &meeting.lines, Format::Txt)}))
    }

    fn meetings_export(&self, id: &str, request: &Request) -> Answer {
        let chosen = read(request, "Say which file to save.", |body| body.text("path").map(str::to_owned))?;
        let path = PathBuf::from(&chosen);
        let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
        let Some(format) = Format::from_name(&ext) else {
            return Err(Refusal::new(400, "Save it as a .txt, .md, .srt or .vtt file."));
        };
        let meeting = self.read_written_meeting(id)?;
        let content = render(&meeting, &meeting.lines, format);
        if let Err(err) = fs::write(&path, crate::files::with_windows_lines(&content).as_bytes()) {
            let name = path.file_name().and_then(|n| n.to_str()).unwrap_or(&chosen);
            return Err(Refusal::new(400, format!("Couldn't save {name}. {}", in_words(&err))));
        }
        Reply::done()
    }

    fn read_written_meeting(&self, id: &str) -> Result<Meeting, Refusal> {
        let folder = self.meeting_folder_for(id)?;
        read_meeting(&folder)
            .map_err(|err| Refusal::new(400, format!("Couldn't read this meeting's text. {}", in_words(&err))))
    }

    fn meetings_audio(&self, id: &str, request: &Request) -> Answer {
        self.refuse_meeting_while_recording(id)?;
        let folder = self.meeting_folder_for(id)?;
        validate_meeting_audio_files(&folder)
            .map_err(|detail| Refusal::new(404, "Couldn't play this meeting's recording.").with_detail(detail))?;
        let rec = open_recording(&folder)
            .map_err(|err| Refusal::new(404, "Couldn't play this meeting's recording.").with_detail(err.to_string()))?;
        if !rec.paths.iter().all(|path| own_meeting_file(&folder, path).is_some()) {
            return Err(Refusal::new(404, "Couldn't play this meeting's recording."));
        }
        let size = rec.wav_size();
        match parse_byte_range(request.header("range").unwrap_or(""), size) {
            ByteRange::Full { size } => {
                let stream = wav_bytes(&rec.paths, rec.rate, rec.samples, 0, size - 1).map_err(|err| {
                    Refusal::new(404, "Couldn't play this meeting's recording.").with_detail(err.to_string())
                })?;
                let chunks = stream.map(|chunk| chunk.map_err(|err| io::Error::other(err.to_string())));
                Ok(Reply::stream(200, "audio/wav", size, Box::new(chunks)).with_header("Accept-Ranges", "bytes"))
            }
            ByteRange::Partial { first, last, content_length, content_range } => {
                let stream = wav_bytes(&rec.paths, rec.rate, rec.samples, first, last).map_err(|err| {
                    Refusal::new(404, "Couldn't play this meeting's recording.").with_detail(err.to_string())
                })?;
                let chunks = stream.map(|chunk| chunk.map_err(|err| io::Error::other(err.to_string())));
                Ok(Reply::stream(206, "audio/wav", content_length, Box::new(chunks))
                    .with_header("Accept-Ranges", "bytes")
                    .with_header("Content-Range", content_range))
            }
            ByteRange::Unsatisfiable { content_range } => {
                Ok(Reply::empty(416).with_header("Content-Range", content_range))
            }
        }
    }

    fn meetings_rename_speaker(&self, id: &str, request: &Request) -> Answer {
        let (key, name) = read(request, "Say which speaker to rename and the new name.", |body| {
            let key = body.text("key")?.to_owned();
            let name: String = body.text("name")?.chars().take(SPEAKER_NAME_CHARS).collect();
            Ok((key, name))
        })?;
        if !is_speaker_key(&key) {
            return Err(Refusal::new(400, "That speaker isn't in this meeting."));
        }
        self.refuse_meeting_live_elsewhere(id)?;
        let transcript = self.meeting_transcript(id)?;
        transcript.rename(&key, &name).map_err(|err| match err {
            TranscriptError::Io(io_err) => {
                Refusal::new(400, format!("Couldn't save the new name. {}", in_words(&io_err)))
            }
            other => Refusal::new(400, other.to_string()),
        })?;
        Reply::done()
    }

    fn meetings_request_english(&self, id: &str) -> Answer {
        let Some(english) = self.host.meeting_english() else {
            return Err(Refusal::new(409, "Show English under Arabic is off, or its model is still downloading."));
        };
        self.refuse_meeting_live_elsewhere(id)?;
        let transcript = self.meeting_transcript(id)?;
        Reply::json(&json!({"lines": transcript.request_english(english)}))
    }

    fn meetings_edit_line(&self, id: &str, entry_id: &str, request: &Request) -> Answer {
        let text = read(request, "Say what the line should say.", |body| body.text("text").map(str::to_owned))?;
        let line_id = parse_line_id(entry_id);
        self.change_meeting(id, |transcript| transcript.edit(line_id, &text).map(|()| None))
    }

    fn meetings_revert_line(&self, id: &str, entry_id: &str) -> Answer {
        let line_id = parse_line_id(entry_id);
        self.change_meeting(id, |transcript| transcript.revert(line_id).map(|()| None))
    }

    fn meetings_delete_line(&self, id: &str, entry_id: &str) -> Answer {
        let line_id = parse_line_id(entry_id);
        self.change_meeting(id, |transcript| transcript.delete(line_id).map(|()| None))
    }

    fn meetings_move_line(&self, id: &str, entry_id: &str, request: &Request) -> Answer {
        let key = read(request, "Say who said the line.", |body| body.text("key").map(str::to_owned))?;
        if key != "new" && !is_speaker_key(&key) {
            return Err(Refusal::new(400, "That speaker isn't in this meeting."));
        }
        let line_id = parse_line_id(entry_id);
        self.change_meeting(id, |transcript| transcript.move_speaker(line_id, &key).map(|()| None))
    }

    fn meetings_join_line(&self, id: &str, entry_id: &str) -> Answer {
        let line_id = parse_line_id(entry_id);
        self.change_meeting(id, |transcript| transcript.join(line_id).map(|()| None))
    }

    fn meetings_replace(&self, id: &str, request: &Request) -> Answer {
        let (find, replacement) = read(request, "Say which words to replace, and with what.", |body| {
            Ok((body.text("find")?.to_owned(), body.text("replace")?.to_owned()))
        })?;
        self.change_meeting(id, |transcript| {
            let changed = transcript.replace(&find, &replacement)?;
            Ok(Some(("changed", json!(changed))))
        })
    }

    fn meetings_merge_speakers(&self, id: &str, request: &Request) -> Answer {
        let (source, target) = read(request, "Say which speaker to merge into which.", |body| {
            Ok((body.text("from")?.to_owned(), body.text("into")?.to_owned()))
        })?;
        self.change_meeting(id, |transcript| transcript.merge(&source, &target).map(|()| None))
    }

    fn meetings_undo(&self, id: &str) -> Answer {
        self.change_meeting(id, |transcript| transcript.undo().map(|()| None))
    }

    fn change_meeting(
        &self,
        id: &str,
        change: impl FnOnce(&Transcript) -> Result<Option<(&'static str, Value)>, TranscriptError>,
    ) -> Answer {
        self.refuse_meeting_while_recording(id)?;
        let transcript = self.meeting_transcript(id)?;
        transcript.set_english(self.host.meeting_english());
        let extra = change(&transcript).map_err(|err| match err {
            TranscriptError::NotFound(msg) => Refusal::new(404, msg),
            TranscriptError::Refused(msg) => Refusal::new(409, msg),
            TranscriptError::Invalid(msg) => Refusal::new(400, msg),
            TranscriptError::Io(io_err) => {
                Refusal::new(400, format!("Couldn't save that change. {}", in_words(&io_err)))
            }
        })?;
        let mut view = transcript.view();
        if let (Some((k, v)), Value::Object(map)) = (extra, &mut view) {
            map.insert(k.to_owned(), v);
        }
        Reply::json(&view)
    }

    fn meetings_rename_meeting(&self, id: &str, request: &Request) -> Answer {
        let name = read(request, "Say what to call the meeting.", |body| body.text("name").map(str::to_owned))?;
        if self.host.name_meeting_later(id, &name) {
            return Reply::json(&json!({"id": id, "later": true}));
        }
        if self.coach.is_summarizing(id) {
            return Err(Refusal::new(409, SUMMARIZING));
        }
        let folder = self.release_meeting_folder(id)?;
        let renamed = rename_meeting(&folder, &name)
            .map_err(|err| Refusal::new(400, format!("Couldn't rename this meeting. {}", in_words(&err))))?;
        let new_id = renamed.file_name().and_then(|n| n.to_str()).unwrap_or(id);
        Reply::json(&json!({"id": new_id}))
    }

    fn meetings_delete(&self, id: &str) -> Answer {
        let folder = self.release_meeting_folder(id)?;
        if let Some(transcript) = Transcript::in_use(&folder) {
            unpoisoned(&self.meetings.kept).0.retain(|kept| !kept.is_same(&transcript));
        }
        self.host
            .recycle_folder(&folder)
            .map_err(|err| Refusal::new(400, format!("Couldn't delete this meeting. {}", in_words(&err))))?;
        Reply::done()
    }

    fn meetings_open(&self, id: &str) -> Answer {
        self.host.open_folder(&self.meeting_folder_for(id)?);
        Reply::done()
    }

    fn refuse_meeting_while_recording(&self, id: &str) -> Result<(), Refusal> {
        if self.host.live_meeting_session(id).is_some_and(|session| session.is_recording) {
            return Err(Refusal::new(409, STILL_RECORDING));
        }
        self.refuse_meeting_live_elsewhere(id)
    }

    /// Nothing may be written to a meeting that another program is still recording or transcribing.
    pub(super) fn refuse_meeting_live_elsewhere(&self, id: &str) -> Result<(), Refusal> {
        if self.host.live_meeting_session(id).is_some() {
            return Ok(());
        }
        let Ok(folder) = self.meeting_folder_for(id) else { return Ok(()) };
        if Transcript::in_use(&folder).is_none() && self.meetings.is_live_elsewhere(&folder) {
            return Err(Refusal::new(409, RECORDING_ELSEWHERE));
        }
        Ok(())
    }

    fn release_meeting_folder(&self, id: &str) -> Result<PathBuf, Refusal> {
        self.refuse_meeting_live_elsewhere(id)?;
        let folder = self.meeting_folder_for(id)?;
        let folder_name = folder.file_name().and_then(|n| n.to_str()).unwrap_or(id);
        self.host.let_go_meeting(folder_name).map_err(|err| Refusal::new(400, err))?;
        Ok(folder)
    }

    /// The meeting's one transcript, or for a meeting that is live elsewhere what it says so far.
    fn meeting_transcript(&self, id: &str) -> Result<Transcript, Refusal> {
        let unreadable =
            |err: TranscriptError| Refusal::new(400, format!("Couldn't read this meeting's text. {}", in_words(&err)));
        let live = self.host.live_meeting_session(id);
        if let Some(live) = &live
            && live.is_recording
        {
            return Ok(live.transcript.clone());
        }
        let mut kept = unpoisoned(&self.meetings.kept);
        let transcript = if let Some(live) = live {
            live.transcript
        } else {
            let folder = self.meeting_folder_for(id)?;
            if let Some(in_use) = Transcript::in_use(&folder) {
                in_use
            } else if self.meetings.is_live_elsewhere(&folder) {
                return Transcript::load(&folder).map_err(unreadable);
            } else {
                let hub = Arc::clone(&self.hub);
                let opened = Transcript::open(&folder, Arc::new(move |event| hub.publish("meeting", &event)))
                    .map_err(unreadable)?;
                if journal::exists(&folder) {
                    self.finish_cut_short(&opened, id);
                }
                opened
            }
        };
        transcript.reload_if_changed().map_err(unreadable)?;
        kept.keep(&transcript);
        Ok(transcript)
    }

    /// Complete the files of a meeting that a crash or power cut ended, using the length of its recording.
    fn finish_cut_short(&self, transcript: &Transcript, meeting_id: &str) {
        let folder = transcript.folder();
        let recorded = validate_meeting_audio_files(&folder)
            .ok()
            .and_then(|()| open_recording(&folder).ok())
            .filter(|rec| rec.rate > 0 && rec.paths.iter().all(|path| own_meeting_file(&folder, path).is_some()))
            .map_or(0.0, |rec| rec.samples as f64 / f64::from(rec.rate));
        transcript.finish(recorded);
        self.hub.publish("meeting", &json!({"type": "saved", "id": meeting_id}));
    }

    pub(super) fn meeting_folder_for(&self, id: &str) -> Result<PathBuf, Refusal> {
        let root = self.meetings_folder();
        let folder = meeting_folder(&root, id).ok_or_else(|| Refusal::new(404, MISSING_MEETING))?;
        if !is_real_path(&folder) {
            return Err(Refusal::new(404, MISSING_MEETING));
        }
        let real_root = fs::canonicalize(&root).map_err(|_| Refusal::new(404, MISSING_MEETING))?;
        let real_folder = fs::canonicalize(&folder).map_err(|_| Refusal::new(404, MISSING_MEETING))?;
        if real_folder.parent() != Some(real_root.as_path())
            || own_meeting_file(&folder, &folder.join(TRANSCRIPT_JSON)).is_none()
        {
            return Err(Refusal::new(404, MISSING_MEETING));
        }
        Ok(folder)
    }

    pub(super) fn live_or_saved_meeting_folder(&self, id: &str) -> Result<PathBuf, Refusal> {
        if let Some(live) = self.host.live_meeting_session(id) {
            return Ok(live.folder);
        }
        self.meeting_folder_for(id)
    }
}

fn is_real_path(path: &Path) -> bool {
    fs::symlink_metadata(path).is_ok_and(|meta| !crate::files::is_symlink_or_junction_with_meta(path, &meta))
}

fn own_meeting_file(folder: &Path, candidate: &Path) -> Option<PathBuf> {
    if !is_real_path(candidate) {
        return None;
    }
    let real_folder = fs::canonicalize(folder).ok()?;
    let real_file = fs::canonicalize(candidate).ok()?;
    (real_file.parent() == Some(real_folder.as_path()) && real_file.is_file()).then_some(real_file)
}

fn validate_meeting_audio_files(folder: &Path) -> Result<(), &'static str> {
    for track in ["me.flac", "them.flac"] {
        let candidate = folder.join(track);
        if fs::symlink_metadata(&candidate).is_ok() && own_meeting_file(folder, &candidate).is_none() {
            return Err("recording file points outside the meeting folder");
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::files::testing::Scratch;

    #[test]
    fn own_meeting_file_allows_direct_children_and_rejects_outside_paths() {
        let root = Scratch::new();
        let meeting = root.join("meeting");
        let outside = root.join("outside");
        fs::create_dir_all(&meeting).unwrap();
        fs::create_dir_all(&outside).unwrap();
        let inside_thumb = meeting.join(THUMBNAIL_JPG);
        let outside_thumb = outside.join(THUMBNAIL_JPG);
        fs::write(&inside_thumb, b"ok").unwrap();
        fs::write(&outside_thumb, b"secret").unwrap();

        assert!(own_meeting_file(&meeting, &inside_thumb).is_some());
        assert!(own_meeting_file(&meeting, &outside_thumb).is_none());
        assert!(own_meeting_file(&meeting, &meeting.join("..").join("outside").join(THUMBNAIL_JPG)).is_none());

        // Real NTFS directory junction must still be rejected by is_real_path, while OneDrive cloud reparse tags are allowed.
        let junction = root.join("junction-meeting");
        let status = std::process::Command::new("cmd")
            .args(["/C", "mklink", "/J"])
            .arg(&junction)
            .arg(&outside)
            .status()
            .unwrap();
        assert!(status.success(), "mklink /J must succeed in temp dir");
        assert!(!is_real_path(&junction), "NTFS junction must be rejected by is_real_path");
        assert!(is_real_path(&meeting), "regular directory must be accepted by is_real_path");
        assert!(crate::files::is_link_reparse_tag(0xA000_0003), "mount point / junction tag must be rejected");
        assert!(crate::files::is_link_reparse_tag(0xA000_000C), "symlink tag must be rejected");
        assert!(!crate::files::is_link_reparse_tag(0x9000_001A), "OneDrive cloud tag must be allowed");
        assert!(!crate::files::is_link_reparse_tag(0x9000_101A), "OneDrive cloud hydrated tag must be allowed");
        assert!(!crate::files::is_link_reparse_tag(0x8000_0021), "OneDrive legacy tag must be allowed");
        let _ = fs::remove_dir(&junction);
    }

    #[test]
    fn kept_transcripts_evicts_least_recently_used_beyond_cap() {
        let root = Scratch::new();
        let mut kept = KeptTranscripts::default();
        let make = |name: &str| Transcript::new(root.join(name), skryb_meetings::MeetingDateTime::now(), false);
        let names = |kept: &KeptTranscripts| -> Vec<String> {
            let folder_name = |one: &Transcript| one.folder().file_name().unwrap().to_str().unwrap().to_owned();
            kept.0.iter().map(folder_name).collect()
        };
        for i in 0..MAX_KEPT_TRANSCRIPTS {
            kept.keep(&make(&format!("m{i}")));
        }
        // Touch m0 so m1 becomes the least recently used one.
        let first = kept.0[0].clone();
        kept.keep(&first);
        drop(first);
        kept.keep(&make("extra"));
        assert_eq!(names(&kept), ["m2", "m3", "m4", "m5", "m6", "m7", "m0", "extra"]);

        // One still at work, or with something to undo, stays: read again, it would have lost that.
        let _held = kept.0[6].clone();
        let edited = make("edited");
        fs::create_dir_all(edited.folder()).unwrap();
        edited.add("me", skryb_meetings::Segment { start: 0.0, end: 1.0, speaker: 0 }, "Hello there.").unwrap();
        edited.edit(edited.view()["entries"][0]["id"].as_i64().unwrap(), "Hello here.").unwrap();
        kept.keep(&edited);
        drop(edited);
        kept.rest();
        assert_eq!(names(&kept), ["m0", "edited"]);
    }
}
