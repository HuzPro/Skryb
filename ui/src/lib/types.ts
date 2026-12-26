export type AppState = "loading" | "idle" | "recording" | "transcribing" | "error";
export type OutputMode = "direct_paste" | "paste_and_clipboard" | "clipboard_only";
export type TranscriptionMode = "batch" | "streaming";
export type Duck = "off" | "lower" | "mute";
export type PasteMethod = "ctrl_v" | "ctrl_shift_v" | "shift_insert" | "type";
export type BindingMode = "toggle" | "hold" | "press";
export type BindingAction = "dictate" | "paste_last" | "copy_last" | "undo_last" | "restore_raw" | "toggle_meeting";
/** The window's look; each comes light and dark. */
export type Theme = "default" | "glass" | "material" | "paper";
/** Light or dark: Windows' own setting for apps, or one picked here whatever Windows says. */
export type Appearance = "system" | "light" | "dark";
/** A theme's accent colour, tuned to each theme; green is the Skryb icon's. */
export type Colourway = "green" | "terracotta" | "ink" | "plum" | "graphite";

export interface Binding {
  keys: string;
  mode: BindingMode;
  action: BindingAction;
}

export interface RecordingSettings {
  warn_when_silent: boolean;
  preferred_devices: string[];
  cues_enabled: boolean;
  cue_volume: number;
  duck_other_audio: Duck;
  duck_level: number;
  max_duration_seconds: number;
  warn_before_cap_seconds: number;
  show_pill: boolean;
}

/** English; Urdu, written in Roman Urdu; each sentence in whichever of those two it is; or Arabic. */
export type MeetingLanguage = "en" | "ur" | "auto" | "ar";

export interface MeetingSettings {
  folder: string;
  record_microphone: boolean;
  language: MeetingLanguage;
}

/** What coding agents connected over MCP may read; `dictation_history` only counts while `enabled` is on. */
export interface AgentSettings {
  enabled: boolean;
  dictation_history: boolean;
}

export type CoachModel = "claude-sonnet-5-6" | "claude-opus-5-5" | "claude-opus-5-6" | "claude-fable-5-2";

export interface CoachSettings {
  enabled: boolean;
  model: CoachModel;
  interval_seconds: number;
  max_cost_usd: number;
  auto_summarize: boolean;
}

export interface Settings {
  model_size: string;
  language: string;
  device: string;
  engine: string;
  output_mode: OutputMode;
  transcription_mode: TranscriptionMode;
  question_marks: boolean;
  capture_content: boolean;
  /** Also keeps what is typed after a dictation lands, with the window's title; needs capture_content, and starts with the next launch. */
  capture_edits: boolean;
  /** Saves per-step millisecond timing logs on this PC so slowdowns can be traced; never saves what was said. */
  capture_profile: boolean;
  input_device: string;
  boost_quiet_speech: boolean;
  hotkey_bindings: Binding[];
  double_tap_locks_hold: boolean;
  recording: RecordingSettings;
  history_retention_days: number;
  paste_method_overrides: [string, PasteMethod][];
  /** Paste only: the clipboard comes back once the app has read the paste, not after a fixed wait. Off until asked for. */
  reliable_paste: boolean;
  /** Dictations are marked so Windows keeps them out of Win+V history and cloud clipboard sync. Off until asked for. */
  keep_out_of_clipboard_history: boolean;
  check_for_updates: boolean;
  meetings: MeetingSettings;
  agents: AgentSettings;
  coach: CoachSettings;
  /** Arabic lines in meetings and History show their English and a gloss under each word; on downloads the model. */
  show_english: boolean;
  /** Off until asked for: which pages, controls and settings are used, kept on this computer. */
  telemetry: boolean;
  theme: Theme;
  appearance: Appearance;
  /** Each theme remembers its own colourway. */
  colourways: Record<Theme, Colourway>;
}

/** How much usage data is kept, and how often each kind:name has happened, most used first. */
export interface TelemetryStatus {
  events: number;
  counts: Record<string, number>;
}

export interface ChangeSet {
  engine_reload_required: boolean;
  hotkey_changed: boolean;
  output_changed: boolean;
  mode_changed: boolean;
  diagnostics_changed: boolean;
  history_retention_changed: boolean;
}

export type DownloadState = "queued" | "downloading" | "paused" | "failed";

export interface Download {
  state: DownloadState;
  bytes_done: number;
  bytes_total: number;
  /** Whole minutes still to go, 0 for less than one; missing until the core can tell. */
  minutes_left?: number | null;
  /** Nothing has come from the server for about fifteen seconds. */
  silent?: boolean;
  error: string;
}

export interface Model {
  name: string;
  /** The name people read. */
  label: string;
  display_size: string;
  description: string;
  installed: boolean;
  supports_batch: boolean;
  supports_streaming: boolean;
  license_id: string | null;
  /** Small, Medium or Large in the dictation lineup; null for live and meeting models. */
  tier?: string | null;
  /** Roughly what it needs to run well. */
  needs?: string | null;
  /** What dictation can be set to with it, such as "en". The first is what it is set to when it doesn't know the one before. */
  languages: string[];
  /** Listed only for whoever has it: once deleted, it is gone from the page. */
  only_if_here?: boolean;
  /** Without it a meeting would have to download a model. */
  needed_for_meetings?: boolean;
  /** First-run setup only: the model picked for this PC's hardware. */
  recommended?: boolean;
  /** First-run setup only: why this PC cannot use the model, and what to do about it. */
  blocked?: { reason: string; fix: string } | null;
  download: Download | null;
}

export type CheckStatus = "ok" | "warning" | "blocker" | "absent" | "pending";

/** One row of setup's system check: what was looked at, what was found, and what is in the way if anything is. */
export interface SystemCheck {
  id: string;
  title: string;
  value: string;
  status: CheckStatus;
  detail: string;
  /** The page of Windows' settings that fixes it, or "". */
  settings: string;
}

/** Setup's try-it dictation as the core measured it; text is null when no model was there to write it, or the microphone heard nothing. */
export interface TrialResult {
  text: string | null;
  audio_seconds: number;
  transcribe_seconds: number | null;
  peak_level: number;
  problem: "silent" | "no_words" | "slow" | null;
}

export interface EngineCandidate {
  id: string;
  label: string;
  recommended: boolean;
  reason: string;
}

export interface Hardware {
  probe_pending: boolean;
  streaming_supported: boolean;
  kind: string;
  device_name: string;
}

export interface Microphone {
  name: string;
  label: string;
  connected: boolean;
  is_default: boolean;
  bluetooth: boolean;
}

export interface LiteralRule {
  kind: "literal";
  spoken: string[];
  replacement: string;
  case_sensitive: boolean;
  whole_words: boolean;
  phonetic: boolean;
  enabled: boolean;
  /** How many times the rule has fired; sent by the core, ignored when saved. */
  fired?: number;
}

export interface RegexRule {
  kind: "regex";
  pattern: string;
  replacement: string;
  enabled: boolean;
  fired?: number;
}

export type DictionaryRule = LiteralRule | RegexRule;

/** A name or term dictation and meetings should spell right; its note tells the model which thing it is. */
export interface Term {
  written: string;
  note: string;
  /** Spellings the model has written for it, swapped for it. */
  heard_as: string[];
  /** Also swap words that only sound like it. */
  phonetic: boolean;
}

/** A spelling to swap for an entry, from re-dictating over a selection that held it. */
export interface Suggestion {
  heard: string;
  written: string;
  times: number;
}

export interface Dictionary {
  /** `cleanup` is the master: with it off the others keep their values but do nothing. */
  options: {
    cleanup: boolean;
    remove_fillers: boolean;
    spoken_commands: boolean;
    numbers: boolean;
    punctuation_model: boolean;
    texting_shortcuts: boolean;
    trailing_off: boolean;
  };
  rules: DictionaryRule[];
  people: Term[];
  /** Read-only: accepted or dismissed through their own requests. */
  suggestions: Suggestion[];
}

export type HistoryStatus = "" | "Cancelled" | "Failed" | "Empty" | "Not saved";

export interface HistoryEntry {
  id: string;
  at: string;
  text: string;
  audio_seconds: number;
  status: HistoryStatus;
  error: string | null;
  has_audio: boolean;
  /** What was typed after the dictionary and formatting; empty with history off and in older entries. */
  typed: string;
}

/** Words kept in history, the seconds spent recording them, the dictations they came from, and seconds lost to recordings that typed nothing. */
export interface Usage {
  words: number;
  seconds: number;
  dictations: number;
  lost_seconds: number;
  not_saved?: number;
}

/** Dictation Home's numbers; each "usual" or "typical" is null until there is enough history to say. */
export interface HistoryUsage {
  all: Usage;
  /** Monday to now. */
  week: Usage;
  today: Usage;
  /** The last 30 days, today included. */
  month: Usage;
  streak: number;
  longest_streak: number;
  /** Words a day, the last 30 days, today last. */
  days: number[];
  /** Recording seconds a day, the last 30 days, today last. */
  days_seconds?: number[];
  /** Words per week, last 12 weeks (Mon-Sun), current week last. */
  weeks_words?: number[];
  /** Recording seconds per week, last 12 weeks, current week last. */
  weeks_seconds?: number[];
  /** Words per month, last 12 months, current month last. */
  months_words?: number[];
  /** Recording seconds per month, last 12 months, current month last. */
  months_seconds?: number[];
  /** Short month names for the 12 monthly buckets. */
  month_labels?: string[];
  /** 7 weekdays (Mon=0..Sun=6) x 24 hours (0..23) dictation counts. */
  heatmap?: number[][];
  /** Local ISO date ("YYYY-MM-DD") the server computed this report for. */
  today_date?: string;
  /** Median words on the days dictated in the four weeks before today. */
  usual_day: number | null;
  /** Median words of earlier weeks from Monday to today's weekday. */
  usual_week: number | null;
  /** Medians over the last 30 days. */
  typical_words: number | null;
  typical_seconds: number | null;
  /** Recordings over the last 30 days that typed something, came back empty or failed; cancelled ones left out. */
  reliability: { typed: number; empty: number; failed: number };
}

export interface EngineInfo {
  ready: boolean;
  loading: boolean;
  error: string | null;
  model: string;
  /** Where dictation runs, for an engine that can say: "GPU", "NPU" or "CPU". */
  device?: string | null;
  /** Why dictation is not on the NPU, when it isn't. */
  device_note?: string | null;
}

export interface AppInfo {
  version: string;
  state: AppState;
  engine: EngineInfo;
  first_run: boolean;
  diagnostics_directory: string;
  history_directory: string;
  pill_default_position: [number, number];
  update: UpdateStatus | null;
  meeting_recording: boolean;
}

export interface UpdateStatus {
  state: "off" | "idle" | "checking" | "up_to_date" | "downloading" | "ready" | "installing" | "updated" | "failed";
  version: string;
  bytes_done: number;
  bytes_total: number;
  error: string;
}

export interface License {
  id: string;
  title: string;
  text: string;
  url?: string;
}

export interface Engines {
  candidates: EngineCandidate[];
  hardware: Hardware;
  /** PyTorch as a download, in the shape of a model, while it could put dictation back on the graphics card. */
  pytorch: Model | null;
}

/** One line of a meeting. `key` is `them:N` for the Nth voice on the speakers, `me:0` for the microphone. */
export interface MeetingEntry {
  id: number;
  track: "me" | "them";
  speaker: number;
  start: number;
  end: number;
  text: string;
  key: string;
  /** Show English: the line in English, sent again once it is ready. */
  english?: string;
  /** Each written word with its English gloss, in the order written. */
  words?: [string, string][];
  /** The text as first transcribed, once someone has changed it; empty while it is as heard. */
  heard?: string;
  edited?: boolean;
}

/** An Arabic line's English, and each written word with its gloss. */
export interface EnglishLine {
  english: string;
  words: [string, string][];
}

/** The translation model this computer downloads for Show English, and where it runs once loaded. */
export interface TranslationStatus {
  name: string;
  label: string;
  description: string;
  display_size: string;
  installed: boolean;
  /** "GPU", "NPU" or "CPU" once the model has started; null before. */
  device: string | null;
  device_name: string | null;
  /** Why the model could not start. */
  error: string | null;
  download: Download | null;
}

export interface MeetingTranscript {
  folder: string;
  started: string;
  /** How long its recording is, or where its last line ends in a file still being written down and in a meeting from before that was noted. */
  seconds: number;
  /** Every speaker's shown name: the name given, else "Speaker N" or "Me". */
  names: Record<string, string>;
  entries: MeetingEntry[];
  /** How many changes to a saved meeting Undo can take back. */
  undoable?: number;
}

export type MeetingStatus = "Starting" | "Loading models" | "Recording" | "Reading the file" | "Transcribing" | "Finishing" | "Saved";
/** The languages a dropped file can be transcribed in. */
export type FileLanguage = "en" | "ur" | "ar";

export interface LiveMeeting extends MeetingTranscript {
  id: string;
  recording: boolean;
  status: MeetingStatus;
  device: string | null;
  warning: string | null;
  /** The file's name when this meeting is a dropped video or audio file being transcribed. */
  source?: string | null;
  /** That file's progress through its current step, 0 to 1. */
  progress?: number | null;
  /** A name given while it records; its folder takes it once the meeting is saved. */
  name?: string | null;
}

export interface MeetingSummary {
  id: string;
  started: string;
  seconds: number;
  speakers: number;
  lines: number;
  words: number;
  has_audio: boolean;
  has_thumbnail: boolean;
  /** Seconds of speech from the microphone, and from everyone. */
  me_seconds: number;
  talk_seconds: number;
}

export interface MeetingModel {
  name: string;
  label: string;
  display_size: string;
  description: string;
  installed: boolean;
  download: Download | null;
}

export interface MeetingOverview {
  recording: boolean;
  folder: string;
  models_ready: boolean;
  models: MeetingModel[];
  meetings: MeetingSummary[];
}

/** One line or note that a search of every meeting found; `snippet` wraps each match in U+0002 and U+0003. */
export interface SearchHit {
  /** The meeting's folder name, its id everywhere else. */
  meeting: string;
  /** Null for a note, as is `key`. */
  entry_id: number | null;
  key: string | null;
  speaker: string;
  /** Seconds into the meeting; null for a note line with no stamp. */
  start: number | null;
  field: "text" | "english" | "note";
  snippet: string;
}

export interface MeetingSearch {
  hits: SearchHit[];
  /** True when the limit cut the list short. */
  more: boolean;
}

/** What an agent needs to run Skryb's MCP server; `config_json` is what its Copy button copies. */
export interface AgentSetup {
  command: string;
  args: string[];
  config_json: string;
  command_line: string;
}

/** What the core sends as `meeting` events; every one names its meeting by `id` except `saved`'s own field. */
export type MeetingEvent =
  | { type: "status"; id: string; status: MeetingStatus; folder: string; device: string | null; warning: string | null; seconds: number; source?: string | null; progress?: number | null }
  | { type: "entry"; id: string; entry: MeetingEntry }
  | { type: "remove"; id: string; entry_id: number }
  | { type: "names"; id: string; names: Record<string, string> }
  | ({ type: "started" } & Omit<LiveMeeting, "recording">)
  /** `saved_as` and `folder` when the meeting took a name given while it was recording. */
  | { type: "saved"; id: string; saved_as?: string; folder?: string };

export interface SaveResult {
  changes: ChangeSet;
  engine_reload_started: boolean;
}

export type CoachPointStatus = "open" | "partial" | "covered";
export type CoachSuggestionKind = "ask" | "steer" | "watch";
export type CoachRunStatus = "idle" | "watching" | "thinking" | "paused" | "cap_reached" | "error" | "saved";

export interface CoachPoint {
  id: string;
  text: string;
  status: CoachPointStatus;
  note: string;
  entry_id: number | null;
  entry_time: number | null;
  manual: boolean;
}

export interface CoachSuggestion {
  id: string;
  kind: CoachSuggestionKind;
  text: string;
  point_id: string | null;
  created_at: string;
}

export interface CoachUsage {
  checks: number;
  input_tokens: number;
  cache_read_tokens: number;
  cache_write_tokens: number;
  output_tokens: number;
  estimated_cost_usd: number;
}

export interface CoachBrief {
  context: string;
  points: CoachPoint[];
}

export interface CoachStatus {
  enabled: boolean;
  configured: boolean;
  ready: boolean;
  hint: string;
  model: CoachModel;
  interval_seconds: number;
  max_cost_usd: number;
  auto_summarize: boolean;
}

export interface CoachState {
  meeting_id: string;
  status: CoachRunStatus;
  active: boolean;
  context: string;
  points: CoachPoint[];
  suggestions: CoachSuggestion[];
  dismissed: string[];
  usage: CoachUsage;
  error: string;
  last_checked_at: string;
  summarizing: boolean;
  summary_error: string;
}

export type CoachEvent =
  | { type: "status"; status: CoachStatus }
  | { type: "draft"; draft: CoachBrief }
  | { type: "state"; id: string; coach: CoachState }
  | { type: "summary"; id: string; status: "generating" | "ready" | "error"; error: string };
