//! `skryb dictate`, `skryb meetings`, `skryb mcp`, and `skryb transcribe` CLI commands.

use std::fs;
use std::io::{self, BufRead, IsTerminal, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

use serde::Serialize;
use serde_json::{Map, Value, json};
use skryb_core::paths::Paths;
use skryb_meetings::formats::{FORMATS, render_by_name};
use skryb_meetings::query::{
    Hit, HitField, MeetingLibrary, clock, meetings_folder, meetings_language, read_config, select_lines,
};
use windows::Win32::System::Console::{CTRL_BREAK_EVENT, CTRL_C_EVENT, SetConsoleCtrlHandler, SetConsoleOutputCP};
use windows::core::BOOL;

use crate::mcp::run_mcp;
use crate::running_app::{RunningApp, RunningAppError, transcribe};

pub const INTERRUPTED: i32 = 130;
pub const FILE_LANGUAGES: [&str; 3] = ["en", "ur", "ar"];
pub const DICTATE_ACTIONS: [&str; 5] = ["toggle", "start", "stop", "cancel", "status"];

const UTF8_CODE_PAGE: u32 = 65001;
const INTERRUPTED_MESSAGE: &str = "Stopped waiting. Skryb is still transcribing the file; it will be under Meetings \
                                   when it's done (skryb meetings list).\n";
const NOTHING_TRANSCRIBED: &str = "Skryb found nothing to transcribe in the file, or stopped early; its page under \
                                   Meetings says why.\n";

static INTERRUPTED_FLAG: AtomicBool = AtomicBool::new(false);
static HANDLER_DEPTH: Mutex<usize> = Mutex::new(0);

/// Report whether `arg` is one of the CLI subcommands (`dictate`, `meetings`, `mcp`, `transcribe`).
pub fn is_cli_command(arg: &str) -> bool {
    matches!(arg, "dictate" | "meetings" | "mcp" | "transcribe")
}

/// Set the Windows console output code page to UTF-8 so non-ASCII text renders intact.
pub fn speak_utf8() {
    // SAFETY: `SetConsoleOutputCP` has no pointer arguments and is safe when no console is attached.
    let _ = unsafe { SetConsoleOutputCP(UTF8_CODE_PAGE) };
}

/// Dispatch CLI `args` (excluding argv[0]) against `paths`, using process stdio.
pub fn run_cli(args: &[String], paths: &Paths) -> i32 {
    speak_utf8();
    let mut stdin = io::stdin().lock();
    let mut stdout = io::stdout().lock();
    let mut stderr = io::stderr().lock();
    let is_tty = io::stderr().is_terminal();
    run_cli_internal(args, paths, &mut stdin, &mut stdout, &mut stderr, is_tty, None)
}

/// Dispatch CLI `args` with injectable streams and interrupt hook for testing.
pub fn run_cli_with_io(
    args: &[String],
    paths: &Paths,
    stdin: &mut dyn BufRead,
    stdout: &mut dyn Write,
    stderr: &mut dyn Write,
    stderr_is_tty: bool,
    interrupted: &dyn Fn() -> bool,
) -> i32 {
    run_cli_internal(args, paths, stdin, stdout, stderr, stderr_is_tty, Some(interrupted))
}

/// Dispatch `skryb dictate ...` arguments (without the leading `"dictate"`).
pub fn run_dictate(args: &[String], paths: &Paths) -> i32 {
    speak_utf8();
    let mut stdout = io::stdout().lock();
    let mut stderr = io::stderr().lock();
    run_dictate_with_io(args, paths, &mut stdout, &mut stderr)
}

/// Dispatch `skryb dictate ...` arguments with explicit output streams.
pub fn run_dictate_with_io(args: &[String], paths: &Paths, stdout: &mut dyn Write, stderr: &mut dyn Write) -> i32 {
    match parse_dictate(args) {
        Ok(ParseOutcome::Help(help)) => write_help(stdout, help),
        Ok(ParseOutcome::Command(action)) => exec_dictate(&action, paths, stdout, stderr),
        Err(usage_err) => complain_usage(stderr, &usage_err),
    }
}

fn run_cli_internal(
    args: &[String],
    paths: &Paths,
    stdin: &mut dyn BufRead,
    stdout: &mut dyn Write,
    stderr: &mut dyn Write,
    stderr_is_tty: bool,
    external_interrupted: Option<&dyn Fn() -> bool>,
) -> i32 {
    match parse_command(args) {
        Ok(ParseOutcome::Help(help)) => write_help(stdout, help),
        Ok(ParseOutcome::Command(cmd)) => {
            execute_command(cmd, paths, stdin, stdout, stderr, stderr_is_tty, external_interrupted)
        }
        Err(usage_err) => complain_usage(stderr, &usage_err),
    }
}

fn execute_command(
    cmd: Command,
    paths: &Paths,
    stdin: &mut dyn BufRead,
    stdout: &mut dyn Write,
    stderr: &mut dyn Write,
    stderr_is_tty: bool,
    external_interrupted: Option<&dyn Fn() -> bool>,
) -> i32 {
    match cmd {
        Command::Dictate { action } => exec_dictate(&action, paths, stdout, stderr),
        Command::MeetingsList { limit, as_json } => exec_meetings_list(limit, as_json, paths, stdout, stderr),
        Command::MeetingsSearch { query, limit, meeting, as_json } => {
            exec_meetings_search(&query, limit, meeting.as_deref(), as_json, paths, stdout, stderr)
        }
        Command::MeetingsShow(opts) => exec_meetings_show(&opts, paths, stdout, stderr),
        Command::Mcp => run_mcp(paths, stdin, stdout),
        Command::Transcribe(opts) => {
            if let Some(interrupted) = external_interrupted {
                exec_transcribe(&opts, paths, stdout, stderr, stderr_is_tty, interrupted)
            } else {
                let _guard = ConsoleCtrlGuard::install();
                exec_transcribe(&opts, paths, stdout, stderr, stderr_is_tty, &|| {
                    INTERRUPTED_FLAG.load(Ordering::Acquire)
                })
            }
        }
    }
}

fn exec_dictate(action: &str, paths: &Paths, stdout: &mut dyn Write, stderr: &mut dyn Write) -> i32 {
    let app = match RunningApp::find(paths) {
        Ok(app) => app,
        Err(err) => return complain(stderr, &err.to_string()),
    };
    if action == "status" {
        return match app.state() {
            Ok(state) => print_text(stdout, &format!("{state}\n")),
            Err(err) => complain(stderr, &err.to_string()),
        };
    }
    match app.call("POST", &format!("/api/dictation/{action}"), None) {
        Ok(_) => 0,
        Err(err) => complain(stderr, &err.to_string()),
    }
}

fn make_library(paths: &Paths) -> MeetingLibrary {
    let config = read_config(&paths.config());
    MeetingLibrary::new(move || meetings_folder(&config))
}

fn exec_meetings_list(limit: i64, as_json: bool, paths: &Paths, stdout: &mut dyn Write, stderr: &mut dyn Write) -> i32 {
    let count = usize::try_from(limit.max(0)).unwrap_or(usize::MAX);
    let mut meetings = make_library(paths).meetings();
    meetings.truncate(count);
    if as_json {
        let items: Vec<Value> = meetings.iter().map(|m| m.summary_json()).collect();
        return print_json(stdout, stderr, &items);
    }
    if meetings.is_empty() {
        return print_text(stdout, "No saved meetings.\n");
    }
    let mut out = String::new();
    for m in &meetings {
        let started_prefix: String = m.started.chars().take(16).collect::<String>().replace('T', " ");
        let notes = if m.has_notes { "notes " } else { "      " };
        let summary = if m.has_summary { "summary " } else { "        " };
        out.push_str(&format!(
            "{:<17} {}  {}  {:>5} lines  {}{}{}\n",
            m.id,
            started_prefix,
            clock(m.seconds()),
            m.lines.len(),
            notes,
            summary,
            m.title(),
        ));
    }
    print_text(stdout, &out)
}

fn exec_meetings_search(
    query: &str,
    limit: i64,
    meeting_id: Option<&str>,
    as_json: bool,
    paths: &Paths,
    stdout: &mut dyn Write,
    stderr: &mut dyn Write,
) -> i32 {
    let count = usize::try_from(limit.max(1)).unwrap_or(usize::MAX);
    let (hits, more) = match make_library(paths).search(query, count, meeting_id) {
        Ok(found) => found,
        Err(err) => return complain(stderr, &err.to_string()),
    };
    if as_json {
        let items: Vec<Value> = hits
            .iter()
            .map(|hit| {
                let mut map = match hit.to_json() {
                    Value::Object(m) => m,
                    _ => Map::new(),
                };
                map.insert("meeting_id".into(), Value::String(hit.meeting.id.clone()));
                Value::Object(map)
            })
            .collect();
        return print_json(stdout, stderr, &json!({"hits": items, "more": more}));
    }
    if hits.is_empty() {
        return print_text(stdout, &format!("Nothing matches \"{}\".\n", query.trim()));
    }
    let mut out = String::new();
    for hit in &hits {
        out.push_str(&hit_row(hit));
    }
    if more {
        out.push_str("(more: raise --limit)\n");
    }
    print_text(stdout, &out)
}

fn exec_meetings_show(opts: &ShowOptions, paths: &Paths, stdout: &mut dyn Write, stderr: &mut dyn Write) -> i32 {
    let meeting = match make_library(paths).find(&opts.id) {
        Ok(meeting) => meeting,
        Err(err) => return complain(stderr, &err.to_string()),
    };
    let lines = select_lines(&meeting, opts.speaker.as_deref(), opts.from, opts.to);
    match render_by_name(&meeting, &lines, &opts.format) {
        Ok(rendered) => print_text(stdout, &rendered),
        Err(err) => complain(stderr, &err.to_string()),
    }
}

fn exec_transcribe(
    opts: &TranscribeOptions,
    paths: &Paths,
    stdout: &mut dyn Write,
    stderr: &mut dyn Write,
    stderr_is_tty: bool,
    interrupted: &dyn Fn() -> bool,
) -> i32 {
    let file = match resolve_file_path(&opts.file) {
        Ok(path) => path,
        Err(err) => return complain(stderr, &format!("{err}: {}", opts.file)),
    };
    if !file.is_file() {
        return complain(stderr, &format!("There is no file at {}.", file.display()));
    }
    let config = read_config(&paths.config());
    let configured = meetings_language(&config);
    let language = match opts.lang.as_deref() {
        Some(explicit) => explicit.to_owned(),
        None if FILE_LANGUAGES.contains(&configured.as_str()) => configured,
        None => "en".to_owned(),
    };
    let app = match RunningApp::find(paths) {
        Ok(app) => app,
        Err(err) => return complain(stderr, &err.to_string()),
    };
    let library = MeetingLibrary::new(move || meetings_folder(&config));
    let mut progress = Progress::new(stderr_is_tty);
    let result =
        transcribe(&app, &library, &file, &language, &mut |status| progress.update(stderr, status), interrupted);
    progress.end(stderr);

    let meeting = match result {
        Ok(meeting) => meeting,
        Err(RunningAppError::Interrupted) => {
            let _ = write_all_and_flush(stderr, INTERRUPTED_MESSAGE);
            return INTERRUPTED;
        }
        Err(err) => return complain(stderr, &err.to_string()),
    };
    if meeting.lines.is_empty() {
        let _ = write_all_and_flush(stderr, NOTHING_TRANSCRIBED);
    }
    let transcript = match render_by_name(&meeting, &meeting.lines, &opts.format) {
        Ok(rendered) => rendered,
        Err(err) => return complain(stderr, &err.to_string()),
    };
    if let Some(out_path) = opts.output.as_deref() {
        if let Err(err) = fs::write(out_path, transcript.as_bytes()) {
            return complain(stderr, &format!("{err}: {}", out_path.display()));
        }
    } else if print_text(stdout, &transcript) != 0 {
        return 1;
    }
    let _ = write_all_and_flush(stderr, &format!("Saved as meeting {} in {}\n", meeting.id, meeting.folder.display()));
    0
}

fn hit_row(hit: &Hit) -> String {
    let where_part = hit.start().map(|s| format!("[{}] ", clock(s))).unwrap_or_default();
    let said = hit.snippet.replace('\u{0002}', "«").replace('\u{0003}', "»");
    let field = match hit.field {
        HitField::Text => "",
        HitField::English => " (English)",
        HitField::Note => " (note)",
    };
    format!("{}  {}{}{}: {}\n", hit.meeting.id, where_part, hit.speaker(), field, said)
}

struct Progress {
    in_place: bool,
    open: bool,
}

impl Progress {
    fn new(in_place: bool) -> Self {
        Self { in_place, open: false }
    }

    fn update(&mut self, stderr: &mut dyn Write, status: &str) {
        let line = if self.in_place { format!("\r{status:<60}") } else { format!("{status}\n") };
        let _ = write_all_and_flush(stderr, &line);
        self.open = self.in_place;
    }

    fn end(&mut self, stderr: &mut dyn Write) {
        if self.open {
            let _ = write_all_and_flush(stderr, "\n");
            self.open = false;
        }
    }
}

struct ConsoleCtrlGuard;

impl ConsoleCtrlGuard {
    fn install() -> Self {
        let mut depth = HANDLER_DEPTH.lock().unwrap_or_else(|e| e.into_inner());
        if *depth == 0 {
            INTERRUPTED_FLAG.store(false, Ordering::Release);
            // SAFETY: `ctrl_handler` has `extern "system"` ABI and only touches lock-free atomics.
            let _ = unsafe { SetConsoleCtrlHandler(Some(ctrl_handler), true) };
        }
        *depth += 1;
        Self
    }
}

impl Drop for ConsoleCtrlGuard {
    fn drop(&mut self) {
        let mut depth = HANDLER_DEPTH.lock().unwrap_or_else(|e| e.into_inner());
        *depth = depth.saturating_sub(1);
        if *depth == 0 {
            // SAFETY: removes the handler installed in `install`.
            let _ = unsafe { SetConsoleCtrlHandler(Some(ctrl_handler), false) };
            INTERRUPTED_FLAG.store(false, Ordering::Release);
        }
    }
}

unsafe extern "system" fn ctrl_handler(ctrl_type: u32) -> BOOL {
    if ctrl_type == CTRL_C_EVENT || ctrl_type == CTRL_BREAK_EVENT {
        INTERRUPTED_FLAG.store(true, Ordering::Release);
        return BOOL(1);
    }
    BOOL(0)
}

fn resolve_file_path(raw: &str) -> io::Result<PathBuf> {
    let expanded = match (raw.strip_prefix('~'), std::env::home_dir()) {
        (Some(rest), Some(home)) if rest.is_empty() || rest.starts_with(['/', '\\']) => {
            home.join(rest.trim_start_matches(['/', '\\']))
        }
        _ => PathBuf::from(raw),
    };
    let absolute = if expanded.is_absolute() { expanded } else { std::env::current_dir()?.join(expanded) };
    let normalized = normalize_lexical(&absolute);
    match fs::canonicalize(&normalized) {
        Ok(canonical) => Ok(strip_verbatim_prefix(&canonical)),
        Err(_) => Ok(normalized),
    }
}

fn normalize_lexical(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for component in path.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

fn strip_verbatim_prefix(path: &Path) -> PathBuf {
    let text = path.to_string_lossy();
    if let Some(unc) = text.strip_prefix(r"\\?\UNC\") {
        PathBuf::from(format!(r"\\{unc}"))
    } else if let Some(plain) = text.strip_prefix(r"\\?\") {
        PathBuf::from(plain)
    } else {
        path.to_path_buf()
    }
}

fn write_all_and_flush(stream: &mut dyn Write, text: &str) -> io::Result<()> {
    stream.write_all(text.as_bytes())?;
    stream.flush()
}

fn print_text(stdout: &mut dyn Write, text: &str) -> i32 {
    if write_all_and_flush(stdout, text).is_err() { 1 } else { 0 }
}

fn print_json<T: Serialize>(stdout: &mut dyn Write, stderr: &mut dyn Write, value: &T) -> i32 {
    match to_json_indent_1(value) {
        Ok(mut text) => {
            text.push('\n');
            print_text(stdout, &text)
        }
        Err(err) => complain(stderr, &err.to_string()),
    }
}

fn to_json_indent_1<T: Serialize>(value: &T) -> io::Result<String> {
    let mut buf = Vec::new();
    let mut ser = serde_json::Serializer::with_formatter(&mut buf, serde_json::ser::PrettyFormatter::with_indent(b" "));
    value.serialize(&mut ser).map_err(io::Error::other)?;
    String::from_utf8(buf).map_err(io::Error::other)
}

fn write_help(stdout: &mut dyn Write, help: &str) -> i32 {
    let _ = write_all_and_flush(stdout, help);
    0
}

fn complain(stderr: &mut dyn Write, message: &str) -> i32 {
    let _ = write_all_and_flush(stderr, &format!("{message}\n"));
    1
}

fn complain_usage(stderr: &mut dyn Write, message: &str) -> i32 {
    let _ = write_all_and_flush(stderr, message);
    2
}

enum ParseOutcome<T> {
    Help(&'static str),
    Command(T),
}

struct ShowOptions {
    id: String,
    speaker: Option<String>,
    from: Option<f64>,
    to: Option<f64>,
    format: String,
}

struct TranscribeOptions {
    file: String,
    lang: Option<String>,
    format: String,
    output: Option<PathBuf>,
}

enum Command {
    Dictate { action: String },
    MeetingsList { limit: i64, as_json: bool },
    MeetingsSearch { query: String, limit: i64, meeting: Option<String>, as_json: bool },
    MeetingsShow(ShowOptions),
    Mcp,
    Transcribe(TranscribeOptions),
}

const TOP_USAGE: &str = "usage: skryb [-h] command ...\n";
const TOP_HELP: &str = "usage: skryb [-h] command ...\n\n\
Skryb from the command line.\n\n\
positional arguments:\n\
  command\n\
    dictate     start or stop a dictation in the running app\n\
    meetings    list, search and print saved meetings\n\
    mcp         serve meetings to an agent over MCP (stdio)\n\
    transcribe  transcribe an audio or video file with the running app\n\n\
options:\n\
  -h, --help           show this help message and exit\n\
  --doctor             say what Skryb finds on this PC\n\
  --create-shortcut    put Skryb in the Start Menu\n\
  --enable-autostart   start Skryb when you sign in to Windows\n\
  --disable-autostart  stop starting it then\n\n\
Without any of these it starts Skryb.\n";

const DICTATE_USAGE: &str = "usage: skryb dictate [-h] [{toggle,start,stop,cancel,status}]\n";
const DICTATE_HELP: &str = "usage: skryb dictate [-h] [{toggle,start,stop,cancel,status}]\n\n\
positional arguments:\n\
  {toggle,start,stop,cancel,status}\n\
                        default: toggle, which starts or stops like your shortcut\n\n\
options:\n\
  -h, --help            show this help message and exit\n";

const MEETINGS_USAGE: &str = "usage: skryb meetings [-h] action ...\n";
const MEETINGS_HELP: &str = "usage: skryb meetings [-h] action ...\n\n\
positional arguments:\n\
  action\n\
    list      saved meetings, newest first\n\
    search    find text in every meeting's lines and notes\n\
    show      print one meeting\n\n\
options:\n\
  -h, --help  show this help message and exit\n";

const MEETINGS_LIST_USAGE: &str = "usage: skryb meetings list [-h] [--limit LIMIT] [--json]\n";
const MEETINGS_LIST_HELP: &str = "usage: skryb meetings list [-h] [--limit LIMIT] [--json]\n\n\
options:\n\
  -h, --help     show this help message and exit\n\
  --limit LIMIT\n\
  --json         JSON for scripts\n";

const MEETINGS_SEARCH_USAGE: &str = "usage: skryb meetings search [-h] [--limit LIMIT] [--meeting ID] [--json] query\n";
const MEETINGS_SEARCH_HELP: &str = "usage: skryb meetings search [-h] [--limit LIMIT] [--meeting ID] [--json] query\n\n\
positional arguments:\n\
  query\n\n\
options:\n\
  -h, --help    show this help message and exit\n\
  --limit LIMIT\n\
  --meeting ID  search only this meeting\n\
  --json        JSON for scripts\n";

const MEETINGS_SHOW_USAGE: &str = "usage: skryb meetings show [-h] [--speaker SPEAKER] [--from SECONDS] [--to SECONDS] [--format {txt,md,json,srt,vtt}] id\n";
const MEETINGS_SHOW_HELP: &str = "usage: skryb meetings show [-h] [--speaker SPEAKER] [--from SECONDS] [--to SECONDS] [--format {txt,md,json,srt,vtt}] id\n\n\
positional arguments:\n\
  id                    the meeting's id (from list) or its folder name\n\n\
options:\n\
  -h, --help            show this help message and exit\n\
  --speaker SPEAKER     only this speaker's lines (a name or a key such as them:1)\n\
  --from SECONDS\n\
  --to SECONDS\n\
  --format {txt,md,json,srt,vtt}\n";

const MCP_USAGE: &str = "usage: skryb mcp [-h]\n";
const MCP_HELP: &str = "usage: skryb mcp [-h]\n\n\
options:\n\
  -h, --help  show this help message and exit\n\n\
An agent's settings need the full path of skryb-cli.exe in Skryb's folder, with\n\
mcp after it. Skryb's Settings has both ready to copy, under AI assistants. An\n\
update of Skryb doesn't end that one.\n";

const TRANSCRIBE_USAGE: &str =
    "usage: skryb transcribe [-h] [--lang {en,ur,ar}] [--format {txt,md,json,srt,vtt}] [-o OUTPUT] file\n";
const TRANSCRIBE_HELP: &str = "usage: skryb transcribe [-h] [--lang {en,ur,ar}] [--format {txt,md,json,srt,vtt}] [-o OUTPUT] file\n\n\
positional arguments:\n\
  file\n\n\
options:\n\
  -h, --help            show this help message and exit\n\
  --lang {en,ur,ar}     default: the meetings language in Settings, or en when that is English and Urdu mixed\n\
  --format {txt,md,json,srt,vtt}\n\
  -o, --output OUTPUT   write the transcript here instead of printing it\n";

fn is_help_flag(arg: &str) -> bool {
    arg == "-h" || arg == "--help"
}

fn usage_error(usage: &str, prog: &str, detail: &str) -> String {
    format!("{usage}{prog}: error: {detail}\n")
}

fn invalid_choice(usage: &str, prog: &str, name: &str, got: &str, choices: &[&str]) -> String {
    let list = choices.iter().map(|c| format!("'{c}'")).collect::<Vec<_>>().join(", ");
    usage_error(usage, prog, &format!("argument {name}: invalid choice: '{got}' (choose from {list})"))
}

fn parse_command(args: &[String]) -> Result<ParseOutcome<Command>, String> {
    let Some(first) = args.first() else {
        return Err(usage_error(TOP_USAGE, "skryb", "the following arguments are required: command"));
    };
    if is_help_flag(first) {
        return Ok(ParseOutcome::Help(TOP_HELP));
    }
    let rest = &args[1..];
    match first.as_str() {
        "dictate" => match parse_dictate(rest)? {
            ParseOutcome::Help(h) => Ok(ParseOutcome::Help(h)),
            ParseOutcome::Command(action) => Ok(ParseOutcome::Command(Command::Dictate { action })),
        },
        "meetings" => parse_meetings(rest),
        "mcp" => parse_mcp(rest),
        "transcribe" => parse_transcribe(rest),
        other => {
            Err(invalid_choice(TOP_USAGE, "skryb", "command", other, &["dictate", "meetings", "mcp", "transcribe"]))
        }
    }
}

fn parse_dictate(args: &[String]) -> Result<ParseOutcome<String>, String> {
    let mut positional: Option<String> = None;
    let mut stop_opts = false;
    for arg in args {
        if !stop_opts && arg == "--" {
            stop_opts = true;
            continue;
        }
        if !stop_opts && is_help_flag(arg) {
            return Ok(ParseOutcome::Help(DICTATE_HELP));
        }
        if !stop_opts && arg.starts_with('-') {
            return Err(usage_error(DICTATE_USAGE, "skryb dictate", &format!("unrecognized arguments: {arg}")));
        }
        if positional.is_some() {
            return Err(usage_error(DICTATE_USAGE, "skryb dictate", &format!("unrecognized arguments: {arg}")));
        }
        positional = Some(arg.clone());
    }
    let action = positional.unwrap_or_else(|| "toggle".to_owned());
    if !DICTATE_ACTIONS.contains(&action.as_str()) {
        return Err(invalid_choice(DICTATE_USAGE, "skryb dictate", "action", &action, &DICTATE_ACTIONS));
    }
    Ok(ParseOutcome::Command(action))
}

fn parse_meetings(args: &[String]) -> Result<ParseOutcome<Command>, String> {
    let Some(first) = args.first() else {
        return Err(usage_error(MEETINGS_USAGE, "skryb meetings", "the following arguments are required: action"));
    };
    if is_help_flag(first) {
        return Ok(ParseOutcome::Help(MEETINGS_HELP));
    }
    let rest = &args[1..];
    match first.as_str() {
        "list" => parse_meetings_list(rest),
        "search" => parse_meetings_search(rest),
        "show" => parse_meetings_show(rest),
        other => Err(invalid_choice(MEETINGS_USAGE, "skryb meetings", "action", other, &["list", "search", "show"])),
    }
}

fn parse_meetings_list(args: &[String]) -> Result<ParseOutcome<Command>, String> {
    let mut limit: i64 = 50;
    let mut as_json = false;
    let mut idx = 0;
    while idx < args.len() {
        let arg = &args[idx];
        if is_help_flag(arg) {
            return Ok(ParseOutcome::Help(MEETINGS_LIST_HELP));
        }
        if arg == "--json" {
            as_json = true;
            idx += 1;
        } else if let Some(val) = take_option(args, &mut idx, "--limit", MEETINGS_LIST_USAGE, "skryb meetings list")? {
            limit = parse_int(&val, "--limit", MEETINGS_LIST_USAGE, "skryb meetings list")?;
        } else {
            return Err(usage_error(
                MEETINGS_LIST_USAGE,
                "skryb meetings list",
                &format!("unrecognized arguments: {arg}"),
            ));
        }
    }
    Ok(ParseOutcome::Command(Command::MeetingsList { limit, as_json }))
}

fn parse_meetings_search(args: &[String]) -> Result<ParseOutcome<Command>, String> {
    let mut query: Option<String> = None;
    let mut limit: i64 = 20;
    let mut meeting: Option<String> = None;
    let mut as_json = false;
    let mut stop_opts = false;
    let mut idx = 0;
    while idx < args.len() {
        let arg = &args[idx];
        if !stop_opts && arg == "--" {
            stop_opts = true;
            idx += 1;
            continue;
        }
        if !stop_opts && is_help_flag(arg) {
            return Ok(ParseOutcome::Help(MEETINGS_SEARCH_HELP));
        }
        if !stop_opts && arg == "--json" {
            as_json = true;
            idx += 1;
        } else if !stop_opts
            && let Some(val) = take_option(args, &mut idx, "--limit", MEETINGS_SEARCH_USAGE, "skryb meetings search")?
        {
            limit = parse_int(&val, "--limit", MEETINGS_SEARCH_USAGE, "skryb meetings search")?;
        } else if !stop_opts
            && let Some(val) = take_option(args, &mut idx, "--meeting", MEETINGS_SEARCH_USAGE, "skryb meetings search")?
        {
            meeting = Some(val);
        } else if !stop_opts && arg.starts_with('-') {
            return Err(usage_error(
                MEETINGS_SEARCH_USAGE,
                "skryb meetings search",
                &format!("unrecognized arguments: {arg}"),
            ));
        } else if query.is_none() {
            query = Some(arg.clone());
            idx += 1;
        } else {
            return Err(usage_error(
                MEETINGS_SEARCH_USAGE,
                "skryb meetings search",
                &format!("unrecognized arguments: {arg}"),
            ));
        }
    }
    let Some(query) = query else {
        return Err(usage_error(
            MEETINGS_SEARCH_USAGE,
            "skryb meetings search",
            "the following arguments are required: query",
        ));
    };
    Ok(ParseOutcome::Command(Command::MeetingsSearch { query, limit, meeting, as_json }))
}

fn parse_meetings_show(args: &[String]) -> Result<ParseOutcome<Command>, String> {
    let mut id: Option<String> = None;
    let mut speaker: Option<String> = None;
    let mut from: Option<f64> = None;
    let mut to: Option<f64> = None;
    let mut format = "txt".to_owned();
    let mut stop_opts = false;
    let mut idx = 0;
    while idx < args.len() {
        let arg = &args[idx];
        if !stop_opts && arg == "--" {
            stop_opts = true;
            idx += 1;
            continue;
        }
        if !stop_opts && is_help_flag(arg) {
            return Ok(ParseOutcome::Help(MEETINGS_SHOW_HELP));
        }
        if !stop_opts
            && let Some(val) = take_option(args, &mut idx, "--speaker", MEETINGS_SHOW_USAGE, "skryb meetings show")?
        {
            speaker = Some(val);
        } else if !stop_opts
            && let Some(val) = take_option(args, &mut idx, "--from", MEETINGS_SHOW_USAGE, "skryb meetings show")?
        {
            from = Some(parse_float(&val, "--from", MEETINGS_SHOW_USAGE, "skryb meetings show")?);
        } else if !stop_opts
            && let Some(val) = take_option(args, &mut idx, "--to", MEETINGS_SHOW_USAGE, "skryb meetings show")?
        {
            to = Some(parse_float(&val, "--to", MEETINGS_SHOW_USAGE, "skryb meetings show")?);
        } else if !stop_opts
            && let Some(val) = take_option(args, &mut idx, "--format", MEETINGS_SHOW_USAGE, "skryb meetings show")?
        {
            if !FORMATS.contains(&val.as_str()) {
                return Err(invalid_choice(MEETINGS_SHOW_USAGE, "skryb meetings show", "--format", &val, &FORMATS));
            }
            format = val;
        } else if !stop_opts && arg.starts_with('-') {
            return Err(usage_error(
                MEETINGS_SHOW_USAGE,
                "skryb meetings show",
                &format!("unrecognized arguments: {arg}"),
            ));
        } else if id.is_none() {
            id = Some(arg.clone());
            idx += 1;
        } else {
            return Err(usage_error(
                MEETINGS_SHOW_USAGE,
                "skryb meetings show",
                &format!("unrecognized arguments: {arg}"),
            ));
        }
    }
    let Some(id) = id else {
        return Err(usage_error(
            MEETINGS_SHOW_USAGE,
            "skryb meetings show",
            "the following arguments are required: id",
        ));
    };
    Ok(ParseOutcome::Command(Command::MeetingsShow(ShowOptions { id, speaker, from, to, format })))
}

fn parse_mcp(args: &[String]) -> Result<ParseOutcome<Command>, String> {
    if let Some(arg) = args.first() {
        if is_help_flag(arg) {
            return Ok(ParseOutcome::Help(MCP_HELP));
        }
        return Err(usage_error(MCP_USAGE, "skryb mcp", &format!("unrecognized arguments: {arg}")));
    }
    Ok(ParseOutcome::Command(Command::Mcp))
}

fn parse_transcribe(args: &[String]) -> Result<ParseOutcome<Command>, String> {
    let mut file: Option<String> = None;
    let mut lang: Option<String> = None;
    let mut format = "txt".to_owned();
    let mut output: Option<PathBuf> = None;
    let mut stop_opts = false;
    let mut idx = 0;
    while idx < args.len() {
        let arg = &args[idx];
        if !stop_opts && arg == "--" {
            stop_opts = true;
            idx += 1;
            continue;
        }
        if !stop_opts && is_help_flag(arg) {
            return Ok(ParseOutcome::Help(TRANSCRIBE_HELP));
        }
        if !stop_opts && let Some(val) = take_option(args, &mut idx, "--lang", TRANSCRIBE_USAGE, "skryb transcribe")? {
            if !FILE_LANGUAGES.contains(&val.as_str()) {
                return Err(invalid_choice(TRANSCRIBE_USAGE, "skryb transcribe", "--lang", &val, &FILE_LANGUAGES));
            }
            lang = Some(val);
        } else if !stop_opts
            && let Some(val) = take_option(args, &mut idx, "--format", TRANSCRIBE_USAGE, "skryb transcribe")?
        {
            if !FORMATS.contains(&val.as_str()) {
                return Err(invalid_choice(TRANSCRIBE_USAGE, "skryb transcribe", "--format", &val, &FORMATS));
            }
            format = val;
        } else if !stop_opts
            && let Some(val) = take_option(args, &mut idx, "--output", TRANSCRIBE_USAGE, "skryb transcribe")?
        {
            output = Some(PathBuf::from(val));
        } else if !stop_opts && let Some(val) = take_short_o(args, &mut idx, TRANSCRIBE_USAGE, "skryb transcribe")? {
            output = Some(PathBuf::from(val));
        } else if !stop_opts && arg.starts_with('-') {
            return Err(usage_error(TRANSCRIBE_USAGE, "skryb transcribe", &format!("unrecognized arguments: {arg}")));
        } else if file.is_none() {
            file = Some(arg.clone());
            idx += 1;
        } else {
            return Err(usage_error(TRANSCRIBE_USAGE, "skryb transcribe", &format!("unrecognized arguments: {arg}")));
        }
    }
    let Some(file) = file else {
        return Err(usage_error(TRANSCRIBE_USAGE, "skryb transcribe", "the following arguments are required: file"));
    };
    Ok(ParseOutcome::Command(Command::Transcribe(TranscribeOptions { file, lang, format, output })))
}

fn take_option(
    args: &[String],
    idx: &mut usize,
    flag: &str,
    usage: &str,
    prog: &str,
) -> Result<Option<String>, String> {
    let arg = &args[*idx];
    if arg == flag {
        let Some(val) = args.get(*idx + 1) else {
            return Err(usage_error(usage, prog, &format!("argument {flag}: expected one argument")));
        };
        *idx += 2;
        return Ok(Some(val.clone()));
    }
    if let Some(rest) = arg.strip_prefix(flag).and_then(|r| r.strip_prefix('=')) {
        *idx += 1;
        return Ok(Some(rest.to_owned()));
    }
    Ok(None)
}

fn take_short_o(args: &[String], idx: &mut usize, usage: &str, prog: &str) -> Result<Option<String>, String> {
    let arg = &args[*idx];
    if arg == "-o" {
        let Some(val) = args.get(*idx + 1) else {
            return Err(usage_error(usage, prog, "argument -o/--output: expected one argument"));
        };
        *idx += 2;
        return Ok(Some(val.clone()));
    }
    if let Some(rest) = arg.strip_prefix("-o")
        && !rest.is_empty()
    {
        *idx += 1;
        return Ok(Some(rest.strip_prefix('=').unwrap_or(rest).to_owned()));
    }
    Ok(None)
}

fn parse_int(raw: &str, flag: &str, usage: &str, prog: &str) -> Result<i64, String> {
    raw.parse::<i64>().map_err(|_| usage_error(usage, prog, &format!("argument {flag}: invalid int value: '{raw}'")))
}

fn parse_float(raw: &str, flag: &str, usage: &str, prog: &str) -> Result<f64, String> {
    raw.parse::<f64>()
        .ok()
        .filter(|v| v.is_finite())
        .ok_or_else(|| usage_error(usage, prog, &format!("argument {flag}: invalid float value: '{raw}'")))
}
