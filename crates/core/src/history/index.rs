//! What the session logs hold, each read again only once it has changed, and remembered on disk between starts.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::io;
use std::panic::resume_unwind;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use serde_json::{Map, Value, json};
use windows::Win32::Storage::FileSystem::{GetFileAttributesExW, GetFileExInfoStandard, WIN32_FILE_ATTRIBUTE_DATA};
use windows::core::HSTRING;

use super::Entries;
use super::entries::{self, Entry, is_session_name};
use crate::unpoisoned;

const VERSION: i64 = 1;
/// 1970 in the hundreds of nanoseconds since 1601 that Windows counts file times in.
const FILETIME_OF_1970: i64 = 116_444_736_000_000_000;
/// From so many logs on it pays to look at them on several threads.
const LOGS_PER_THREAD: usize = 50;
const MOST_THREADS: usize = 6;

pub(super) struct Index {
    root: PathBuf,
    cache: Option<Arc<Cache>>,
    known: Mutex<Known>,
}

struct Cache {
    path: PathBuf,
    writing: Mutex<()>,
}

#[derive(Default)]
struct Known {
    cache_was_read: bool,
    sessions: HashMap<Arc<str>, Session>,
    /// All of them together, as long as nothing has changed.
    together: Option<Entries>,
}

#[derive(Clone)]
struct Session {
    log: LogState,
    entries: Vec<Arc<Entry>>,
}

/// A log that still has this time, in nanoseconds since 1970, and size hasn't changed.
#[derive(Clone, Copy, PartialEq, Eq)]
struct LogState {
    modified: i64,
    size: u64,
}

impl Index {
    pub fn new(root: PathBuf, cache: PathBuf) -> Self {
        let cache = Some(Arc::new(Cache { path: cache, writing: Mutex::default() }));
        Self { root, cache, known: Mutex::default() }
    }

    pub fn read_only(root: PathBuf) -> Self {
        Self { root, cache: None, known: Mutex::default() }
    }

    pub fn warm_up(&self) {
        self.read_cache(&mut unpoisoned(&self.known));
    }

    pub fn forget_session(&self, name: &str) {
        let mut known = unpoisoned(&self.known);
        known.sessions.remove(name);
        known.together = None;
    }

    pub fn clear(&self) {
        *unpoisoned(&self.known) = Known { cache_was_read: true, ..Known::default() };
        if let Some(cache) = &self.cache {
            let _writing = unpoisoned(&cache.writing);
            let _ = fs::remove_file(&cache.path);
        }
    }

    /// Every entry there is now, newest first. The same list as before while nothing has changed.
    pub fn entries(&self) -> Entries {
        let mut known = unpoisoned(&self.known);
        self.read_cache(&mut known);
        let Ok(names) = session_names(&self.root) else { return Entries::default() };
        let newest = names.iter().max().cloned();
        let mut is_changed = false;
        // The newest log grows with every dictation. It is quickly read, so the cache isn't written for it alone.
        let mut is_cache_old = false;
        let mut unsettled = Vec::new();
        for (name, log) in log_states(&self.root, &names) {
            if log.is_some() && known.sessions.get(name).map(|session| session.log) == log {
                continue;
            }
            let was_known = known.sessions.remove(name).is_some();
            let mut is_kept = false;
            if let Some(log) = log {
                let read = entries::of_session(&self.root, name);
                let entries = read.entries.into_iter().map(Arc::new).collect();
                if read.is_whole {
                    known.sessions.insert(Arc::clone(name), Session { log, entries });
                    is_kept = true;
                } else {
                    unsettled.push(entries);
                }
            }
            if was_known || is_kept {
                is_changed = true;
                is_cache_old |= Some(name) != newest.as_ref();
            }
        }
        let before = known.sessions.len();
        known.sessions.retain(|name, _| names.contains(name));
        if known.sessions.len() < before {
            is_changed = true;
            is_cache_old = true;
        }
        if is_cache_old {
            self.save_cache(&known.sessions);
        }
        if let Some(together) = &known.together
            && !is_changed
            && unsettled.is_empty()
        {
            return Arc::clone(together);
        }
        let settled = known.sessions.values().flat_map(|session| &session.entries).cloned();
        let mut all: Vec<Arc<Entry>> =
            settled.chain(unsettled.iter().flat_map(|entries: &Vec<_>| entries).cloned()).collect();
        all.sort_unstable_by(|one, other| one.newest_first(other));
        let all = Arc::new(all);
        known.together = unsettled.is_empty().then(|| Arc::clone(&all));
        all
    }

    fn read_cache(&self, known: &mut Known) {
        if !std::mem::replace(&mut known.cache_was_read, true)
            && let Some(cache) = &self.cache
        {
            known.sessions = read_cache(&cache.path, &self.root).unwrap_or_default();
        }
    }

    fn save_cache(&self, sessions: &HashMap<Arc<str>, Session>) {
        let Some(cache) = &self.cache else {
            return;
        };
        let (cache, root, sessions) = (Arc::clone(cache), self.root.clone(), sessions.clone());
        let save = move || {
            let _writing = unpoisoned(&cache.writing);
            if let Err(error) = write_cache(&cache.path, &root, &sessions) {
                log::debug!("The history index isn't saved: {error}");
            }
        };
        let _ = std::thread::Builder::new().name("history-index-save".into()).spawn(save);
    }
}

fn session_names(root: &Path) -> io::Result<HashSet<Arc<str>>> {
    let names = fs::read_dir(root)?.flatten().map(|folder| folder.file_name());
    Ok(names.filter_map(|name| name.to_str().filter(|name| is_session_name(name)).map(Arc::from)).collect())
}

fn log_states<'a>(root: &Path, names: &'a HashSet<Arc<str>>) -> Vec<(&'a Arc<str>, Option<LogState>)> {
    let names: Vec<&Arc<str>> = names.iter().collect();
    let look = |names: &[&'a Arc<str>]| names.iter().map(|&name| (name, log_state(root, name))).collect::<Vec<_>>();
    let threads = (names.len() / LOGS_PER_THREAD).clamp(1, MOST_THREADS);
    let (own, others) = names.split_at(names.len() / threads);
    std::thread::scope(|scope| {
        let others: Vec<_> = others.chunks(own.len().max(1)).map(|names| scope.spawn(move || look(names))).collect();
        let mut states = look(own);
        states.extend(others.into_iter().flat_map(|other| other.join().unwrap_or_else(|panic| resume_unwind(panic))));
        states
    })
}

/// Without opening the file, which takes several times as long.
fn log_state(root: &Path, name: &str) -> Option<LogState> {
    let path = HSTRING::from(root.join(name).join("session.jsonl").as_path());
    let mut log = WIN32_FILE_ATTRIBUTE_DATA::default();
    // SAFETY: the path and the structure Windows fills outlive the call.
    unsafe { GetFileAttributesExW(&path, GetFileExInfoStandard, (&raw mut log).cast()) }.ok()?;
    let whole = |high: u32, low: u32| u64::from(high) << 32 | u64::from(low);
    let written = i64::try_from(whole(log.ftLastWriteTime.dwHighDateTime, log.ftLastWriteTime.dwLowDateTime)).ok()?;
    let modified = written.checked_sub(FILETIME_OF_1970)?.checked_mul(100)?;
    Some(LogState { modified, size: whole(log.nFileSizeHigh, log.nFileSizeLow) })
}

fn read_cache(path: &Path, root: &Path) -> Option<HashMap<Arc<str>, Session>> {
    let mut saved: Map<String, Value> = serde_json::from_slice(&fs::read(path).ok()?).ok()?;
    if saved.get("v")?.as_i64() != Some(VERSION) || saved.get("root")?.as_str() != root.to_str() {
        return None;
    }
    let Value::Object(sessions) = saved.get_mut("sessions")?.take() else { return None };
    let session = |(name, mut saved): (String, Value)| {
        let log = LogState { modified: saved.get("m")?.as_i64()?, size: saved.get("s")?.as_u64()? };
        let Value::Array(rows) = saved.get_mut("e")?.take() else { return None };
        let name: Arc<str> = is_session_name(&name).then(|| name.into())?;
        let entries: Option<_> = rows.into_iter().map(|row| Entry::from_row(&name, row).map(Arc::new)).collect();
        Some((name, Session { log, entries: entries? }))
    };
    Some(sessions.into_iter().filter_map(session).collect())
}

fn write_cache(path: &Path, root: &Path, sessions: &HashMap<Arc<str>, Session>) -> io::Result<()> {
    let session = |(name, session): (&Arc<str>, &Session)| {
        let rows: Vec<Value> = session.entries.iter().map(|entry| entry.row()).collect();
        (name.to_string(), json!({"m": session.log.modified, "s": session.log.size, "e": rows}))
    };
    let sessions: Map<String, Value> = sessions.iter().map(session).collect();
    let document = json!({"v": VERSION, "root": root.to_string_lossy(), "sessions": sessions});
    if let Some(folder) = path.parent() {
        fs::create_dir_all(folder)?;
    }
    let staged = path.with_extension(format!("{}.tmp", std::process::id()));
    fs::write(&staged, serde_json::to_vec(&document)?)?;
    fs::rename(&staged, path)
}

#[cfg(test)]
mod tests {
    use super::super::testing::{dictation, session};
    use super::*;
    use crate::files::testing::Scratch;

    fn name(number: usize) -> String {
        format!("20260920T{:02}{:02}{:02}Z-{number:08x}", number / 3600, number / 60 % 60, number % 60)
    }

    fn at(number: usize, line: usize) -> String {
        format!("2026-09-20T{:02}:{:02}:{:02}.{line:06}Z", number / 3600, number / 60 % 60, number % 60)
    }

    fn index(root: &Scratch) -> Index {
        Index::new(root.to_path_buf(), root.join("cache").join("index.json"))
    }

    /// Wait for the thread that saves the cache.
    fn saved_cache(index: &Index) -> Value {
        for _ in 0..200 {
            if let Ok(saved) = fs::read(&index.cache.as_ref().unwrap().path) {
                return serde_json::from_slice(&saved).unwrap();
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        panic!("no cache was saved");
    }

    #[test]
    fn thousands_of_dictations_are_listed_newest_first_and_only_a_changed_log_is_read_again() {
        let root = Scratch::new();
        for number in 0..60 {
            let lines: Vec<Value> =
                (0..100).map(|line| dictation(line as i64, &at(number, line), &format!("said {line}"))).collect();
            session(&root, &name(number), &lines);
        }
        let index = index(&root);
        let all = index.entries();
        assert_eq!(all.len(), 6000);
        assert!(all.windows(2).all(|pair| pair[0].at > pair[1].at));
        assert!(Arc::ptr_eq(&all, &index.entries()));
        session(&root, &name(59), &[dictation(1, &at(59, 1), "only one now")]);
        let changed = index.entries();
        assert_eq!(changed.len(), 5901);
        assert!(Arc::ptr_eq(&all[200], &changed[101]));
    }

    #[test]
    fn a_new_start_takes_what_the_last_one_remembered_unless_the_log_has_changed() {
        let root = Scratch::new();
        session(&root, &name(1), &[dictation(1, &at(1, 1), "one"), dictation(2, &at(1, 2), "two")]);
        session(&root, &name(2), &[dictation(1, &at(2, 1), "three")]);
        let first = index(&root);
        let entries = first.entries();
        let mut saved = saved_cache(&first);
        assert_eq!(*index(&root).entries(), *entries);
        saved["sessions"][name(1)]["e"][0][2] = json!("from the cache");
        saved["sessions"][name(2)]["s"] = json!(1);
        saved["sessions"][name(2)]["e"][0][2] = json!("from an old cache");
        saved["sessions"][name(3)] = json!({"m": 1, "s": 1, "e": []});
        fs::write(&first.cache.as_ref().unwrap().path, saved.to_string()).unwrap();
        let texts: Vec<String> = index(&root).entries().iter().map(|entry| entry.text.clone()).collect();
        assert_eq!(texts, ["three", "two", "from the cache"]);
    }

    #[test]
    fn a_cache_that_is_damaged_or_of_another_folder_is_not_used() {
        let root = Scratch::new();
        session(&root, &name(1), &[dictation(1, &at(1, 1), "one")]);
        for cache in ["", "{}", "[]", r#"{"v": 1, "root": "D:\\other", "sessions": {}}"#] {
            fs::create_dir_all(root.join("cache")).unwrap();
            fs::write(root.join("cache").join("index.json"), cache).unwrap();
            assert_eq!(index(&root).entries().len(), 1);
        }
    }

    #[test]
    fn a_dictation_whose_text_is_only_in_a_file_beside_the_log_is_read_each_time() {
        let root = Scratch::new();
        let mut said = dictation(1, &at(1, 1), "");
        said["is_empty"] = json!(false);
        let folder = session(&root, &name(1), &[said]);
        let index = index(&root);
        for text in ["one", "two"] {
            fs::write(folder.join("transcripts").join("0001.txt"), text).unwrap();
            assert_eq!(index.entries()[0].text, text);
        }
        fs::remove_file(folder.join("transcripts").join("0001.txt")).unwrap();
        assert!(index.entries().is_empty());
    }

    #[test]
    fn a_session_folder_that_is_gone_takes_its_dictations_with_it() {
        let (root, cache) = (Scratch::new(), Scratch::new());
        for number in 1..=2 {
            session(&root, &name(number), &[dictation(1, &at(number, 1), "one")]);
        }
        let index = Index::new(root.to_path_buf(), cache.join("index.json"));
        assert_eq!(index.entries().len(), 2);
        fs::remove_dir_all(root.join(name(1))).unwrap();
        assert_eq!(index.entries().len(), 1);
        fs::remove_dir_all(&*root).unwrap();
        assert!(index.entries().is_empty());
    }
}
