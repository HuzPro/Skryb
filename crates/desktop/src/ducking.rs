//! Lowers or mutes other apps' audio while a recording runs, then puts it back.
//!
//! Windows keeps a volume per app per playback device (an audio session), the same one its volume
//! mixer shows. One the user moves meanwhile is theirs again and stays where they put it.
//!
//! Windows also remembers an app's volume for the next time it plays. What was lowered is therefore
//! kept in a file until it is back up, and tried again now and then. So an app that closed meanwhile, a
//! playback device that was unplugged, or a Skryb that closed never leaves anything quiet for good.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender, channel};
use std::sync::{Mutex, PoisonError};
use std::thread;
use std::time::Duration;

use log::{debug, warn};
use serde_json::{Map, Value, json};
use windows::Win32::Media::Audio::{
    DEVICE_STATE_ACTIVE, IAudioSessionControl2, IAudioSessionManager2, IMMDevice, ISimpleAudioVolume, eRender,
};
use windows::Win32::System::Com::{CLSCTX_ALL, CoTaskMemFree};
use windows::core::{Interface, Result};

use crate::microphone::devices::enumerator;

/// Apps that start playing mid-recording are caught this often.
const LOOK_AGAIN: Duration = Duration::from_secs(2);
/// What couldn't be put back is tried again after `LOOK_AGAIN`, then after twice as long each time, up to this.
const LONGEST_WAIT: Duration = Duration::from_secs(60);
/// Session volumes come back as 32-bit floats, never quite what was set.
const SAME_VOLUME: f64 = 0.005;
const QUIT_WAIT: Duration = Duration::from_secs(1);

/// The share of its volume another app keeps while recording, or nothing when it is left alone.
/// `mode` and `level` are the settings `audio.duck_other_audio` and `audio.duck_level`.
pub fn share_to_keep(mode: &str, level: f64) -> Option<f64> {
    match mode {
        "mute" => Some(0.0),
        "lower" => Some(level.clamp(0.0, 1.0)),
        _ => None,
    }
}

enum Command {
    Duck(f64),
    Restore,
    Finish(Sender<()>),
}

/// Changes the volumes on a thread of its own, which exists once something has to be lowered.
pub struct Ducking {
    notes: PathBuf,
    worker: Mutex<Option<Sender<Command>>>,
}

impl Ducking {
    /// `notes` is where lowered volumes are kept; those a crash left behind are put back now.
    pub fn new(notes: PathBuf) -> Self {
        let left_low = notes.exists();
        let ducking = Self { notes, worker: Mutex::new(None) };
        if left_low {
            ducking.send(Command::Restore);
        }
        ducking
    }

    /// One that leaves every volume alone, for tests: they run on a PC that somebody is using.
    pub fn off() -> Self {
        Self { notes: PathBuf::new(), worker: Mutex::new(Some(channel().0)) }
    }

    /// Turns every other app down to the `keep` share of its volume, and those that start playing later.
    pub fn duck(&self, keep: f64) {
        self.send(Command::Duck(keep));
    }

    pub fn restore(&self) {
        if let Some(worker) = &*self.worker.lock().unwrap_or_else(PoisonError::into_inner) {
            let _ = worker.send(Command::Restore);
        }
    }

    /// Puts every app's volume back before the process goes.
    pub fn dispose(&self) {
        let worker = self.worker.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(worker) = &*worker {
            let (done, finished) = channel();
            let _ = worker.send(Command::Restore);
            let _ = worker.send(Command::Finish(done));
            let _ = finished.recv_timeout(QUIT_WAIT);
        }
    }

    fn send(&self, command: Command) {
        let mut worker = self.worker.lock().unwrap_or_else(PoisonError::into_inner);
        if worker.is_none() {
            let (commands, received) = channel();
            let ducker = Ducker::new(self.notes.clone(), std::process::id());
            let work = move || serve(ducker, &received, core_audio_sessions, LOOK_AGAIN);
            let started = thread::Builder::new().name("audio-ducking".into()).spawn(work);
            if let Err(error) = started {
                warn!("Changing other apps' volume failed: {error}");
                return;
            }
            *worker = Some(commands);
        }
        if let Some(worker) = &*worker {
            let _ = worker.send(command);
        }
    }
}

fn serve<S: Session>(
    mut ducker: Ducker,
    commands: &Receiver<Command>,
    list: impl Fn() -> Result<Vec<S>>,
    look_again: Duration,
) {
    let mut wait = look_again;
    loop {
        let command = if ducker.keep.is_some() || !ducker.ducked.is_empty() {
            commands.recv_timeout(wait)
        } else {
            commands.recv().map_err(|_| RecvTimeoutError::Disconnected)
        };
        let is_another_try = ducker.keep.is_none() && matches!(command, Err(RecvTimeoutError::Timeout));
        wait = if is_another_try { (wait * 2).min(LONGEST_WAIT) } else { look_again };
        let changed = match command {
            Ok(Command::Duck(keep)) => {
                ducker.keep = Some(keep);
                ducker.duck_new_sessions(&list)
            }
            Err(RecvTimeoutError::Timeout) if !is_another_try => ducker.duck_new_sessions(&list),
            Ok(Command::Restore) | Err(RecvTimeoutError::Timeout) => ducker.restore(&list),
            Ok(Command::Finish(done)) => {
                let _ = done.send(());
                Ok(())
            }
            Err(RecvTimeoutError::Disconnected) => return,
        };
        if let Err(error) = changed {
            warn!("Changing other apps' volume failed: {error}");
        }
    }
}

trait Session {
    fn key(&self) -> &str;
    fn pid(&self) -> u32;
    fn volume(&self) -> Result<f64>;
    fn set_volume(&self, volume: f64) -> Result<()>;
}

/// A lowered session's volume before, and the one it was given.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Lowered {
    before: f64,
    volume: f64,
}

/// Turns sessions down and back up.
struct Ducker {
    notes: PathBuf,
    own_pid: u32,
    keep: Option<f64>,
    ducked: Vec<(String, Lowered)>,
}

impl Ducker {
    fn new(notes: PathBuf, own_pid: u32) -> Self {
        let ducked = read_notes(&notes);
        Self { notes, own_pid, keep: None, ducked }
    }

    fn duck_new_sessions<S: Session>(&mut self, list: impl FnOnce() -> Result<Vec<S>>) -> Result<()> {
        let Some(keep) = self.keep else {
            return Ok(());
        };
        let mut lowering = Vec::new();
        for session in list()? {
            let known = self.ducked.iter().any(|(key, _)| key == session.key());
            if known || session.pid() == self.own_pid {
                continue;
            }
            match session.volume() {
                Ok(volume) => {
                    // Already at the lowered volume: Windows kept it from last time.
                    let before = self.volume_before(session.key(), volume).unwrap_or(volume);
                    let volume = before * keep;
                    lowering.push((session, Lowered { before, volume }));
                }
                Err(error) => debug!("Reading an app's volume failed: {error}"),
            }
        }
        if lowering.is_empty() {
            return Ok(());
        }
        // Noted first: Skryb closing in between may leave a note too many, never an app too quiet.
        let noted = lowering.iter().map(|(session, lowered)| (session.key().to_owned(), *lowered));
        self.ducked.extend(noted);
        self.write_notes();
        for (session, lowered) in lowering {
            if let Err(error) = session.set_volume(lowered.volume) {
                debug!("Lowering an app's volume failed: {error}");
            }
        }
        Ok(())
    }

    fn restore<S: Session>(&mut self, list: impl FnOnce() -> Result<Vec<S>>) -> Result<()> {
        self.keep = None;
        if self.ducked.is_empty() {
            return Ok(());
        }
        let try_one = |session: S| {
            let tried =
                self.put_back(&session).inspect_err(|error| debug!("Restoring an app's volume failed: {error}"));
            (session, tried.is_ok())
        };
        let tried: Vec<(S, bool)> = list()?.into_iter().map(try_one).collect();
        let is_settled = |key: &str| match tried.iter().find(|(session, _)| session.key() == key) {
            Some((_, is_back)) => *is_back,
            None => tried.iter().any(|(session, is_back)| *is_back && app(session.key()) == app(key)),
        };
        let before = self.ducked.len();
        self.ducked.retain(|(key, _)| !is_settled(key));
        if self.ducked.len() != before {
            self.write_notes();
        }
        Ok(())
    }

    fn put_back(&self, session: &impl Session) -> Result<()> {
        if self.noted(session.key()).next().is_none() {
            return Ok(());
        }
        // Moved by the user while lowered: their volume now, not ours to undo.
        match self.volume_before(session.key(), session.volume()?) {
            Some(before) => session.set_volume(before),
            None => Ok(()),
        }
    }

    fn volume_before(&self, key: &str, volume: f64) -> Option<f64> {
        self.noted(key).find(|lowered| (volume - lowered.volume).abs() <= SAME_VOLUME).map(|lowered| lowered.before)
    }

    /// What is known of a session: its own entry, or else those of the same app.
    fn noted<'a>(&'a self, key: &'a str) -> impl Iterator<Item = Lowered> + 'a {
        let is_known = self.ducked.iter().any(|(other, _)| other == key);
        self.ducked
            .iter()
            .filter(move |(other, _)| if is_known { other == key } else { app(other) == app(key) })
            .map(|(_, lowered)| *lowered)
    }

    fn write_notes(&self) {
        // Only an app that closes, or a crash, needs the file.
        if let Err(error) = write_notes(&self.notes, &self.ducked) {
            warn!("Noting which apps are lowered failed: {error}");
        }
    }
}

/// The part of a session's key that stays the same when its app starts again.
fn app(key: &str) -> &str {
    match key.rsplit_once('|') {
        Some((app, _)) if !app.is_empty() => app,
        _ => key,
    }
}

fn read_notes(notes: &Path) -> Vec<(String, Lowered)> {
    let text = match fs::read_to_string(notes) {
        Ok(text) => text,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Vec::new(),
        Err(error) => {
            warn!("Reading which apps were lowered failed: {error}");
            return Vec::new();
        }
    };
    parse_notes(&text).unwrap_or_else(|| {
        warn!("The file with the apps that were lowered is damaged.");
        Vec::new()
    })
}

fn parse_notes(text: &str) -> Option<Vec<(String, Lowered)>> {
    let saved: Map<String, Value> = serde_json::from_str(text).ok()?;
    saved
        .into_iter()
        .map(|(key, volumes)| match volumes.as_array()?.as_slice() {
            [before, volume] => Some((key, Lowered { before: before.as_f64()?, volume: volume.as_f64()? })),
            _ => None,
        })
        .collect()
}

fn write_notes(notes: &Path, ducked: &[(String, Lowered)]) -> io::Result<()> {
    if ducked.is_empty() {
        return match fs::remove_file(notes) {
            Err(error) if error.kind() != io::ErrorKind::NotFound => Err(error),
            _ => Ok(()),
        };
    }
    if let Some(folder) = notes.parent() {
        fs::create_dir_all(folder)?;
    }
    let saved: Map<String, Value> =
        ducked.iter().map(|(key, lowered)| (key.clone(), json!([lowered.before, lowered.volume]))).collect();
    let staged = notes.with_extension("tmp");
    fs::write(&staged, Value::Object(saved).to_string())?;
    fs::rename(&staged, notes)
}

struct AppSession {
    key: String,
    pid: u32,
    volume: ISimpleAudioVolume,
}

impl Session for AppSession {
    fn key(&self) -> &str {
        &self.key
    }

    fn pid(&self) -> u32 {
        self.pid
    }

    fn volume(&self) -> Result<f64> {
        // SAFETY: plain COM calls, here and below.
        unsafe { self.volume.GetMasterVolume() }.map(f64::from)
    }

    fn set_volume(&self, volume: f64) -> Result<()> {
        unsafe { self.volume.SetMasterVolume(volume as f32, std::ptr::null()) }
    }
}

/// Every app's audio session on every active playback device.
fn core_audio_sessions() -> Result<Vec<AppSession>> {
    // SAFETY: plain COM calls on objects made here, and below.
    let devices = unsafe { enumerator()?.EnumAudioEndpoints(eRender, DEVICE_STATE_ACTIVE) }?;
    let count = unsafe { devices.GetCount() }?;
    Ok(on_each_device(count, |index| sessions_on(&unsafe { devices.Item(index) }?)))
}

/// What `list` finds on the devices. One that goes away while we look doesn't keep us from the others.
fn on_each_device<S>(count: u32, list: impl Fn(u32) -> Result<Vec<S>>) -> Vec<S> {
    let on_one = |index| list(index).inspect_err(|error| debug!("Reading a playback device failed: {error}"));
    (0..count).filter_map(|index| on_one(index).ok()).flatten().collect()
}

fn sessions_on(device: &IMMDevice) -> Result<Vec<AppSession>> {
    let mut sessions = Vec::new();
    // SAFETY: plain COM calls on objects made here.
    unsafe {
        let manager: IAudioSessionManager2 = device.Activate(CLSCTX_ALL, None)?;
        let listing = manager.GetSessionEnumerator()?;
        for position in 0..listing.GetCount()? {
            match listing.GetSession(position).and_then(|control| describe(&control.cast()?)) {
                Ok(session) => sessions.push(session),
                // One that ended while we looked is simply gone.
                Err(error) => debug!("Reading an audio session failed: {error}"),
            }
        }
    }
    Ok(sessions)
}

fn describe(control: &IAudioSessionControl2) -> Result<AppSession> {
    // SAFETY: Windows allocates the text, which is freed once here.
    unsafe {
        let text = control.GetSessionInstanceIdentifier()?;
        let key = String::from_utf16_lossy(text.as_wide());
        CoTaskMemFree(Some(text.0.cast()));
        Ok(AppSession { key, pid: control.GetProcessId()?, volume: control.cast()? })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::{Cell, RefCell};
    use std::collections::HashSet;
    use std::rc::Rc;
    use std::sync::atomic::{AtomicU32, Ordering};
    use windows::Win32::Foundation::E_FAIL;

    const OUR_PID: u32 = 4242;
    const PLAYER: &str = r"{0.0.0}.{speakers}|\Device\HarddiskVolume3\Player.exe%b{0}|1%b";

    #[derive(Default)]
    struct Apps {
        playing: Vec<(String, u32, f32)>,
        closed: HashSet<String>,
        crashes_after_one_change: bool,
        changes: u32,
    }

    /// Windows' volume mixer, which keeps volumes as 32-bit floats.
    #[derive(Clone, Default)]
    struct Mixer(Rc<RefCell<Apps>>);

    struct FakeSession(Mixer, String, u32);

    impl Session for FakeSession {
        fn key(&self) -> &str {
            &self.1
        }
        fn pid(&self) -> u32 {
            self.2
        }
        fn volume(&self) -> Result<f64> {
            if self.0.0.borrow().closed.contains(&self.1) {
                return Err(E_FAIL.into());
            }
            Ok(f64::from(self.0.volume(&self.1)))
        }
        fn set_volume(&self, volume: f64) -> Result<()> {
            self.volume()?;
            let mut apps = self.0.0.borrow_mut();
            apps.changes += 1;
            if apps.crashes_after_one_change && apps.changes > 1 {
                return Ok(());
            }
            for app in apps.playing.iter_mut().filter(|app| app.0 == self.1) {
                app.2 = volume as f32;
            }
            Ok(())
        }
    }

    impl Mixer {
        fn with(apps: &[(&str, u32, f32)]) -> Self {
            let mixer = Self::default();
            for &(key, pid, volume) in apps {
                mixer.play(key, pid, volume);
            }
            mixer
        }
        fn desk() -> Self {
            Self::with(&[
                ("player", 1000, 0.8),
                ("browser-tab-1", 1001, 1.0),
                ("browser-tab-2", 1001, 0.33),
                ("system-sounds", 0, 0.5),
                ("skryb-cues", OUR_PID, 1.0),
            ])
        }
        fn play(&self, key: &str, pid: u32, volume: f32) {
            self.0.borrow_mut().playing.push((key.into(), pid, volume));
        }
        fn stop(&self, key: &str) -> f32 {
            let volume = self.volume(key);
            self.0.borrow_mut().playing.retain(|app| app.0 != key);
            volume
        }
        fn user_sets(&self, key: &str, volume: f32) {
            for app in &mut self.0.borrow_mut().playing {
                if app.0 == key {
                    app.2 = volume;
                }
            }
        }
        fn volume(&self, key: &str) -> f32 {
            let apps = self.0.borrow();
            apps.playing.iter().find(|app| app.0 == key).expect("plays").2
        }
        fn volumes(&self) -> Vec<f32> {
            self.0.borrow().playing.iter().map(|app| app.2).collect()
        }
        fn list(&self) -> impl FnOnce() -> Result<Vec<FakeSession>> + '_ {
            || self.on("")
        }
        /// The sessions whose key begins with `device`.
        fn on(&self, device: &str) -> Result<Vec<FakeSession>> {
            let apps = self.0.borrow();
            let sessions = apps.playing.iter().filter(|(key, ..)| key.starts_with(device));
            Ok(sessions.map(|(key, pid, _)| FakeSession(self.clone(), key.clone(), *pid)).collect())
        }
    }

    struct Notes(PathBuf);

    impl Notes {
        fn new() -> Self {
            static NEXT: AtomicU32 = AtomicU32::new(0);
            let name = format!("skryb-ducking-{}-{}", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed));
            Self(std::env::temp_dir().join(name).join("lowered-volumes.json"))
        }
        fn ducker(&self) -> Ducker {
            Ducker::new(self.0.clone(), OUR_PID)
        }
    }

    impl Drop for Notes {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(self.0.parent().expect("a folder"));
        }
    }

    fn duck(ducker: &mut Ducker, mixer: &Mixer, keep: f64) {
        ducker.keep = Some(keep);
        ducker.duck_new_sessions(mixer.list()).expect("lists");
    }

    fn close_to(one: f32, other: f32) -> bool {
        (one - other).abs() < 1e-6
    }

    #[test]
    fn lowering_turns_every_app_but_our_own_down_and_restoring_puts_each_back_exactly() {
        let (notes, mixer) = (Notes::new(), Mixer::desk());
        let before = mixer.volumes();
        let mut ducker = notes.ducker();
        duck(&mut ducker, &mixer, 0.2);
        for (got, wanted) in mixer.volumes().into_iter().zip([0.16, 0.2, 0.066, 0.1, 1.0]) {
            assert!(close_to(got, wanted), "{got} for {wanted}");
        }
        ducker.restore(mixer.list()).expect("lists");
        assert_eq!(mixer.volumes(), before);
        assert!(!notes.0.exists());
    }

    #[test]
    fn a_volume_the_user_moved_while_lowered_is_left_where_they_put_it() {
        let (notes, mixer) = (Notes::new(), Mixer::desk());
        let mut ducker = notes.ducker();
        duck(&mut ducker, &mixer, 0.2);
        mixer.user_sets("player", 0.45);
        ducker.restore(mixer.list()).expect("lists");
        assert_eq!(mixer.volume("player"), 0.45);
        assert_eq!(mixer.volume("browser-tab-1"), 1.0);
    }

    #[test]
    fn an_app_that_starts_playing_mid_recording_is_lowered_once_and_nothing_after_it_ends() {
        let (notes, mixer) = (Notes::new(), Mixer::desk());
        let mut ducker = notes.ducker();
        duck(&mut ducker, &mixer, 0.5);
        mixer.play("call", 2000, 0.9);
        for _ in 0..5 {
            ducker.duck_new_sessions(mixer.list()).expect("lists");
        }
        assert!(close_to(mixer.volume("call"), 0.45));
        assert!(close_to(mixer.volume("player"), 0.4));
        ducker.restore(mixer.list()).expect("lists");
        assert_eq!(mixer.volume("call"), 0.9);
        mixer.play("late", 3000, 0.7);
        ducker.duck_new_sessions(mixer.list()).expect("lists");
        assert_eq!(mixer.volume("late"), 0.7);
    }

    #[test]
    fn an_app_that_closed_meanwhile_does_not_stop_the_rest_coming_back() {
        let (notes, mixer) = (Notes::new(), Mixer::desk());
        let mut ducker = notes.ducker();
        duck(&mut ducker, &mixer, 0.2);
        mixer.0.borrow_mut().closed.insert("browser-tab-1".into());
        ducker.restore(mixer.list()).expect("lists");
        assert_eq!(mixer.volume("player"), 0.8);
        assert_eq!(mixer.volume("system-sounds"), 0.5);
        let left: Vec<_> = read_notes(&notes.0).into_iter().map(|(key, _)| key).collect();
        assert_eq!(left, ["browser-tab-1"]);
    }

    /// What the thread of [`Ducking`] does with `given`, until `look` has seen enough or 5 s are over. `look` is told how
    /// many looks at the devices came before, and says which of the two fail now. `None` is enough.
    fn serve_until(
        notes: &Notes,
        given: Vec<Command>,
        mixer: &Mixer,
        look: impl Fn(u32) -> Option<[bool; 2]>,
    ) -> Duration {
        let (commands, received) = channel();
        let (enough, told) = channel::<()>();
        for command in given {
            commands.send(command).unwrap();
        }
        thread::spawn(move || {
            let _ = told.recv_timeout(Duration::from_secs(5));
            drop(commands);
        });
        let (began, looks) = (std::time::Instant::now(), Cell::new(0));
        let list = || {
            let fails = look(looks.replace(looks.get() + 1)).unwrap_or_else(|| {
                let _ = enough.send(());
                [false; 2]
            });
            let on = |device: u32| {
                if fails[device as usize] { Err(E_FAIL.into()) } else { mixer.on(DEVICES[device as usize]) }
            };
            Ok(on_each_device(2, on))
        };
        serve(notes.ducker(), &received, list, Duration::from_millis(1));
        began.elapsed()
    }

    const DEVICES: [&str; 2] = ["{headphones}", "{speakers}"];
    const ON_HEADPHONES: &str = r"{headphones}|\Device\Player.exe%b{0}|1%b7001";
    const ON_SPEAKERS: &str = r"{speakers}|\Device\Player.exe%b{0}|1%b7001";

    fn on_two_devices() -> Mixer {
        Mixer::with(&[(ON_HEADPHONES, 7001, 0.8), (ON_SPEAKERS, 7001, 0.6)])
    }

    #[test]
    fn a_device_that_goes_away_as_a_recording_ends_keeps_no_other_quiet_and_its_own_apps_come_back_with_it() {
        let (notes, mixer) = (Notes::new(), on_two_devices());
        let took = serve_until(&notes, vec![Command::Duck(0.5), Command::Restore], &mixer, |looks| {
            match looks {
                0 => return Some([false; 2]),
                1 => assert_eq!(mixer.volumes(), [0.4, 0.3]),
                _ => assert_eq!(mixer.volumes(), [0.4, 0.6], "the other device has to be back"),
            }
            (looks < 4).then_some([true, false])
        });
        assert_eq!(mixer.volumes(), [0.8, 0.6]);
        assert!(!notes.0.exists());
        assert!(took < Duration::from_secs(5));
    }

    #[test]
    fn a_device_that_is_back_only_after_skryb_was_closed_gets_its_volume_back_then() {
        let (notes, mixer) = (Notes::new(), on_two_devices());
        serve_until(&notes, vec![Command::Duck(0.5), Command::Restore], &mixer, |looks| {
            (looks < 2).then_some([looks == 1, false]).or_else(|| {
                mixer.0.borrow_mut().closed.insert(ON_HEADPHONES.into());
                None
            })
        });
        assert_eq!(mixer.volumes(), [0.4, 0.6]);
        assert!(notes.0.exists());
        mixer.0.borrow_mut().closed.clear();
        serve_until(&notes, vec![Command::Restore], &mixer, |_| None);
        assert_eq!(mixer.volumes(), [0.8, 0.6]);
        assert!(!notes.0.exists());
    }

    #[test]
    fn a_volume_the_user_moved_before_it_could_be_put_back_is_theirs() {
        for moved_to in [0.1, 0.5, 1.0] {
            let (notes, mixer) = (Notes::new(), on_two_devices());
            serve_until(&notes, vec![Command::Duck(0.5), Command::Restore], &mixer, |looks| {
                if looks == 3 {
                    mixer.user_sets(ON_HEADPHONES, moved_to);
                }
                (looks < 3).then_some([looks > 0, false])
            });
            assert_eq!(mixer.volumes(), [moved_to, 0.6]);
            assert!(!notes.0.exists());
        }
    }

    #[test]
    fn hundreds_of_sessions_come_back_as_they_were() {
        let (notes, mixer) = (Notes::new(), Mixer::default());
        for index in 0..600u16 {
            let volume = f32::from(index % 101) / 100.0;
            mixer.play(&format!("app-{index}"), 3000 + u32::from(index % 50), volume);
        }
        let before = mixer.volumes();
        let mut ducker = notes.ducker();
        duck(&mut ducker, &mixer, 0.2);
        ducker.restore(mixer.list()).expect("lists");
        assert_eq!(mixer.volumes(), before);
    }

    #[test]
    fn after_a_crash_even_halfway_every_app_is_back_at_its_volume_when_skryb_starts() {
        for halfway in [false, true] {
            let (notes, mixer) = (Notes::new(), Mixer::with(&[]));
            mixer.play(&format!("{PLAYER}7001"), 7001, 0.8);
            mixer.play("Müller Player", 7002, 1.0);
            let before = mixer.volumes();
            mixer.0.borrow_mut().crashes_after_one_change = halfway;
            duck(&mut notes.ducker(), &mixer, 0.2);
            assert_ne!(mixer.volumes(), before);
            mixer.0.borrow_mut().crashes_after_one_change = false;
            notes.ducker().restore(mixer.list()).expect("lists");
            assert_eq!(mixer.volumes(), before);
            assert!(!notes.0.exists());
        }
    }

    #[test]
    fn an_app_closed_while_lowered_gets_its_volume_back_the_next_time_it_plays() {
        let (notes, mixer) = (Notes::new(), Mixer::with(&[]));
        mixer.play(&format!("{PLAYER}7001"), 7001, 0.8);
        mixer.play("Müller Player", 7002, 1.0);
        let mut ducker = notes.ducker();
        duck(&mut ducker, &mixer, 0.2);
        let quiet = mixer.stop(&format!("{PLAYER}7001"));
        ducker.restore(mixer.list()).expect("lists");
        assert!(notes.0.exists());

        mixer.play(&format!("{PLAYER}9120"), 9120, quiet);
        notes.ducker().restore(mixer.list()).expect("lists");
        assert_eq!(mixer.volume(&format!("{PLAYER}9120")), 0.8);
        assert!(!notes.0.exists());
    }

    #[test]
    fn an_app_restarted_during_a_recording_is_neither_lowered_twice_nor_left_low() {
        for keep in [0.0, 0.2] {
            let (notes, mixer) = (Notes::new(), Mixer::with(&[]));
            let (old, new) = (format!("{PLAYER}7001"), format!("{PLAYER}7443"));
            mixer.play(&old, 7001, 0.8);
            let mut ducker = notes.ducker();
            duck(&mut ducker, &mixer, keep);
            let quiet = mixer.stop(&old);
            mixer.play(&new, 7443, quiet);
            ducker.duck_new_sessions(mixer.list()).expect("lists");
            assert!(close_to(mixer.volume(&new), 0.8 * keep as f32));
            ducker.restore(mixer.list()).expect("lists");
            assert_eq!(mixer.volume(&new), 0.8);
            assert!(!notes.0.exists());
        }
    }

    #[test]
    fn a_second_window_of_an_app_keeps_its_own_volume() {
        let (notes, mixer) = (Notes::new(), Mixer::with(&[]));
        let (first, second) = (format!("{PLAYER}7001"), format!("{PLAYER}7005"));
        mixer.play(&first, 7001, 0.8);
        mixer.play(&second, 7005, 0.16);
        let mut ducker = notes.ducker();
        duck(&mut ducker, &mixer, 0.2);
        ducker.restore(mixer.list()).expect("lists");
        assert_eq!((mixer.volume(&first), mixer.volume(&second)), (0.8, 0.16));
    }

    #[test]
    fn a_damaged_file_is_ignored_and_one_from_the_python_app_is_read() {
        for text in ["", "{", "[]", r#"{"player": 3}"#, r#"{"player": ["a", "b"]}"#, "null"] {
            assert_eq!(parse_notes(text), None, "{text}");
        }
        let saved = r#"{"M\u00fcller Player": [1.0, 0.2], "x|1": [0.800000011920929, 0.16000000238418582]}"#;
        let read = parse_notes(saved).expect("readable");
        assert_eq!(read[0].0, "Müller Player");
        assert_eq!(read[1].1.before, 0.800000011920929);
    }

    #[test]
    fn the_settings_say_how_much_of_its_volume_an_app_keeps() {
        assert_eq!(share_to_keep("off", 0.2), None);
        assert_eq!(share_to_keep("mute", 0.2), Some(0.0));
        assert_eq!(share_to_keep("lower", 0.2), Some(0.2));
        assert_eq!(share_to_keep("lower", 7.0), Some(1.0));
    }
}
