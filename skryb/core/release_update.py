"""Offer the newest Skryb release from GitHub and install it when asked.

Only a copy Skryb-Setup installed updates this way; a copy running from a
git checkout keeps updating through git (``self_update``). The installer is
downloaded in the background and checked against the SHA-256 GitHub records
for it before it is offered. Installing runs it silently: it unpacks the new
version beside this one, which goes on working, and writes how far it has got
to ``install-progress.json`` for the Settings window to show. Once it is ready
this copy closes, and setup starts the new version, or this one again when it
had to stop. The window hands its place over to the next one through
``window.json``.
"""

import contextlib
import hashlib
import json
import logging
import re
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Protocol

from skryb.core.installed_versions import did_not_come_up
from skryb.downloads.chunked_file_downloader import FileDownloadPlan
from skryb.downloads.failure import in_words

_logger = logging.getLogger(__name__)

# Not the API: its 60 anonymous requests an hour are shared with everything on the
# connection. Each release publishes this file (release/latest_manifest.py) instead.
LATEST_RELEASE_URL = "https://github.com/HuzPro/Skryb/releases/latest/download/latest.json"
# Seconds to connect, then for each read. The file is a kilobyte, and "Restart and update" waits on it.
_FETCH_TIMEOUT = (5, 10)
FIRST_CHECK_SECONDS = 15.0
CHECK_EVERY_SECONDS = 3600.0
# The installer is about 50 MB; anything far bigger is not one of ours.
_MAX_INSTALLER_BYTES = 500 * 1024 * 1024
_IDLE_POLL_SECONDS = 0.05
_SETUP_POLL_SECONDS = 0.05
# Setup's log of one update is about 1.5 MB, and nobody reads one from three updates ago.
_LOGS_KEPT = 3
_PENDING_FILE = "pending.json"
PROGRESS_FILE = "install-progress.json"
WINDOW_FILE = "window.json"
# Older than this, a saved window is from an update that never finished, not one to reopen.
_RESTORE_WITHIN_SECONDS = 600.0
# [0-9], not \d: \d also matches digits such as Arabic-Indic ones.
_VERSION = re.compile(r"^v?([0-9]+)\.([0-9]+)\.([0-9]+)$")
_DETACHED_PROCESS = 0x00000008
_CREATE_NEW_PROCESS_GROUP = 0x00000200
_CREATE_BREAKAWAY_FROM_JOB = 0x01000000


@dataclass(frozen=True)
class Release:
    version: str
    installer_name: str
    url: str
    size: int
    sha256: str


@dataclass(frozen=True)
class UpdateStatus:
    """What the tray and Settings show. ``state`` is one of
    off, idle, checking, up_to_date, downloading, ready, installing, updated, failed."""

    state: str = "idle"
    version: str = ""
    bytes_done: int = 0
    bytes_total: int = 0
    error: str = ""


class InstallerDownloader(Protocol):
    def download(
        self,
        plan: FileDownloadPlan,
        on_progress: Callable[[int], None],
        cancel_event: threading.Event,
        pause_event: threading.Event,
    ) -> None: ...


class RunningSetup(Protocol):
    def poll(self) -> int | None: ...


def parse_version(text: str) -> tuple[int, int, int] | None:
    match = _VERSION.match(text.strip())
    if match is None:
        return None
    major, minor, patch = (int(part) for part in match.groups())
    return major, minor, patch


def is_newer(candidate: str, running: str) -> bool:
    """Whether *candidate* is a later release; a version either can't parse never is."""
    new, old = parse_version(candidate), parse_version(running)
    return new is not None and old is not None and new > old


def release_from_github(document: object) -> Release | None:
    """The installer a ``releases/latest`` answer offers, or None when it offers none we trust."""
    if not isinstance(document, dict):
        return None
    tag = document.get("tag_name")
    if not isinstance(tag, str) or parse_version(tag) is None:
        return None
    version = tag.strip().removeprefix("v")
    name = f"Skryb-Setup-{version}.exe"
    for asset in document.get("assets") or []:
        if isinstance(asset, dict) and asset.get("name") == name:
            return _trusted_asset(version, name, asset)
    return None


def _trusted_asset(version: str, name: str, asset: dict[str, object]) -> Release | None:
    digest, size, url = asset.get("digest"), asset.get("size"), asset.get("browser_download_url")
    if not (isinstance(digest, str) and digest.startswith("sha256:")):
        return None
    if isinstance(size, bool) or not isinstance(size, int) or not 0 < size <= _MAX_INSTALLER_BYTES:
        return None
    if not (isinstance(url, str) and url.startswith("https://github.com/")):
        return None
    sha256 = digest.removeprefix("sha256:").lower()
    if not re.fullmatch(r"[0-9a-f]{64}", sha256):
        return None
    return Release(version=version, installer_name=name, url=url, size=size, sha256=sha256)


def is_installed_copy(prefix: Path = Path(sys.prefix)) -> bool:
    """Whether Skryb-Setup installed this copy: its uninstaller sits beside the bundled Python."""
    return (prefix.parent / "unins000.exe").is_file()


def sha256_of(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


_SESSION_LOCK = threading.Lock()
_SESSION: Any = None


def _latest_release_session() -> Any:
    global _SESSION
    with _SESSION_LOCK:
        if _SESSION is None:
            import requests

            _SESSION = requests.Session()
        return _SESSION


def fetch_latest_release(running_version: str) -> object:
    response = _latest_release_session().get(
        LATEST_RELEASE_URL,
        headers={"User-Agent": f"skryb/{running_version}"},
        timeout=_FETCH_TIMEOUT,
    )
    response.raise_for_status()
    return response.json()


def run_installer(installer: Path, log: Path, progress: Path) -> RunningSetup:
    """Start the installer on its own, so it outlives this process and can start the next one."""
    import os

    # No setup window or message box: the Settings window shows the progress.
    # Setup waits for this process, however long, and closes nothing before.
    command = [
        str(installer), "/VERYSILENT", "/SUPPRESSMSGBOXES", "/NORESTART", "/FORCECLOSEAPPLICATIONS", "/KEEPSRUNNING",
        f"/WAITPID={os.getpid()}", f"/LOG={log}", f"/PROGRESSFILE={progress}",
    ]
    flags = _DETACHED_PROCESS | _CREATE_NEW_PROCESS_GROUP
    try:
        return subprocess.Popen(command, creationflags=flags | _CREATE_BREAKAWAY_FROM_JOB, close_fds=True)
    except PermissionError:
        # A job that forbids breaking away refuses the flag; the installer
        # still runs, it only shares the job.
        return subprocess.Popen(command, creationflags=flags, close_fds=True)


class ReleaseUpdater:
    """Checks GitHub every hour, downloads a newer installer, and installs the newest when asked.

    ``on_change`` hears every status change; ``offer`` is told once per
    version that an update is ready. Checks and downloads run on the
    updater's own thread; ``install`` may be called from any thread, looks
    for a release newer than the one downloaded first, and has setup unpack
    it. Then it waits for a dictation to finish before ``close_window`` and
    ``quit`` close the app. A downloaded installer is replaced only by a
    newer one that has downloaded and matched its SHA-256.
    """

    def __init__(
        self,
        *,
        running_version: str,
        updates_dir: Path,
        enabled: Callable[[], bool],
        fetch_latest: Callable[[], object],
        downloader: InstallerDownloader,
        is_busy: Callable[[], bool],
        close_window: Callable[[], None],
        quit: Callable[[], None],
        start_installer: Callable[[Path, Path, Path], RunningSetup] = run_installer,
        on_change: Callable[[UpdateStatus], None] = lambda _status: None,
        offer: Callable[[str], None] = lambda _version: None,
        came_back_from: Callable[[], str] = did_not_come_up,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._running_version = running_version
        self._updates_dir = updates_dir
        self._enabled = enabled
        self._fetch_latest = fetch_latest
        self._downloader = downloader
        self._is_busy = is_busy
        self._close_window = close_window
        self._quit = quit
        self._start_installer = start_installer
        self._on_change = on_change
        self._offer = offer
        self._came_back_from = came_back_from
        self._sleep = sleep
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._stopped = threading.Event()
        self._manual = False
        self._status = UpdateStatus()
        self._ready: Release | None = None
        self._offered = ""
        self._installing = False
        # Held while checking, downloading or installing: one of them at a time.
        self._working = threading.Lock()
        self._thread: threading.Thread | None = None

    @property
    def updates_dir(self) -> Path:
        return self._updates_dir

    def status(self) -> UpdateStatus:
        with self._lock:
            return self._status

    def offered_version(self) -> str:
        """The version waiting to be installed, or "" when there is none."""
        with self._lock:
            return self._ready.version if self._ready is not None else ""

    def is_installing(self) -> bool:
        """From the click on, so while GitHub is asked for a newer one too, which its state calls checking."""
        with self._lock:
            return self._installing

    def window_to_restore(self) -> bool:
        """Whether the last version's Settings window handed its place over to this one.

        A saved window too old to be from an update that just finished is
        thrown away instead.
        """
        saved = self._updates_dir / WINDOW_FILE
        try:
            age = time.time() - saved.stat().st_mtime
        except OSError:
            return False
        if 0 <= age <= _RESTORE_WITHIN_SECONDS:
            return True
        saved.unlink(missing_ok=True)
        return False

    def start(self, first_check_after: float = FIRST_CHECK_SECONDS) -> None:
        self._report_unfinished_update()
        (self._updates_dir / PROGRESS_FILE).unlink(missing_ok=True)
        self._delete_old_logs()
        self._thread = threading.Thread(
            target=self._run, args=(first_check_after,), name="release-updater", daemon=True,
        )
        self._thread.start()

    def check_now(self) -> None:
        """Check at once, even with automatic checks turned off."""
        with self._lock:
            self._manual = True
        self._wake.set()

    def dispose(self) -> None:
        self._stopped.set()
        self._wake.set()

    def install(self) -> None:
        """Install the newest release, and close Skryb for it once no dictation is under way.

        A release newer than the one downloaded is fetched first; when that
        fails, the one downloaded is installed. Ignored while an install is
        under way or with nothing downloaded.
        """
        with self._lock:
            ready = self._ready
            if ready is None or self._installing:
                return
            self._installing = True
        threading.Thread(target=self._install_newest, args=(ready,), name="release-install", daemon=True).start()

    # -- checking --------------------------------------------------------------------------

    def _run(self, first_check_after: float) -> None:
        self._wake.wait(first_check_after)
        while not self._stopped.is_set():
            # Cleared before the flag is read, so a click in between still wakes the next pass.
            self._wake.clear()
            with self._lock:
                manual, self._manual = self._manual, False
            if manual or self._enabled():
                self.check_once()
            elif self.status().state not in ("ready", "installing"):
                self._set(self._unless_the_last_one_did_not_come_up(UpdateStatus(state="off")))
            self._wake.wait(CHECK_EVERY_SECONDS)

    def check_once(self) -> None:
        """Look for a newer release; ignored while a check, a download or an install is under way."""
        if self.status().state == "installing" or not self._working.acquire(blocking=False):
            return
        try:
            self._show_outcome(self._fetch_newest())
        finally:
            self._working.release()

    def _fetch_newest(self) -> str:
        """Make the newest release the ready one; returns what went wrong, or "".

        Only a release newer than this copy and than the ready one is
        downloaded, so a failure leaves the ready one ready.
        """
        self._set(replace(self.status(), state="checking", error=""))
        try:
            release = self._newer_release()
        except Exception as exc:  # noqa: BLE001 - any failure is reported, never raised
            return _failure("Couldn't check for updates", exc)
        return "" if release is None else self._fetch(release)

    def _newer_release(self) -> Release | None:
        """Newer than what is here, and than one that has been here and didn't come up: that one would not the next time either."""
        release = release_from_github(self._fetch_latest())
        known = (self._running_version, self.offered_version(), self._came_back_from())
        if release is None or not all(is_newer(release.version, version) for version in known if version):
            return None
        return release

    def _fetch(self, release: Release) -> str:
        try:
            self._download(release)
        except Exception as exc:  # noqa: BLE001
            return _failure(f"Couldn't download Skryb {release.version}", exc)
        else:
            with self._lock:
                self._ready = release
            return ""

    def _show_outcome(self, error: str) -> None:
        with self._lock:
            ready = self._ready
            first_offer = ready is not None and self._offered != ready.version
            if ready is not None:
                self._offered = ready.version
        if ready is not None:
            self._set(UpdateStatus(state="ready", version=ready.version, error=error))
        elif error:
            self._set(UpdateStatus(state="failed", error=error))
        else:
            self._set(self._unless_the_last_one_did_not_come_up(UpdateStatus(state="up_to_date")))
        if ready is not None and first_offer:
            self._offer(ready.version)

    # -- downloading -----------------------------------------------------------------------

    def _download(self, release: Release) -> None:
        """Fetch *release*'s installer and check it; the ready one is deleted only once it matches."""
        target = self._updates_dir / release.installer_name
        with self._lock:
            ready = self._ready
        self._remove_other_installers(target, *([self._updates_dir / ready.installer_name] if ready else []))
        if not (target.is_file() and sha256_of(target) == release.sha256):
            self._download_afresh(release, target)
        self._remove_other_installers(target)

    def _download_afresh(self, release: Release, target: Path) -> None:
        target.unlink(missing_ok=True)
        self._set(UpdateStatus(state="downloading", version=release.version, bytes_total=release.size))
        progress = threading.Lock()
        done = 0
        shown_percent = 0

        # Chunks arrive on several threads; only a new whole percent is shown.
        def advance(delta: int) -> None:
            nonlocal done, shown_percent
            with progress:
                done = min(done + delta, release.size)
                percent = done * 100 // release.size
                if percent == shown_percent:
                    return
                shown_percent = percent
                status = UpdateStatus(
                    state="downloading", version=release.version,
                    bytes_done=done, bytes_total=release.size,
                )
                self._set(status)  # still in turn, or 99% can be shown after 100%

        plan = FileDownloadPlan(url=release.url, target=target, expected_size=release.size)
        self._downloader.download(plan, advance, self._stopped, threading.Event())
        if sha256_of(target) != release.sha256:
            target.unlink(missing_ok=True)
            raise ValueError("The download doesn't match the file GitHub published. Try again later.")

    def _remove_other_installers(self, *keep: Path) -> None:
        """Deletes every installer but *keep* and their partial downloads."""
        self._updates_dir.mkdir(parents=True, exist_ok=True)
        for old in self._updates_dir.glob("Skryb-Setup-*.exe*"):
            if not any(old.name.startswith(kept.name) for kept in keep):
                old.unlink(missing_ok=True)

    # -- installing ------------------------------------------------------------------------

    def _install_newest(self, ready: Release) -> None:
        with self._working:
            error = self._fetch_newest()
            with self._lock:
                newest = self._ready or ready
            if error:
                error = f"{error} Installing Skryb {newest.version} instead, which was already downloaded."
                _logger.warning(error)
            self._install_when_idle(newest, error)

    def _install_when_idle(self, release: Release, error: str = "") -> None:
        self._set(UpdateStatus(state="installing", version=release.version, error=error))
        self._wait_until_idle()  # unpacking takes from a dictation's time
        installer = self._updates_dir / release.installer_name
        if not installer.is_file() or sha256_of(installer) != release.sha256:
            with self._lock:
                self._ready = None
                self._installing = False
            self._set(UpdateStatus(
                state="failed", version=release.version,
                error="The downloaded update has been changed on this PC, so Skryb didn't run it. Check for updates to download it again.",
            ))
            return
        _logger.info("Installing Skryb %s.", release.version)
        log = self._updates_dir / f"install-{release.version}.log"
        try:
            self._remember_pending(release.version, log)
            setup = self._start_installer(installer, log, self._updates_dir / PROGRESS_FILE)
        except OSError as exc:
            self._give_up(UpdateStatus(state="failed", error=_failure("Couldn't start the installer", exc)))
            return
        if not (self._unpacks(setup) and self._makes_room(setup, release.version)):
            self._give_up(UpdateStatus(state="failed", version=release.version, error=self._why_it_stopped(release.version, str(log))))

    def _wait_until_idle(self) -> None:
        while self._is_busy():
            self._sleep(_IDLE_POLL_SECONDS)

    def _remember_pending(self, version: str, log: Path) -> None:
        pending = {"version": version, "log": str(log)}
        (self._updates_dir / _PENDING_FILE).write_text(json.dumps(pending), encoding="utf-8")
        self._note_step("copying", version)

    def _note_step(self, step: str, version: str) -> None:
        """For the Settings window, in the words of setup, which writes every other step. Without it the update still goes on."""
        with contextlib.suppress(OSError):
            (self._updates_dir / PROGRESS_FILE).write_text(json.dumps({"step": step, "percent": 0, "version": version}), encoding="utf-8")

    def _unpacks(self, setup: RunningSetup) -> bool:
        """Wait until the new version is there; False when setup stopped before."""
        while True:
            ended = setup.poll() is not None  # asked first: what it wrote last is there by then
            step = self._setups_note().get("step")
            if step == "ready":
                return True
            if ended or step == "failed":
                return False
            self._sleep(_SETUP_POLL_SECONDS)

    def _makes_room(self, setup: RunningSetup, version: str) -> bool:
        """Close Skryb, its window first, which needs a moment to hand over. Whoever begins to dictate in that moment goes first.

        False when setup was ended meanwhile, which can be a meeting of hours: nobody would start Skryb again.
        """
        while True:
            self._wait_until_idle()
            if setup.poll() is not None:
                return False
            self._note_step("starting", version)
            self._close_window()
            if not self._is_busy():
                self._quit()
                return True
            self._note_step("ready", version)

    def _give_up(self, status: UpdateStatus) -> None:
        self._forget_the_attempt()
        with self._lock:
            self._installing = False
        self._set(status)

    def _forget_the_attempt(self) -> None:
        for marker in (_PENDING_FILE, PROGRESS_FILE):
            with contextlib.suppress(OSError):  # not there, or a virus scanner looks at it
                (self._updates_dir / marker).unlink()

    def _report_unfinished_update(self) -> None:
        self._set(self._unless_the_last_one_did_not_come_up(self.status()))
        marker = self._updates_dir / _PENDING_FILE
        if not marker.is_file():
            return
        try:
            pending = json.loads(marker.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pending = {}
        marker.unlink(missing_ok=True)
        version = str(pending.get("version", "")) if isinstance(pending, dict) else ""
        if version and version == self._running_version:
            self._set(UpdateStatus(state="updated", version=version))
        elif version and is_newer(version, self._running_version):
            log = pending.get("log", "") if isinstance(pending, dict) else ""
            self._set(UpdateStatus(state="failed", version=version, error=self._why_it_stopped(version, log)))

    def _why_it_stopped(self, version: str, log: str) -> str:
        note = self._setups_note()
        if note.get("step") != "failed":
            note = {}
        if held := note.get("held"):
            return (
                f"Skryb {version} didn't install because another program is using {held} in Skryb's folder."
                " Close that program or restart your PC, then update again."
            )
        if room := note.get("room"):
            return f"Skryb {version} needs {room} MB of room on drive {note.get('drive')}. Make some room there, then update again."
        if note.get("another"):
            return f"Skryb {version} didn't install because another Skryb setup is running. Finish or close that one, then update again."
        if self._came_back_from() == version:
            return self._could_not_start(version)
        return f"Skryb {version} didn't finish installing. What went wrong is in {log}."

    def _could_not_start(self, version: str) -> str:
        return f"Skryb {version} couldn't start on this PC, so you have {self._running_version} again and keep it until the next version is out."

    def _unless_the_last_one_did_not_come_up(self, status: UpdateStatus) -> UpdateStatus:
        """That stays said until there is a newer one, for whoever opens Settings a day later or has run setup by hand."""
        version = self._came_back_from()
        return UpdateStatus(state="failed", version=version, error=self._could_not_start(version)) if version else status

    def _setups_note(self) -> dict[str, object]:
        """The step setup is at, as it wrote it, or nothing."""
        try:
            note = json.loads((self._updates_dir / PROGRESS_FILE).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return note if isinstance(note, dict) else {}

    def _delete_old_logs(self) -> None:
        logs = sorted(self._updates_dir.glob("install-*.log"), key=lambda log: log.stat().st_mtime, reverse=True)
        for old in logs[_LOGS_KEPT:]:
            try:
                old.unlink()
            except OSError:
                _logger.info("Left %s: another program has it open.", old.name)

    # -- status ----------------------------------------------------------------------------

    def _set(self, status: UpdateStatus) -> None:
        with self._lock:
            if status == self._status:
                return
            self._status = status
        self._on_change(status)


def _failure(what: str, exc: Exception) -> str:
    """Logs *what* went wrong and returns it in plain words, with why."""
    _logger.warning("%s: %s", what, exc, exc_info=not isinstance(exc, OSError))
    return f"{what}. {in_words(exc)}"
