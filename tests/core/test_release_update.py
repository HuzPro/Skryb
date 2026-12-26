import errno
import hashlib
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
import requests

from skryb.core import release_update
from skryb.core.release_update import (
    Release,
    ReleaseUpdater,
    UpdateStatus,
    is_installed_copy,
    is_newer,
    release_from_github,
    run_installer,
)
from skryb.downloads.chunked_file_downloader import FileDownloadPlan

# The installer bytes the fake GitHub serves: 31 MB in the real release,
# 300 kB here, big enough for a thousand progress callbacks.
_INSTALLER = bytes(range(256)) * 1200
_SHA = hashlib.sha256(_INSTALLER).hexdigest()


def _asset(version: str, **overrides: object) -> dict[str, object]:
    return {
        "name": f"Skryb-Setup-{version}.exe",
        "size": len(_INSTALLER),
        "digest": f"sha256:{_SHA}",
        "browser_download_url": f"https://github.com/HuzPro/Skryb/releases/download/v{version}/Skryb-Setup-{version}.exe",
        **overrides,
    }


def _github(version: str, *assets: dict[str, object]) -> dict[str, object]:
    """A ``releases/latest`` answer shaped like the real v0.1.0 one."""
    return {
        "tag_name": f"v{version}",
        "name": f"Skryb v{version}",
        "prerelease": False,
        "draft": False,
        "assets": list(assets) if assets else [_asset(version)],
    }


class _Downloader:
    """Writes the installer in 1,200 pieces from eight threads, like the chunked downloader.

    With ``gate`` set, each download waits for it once it has started, which ``started`` says.
    """

    def __init__(self, payload: bytes = _INSTALLER) -> None:
        self.payload = payload
        self.plans: list[FileDownloadPlan] = []
        self.gate: threading.Event | None = None
        self.started = threading.Event()

    def download(self, plan, on_progress, cancel_event, pause_event) -> None:
        self.plans.append(plan)
        self.started.set()
        if self.gate is not None:
            assert self.gate.wait(5), "the download was never let through"
        plan.target.write_bytes(self.payload)
        pieces = [256] * (len(self.payload) // 256)
        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(on_progress, pieces))


class _Setup:
    """Each time it is asked whether it has ended, it has got one step further, as it writes them to its file.
    Once it is ready it waits for Skryb to close."""

    def __init__(self, progress: Path, steps: list[str]) -> None:
        self._progress = progress
        self._steps = steps
        self.waits_for_skryb = any('"ready"' in step for step in steps)

    def poll(self) -> int | None:
        if not self._steps:
            return None if self.waits_for_skryb else 1
        self._progress.write_text(self._steps.pop(0), encoding="utf-8")
        return None


class _Rig:
    def __init__(self, tmp_path: Path, *, running: str = "0.1.0", latest: object = None) -> None:
        self.updates_dir = tmp_path / "updates"
        self.latest = latest if latest is not None else _github("0.2.0")
        self.fetches = 0
        self.downloader = _Downloader()
        self.statuses: list[UpdateStatus] = []
        self.offers: list[str] = []
        self.busy_for_sleeps = 0
        self.started: list[tuple[Path, Path, Path]] = []
        self.setup_writes = ['{"step":"copying","percent":0}', '{"step":"cop', '{"step":"copying","percent":100}', '{"step":"ready","percent":100}']
        self.came_back_from = ""
        self.window_closed_at: list[str] = []
        self.quits = 0
        self.enabled = True
        self.updater = ReleaseUpdater(
            running_version=running,
            updates_dir=self.updates_dir,
            enabled=lambda: self.enabled,
            fetch_latest=self._fetch,
            downloader=self.downloader,
            is_busy=lambda: self.busy_for_sleeps > 0,
            close_window=lambda: self.window_closed_at.append(self.step()),
            quit=self._quit,
            start_installer=self._start_installer,
            on_change=self.statuses.append,
            offer=self.offers.append,
            came_back_from=lambda: self.came_back_from,
            sleep=self._sleep,
        )

    def _fetch(self) -> object:
        self.fetches += 1
        if isinstance(self.latest, Exception):
            raise self.latest
        return self.latest

    def _sleep(self, _seconds: float) -> None:
        self.busy_for_sleeps -= 1

    def _start_installer(self, installer: Path, log: Path, progress: Path) -> _Setup:
        assert self.busy_for_sleeps <= 0, "setup takes from a dictation's time"
        self.started.append((installer, log, progress))
        return _Setup(progress, list(self.setup_writes))

    def _quit(self) -> None:
        assert self.busy_for_sleeps <= 0, "quit in the middle of a dictation"
        self.quits += 1

    def step(self) -> str:
        """What a Settings window reads at this moment."""
        return str(json.loads((self.updates_dir / "install-progress.json").read_text(encoding="utf-8"))["step"])

    def installers_run(self) -> list[str]:
        return [installer.name for installer, _log, _progress in self.started]

    def installers_on_disk(self) -> list[str]:
        return sorted(path.name for path in self.updates_dir.glob("Skryb-Setup-*"))

    def install_and_wait(self) -> None:
        self.updater.install()
        _wait_for(lambda: not any(thread.name == "release-install" for thread in threading.enumerate()))


def _wait_for(condition) -> None:
    for _ in range(500):
        if condition():
            return
        threading.Event().wait(0.01)
    raise AssertionError("timed out")


def _ready_on(tmp_path: Path, version: str, *, running: str = "0.18.0") -> _Rig:
    """A copy running *running* with *version* downloaded and waiting to be installed."""
    rig = _Rig(tmp_path, running=running, latest=_github(version))
    rig.updater.check_once()
    assert rig.updater.status() == UpdateStatus(state="ready", version=version)
    return rig


def _fail_download(plan, *_args) -> None:
    raise ConnectionError("connection reset by GitHub")


class TestReadingGitHubsLatestRelease:
    def test_takes_the_setup_exe_from_a_release_with_other_assets(self):
        document = _github(
            "0.2.0",
            {"name": "Source code (zip)", "size": 10, "browser_download_url": "https://github.com/x.zip"},
            _asset("0.1.0"),
            _asset("0.2.0"),
            _asset("0.2.0", digest="sha256:" + "0" * 64),
        )

        release = release_from_github(document)

        assert release == Release(
            version="0.2.0",
            installer_name="Skryb-Setup-0.2.0.exe",
            url="https://github.com/HuzPro/Skryb/releases/download/v0.2.0/Skryb-Setup-0.2.0.exe",
            size=len(_INSTALLER),
            sha256=_SHA,
        )

    @pytest.mark.parametrize("digest", [None, "", "sha256:", "sha512:" + "a" * 128, "sha256:" + "z" * 64, "sha256:abc", 42])
    def test_offers_nothing_without_a_sha256_github_recorded(self, digest):
        assert release_from_github(_github("0.2.0", _asset("0.2.0", digest=digest))) is None

    def test_reads_an_uppercase_digest(self):
        release = release_from_github(_github("0.2.0", _asset("0.2.0", digest=f"sha256:{_SHA.upper()}")))

        assert release is not None and release.sha256 == _SHA

    @pytest.mark.parametrize("tag", ["", None, "nightly", "v0.2", "v0.2.0-rc1", "0.2.0.1", "v٠.٢.٠", " ", 3])
    def test_offers_nothing_for_a_tag_that_is_not_a_plain_version(self, tag):
        document = _github("0.2.0")
        document["tag_name"] = tag

        assert release_from_github(document) is None

    @pytest.mark.parametrize("size", [0, -1, True, None, "31 MB", 500 * 1024 * 1024 + 1])
    def test_offers_nothing_for_an_installer_size_that_cannot_be_ours(self, size):
        assert release_from_github(_github("0.2.0", _asset("0.2.0", size=size))) is None

    def test_accepts_an_installer_of_exactly_the_largest_size(self):
        release = release_from_github(_github("0.2.0", _asset("0.2.0", size=500 * 1024 * 1024)))

        assert release is not None

    @pytest.mark.parametrize("url", [
        "http://github.com/HuzPro/Skryb/releases/download/v0.2.0/Skryb-Setup-0.2.0.exe",
        "https://github.com.evil.example/Skryb-Setup-0.2.0.exe",
        "https://example.com/Skryb-Setup-0.2.0.exe",
        "",
        None,
    ])
    def test_offers_nothing_downloaded_from_anywhere_but_github(self, url):
        assert release_from_github(_github("0.2.0", _asset("0.2.0", browser_download_url=url))) is None

    def test_offers_nothing_when_the_setup_exe_is_named_for_another_version(self):
        assert release_from_github(_github("0.2.0", _asset("0.1.9"))) is None

    @pytest.mark.parametrize("document", [None, [], "Not Found", {"message": "Not Found"}, {"tag_name": "v0.2.0"}, {"tag_name": "v0.2.0", "assets": None}])
    def test_offers_nothing_for_an_answer_that_is_not_a_release(self, document):
        assert release_from_github(document) is None


class TestComparingVersions:
    @pytest.mark.parametrize(("candidate", "running", "newer"), [
        ("0.2.0", "0.1.0", True),
        ("0.1.1", "0.1.0", True),
        ("0.1.10", "0.1.9", True),
        ("1.0.0", "0.99.99", True),
        ("v0.2.0", "0.1.0", True),
        ("0.1.0", "0.1.0", False),
        ("0.0.9", "0.1.0", False),
        ("0.2.0", "unknown", False),
        ("garbage", "0.1.0", False),
        ("", "", False),
    ])
    def test_compares_each_number_as_a_number(self, candidate, running, newer):
        assert is_newer(candidate, running) is newer


class TestCheckingForAnUpdate:
    def test_downloads_a_newer_installer_and_offers_it_once(self, tmp_path):
        rig = _Rig(tmp_path)

        rig.updater.check_once()

        assert rig.updater.status() == UpdateStatus(state="ready", version="0.2.0")
        assert rig.updater.offered_version() == "0.2.0"
        assert rig.offers == ["0.2.0"]
        assert (rig.updates_dir / "Skryb-Setup-0.2.0.exe").read_bytes() == _INSTALLER

    def test_shows_download_progress_a_percent_at_a_time_from_a_thousand_pieces(self, tmp_path):
        rig = _Rig(tmp_path)

        rig.updater.check_once()

        downloading = [status for status in rig.statuses if status.state == "downloading"]
        assert 90 <= len(downloading) <= 101
        assert downloading[-1].bytes_done == len(_INSTALLER)
        done = [status.bytes_done for status in downloading]
        assert done == sorted(done)

    def test_says_up_to_date_when_the_running_copy_is_the_latest(self, tmp_path):
        rig = _Rig(tmp_path, running="0.2.0")

        rig.updater.check_once()

        assert rig.updater.status().state == "up_to_date"
        assert rig.downloader.plans == []
        assert rig.offers == []

    def test_never_offers_an_older_release_than_the_running_copy(self, tmp_path):
        rig = _Rig(tmp_path, running="0.3.0", latest=_github("0.2.0"))

        rig.updater.check_once()

        assert rig.updater.status().state == "up_to_date"

    def test_throws_away_a_download_that_does_not_match_githubs_sha256(self, tmp_path):
        rig = _Rig(tmp_path)
        rig.downloader.payload = _INSTALLER[:-1] + b"\x00"

        rig.updater.check_once()

        status = rig.updater.status()
        assert status.state == "failed"
        assert "doesn't match the file GitHub published" in status.error
        assert not (rig.updates_dir / "Skryb-Setup-0.2.0.exe").exists()
        assert rig.offers == []
        assert rig.updater.offered_version() == ""

    @pytest.mark.parametrize(("failure", "why"), [
        (requests.ConnectionError("HTTPSConnectionPool(host='github.com', port=443): Max retries exceeded"),
         "Skryb couldn't reach the internet. Check your connection, then try again."),
        (requests.ConnectionError("('Connection aborted.', ConnectionResetError(10054, 'An existing connection was forcibly closed'))"),
         "Skryb couldn't reach the internet. Check your connection, then try again."),
        (requests.ReadTimeout("HTTPSConnectionPool(host='api.github.com', port=443): Read timed out."),
         "The server took too long to answer. Try again in a moment."),
        (KeyError("assets"), "What went wrong is in Skryb's logs. You can open them in Settings."),
    ])
    def test_reports_a_failed_check_in_plain_words(self, tmp_path, failure, why):
        rig = _Rig(tmp_path, latest=failure)

        rig.updater.check_once()

        assert rig.updater.status() == UpdateStatus(state="failed", error=f"Couldn't check for updates. {why}")

    def test_keeps_a_ready_update_ready_when_a_later_check_fails_and_says_why(self, tmp_path):
        rig = _Rig(tmp_path)
        rig.updater.check_once()
        rig.latest = requests.ConnectionError("HTTPSConnectionPool(host='github.com', port=443): Max retries exceeded")

        rig.updater.check_once()

        assert rig.updater.status() == UpdateStatus(
            state="ready", version="0.2.0",
            error="Couldn't check for updates. Skryb couldn't reach the internet. Check your connection, then try again.",
        )
        assert rig.updater.offered_version() == "0.2.0"

    def test_a_good_check_after_a_failed_one_clears_the_error(self, tmp_path):
        rig = _ready_on(tmp_path, "0.18.1")
        rig.latest = TimeoutError("timed out")
        rig.updater.check_once()
        rig.latest = _github("0.18.1")

        rig.updater.check_once()

        assert rig.updater.status() == UpdateStatus(state="ready", version="0.18.1")

    def test_a_thousand_checks_download_once_and_offer_once(self, tmp_path):
        rig = _Rig(tmp_path)

        for _ in range(1000):
            rig.updater.check_once()

        assert len(rig.downloader.plans) == 1
        assert rig.offers == ["0.2.0"]
        assert rig.fetches == 1000

    def test_reuses_an_installer_downloaded_before_a_restart(self, tmp_path):
        rig = _Rig(tmp_path)
        rig.updates_dir.mkdir()
        (rig.updates_dir / "Skryb-Setup-0.2.0.exe").write_bytes(_INSTALLER)

        rig.updater.check_once()

        assert rig.downloader.plans == []
        assert rig.updater.status() == UpdateStatus(state="ready", version="0.2.0")

    def test_deletes_installers_for_other_versions_but_keeps_a_partial_one_for_this(self, tmp_path):
        rig = _Rig(tmp_path)
        rig.updates_dir.mkdir()
        for name in ("Skryb-Setup-0.1.5.exe", "Skryb-Setup-0.1.9.exe.part", "Skryb-Setup-0.2.0.exe.part.meta", "notes.txt"):
            (rig.updates_dir / name).write_text("x", encoding="utf-8")
        rig.downloader.download = lambda plan, *_args: None  # stops before writing anything

        rig.updater.check_once()

        assert sorted(path.name for path in rig.updates_dir.iterdir()) == ["Skryb-Setup-0.2.0.exe.part.meta", "notes.txt"]

    def test_a_newer_release_replaces_the_one_waiting(self, tmp_path):
        rig = _Rig(tmp_path)
        rig.updater.check_once()
        rig.latest = _github("0.3.0")

        rig.updater.check_once()

        assert rig.updater.offered_version() == "0.3.0"
        assert rig.offers == ["0.2.0", "0.3.0"]
        assert sorted(path.name for path in rig.updates_dir.iterdir()) == ["Skryb-Setup-0.3.0.exe"]


class TestCheckingWhileAnUpdateIsReady:
    def test_a_check_with_one_version_ready_downloads_the_newer_one_in_its_place(self, tmp_path):
        rig = _ready_on(tmp_path, "0.18.1")
        rig.latest = _github("0.19.0")

        rig.updater.check_once()

        assert rig.updater.status() == UpdateStatus(state="ready", version="0.19.0")
        assert rig.installers_on_disk() == ["Skryb-Setup-0.19.0.exe"]
        assert rig.offers == ["0.18.1", "0.19.0"]

    def test_the_ready_version_stays_installable_while_the_newer_one_downloads(self, tmp_path):
        rig = _ready_on(tmp_path, "0.18.1")
        rig.latest = _github("0.19.0")
        rig.downloader.gate = threading.Event()
        rig.downloader.started.clear()
        checking = threading.Thread(target=rig.updater.check_once)
        checking.start()
        assert rig.downloader.started.wait(5)

        during = (rig.updater.offered_version(), rig.updater.status().state, rig.installers_on_disk())
        rig.downloader.gate.set()
        checking.join(5)

        assert during == ("0.18.1", "downloading", ["Skryb-Setup-0.18.1.exe"])
        assert rig.updater.offered_version() == "0.19.0"

    def test_skips_every_version_between_the_ready_one_and_the_latest(self, tmp_path):
        rig = _ready_on(tmp_path, "0.18.1")
        rig.latest = _github("0.19.2")

        rig.updater.check_once()

        assert [plan.target.name for plan in rig.downloader.plans] == ["Skryb-Setup-0.18.1.exe", "Skryb-Setup-0.19.2.exe"]
        assert rig.updater.status() == UpdateStatus(state="ready", version="0.19.2")
        assert rig.offers == ["0.18.1", "0.19.2"]

    @pytest.mark.parametrize("latest", ["0.19.0", "0.18.5", "0.18.0", "0.17.9"])
    def test_keeps_the_ready_version_when_the_latest_is_no_newer_than_it(self, tmp_path, latest):
        rig = _ready_on(tmp_path, "0.19.0")
        rig.latest = _github(latest)

        rig.updater.check_once()

        assert rig.updater.status() == UpdateStatus(state="ready", version="0.19.0")
        assert len(rig.downloader.plans) == 1
        assert rig.installers_on_disk() == ["Skryb-Setup-0.19.0.exe"]
        assert rig.offers == ["0.19.0"]

    @pytest.mark.parametrize("latest", [
        None,
        "",
        [],
        {"message": "Not Found"},
        _github("0.19.0", _asset("0.19.0", digest=None)),
        _github("0.19.0", _asset("0.19.0", browser_download_url="https://example.com/Skryb-Setup-0.19.0.exe")),
        _github("0.19.0", _asset("0.18.9")),
        _github("0.19.0", _asset("0.19.0", size=500 * 1024 * 1024 + 1)),
        {"tag_name": "v٠.١٩.٠", "assets": [_asset("٠.١٩.٠")]},
    ])
    def test_keeps_the_ready_version_when_the_latest_is_malformed_or_untrusted(self, tmp_path, latest):
        rig = _ready_on(tmp_path, "0.18.1")
        rig.latest = latest

        rig.updater.check_once()

        assert rig.updater.status() == UpdateStatus(state="ready", version="0.18.1")
        assert rig.installers_on_disk() == ["Skryb-Setup-0.18.1.exe"]
        assert len(rig.downloader.plans) == 1

    @pytest.mark.parametrize("why", ["wrong bytes", "connection reset"])
    def test_a_newer_download_that_fails_or_does_not_match_leaves_the_ready_one_in_place(self, tmp_path, why):
        rig = _ready_on(tmp_path, "0.18.1")
        rig.latest = _github("0.19.0")
        if why == "wrong bytes":
            rig.downloader.payload = _INSTALLER[:-1] + b"\x00"
        else:
            rig.downloader.download = _fail_download

        rig.updater.check_once()

        status = rig.updater.status()
        assert (status.state, status.version) == ("ready", "0.18.1")
        assert status.error.startswith("Couldn't download Skryb 0.19.0. ")
        assert rig.installers_on_disk() == ["Skryb-Setup-0.18.1.exe"]
        assert hashlib.sha256((rig.updates_dir / "Skryb-Setup-0.18.1.exe").read_bytes()).hexdigest() == _SHA
        assert rig.offers == ["0.18.1"]

    def test_a_check_that_fails_with_a_version_ready_keeps_its_installer(self, tmp_path):
        rig = _ready_on(tmp_path, "0.18.1")
        rig.latest = ConnectionError("Max retries exceeded with url: /HuzPro/Skryb/releases/latest/download/latest.json")

        rig.updater.check_once()

        assert rig.updater.status().state == "ready"
        assert rig.updater.offered_version() == "0.18.1"
        assert rig.installers_on_disk() == ["Skryb-Setup-0.18.1.exe"]

    def test_a_thousand_checks_with_a_newer_release_out_download_and_offer_each_version_once(self, tmp_path):
        rig = _ready_on(tmp_path, "0.18.1")
        rig.latest = _github("0.19.0")

        for _ in range(1000):
            rig.updater.check_once()

        assert len(rig.downloader.plans) == 2
        assert rig.offers == ["0.18.1", "0.19.0"]
        assert rig.installers_on_disk() == ["Skryb-Setup-0.19.0.exe"]

    def test_a_check_is_ignored_while_another_is_downloading(self, tmp_path):
        rig = _ready_on(tmp_path, "0.18.1")
        rig.latest = _github("0.19.0")
        rig.downloader.gate = threading.Event()
        rig.downloader.started.clear()
        first = threading.Thread(target=rig.updater.check_once)
        first.start()
        assert rig.downloader.started.wait(5)
        fetches = rig.fetches

        rig.updater.check_once()
        rig.downloader.gate.set()
        first.join(5)

        assert rig.fetches == fetches
        assert len(rig.downloader.plans) == 2


class TestInstalling:
    def test_waits_for_the_dictation_then_has_setup_unpack_and_closes_when_the_new_version_is_ready(self, tmp_path):
        rig = _Rig(tmp_path)
        rig.updater.check_once()
        rig.busy_for_sleeps = 5

        rig.updater._install_when_idle(release_from_github(rig.latest))

        assert rig.quits == 1
        assert rig.window_closed_at == ["starting"]
        assert rig.started == [(
            rig.updates_dir / "Skryb-Setup-0.2.0.exe",
            rig.updates_dir / "install-0.2.0.log",
            rig.updates_dir / "install-progress.json",
        )]
        pending = json.loads((rig.updates_dir / "pending.json").read_text(encoding="utf-8"))
        assert pending == {"version": "0.2.0", "log": str(rig.updates_dir / "install-0.2.0.log")}

    def test_a_settings_window_finds_the_install_under_way_before_setup_has_written_anything(self, tmp_path):
        rig = _Rig(tmp_path)
        rig.updater.check_once()
        found: list[object] = []

        def start_installer(_installer: Path, _log: Path, progress: Path) -> _Setup:
            found.append(json.loads(progress.read_text(encoding="utf-8")))
            return _Setup(progress, list(rig.setup_writes))

        rig.updater._start_installer = start_installer

        rig.updater._install_when_idle(release_from_github(rig.latest))

        assert found == [{"step": "copying", "percent": 0, "version": "0.2.0"}]

    def test_a_dictation_begun_while_setup_unpacks_is_waited_for(self, tmp_path):
        rig = _Rig(tmp_path)
        rig.updater.check_once()
        start_installer = rig.updater._start_installer

        def start_and_begin_to_dictate(*files: Path) -> _Setup:
            setup = start_installer(*files)
            rig.busy_for_sleeps = 400
            return setup

        rig.updater._start_installer = start_and_begin_to_dictate

        rig.updater._install_when_idle(release_from_github(rig.latest))

        assert rig.busy_for_sleeps <= 0
        assert rig.quits == 1

    def test_a_setup_that_was_ended_during_a_long_meeting_leaves_skryb_open_after_it(self, tmp_path):
        rig = _ready_on(tmp_path, "0.18.1")
        start_installer = rig.updater._start_installer
        running: list[_Setup] = []

        def start_and_begin_a_meeting(*files: Path) -> _Setup:
            running.append(start_installer(*files))
            rig.busy_for_sleeps = 7000
            return running[-1]

        def sleep(_seconds: float) -> None:
            rig.busy_for_sleeps -= 1
            if rig.busy_for_sleeps == 2500:
                running[-1].waits_for_skryb = False

        rig.updater._start_installer, rig.updater._sleep = start_and_begin_a_meeting, sleep
        rig.install_and_wait()

        assert (rig.quits, rig.window_closed_at) == (0, [])
        log = rig.updates_dir / "install-0.18.1.log"
        assert rig.updater.status() == UpdateStatus(
            state="failed", version="0.18.1", error=f"Skryb 0.18.1 didn't finish installing. What went wrong is in {log}.",
        )

        rig.updater.check_once()
        rig.updater._start_installer = start_installer
        rig.install_and_wait()
        assert rig.quits == 1

    def test_whoever_begins_to_dictate_while_the_window_closes_goes_first(self, tmp_path):
        rig = _Rig(tmp_path)
        rig.updater.check_once()
        waiting: list[str] = []

        def close_window() -> None:
            rig.window_closed_at.append(rig.step())
            if len(rig.window_closed_at) == 1:
                rig.busy_for_sleeps = 7

        def sleep(_seconds: float) -> None:
            if rig.window_closed_at:
                waiting.append(rig.step())
            rig.busy_for_sleeps -= 1

        rig.updater._close_window, rig.updater._sleep = close_window, sleep

        rig.updater._install_when_idle(release_from_github(rig.latest))

        # A window opened meanwhile must not take itself for the old one and close.
        assert waiting == ["ready"] * 7
        assert rig.window_closed_at == ["starting", "starting"]
        assert rig.quits == 1
        assert len(rig.started) == 1

    @pytest.mark.parametrize(
        ("setup_writes", "said"),
        [
            (['{"step":"copying","percent":40}', '{"step":"failed","percent":0,"log":"a.log"}'], "didn't finish installing. What went wrong is in {log}."),
            (['{"step":"copying","percent":99}'], "didn't finish installing. What went wrong is in {log}."),  # ended from outside
            ([], "didn't finish installing. What went wrong is in {log}."),
        ],
    )
    def test_a_setup_that_stops_leaves_skryb_open_and_the_update_there_to_try_again(self, tmp_path, setup_writes, said):
        rig = _ready_on(tmp_path, "0.18.1")
        rig.setup_writes = setup_writes

        rig.install_and_wait()

        assert rig.quits == 0 and rig.window_closed_at == []
        log = rig.updates_dir / "install-0.18.1.log"
        assert rig.updater.status() == UpdateStatus(state="failed", version="0.18.1", error=f"Skryb 0.18.1 {said.format(log=log)}")
        assert not (rig.updates_dir / "pending.json").exists()
        assert not (rig.updates_dir / "install-progress.json").exists()

        rig.updater.check_once()
        assert rig.updater.status() == UpdateStatus(state="ready", version="0.18.1")
        rig.setup_writes = ['{"step":"ready","percent":100}']
        rig.install_and_wait()
        assert rig.quits == 1
        assert len(rig.downloader.plans) == 1

    def test_runs_install_off_the_calling_thread(self, tmp_path):
        rig = _Rig(tmp_path)
        rig.updater.check_once()
        quit_on: list[threading.Thread] = []
        quitting = threading.Event()

        def quit() -> None:
            quit_on.append(threading.current_thread())
            quitting.set()

        rig.updater._quit = quit

        rig.updater.install()

        assert quitting.wait(5)
        assert quit_on[0] is not threading.current_thread()
        assert rig.updater.status() == UpdateStatus(state="installing", version="0.2.0")

    def test_does_nothing_with_no_update_downloaded(self, tmp_path):
        rig = _Rig(tmp_path, running="0.2.0")
        rig.updater.check_once()

        rig.updater.install()

        assert rig.quits == 0
        assert rig.updater.status().state == "up_to_date"

    def test_refuses_an_installer_that_changed_on_disk_after_its_check(self, tmp_path):
        rig = _Rig(tmp_path)
        rig.updater.check_once()
        (rig.updates_dir / "Skryb-Setup-0.2.0.exe").write_bytes(b"MZ not ours")

        rig.updater._install_when_idle(release_from_github(rig.latest))

        assert rig.quits == 0
        assert rig.updater.status().state == "failed"
        assert rig.updater.offered_version() == ""

    def test_keeps_skryb_running_when_the_installer_will_not_start(self, tmp_path):
        rig = _Rig(tmp_path)
        rig.updater.check_once()

        def blocked(_installer: Path, _log: Path, _progress: Path) -> None:
            raise PermissionError("Access is denied")

        rig.updater._start_installer = blocked

        rig.updater._install_when_idle(release_from_github(rig.latest))

        assert rig.quits == 0
        assert not (rig.updates_dir / "pending.json").exists()
        assert not (rig.updates_dir / "install-progress.json").exists()
        assert rig.updater.status().error == (
            "Couldn't start the installer. Windows won't let Skryb use that file or folder. "
            "Close any program that has it open, or pick another folder."
        )

    def test_an_update_goes_on_when_its_step_cannot_be_written_down_for_the_window(self, tmp_path):
        rig = _Rig(tmp_path)
        rig.updater.check_once()
        progress = rig.updates_dir / "install-progress.json"
        rig.updater._is_busy = lambda: progress.exists() and progress.chmod(0o444)

        rig.updater._install_when_idle(release_from_github(rig.latest))

        assert rig.window_closed_at == ["ready"]
        assert rig.quits == 1

    def test_a_disk_too_full_to_note_the_update_stops_it_with_the_reason(self, tmp_path, monkeypatch):
        def is_full(*_args, **_options) -> None:
            raise OSError(errno.ENOSPC, "No space left on device")

        rig = _ready_on(tmp_path, "0.18.1")
        monkeypatch.setattr(Path, "write_text", is_full)

        rig.install_and_wait()

        assert rig.started == [] and rig.quits == 0
        assert rig.updater.status() == UpdateStatus(
            state="failed", error="Couldn't start the installer. The disk is full. Free up some space, then try again.",
        )
        monkeypatch.undo()
        rig.updater.check_once()
        rig.install_and_wait()
        assert rig.quits == 1

    def test_can_be_asked_again_after_the_installer_would_not_start(self, tmp_path):
        rig = _ready_on(tmp_path, "0.18.1")
        tries: list[str] = []

        def blocked_once(installer: Path, _log: Path, progress: Path) -> _Setup:
            tries.append(installer.name)
            if len(tries) == 1:
                raise PermissionError("Access is denied")
            return _Setup(progress, list(rig.setup_writes))

        rig.updater._start_installer = blocked_once

        rig.install_and_wait()
        rig.install_and_wait()

        assert tries == ["Skryb-Setup-0.18.1.exe", "Skryb-Setup-0.18.1.exe"]
        assert rig.quits == 1


class TestInstallingTheNewest:
    def test_installs_a_release_published_after_the_ready_one_without_a_second_click(self, tmp_path):
        rig = _ready_on(tmp_path, "0.18.1")
        rig.latest = _github("0.19.0")
        before = len(rig.statuses)

        rig.install_and_wait()

        assert rig.installers_run() == ["Skryb-Setup-0.19.0.exe"]
        assert rig.quits == 1
        shown = [(status.state, status.version) for status in rig.statuses[before:]]
        assert shown[0] == ("checking", "0.18.1")
        assert ("downloading", "0.19.0") in shown
        assert shown[-1] == ("installing", "0.19.0")
        assert "ready" not in {state for state, _version in shown}
        assert json.loads((rig.updates_dir / "pending.json").read_text(encoding="utf-8"))["version"] == "0.19.0"
        assert rig.installers_on_disk() == ["Skryb-Setup-0.19.0.exe"]
        assert rig.offers == ["0.18.1"], "no notice offers what is already being installed"

    @pytest.mark.parametrize("latest", ["0.18.2", "0.19.2", "1.0.0"])
    def test_jumps_straight_to_the_latest_over_versions_never_downloaded(self, tmp_path, latest):
        rig = _ready_on(tmp_path, "0.18.1")
        rig.latest = _github(latest)

        rig.install_and_wait()

        assert rig.installers_run() == [f"Skryb-Setup-{latest}.exe"]
        assert [plan.target.name for plan in rig.downloader.plans] == ["Skryb-Setup-0.18.1.exe", f"Skryb-Setup-{latest}.exe"]

    def test_installs_the_ready_one_as_it_is_when_nothing_newer_is_out(self, tmp_path):
        rig = _ready_on(tmp_path, "0.18.1")
        before = len(rig.statuses)

        rig.install_and_wait()

        assert rig.installers_run() == ["Skryb-Setup-0.18.1.exe"]
        assert len(rig.downloader.plans) == 1
        assert rig.statuses[before:] == [
            UpdateStatus(state="checking", version="0.18.1"),
            UpdateStatus(state="installing", version="0.18.1"),
        ]

    @pytest.mark.parametrize("failure", [
        ConnectionError("connection reset by GitHub"),
        TimeoutError("timed out"),
        OSError("[WinError 10051] A socket operation was attempted to an unreachable network"),
    ])
    def test_installs_the_ready_one_when_the_check_fails_and_says_so(self, tmp_path, failure):
        rig = _ready_on(tmp_path, "0.18.1")
        rig.latest = failure

        rig.install_and_wait()

        assert rig.installers_run() == ["Skryb-Setup-0.18.1.exe"]
        status = rig.updater.status()
        assert (status.state, status.version) == ("installing", "0.18.1")
        assert status.error.startswith("Couldn't check for updates. ")
        assert status.error.endswith(" Installing Skryb 0.18.1 instead, which was already downloaded.")

    @pytest.mark.parametrize("why", ["wrong bytes", "connection reset"])
    def test_installs_the_ready_one_when_the_newer_download_fails_or_does_not_match(self, tmp_path, why):
        rig = _ready_on(tmp_path, "0.18.1")
        rig.latest = _github("0.19.0")
        if why == "wrong bytes":
            rig.downloader.payload = b"MZ" + _INSTALLER[2:-1]
        else:
            rig.downloader.download = _fail_download

        rig.install_and_wait()

        assert rig.installers_run() == ["Skryb-Setup-0.18.1.exe"]
        assert rig.installers_on_disk() == ["Skryb-Setup-0.18.1.exe"]
        assert hashlib.sha256((rig.updates_dir / "Skryb-Setup-0.18.1.exe").read_bytes()).hexdigest() == _SHA
        assert rig.updater.status().error.startswith("Couldn't download Skryb 0.19.0. ")

    def test_counts_as_installing_while_it_still_asks_for_a_newer_one_and_no_longer_once_setup_has_stopped(self, tmp_path):
        rig = _ready_on(tmp_path, "0.18.1")
        rig.setup_writes, fetch, counted = [], rig.updater._fetch_latest, []
        rig.updater._fetch_latest = lambda: counted.append(rig.updater.is_installing()) or fetch()

        rig.updater.check_once()
        rig.install_and_wait()

        assert counted == [False, True], "a look for a newer one is no install"
        assert rig.updater.status().state == "failed" and not rig.updater.is_installing()

    def test_checks_before_installing_with_automatic_checks_off(self, tmp_path):
        rig = _ready_on(tmp_path, "0.18.1")
        rig.enabled = False
        rig.latest = _github("0.19.0")

        rig.install_and_wait()

        assert rig.installers_run() == ["Skryb-Setup-0.19.0.exe"]

    def test_waits_for_the_dictation_after_fetching_the_newer_release(self, tmp_path):
        rig = _ready_on(tmp_path, "0.18.1")
        rig.latest = _github("0.19.0")
        rig.busy_for_sleeps = 40

        rig.install_and_wait()

        assert rig.busy_for_sleeps <= 0
        assert rig.installers_run() == ["Skryb-Setup-0.19.0.exe"]

    def test_many_install_requests_at_once_run_one_installer(self, tmp_path):
        rig = _ready_on(tmp_path, "0.18.1")
        rig.latest = _github("0.19.0")
        rig.downloader.gate = threading.Event()
        rig.downloader.started.clear()

        with ThreadPoolExecutor(max_workers=16) as pool:
            list(pool.map(lambda _n: rig.updater.install(), range(200)))
        assert rig.downloader.started.wait(5)
        rig.updater.install()
        rig.downloader.gate.set()
        _wait_for(lambda: not any(thread.name == "release-install" for thread in threading.enumerate()))

        assert rig.installers_run() == ["Skryb-Setup-0.19.0.exe"]
        assert rig.quits == 1
        assert len(rig.downloader.plans) == 2

    def test_does_nothing_more_once_installing(self, tmp_path):
        rig = _ready_on(tmp_path, "0.18.1")
        rig.install_and_wait()

        rig.install_and_wait()
        rig.updater.check_once()

        assert rig.installers_run() == ["Skryb-Setup-0.18.1.exe"]
        assert rig.updater.status().state == "installing"

    def test_a_check_during_the_install_time_download_is_ignored(self, tmp_path):
        rig = _ready_on(tmp_path, "0.18.1")
        rig.latest = _github("0.19.0")
        rig.downloader.gate = threading.Event()
        rig.downloader.started.clear()
        rig.updater.install()
        assert rig.downloader.started.wait(5)
        fetches = rig.fetches

        rig.updater.check_once()
        rig.downloader.gate.set()
        _wait_for(lambda: rig.quits == 1)

        assert rig.fetches == fetches
        assert rig.installers_run() == ["Skryb-Setup-0.19.0.exe"]

    def test_a_check_while_the_install_waits_for_a_dictation_is_ignored(self, tmp_path):
        rig = _ready_on(tmp_path, "0.18.1")
        dictation_over = threading.Event()
        rig.updater._is_busy = lambda: not dictation_over.is_set()
        rig.updater._sleep = lambda _seconds: dictation_over.wait(0.01)
        rig.updater.install()
        _wait_for(lambda: rig.updater.status().state == "installing")
        fetches = rig.fetches

        rig.updater.check_once()
        dictation_over.set()
        _wait_for(lambda: rig.quits == 1)

        assert rig.fetches == fetches
        assert rig.installers_run() == ["Skryb-Setup-0.18.1.exe"]

    def test_an_install_asked_for_mid_download_waits_for_it_and_installs_what_it_brought(self, tmp_path):
        rig = _ready_on(tmp_path, "0.18.1")
        rig.latest = _github("0.19.0")
        rig.downloader.gate = threading.Event()
        rig.downloader.started.clear()
        checking = threading.Thread(target=rig.updater.check_once)
        checking.start()
        assert rig.downloader.started.wait(5)

        rig.updater.install()
        assert rig.quits == 0
        rig.downloader.gate.set()
        checking.join(5)
        _wait_for(lambda: rig.quits == 1)

        assert rig.installers_run() == ["Skryb-Setup-0.19.0.exe"]
        assert len(rig.downloader.plans) == 2


class TestAfterAnUpdate:
    def _pending(self, rig: _Rig, text: str) -> None:
        rig.updates_dir.mkdir(parents=True, exist_ok=True)
        (rig.updates_dir / "pending.json").write_text(text, encoding="utf-8")

    def test_the_new_version_says_it_was_just_updated_and_forgets_the_marker(self, tmp_path):
        rig = _Rig(tmp_path, running="0.2.0")
        self._pending(rig, json.dumps({"version": "0.2.0", "log": "C:\\Users\\Hüz\\install-0.2.0.log"}))

        rig.updater._report_unfinished_update()

        assert rig.statuses == [UpdateStatus(state="updated", version="0.2.0")]
        assert not (rig.updates_dir / "pending.json").exists()

    def test_starting_clears_the_progress_the_installer_left_behind(self, tmp_path):
        rig = _Rig(tmp_path, running="0.2.0")
        self._pending(rig, json.dumps({"version": "0.2.0", "log": "install-0.2.0.log"}))
        (rig.updates_dir / "install-progress.json").write_text('{"step":"starting","percent":100}', encoding="utf-8")

        rig.updater.start(first_check_after=3600)
        rig.updater.dispose()

        assert not (rig.updates_dir / "install-progress.json").exists()

    def test_the_old_version_says_the_update_did_not_finish_and_names_the_log(self, tmp_path):
        rig = _Rig(tmp_path, running="0.1.0")
        self._pending(rig, json.dumps({"version": "0.2.0", "log": "C:\\Users\\Hüz\\install-0.2.0.log"}))

        rig.updater._report_unfinished_update()

        assert rig.updater.status() == UpdateStatus(
            state="failed", version="0.2.0",
            error="Skryb 0.2.0 didn't finish installing. What went wrong is in C:\\Users\\Hüz\\install-0.2.0.log.",
        )

    @pytest.mark.parametrize(
        ("noted", "said"),
        [
            (
                '{"step":"failed","percent":0,"version":"0.2.0","log":"C:\\\\Users\\\\Hüz\\\\a.log","held":"python.exe"}',
                "Skryb 0.2.0 didn't install because another program is using python.exe in Skryb's folder."
                " Close that program or restart your PC, then update again.",
            ),
            (
                '{"step":"failed","percent":0,"version":"0.2.0","log":"a.log","room":281,"drive":"D"}',
                "Skryb 0.2.0 needs 281 MB of room on drive D. Make some room there, then update again.",
            ),
            (
                '{"step":"failed","percent":0,"version":"0.2.0","log":"a.log","another":true}\r\n',
                "Skryb 0.2.0 didn't install because another Skryb setup is running. Finish or close that one, then update again.",
            ),
            ('{"step":"failed","percent":0,"version":"0.2.0","log":"a.log"}', "Skryb 0.2.0 didn't finish installing. What went wrong is in a.log."),
            ('{"step":"copying","percent":40,"version":"0.2.0"}', "Skryb 0.2.0 didn't finish installing. What went wrong is in a.log."),
            ('{"step":"fai', "Skryb 0.2.0 didn't finish installing. What went wrong is in a.log."),
            ("[1]", "Skryb 0.2.0 didn't finish installing. What went wrong is in a.log."),
        ],
    )
    def test_the_old_version_says_what_stopped_setup_when_setup_noted_it(self, tmp_path, noted, said):
        rig = _Rig(tmp_path, running="0.1.0")
        self._pending(rig, json.dumps({"version": "0.2.0", "log": "a.log"}))
        (rig.updates_dir / "install-progress.json").write_text(noted, encoding="utf-8")

        rig.updater.start(first_check_after=3600)
        rig.updater.dispose()

        assert rig.updater.status() == UpdateStatus(state="failed", version="0.2.0", error=said)

    def test_a_version_that_took_over_and_never_came_up_is_said_to_be_the_one_that_did_not_start(self, tmp_path):
        rig = _Rig(tmp_path, running="0.1.0")
        rig.came_back_from = "0.2.0"
        self._pending(rig, json.dumps({"version": "0.2.0", "log": "a.log"}))
        (rig.updates_dir / "install-progress.json").write_text('{"step":"starting","percent":100}', encoding="utf-8")

        rig.updater.start(first_check_after=3600)
        rig.updater.dispose()

        assert rig.updater.status() == UpdateStatus(
            state="failed", version="0.2.0",
            error="Skryb 0.2.0 couldn't start on this PC, so you have 0.1.0 again and keep it until the next version is out.",
        )

    def test_a_version_that_did_not_come_up_is_not_offered_again_and_the_reason_stays_until_a_newer_one_is_out(self, tmp_path):
        rig = _Rig(tmp_path, running="0.1.0", latest=_github("0.2.0"))
        rig.came_back_from = "0.2.0"
        rig.updater._report_unfinished_update()  # after a setup run by hand, which leaves no marker
        why = rig.updater.status()
        assert (why.state, why.version) == ("failed", "0.2.0") and why.error.startswith("Skryb 0.2.0 couldn't start on this PC")

        for _ in range(100):
            rig.updater.check_once()
        assert (rig.updater.status(), rig.offers, rig.downloader.plans) == (why, [], [])

        rig.latest = _github("0.2.1")
        rig.updater.check_once()
        assert rig.updater.status() == UpdateStatus(state="ready", version="0.2.1")
        assert rig.offers == ["0.2.1"]

    def test_starting_keeps_the_logs_of_the_last_three_updates_only(self, tmp_path):
        rig = _Rig(tmp_path, running="0.2.0")
        rig.updates_dir.mkdir(parents=True)
        for age, version in enumerate(["0.31.0", "0.30.0", "0.29.0", "0.28.0", "0.9.0", "0.10.0"]):
            log = rig.updates_dir / f"install-{version}.log"
            log.write_text("Setup version", encoding="utf-8")
            os.utime(log, (1_790_000_000 - age * 86_400,) * 2)
        (rig.updates_dir / "Skryb-Setup-0.31.0.exe").write_bytes(b"MZ")

        rig.updater.start(first_check_after=3600)
        rig.updater.dispose()

        assert sorted(path.name for path in rig.updates_dir.iterdir()) == [
            "Skryb-Setup-0.31.0.exe", "install-0.29.0.log", "install-0.30.0.log", "install-0.31.0.log",
        ]

    @pytest.mark.parametrize("text", ["", "   ", "not json", "[]", "null", '{"version": ""}', '{"version": "ünïcode"}', "\x00\x01"])
    def test_ignores_and_removes_a_marker_it_cannot_read(self, tmp_path, text):
        rig = _Rig(tmp_path)
        self._pending(rig, text)

        rig.updater._report_unfinished_update()

        assert rig.statuses == []
        assert not (rig.updates_dir / "pending.json").exists()


class TestReopeningTheWindowAfterAnUpdate:
    def _saved_window(self, rig: _Rig, age_seconds: float) -> Path:
        rig.updates_dir.mkdir(parents=True, exist_ok=True)
        saved = rig.updates_dir / "window.json"
        saved.write_text(
            '{"route":"/updates","scroll":0,"x":-1910,"y":40,"width":1040,"height":720,"maximized":false}',
            encoding="utf-8",
        )
        modified = time.time() - age_seconds
        os.utime(saved, (modified, modified))
        return saved

    def test_reopens_a_window_the_last_version_handed_over_a_moment_ago(self, tmp_path):
        rig = _Rig(tmp_path, running="0.2.0")
        saved = self._saved_window(rig, age_seconds=4)

        assert rig.updater.window_to_restore() is True
        assert saved.exists(), "the window reads and deletes it itself"

    @pytest.mark.parametrize("age_seconds", [601, 86_400 * 30, -3600])
    def test_throws_away_a_window_saved_too_long_ago_or_in_the_future(self, tmp_path, age_seconds):
        rig = _Rig(tmp_path, running="0.2.0")
        saved = self._saved_window(rig, age_seconds)

        assert rig.updater.window_to_restore() is False
        assert not saved.exists()

    def test_reopens_nothing_when_no_window_was_handed_over(self, tmp_path):
        assert _Rig(tmp_path, running="0.2.0").updater.window_to_restore() is False


class TestTheHourlyLoop:
    def test_checks_soon_after_start_when_automatic_checks_are_on(self, tmp_path):
        rig = _Rig(tmp_path)
        rig.updater.start(first_check_after=0)
        try:
            _wait_for(lambda: rig.updater.status().state == "ready")
        finally:
            rig.updater.dispose()
        assert rig.fetches == 1

    def test_does_not_ask_github_when_automatic_checks_are_off(self, tmp_path):
        rig = _Rig(tmp_path)
        rig.enabled = False
        rig.updater.start(first_check_after=0)
        try:
            _wait_for(lambda: rig.updater.status().state == "off")
            assert rig.fetches == 0

            rig.updater.check_now()
            _wait_for(lambda: rig.updater.status().state == "ready")
        finally:
            rig.updater.dispose()
        assert rig.fetches == 1


class TestStartingTheInstaller:
    def test_runs_it_silently_detached_and_waiting_for_this_process(self, monkeypatch, tmp_path):
        calls = []
        monkeypatch.setattr(release_update.subprocess, "Popen", lambda command, **kwargs: calls.append((command, kwargs)) or "setup")
        monkeypatch.setattr("os.getpid", lambda: 4242)
        installer, log = tmp_path / "Skryb Setup 0.2.0.exe", tmp_path / "logs ü" / "install.log"
        progress = tmp_path / "logs ü" / "install-progress.json"

        assert run_installer(installer, log, progress) == "setup"

        command, kwargs = calls[0]
        assert command == [
            str(installer), "/VERYSILENT", "/SUPPRESSMSGBOXES", "/NORESTART", "/FORCECLOSEAPPLICATIONS", "/KEEPSRUNNING",
            "/WAITPID=4242", f"/LOG={log}", f"/PROGRESSFILE={progress}",
        ]
        assert kwargs["creationflags"] & 0x00000008  # detached
        assert kwargs["creationflags"] & 0x01000000  # out of any job Skryb is in

    def test_still_runs_it_when_the_job_forbids_breaking_away(self, monkeypatch, tmp_path):
        calls = []

        def popen(command, **kwargs):
            calls.append(kwargs["creationflags"])
            if kwargs["creationflags"] & 0x01000000:
                raise PermissionError("Access is denied")

        monkeypatch.setattr(release_update.subprocess, "Popen", popen)

        run_installer(tmp_path / "Skryb-Setup-0.2.0.exe", tmp_path / "install.log", tmp_path / "progress.json")

        assert len(calls) == 2 and not calls[1] & 0x01000000


class TestKnowingAnInstalledCopy:
    def test_an_installed_copy_has_the_uninstaller_beside_its_python(self, tmp_path):
        (tmp_path / "python").mkdir()
        (tmp_path / "unins000.exe").write_bytes(b"MZ")

        assert is_installed_copy(tmp_path / "python")

    def test_a_venv_or_checkout_has_no_uninstaller(self, tmp_path):
        (tmp_path / "venv").mkdir()

        assert not is_installed_copy(tmp_path / "venv")


class TestAskingGitHub:
    def test_checks_through_the_release_download_link_not_the_rate_limited_api(self, monkeypatch):
        asked: list[str] = []

        class _Answer:
            def raise_for_status(self) -> None:
                pass

            def json(self) -> object:
                return _github("0.7.0")

        def get(_self: requests.Session, url: str, **_kwargs: object) -> _Answer:
            asked.append(url)
            return _Answer()

        monkeypatch.setattr("requests.Session.get", get)

        answer = release_update.fetch_latest_release("0.6.0")

        assert asked == ["https://github.com/HuzPro/Skryb/releases/latest/download/latest.json"]
        assert release_from_github(answer).version == "0.7.0"

    def test_reuses_one_pooled_session_across_release_checks(self, monkeypatch):
        sessions: list[requests.Session] = []

        class _Answer:
            def raise_for_status(self) -> None:
                pass

            def json(self) -> object:
                return _github("0.7.0")

        def get(session: requests.Session, _url: str, **_kwargs: object) -> _Answer:
            sessions.append(session)
            return _Answer()

        monkeypatch.setattr("requests.Session.get", get)

        release_update.fetch_latest_release("0.6.0")
        release_update.fetch_latest_release("0.6.0")

        assert len(sessions) == 2 and sessions[0] is sessions[1]

    def test_gives_up_on_a_github_that_does_not_answer_within_seconds(self, monkeypatch):
        timeouts: list[object] = []

        def get(_self: requests.Session, _url: str, **kwargs: object) -> object:
            timeouts.append(kwargs["timeout"])
            raise TimeoutError("timed out")

        monkeypatch.setattr("requests.Session.get", get)

        with pytest.raises(TimeoutError):
            release_update.fetch_latest_release("0.18.0")

        (connect, read), = timeouts
        assert 0 < connect <= 5 and 0 < read <= 10, "Restart and update waits on this check"
