"""Opening the UI shell: which exe, what it is told, and what the user hears when there is none."""

import ctypes
import os
import sys
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from skryb.core.event_bus import SimpleEventBus
from skryb.core.state_machine import AppStateMachine
from skryb.tray.app import SystemTrayApp
from skryb.ui.launcher import (
    SHELL_NOT_BUILT,
    SHELL_WOULD_NOT_START,
    UI_EXE_ENV,
    ShellLauncher,
    shell_candidates,
    shell_command,
    window_is_hidden,
)

_PACKAGE = Path(__file__).resolve().parents[2] / "skryb"
_THIS_PROCESS = str(os.getpid())


@dataclass(frozen=True)
class _Address:
    port: int = 51_234
    token: str = "tok-_3n"


class _Shell:
    def __init__(self, pid: int = 4_100) -> None:
        self.pid = pid
        self.exit_code: int | None = None
        self.terminated = False

    def poll(self) -> int | None:
        return self.exit_code

    def terminate(self) -> None:
        self.terminated = True
        self.exit_code = -15


class _Spawner:
    def __init__(self) -> None:
        self.commands: list[list[str]] = []
        self.shells: list[_Shell] = []

    def __call__(self, args: list[str]) -> _Shell:
        self.commands.append(args)
        self.shells.append(_Shell(pid=4_100 + len(self.shells)))
        return self.shells[-1]


def _exe(folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    exe = folder / "skryb-ui.exe"
    exe.write_bytes(b"MZ")
    return exe


def test_the_shell_is_looked_for_in_the_configured_path_then_the_repo_build_then_the_package() -> None:
    repo_build = _PACKAGE.parent / "ui" / "src-tauri" / "target" / "release" / "skryb-ui.exe"
    packaged = _PACKAGE / "ui-bin" / "skryb_ui.dll"

    assert shell_candidates({UI_EXE_ENV: r"D:\Builds\UI ✓\skryb-ui.exe"}) == [
        Path(r"D:\Builds\UI ✓\skryb-ui.exe"), repo_build, packaged,
    ]
    assert shell_candidates({UI_EXE_ENV: "   "}) == [repo_build, packaged]
    assert shell_candidates({}) == [repo_build, packaged]


def test_the_first_shell_found_opens_on_the_page_with_the_servers_port_and_token(tmp_path: Path) -> None:
    spawn = _Spawner()
    found = _exe(tmp_path / "repo build")
    later = _exe(tmp_path / "packaged")
    launcher = ShellLauncher(
        _Address(), MagicMock(), spawn=spawn,
        candidates=lambda: [tmp_path / "not built" / "skryb-ui.exe", found, later],
    )

    assert launcher.is_running() is False
    assert launcher.open("history") is True

    assert spawn.commands == [
        [str(found), "--port", "51234", "--token", "tok-_3n", "--core-pid", _THIS_PROCESS, "--page", "history"],
    ]
    assert launcher.is_running() is True
    spawn.shells[0].exit_code = 0
    assert launcher.is_running() is False


@pytest.mark.parametrize(
    ("install", "version", "dll"),
    [
        ("Zoë O'Hara/AppData/Local/Programs/Skryb", "0.36.0", "skryb_ui.dll"),
        ("Zoë O'Hara/AppData/Local/Programs/Skryb", "0.36.0.2", "skryb_ui.dll"),  # installed again over itself
        ("Apps (portable) ✓/Skryb", "1.10.0", "SKRYB_UI.DLL"),
    ],
)
def test_an_installed_copys_window_is_skryb_exe_told_whose_settings_window_to_be(
    tmp_path: Path, install: str, version: str, dll: str,
) -> None:
    folder = tmp_path / install / version
    packaged = folder / "Lib" / "site-packages" / "skryb" / "ui-bin" / dll

    command = shell_command(packaged, folder)

    # Skryb.exe is where every update leaves it. An update may already have put another version beside this one.
    assert command == [str(tmp_path / install / "python" / "Skryb.exe"), "--settings-window", "--from", version]


@pytest.mark.parametrize("shell", ["Builds/UI ✓/skryb-ui.exe", "repo/ui/src-tauri/target/release/SKRYB-UI.EXE"])
def test_a_source_checkouts_window_is_the_shells_own_exe(tmp_path: Path, shell: str) -> None:
    assert shell_command(tmp_path / shell, tmp_path / "repo" / "venv") == [str(tmp_path / shell)]


def test_the_installed_window_opens_through_skryb_exe_with_the_same_page_and_handover(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    spawn = _Spawner()
    version = tmp_path / "0.36.0"
    packaged = version / "Lib" / "site-packages" / "skryb" / "ui-bin" / "skryb_ui.dll"
    packaged.parent.mkdir(parents=True)
    packaged.write_bytes(b"MZ")
    monkeypatch.setattr(sys, "prefix", str(version))
    updates = tmp_path / "updates"
    launcher = ShellLauncher(_Address(), MagicMock(), spawn=spawn, candidates=lambda: [packaged], updates_dir=updates)

    assert launcher.open("updates", restore=True) is True

    assert spawn.commands == [[
        str(tmp_path / "python" / "Skryb.exe"), "--settings-window", "--from", "0.36.0",
        "--port", "51234", "--token", "tok-_3n", "--core-pid", _THIS_PROCESS, "--page", "updates", "--updates-dir", str(updates), "--restore",
    ]]


def test_asking_again_while_the_shell_runs_hands_it_the_new_page(tmp_path: Path) -> None:
    spawn = _Spawner()
    exe = _exe(tmp_path)
    launcher = ShellLauncher(_Address(), MagicMock(), spawn=spawn, candidates=lambda: [exe])

    launcher.open("settings")
    launcher.open("history")

    assert [command[-1] for command in spawn.commands] == ["settings", "history"]


def test_an_installed_copy_tells_the_shell_where_updates_report_and_hands_over(tmp_path: Path) -> None:
    spawn = _Spawner()
    exe = _exe(tmp_path)
    updates = tmp_path / "Hüz's AppData" / "Skryb" / "updates"
    launcher = ShellLauncher(_Address(), MagicMock(), spawn=spawn, candidates=lambda: [exe], updates_dir=updates)

    launcher.open("updates")
    launcher.open("settings", restore=True)

    assert spawn.commands == [
        [str(exe), "--port", "51234", "--token", "tok-_3n", "--core-pid", _THIS_PROCESS, "--page", "updates", "--updates-dir", str(updates)],
        [str(exe), "--port", "51234", "--token", "tok-_3n", "--core-pid", _THIS_PROCESS, "--page", "settings", "--updates-dir", str(updates), "--restore"],
    ]


def test_a_source_checkout_has_no_window_to_restore(tmp_path: Path) -> None:
    spawn = _Spawner()
    exe = _exe(tmp_path)
    launcher = ShellLauncher(_Address(), MagicMock(), spawn=spawn, candidates=lambda: [exe])

    launcher.open("settings", restore=True)

    assert spawn.commands == [[str(exe), "--port", "51234", "--token", "tok-_3n", "--core-pid", _THIS_PROCESS, "--page", "settings"]]


def test_with_no_shell_built_the_tray_says_how_to_build_it_and_nothing_starts(tmp_path: Path) -> None:
    icon = MagicMock()
    icon.run.side_effect = lambda setup: setup(icon)
    bus = SimpleEventBus()
    app = SystemTrayApp(
        use_case=MagicMock(), state_machine=AppStateMachine(bus), event_bus=bus,
        hotkey_listener=MagicMock(), tray_factory=lambda **_kwargs: icon,
    )
    app.run()
    spawn = _Spawner()
    launcher = ShellLauncher(
        _Address(), app.notify, spawn=spawn,
        candidates=lambda: [tmp_path / "a" / "skryb-ui.exe", tmp_path / "b" / "skryb-ui.exe"],
    )

    assert launcher.open("settings") is False

    icon.notify.assert_called_once_with("Skryb", SHELL_NOT_BUILT)
    assert spawn.commands == []
    assert SHELL_NOT_BUILT == "The settings window isn't built yet. Run scripts\\build_ui.ps1."


def test_a_shell_that_will_not_start_is_reported_and_leaves_nothing_running(tmp_path: Path) -> None:
    notices: list[str] = []
    exe = _exe(tmp_path)

    def refuse(_args: list[str]) -> _Shell:
        raise PermissionError(13, "Access is denied", str(exe))

    launcher = ShellLauncher(_Address(), notices.append, spawn=refuse, candidates=lambda: [exe])

    assert launcher.open("settings") is False
    assert notices == [SHELL_WOULD_NOT_START]
    assert launcher.is_running() is False


def test_a_tray_balloon_before_the_icon_exists_is_dropped_rather_than_failing() -> None:
    bus = SimpleEventBus()
    app = SystemTrayApp(
        use_case=MagicMock(), state_machine=AppStateMachine(bus), event_bus=bus,
        hotkey_listener=MagicMock(), tray_factory=MagicMock(),
    )

    app.notify("The settings window is not built.")


def test_reopening_a_second_page_keeps_tracking_the_original_running_window(tmp_path: Path) -> None:
    spawn = _Spawner()
    exe = _exe(tmp_path)
    launcher = ShellLauncher(_Address(), MagicMock(), spawn=spawn, candidates=lambda: [exe])

    launcher.open("settings")
    launcher.open("history")
    # The second launch forwards its page to the first window and exits at once.
    spawn.shells[1].exit_code = 0

    assert launcher.is_running() is True

    launcher.close(timeout_seconds=0.0, sleep=lambda _s: None)

    assert spawn.shells[0].terminated is True
    assert spawn.shells[1].terminated is False
    assert launcher.is_running() is False


def test_closing_notifies_the_window_and_waits_for_it_to_exit_cleanly_without_terminating(tmp_path: Path) -> None:
    spawn = _Spawner()
    exe = _exe(tmp_path)
    launcher = ShellLauncher(_Address(), MagicMock(), spawn=spawn, candidates=lambda: [exe])
    launcher.open("settings")
    notified: list[str] = []

    def notify_quit() -> None:
        notified.append("quit")
        spawn.shells[0].exit_code = 0

    sleeps: list[float] = []
    launcher.close(notify_quit=notify_quit, sleep=sleeps.append)

    assert notified == ["quit"]
    assert spawn.shells[0].terminated is False
    assert sleeps == []


def test_closing_terminates_a_window_that_does_not_exit_after_the_quit_notice(tmp_path: Path) -> None:
    spawn = _Spawner()
    exe = _exe(tmp_path)
    launcher = ShellLauncher(_Address(), MagicMock(), spawn=spawn, candidates=lambda: [exe])
    launcher.open("settings")
    now = [0.0]

    def fake_sleep(seconds: float) -> None:
        now[0] += seconds

    notified: list[str] = []
    launcher.close(
        notify_quit=lambda: notified.append("quit"),
        timeout_seconds=0.1,
        poll_seconds=0.05,
        sleep=fake_sleep,
        clock=lambda: now[0],
    )

    assert notified == ["quit"]
    assert spawn.shells[0].terminated is True
    assert now[0] >= 0.1


@pytest.mark.parametrize(("leaves_after", "ended"), [(0.7, False), (60.0, True)])
def test_an_update_waits_for_the_window_to_leave_its_place_and_ends_one_that_does_not(
    tmp_path: Path, leaves_after: float, ended: bool,
) -> None:
    spawn = _Spawner()
    launcher = ShellLauncher(_Address(), MagicMock(), spawn=spawn, candidates=lambda: [_exe(tmp_path)])
    launcher.open("history")
    window, now = spawn.shells[0], [0.0]

    def sleep(seconds: float) -> None:
        now[0] += seconds
        if now[0] >= leaves_after:
            window.exit_code = 0

    launcher.hand_over(sleep=sleep, clock=lambda: now[0])

    assert window.poll() is not None
    assert window.terminated is ended
    assert now[0] < 4
    # Skryb itself is still open, for whoever began to dictate at that moment.
    assert launcher.open("home") is True


def test_closing_notifies_a_connected_window_from_an_earlier_restart_and_waits_for_flush(tmp_path: Path) -> None:
    spawn = _Spawner()
    exe = _exe(tmp_path)
    launcher = ShellLauncher(_Address(), MagicMock(), spawn=spawn, candidates=lambda: [exe])
    notified: list[str] = []
    sleeps: list[float] = []

    launcher.close(
        notify_quit=lambda: notified.append("quit"),
        has_clients=lambda: True,
        client_flush_seconds=0.12,
        sleep=sleeps.append,
    )

    assert notified == ["quit"]
    assert sleeps == [0.12]


def test_closing_does_nothing_when_no_window_is_open_or_connected(tmp_path: Path) -> None:
    spawn = _Spawner()
    exe = _exe(tmp_path)
    launcher = ShellLauncher(_Address(), MagicMock(), spawn=spawn, candidates=lambda: [exe])
    notified: list[str] = []
    sleeps: list[float] = []

    launcher.close(
        notify_quit=lambda: notified.append("quit"),
        has_clients=lambda: False,
        sleep=sleeps.append,
    )

    assert notified == []
    assert sleeps == []
    assert launcher.open("settings") is False
    assert spawn.commands == []


def test_reopening_a_warm_shell_uses_present_running_without_spawning_a_new_process(tmp_path: Path) -> None:
    spawn = _Spawner()
    exe = _exe(tmp_path)
    presented: list[str] = []
    warm = [False]

    def present(page: str) -> bool:
        if not warm[0]:
            return False
        presented.append(page)
        return True

    launcher = ShellLauncher(
        _Address(), MagicMock(), spawn=spawn, candidates=lambda: [exe],
        updates_dir=tmp_path / "updates", present_running=present,
    )

    assert launcher.open("settings") is True
    assert len(spawn.commands) == 1
    assert presented == []

    warm[0] = True
    assert launcher.open("history") is True
    assert len(spawn.commands) == 1
    assert presented == ["history"]

    # An update handover restore always spawns the new version's window.
    assert launcher.open("settings", restore=True) is True
    assert len(spawn.commands) == 2
    assert presented == ["history"]


@pytest.mark.parametrize("exit_code", [0, 1, -1_073_741_819])
def test_the_first_click_after_the_window_crashed_or_was_ended_opens_a_new_one(tmp_path: Path, exit_code: int) -> None:
    spawn = _Spawner()
    exe = _exe(tmp_path)
    asked_to_show: list[str] = []
    # The event stream only notices at its next heartbeat that a page has gone.
    counts_as_connected = [False]

    def present(page: str) -> bool:
        if counts_as_connected[0]:
            asked_to_show.append(page)
        return counts_as_connected[0]

    launcher = ShellLauncher(_Address(), MagicMock(), spawn=spawn, candidates=lambda: [exe], present_running=present)
    launcher.open("settings")
    counts_as_connected[0] = True
    spawn.shells[0].exit_code = exit_code

    assert launcher.open("history") is True
    assert asked_to_show == []
    assert [command[-1] for command in spawn.commands] == ["settings", "history"]

    assert launcher.open("settings") is True
    assert asked_to_show == ["settings"]
    assert len(spawn.commands) == 2


def test_a_window_that_outlived_a_restart_of_skryb_is_shown_again_rather_than_started_twice(tmp_path: Path) -> None:
    # The Skryb before this one started it, so this one has never heard of its process.
    spawn = _Spawner()
    asked_to_show: list[str] = []
    launcher = ShellLauncher(
        _Address(), MagicMock(), spawn=spawn, candidates=lambda: [_exe(tmp_path)],
        present_running=lambda page: asked_to_show.append(page) is None,
    )

    assert launcher.open("meetings") is True

    assert asked_to_show == ["meetings"]
    assert spawn.commands == []


class _Skryb:
    """Skryb with its window: the clicks that open it, the button that closes it and the minutes going by."""

    def __init__(self, tmp_path: Path) -> None:
        self.spawn = _Spawner()
        self.on_screen = False
        self.asked_to_show: list[str] = []
        self.quits = 0
        # The event stream only notices at its next heartbeat that a page has gone.
        self.page_counts_as_connected = False
        self.quits_when_asked = True
        self.now = 0.0
        exe = _exe(tmp_path)
        self.launcher = ShellLauncher(
            _Address(), MagicMock(), spawn=self.spawn, candidates=lambda: [exe],
            present_running=self._present, is_hidden=lambda pid: pid == self.spawn.shells[-1].pid and not self.on_screen,
        )

    def _present(self, page: str) -> bool:
        if not self.page_counts_as_connected:
            return False
        self.asked_to_show.append(page)
        self.on_screen = True
        return True

    def click(self, page: str = "settings") -> None:
        started = len(self.spawn.shells)
        assert self.launcher.open(page) is True
        if len(self.spawn.shells) > started:
            self.on_screen = self.page_counts_as_connected = True

    def close_the_window(self) -> None:
        self.on_screen = False

    def _quit(self) -> None:
        self.quits += 1
        if self.quits_when_asked:
            self.spawn.shells[-1].exit_code = 0

    def minutes_pass(self, minutes: int, busy: bool = False, sleep: Callable[[float], None] | None = None) -> None:
        for _ in range(minutes):
            self.launcher.rest_if_quiet(busy, self._quit, sleep=sleep or self._wait, clock=lambda: self.now)

    def _wait(self, seconds: float) -> None:
        self.now += seconds

    @property
    def window_runs(self) -> bool:
        return self.launcher.is_running()


@pytest.fixture
def skryb(tmp_path: Path) -> _Skryb:
    return _Skryb(tmp_path)


def test_ten_minutes_after_you_close_the_window_its_process_ends_and_the_next_click_starts_it_again(skryb: _Skryb) -> None:
    skryb.click()
    skryb.close_the_window()

    skryb.minutes_pass(10)
    assert skryb.window_runs is True
    skryb.minutes_pass(1)
    assert skryb.window_runs is False
    assert skryb.quits == 1
    assert skryb.spawn.shells[0].terminated is False

    skryb.click("history")
    assert [command[-1] for command in skryb.spawn.commands] == ["settings", "history"]
    assert skryb.asked_to_show == []
    assert skryb.on_screen is True


def test_a_window_you_can_see_or_have_minimised_stays_however_long_you_leave_it(skryb: _Skryb) -> None:
    skryb.click()

    skryb.minutes_pass(600)

    assert skryb.window_runs is True
    assert skryb.quits == 0


def test_opening_the_window_again_in_time_is_quick_and_the_ten_minutes_start_over(skryb: _Skryb) -> None:
    skryb.click()
    skryb.close_the_window()
    skryb.minutes_pass(10)

    skryb.click()
    assert skryb.asked_to_show == ["settings"]
    assert len(skryb.spawn.commands) == 1

    skryb.close_the_window()
    skryb.minutes_pass(10)
    assert skryb.window_runs is True
    skryb.minutes_pass(1)
    assert skryb.window_runs is False


def test_a_closed_window_stays_ready_during_a_meeting_a_download_or_an_update_and_for_ten_minutes_after(skryb: _Skryb) -> None:
    skryb.click()
    skryb.close_the_window()
    skryb.minutes_pass(9)

    skryb.minutes_pass(90, busy=True)
    skryb.minutes_pass(10)
    assert skryb.window_runs is True

    skryb.minutes_pass(1)
    assert skryb.window_runs is False


def test_with_no_window_open_or_after_skryb_was_quit_the_minutes_do_nothing(skryb: _Skryb) -> None:
    skryb.minutes_pass(30)
    skryb.click()
    skryb.close_the_window()
    skryb.launcher.close(timeout_seconds=0.0, sleep=lambda _s: None)

    skryb.minutes_pass(30)

    assert skryb.quits == 0


def test_a_closed_window_that_does_not_answer_is_ended_all_the_same(skryb: _Skryb) -> None:
    skryb.click()
    skryb.close_the_window()
    skryb.quits_when_asked = False

    skryb.minutes_pass(11)

    assert skryb.spawn.shells[0].terminated is True
    skryb.click()
    assert len(skryb.spawn.commands) == 2


def test_a_click_while_the_window_is_ending_waits_for_it_and_is_not_lost(skryb: _Skryb) -> None:
    skryb.click()
    skryb.close_the_window()
    skryb.quits_when_asked = False
    late_click = threading.Thread(target=skryb.click, args=("history",), daemon=True)
    waited = []

    def while_it_ends(_seconds: float) -> None:
        late_click.start()
        late_click.join(0.1)
        # Started now, a second window would hand its page to the one that is going away.
        waited.append((late_click.is_alive(), len(skryb.spawn.commands)))
        skryb.spawn.shells[0].exit_code = 0

    skryb.minutes_pass(11, sleep=while_it_ends)
    late_click.join(5)

    assert waited == [(True, 1)]
    assert skryb.spawn.shells[0].terminated is False
    assert [command[-1] for command in skryb.spawn.commands] == ["settings", "history"]
    assert skryb.asked_to_show == []


@pytest.mark.parametrize(("seconds", "waited_for"), [(0.01, True), (1.5, True), (3_600, False)])
def test_a_click_just_after_the_window_had_to_be_ended_by_force_opens_a_new_one(
    skryb: _Skryb, seconds: float, waited_for: bool,
) -> None:
    skryb.click()
    skryb.close_the_window()
    skryb.quits_when_asked = False
    window, told_to_end = skryb.spawn.shells[0], []
    # Windows ends a process in its own time: this comes back at once, and until it has gone the process looks alive.
    window.terminate = lambda: told_to_end.append(skryb.now)
    window.poll = lambda: 1 if told_to_end and skryb.now >= told_to_end[0] + seconds else None

    skryb.minutes_pass(11)
    assert len(told_to_end) == 1
    has_gone = window.poll() is not None
    skryb.click("history")

    assert ([command[-1] for command in skryb.spawn.commands], skryb.asked_to_show) == (["settings", "history"], [])
    # A new window hands its page to an old one that hasn't gone yet. One that never goes must not keep the click waiting.
    assert has_gone is waited_for


@pytest.mark.parametrize(("windows", "hidden"), [
    ([("Skryb", 4_100, False)], True),
    ([("Skryb", 4_100, True)], False),
    # The icon by the clock has a hidden window of the same name, in Skryb's own process.
    ([("Skryb", 900, False), ("Skryb", 4_100, True)], False),
    ([("Skryb", 900, True), ("Skryb", 4_100, False)], True),
    ([("Skryb", 900, False), ("Open", 4_100, False)], False),
    ([], False),
])
def test_only_the_windows_own_process_says_whether_it_is_hidden(
    monkeypatch: pytest.MonkeyPatch, windows: list[tuple[str, int, bool]], hidden: bool,
) -> None:
    def next_window(_parent: object, after: int | None, _kind: object, title: str) -> int | None:
        return next((n for n in range((after or 0) + 1, len(windows) + 1) if windows[n - 1][0] == title), None)

    def process_of(window: int, owner: object) -> int:
        owner._obj.value = windows[window - 1][1]  # type: ignore[attr-defined]
        return 7

    user32 = SimpleNamespace(
        FindWindowExW=next_window, GetWindowThreadProcessId=process_of, IsWindowVisible=lambda window: int(windows[window - 1][2]),
    )
    monkeypatch.setattr(ctypes, "WinDLL", lambda _name: user32, raising=False)
    monkeypatch.setattr(sys, "platform", "win32")

    assert window_is_hidden(4_100) is hidden
