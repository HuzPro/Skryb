"""Opens the UI shell, a separate process, on the page asked for.

Nothing is spawned until the user asks for a window. A second ``open``
while the shell runs spawns again: the shell's single-instance plugin hands
the new page to the window already open and the new process exits.

A source checkout runs the shell's own exe. An installed copy has the shell
as a DLL that Skryb.exe loads when started with ``--settings-window``
(``native/host/skryb.c``): the window is then a second process of the
program the app itself runs as, and Windows lists the two as one "Skryb".

Closing the window only hides it, and it opens again in a quarter of a
second. Its browser holds as much memory as Skryb itself, so after ten
minutes the process is ended, and the next ``open`` starts a new one.
"""

from __future__ import annotations

import logging
import os
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

from skryb.core.installed_versions import SKRYB, program

if TYPE_CHECKING:
    import tkinter

_logger = logging.getLogger(__name__)

UI_EXE_ENV = "SKRYB_UI_EXE"
SHELL_NOT_BUILT = "The settings window isn't built yet. Run scripts\\build_ui.ps1."
SHELL_WOULD_NOT_START = "Skryb couldn't open its window. The log says why."
SETTINGS_WINDOW_FLAG = "--settings-window"
FROM_FLAG = "--from"
_EXE_NAME = "skryb-ui.exe"
_DLL_NAME = "skryb_ui.dll"
_PACKAGE_DIR = Path(__file__).resolve().parent.parent
_ASFW_ANY = -1
_SETUP_POLL_MS = 100
_QUIT_GRACE_SECONDS = 0.5
_HANDOVER_SECONDS = 3.0
_QUIT_POLL_SECONDS = 0.02
_CLIENT_FLUSH_SECONDS = 0.15
_WINDOW_TITLE = "Skryb"  # from ui/src-tauri/tauri.conf.json
_QUIET_MINUTES = 10
_QUIET_GRACE_SECONDS = 2.0


class ShellProcess(Protocol):
    @property
    def pid(self) -> int: ...

    def poll(self) -> int | None: ...
    def terminate(self) -> None: ...


class ShellAddress(Protocol):
    @property
    def port(self) -> int: ...

    @property
    def token(self) -> str: ...


Spawn = Callable[[list[str]], ShellProcess]


def shell_candidates(environ: Mapping[str, str] = os.environ) -> list[Path]:
    """Where the shell may be, most specific first."""
    configured = environ.get(UI_EXE_ENV, "").strip()
    return [
        *([Path(configured)] if configured else []),
        _PACKAGE_DIR.parent / "ui" / "src-tauri" / "target" / "release" / _EXE_NAME,
        _PACKAGE_DIR / "ui-bin" / _DLL_NAME,
    ]


def shell_command(shell: Path, version: Path | None = None) -> list[str]:
    """What starts *shell*: an exe runs itself, the DLL is run by Skryb.exe, which is told the version it is of."""
    if shell.suffix.lower() != ".dll":
        return [str(shell)]
    version = version or Path(sys.prefix)
    return [str(program(SKRYB, version)), SETTINGS_WINDOW_FLAG, FROM_FLAG, version.name]


def spawn_shell(args: list[str]) -> ShellProcess:
    _let_the_shell_come_to_the_front()
    return subprocess.Popen(
        args,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        close_fds=True,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )


def _let_the_shell_come_to_the_front() -> None:
    """Pass on the right to take the foreground that the tray click gave us.

    Without it Windows only flashes the shell's taskbar button, and the
    window already open never comes forward for a second request.
    """
    if sys.platform != "win32":
        return
    import ctypes

    ctypes.windll.user32.AllowSetForegroundWindow(_ASFW_ANY)


def window_is_hidden(process: int) -> bool:
    """Whether *process* has hidden its window, which is what closing it does. Minimised is not hidden."""
    if sys.platform != "win32":
        return False
    import ctypes
    from ctypes import wintypes

    user32 = ctypes.WinDLL("user32")
    user32.FindWindowExW.argtypes = [wintypes.HWND, wintypes.HWND, wintypes.LPCWSTR, wintypes.LPCWSTR]
    user32.FindWindowExW.restype = wintypes.HWND
    user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
    user32.IsWindowVisible.argtypes = [wintypes.HWND]
    window, owner = None, wintypes.DWORD()
    while window := user32.FindWindowExW(None, window, None, _WINDOW_TITLE):
        user32.GetWindowThreadProcessId(window, ctypes.byref(owner))
        if owner.value == process:
            return not user32.IsWindowVisible(window)
    return False


class ShellLauncher:
    def __init__(
        self,
        address: ShellAddress,
        notify: Callable[[str], None],
        *,
        spawn: Spawn = spawn_shell,
        candidates: Callable[[], list[Path]] = shell_candidates,
        updates_dir: Path | None = None,
        present_running: Callable[[str], bool] | None = None,
        is_hidden: Callable[[int], bool] = window_is_hidden,
    ) -> None:
        self._address = address
        self._notify = notify
        self._spawn = spawn
        self._candidates = candidates
        self._updates_dir = updates_dir
        self._present_running = present_running
        self._is_hidden = is_hidden
        self._lock = threading.Lock()
        self._children: list[ShellProcess] = []
        self._started = False
        self._quiet_checks = 0
        self._closed = False

    def open(self, page: str, *, restore: bool = False) -> bool:
        """Show *page*; ``False``, after telling the user why, when it cannot.

        ``restore`` reopens the window the last version handed over on
        updating, where it was and on the page it showed.
        """
        with self._lock:
            if self._closed:
                return False
            self._quiet_checks = 0
            self._children = [child for child in self._children if child.poll() is None]
            # Its page counts as connected for up to a heartbeat more, and would be asked to show itself.
            ended = self._started and not self._children
        if not restore and not ended and self._present_running is not None:
            _let_the_shell_come_to_the_front()
            if self._present_running(page):
                _logger.info("Reopened warm UI shell on the %s page.", page)
                return True
        candidates = self._candidates()
        exe = next((path for path in candidates if path.is_file()), None)
        if exe is None:
            _logger.warning(
                "No UI shell found; looked for %s", ", ".join(str(path) for path in candidates),
            )
            self._notify(SHELL_NOT_BUILT)
            return False
        command = [
            *shell_command(exe),
            "--port", str(self._address.port),
            "--token", self._address.token,
            # So the window can let what we open for it come to the front.
            "--core-pid", str(os.getpid()),
            "--page", page,
        ]
        # Where the installer reports its progress and the window is handed over.
        if self._updates_dir is not None:
            command += ["--updates-dir", str(self._updates_dir)]
            if restore:
                command.append("--restore")
        child = self._start_shell(command, exe)
        if child is None:
            return False
        if not self._record_or_close(child):
            return False
        _logger.info("Opened the UI shell on the %s page.", page)
        return True

    def is_running(self) -> bool:
        with self._lock:
            children = list(self._children)
        return any(child.poll() is None for child in children)

    def rest_if_quiet(
        self,
        busy: bool,
        notify_quit: Callable[[], None],
        *,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        """Called once a minute: end the window's process once it has been closed for ten minutes and nothing is going on.

        ``open`` waits for the lock meanwhile. A window started before the old one is gone would hand
        its page to that one and exit, and the click would be lost.
        """
        with self._lock:
            live = [child for child in self._children if child.poll() is None]
            quiet = bool(live) and not busy and all(self._is_hidden(child.pid) for child in live)
            self._quiet_checks = self._quiet_checks + 1 if quiet else 0
            if self._quiet_checks <= _QUIET_MINUTES:  # the first one may come right after it was closed
                return
            self._quiet_checks = 0
            _notify_quit_quietly(notify_quit)
            _wait_then_terminate(live, _QUIET_GRACE_SECONDS, _QUIT_POLL_SECONDS, sleep, clock)
            # One that had to be terminated still runs for a moment. It counts as gone, however long that takes.
            _wait_for_exit(live, _QUIET_GRACE_SECONDS, _QUIT_POLL_SECONDS, sleep, clock)
            self._children.clear()
        _logger.info("The window was closed for %d minutes, so its process has ended.", _QUIET_MINUTES)

    def hand_over(
        self, *, sleep: Callable[[float], None] = time.sleep, clock: Callable[[], float] = time.monotonic,
    ) -> None:
        """Wait for the window to leave its place to the next version's, as an update asks it to, and end one that doesn't."""
        with self._lock:
            live = [child for child in self._children if child.poll() is None]
        _wait_then_terminate(live, _HANDOVER_SECONDS, _QUIT_POLL_SECONDS, sleep, clock)

    def close(
        self,
        *,
        notify_quit: Callable[[], None] | None = None,
        has_clients: Callable[[], bool] | None = None,
        timeout_seconds: float = _QUIT_GRACE_SECONDS,
        poll_seconds: float = _QUIT_POLL_SECONDS,
        client_flush_seconds: float = _CLIENT_FLUSH_SECONDS,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        """Close every UI shell window when the user quits Skryb."""
        with self._lock:
            self._closed = True
            live = [child for child in self._children if child.poll() is None]
            self._children.clear()
        connected = bool(has_clients()) if has_clients is not None else False
        if not live and not connected:
            return
        if notify_quit is not None:
            _notify_quit_quietly(notify_quit)
        if live:
            _wait_then_terminate(live, timeout_seconds, poll_seconds, sleep, clock)
        elif connected and client_flush_seconds > 0:
            sleep(client_flush_seconds)

    def _start_shell(self, command: list[str], exe: Path) -> ShellProcess | None:
        try:
            return self._spawn(command)
        except (OSError, ValueError):
            _logger.exception("Could not start the UI shell %s", exe)
            self._notify(SHELL_WOULD_NOT_START)
            return None

    def _record_or_close(self, child: ShellProcess) -> bool:
        with self._lock:
            if not self._closed:
                self._children.append(child)
                self._started = True
                return True
        _terminate_quietly(child)
        return False


def _notify_quit_quietly(notify_quit: Callable[[], None]) -> None:
    try:
        notify_quit()
    except Exception:
        _logger.exception("Could not notify the UI shell to close.")


def _wait_then_terminate(
    children: list[ShellProcess],
    timeout_seconds: float,
    poll_seconds: float,
    sleep: Callable[[float], None],
    clock: Callable[[], float],
) -> None:
    _wait_for_exit(children, timeout_seconds, poll_seconds, sleep, clock)
    for child in children:
        if child.poll() is None:
            _terminate_quietly(child)


def _wait_for_exit(
    children: list[ShellProcess],
    timeout_seconds: float,
    poll_seconds: float,
    sleep: Callable[[float], None],
    clock: Callable[[], float],
) -> None:
    deadline = clock() + max(0.0, timeout_seconds)
    while any(child.poll() is None for child in children):
        remaining = deadline - clock()
        if remaining <= 0:
            return
        sleep(min(poll_seconds, remaining))


def _terminate_quietly(child: ShellProcess) -> None:
    try:
        child.terminate()
    except OSError:
        _logger.debug("UI shell already exited before terminate.")


def wait_for_setup(
    root: Any, finished: Callable[[], bool], poll_ms: int = _SETUP_POLL_MS,
) -> None:
    """Keep GUI events flowing, as ``wait_window`` did, until *finished* says so.

    No closure holds the variable, so it is freed here on the GUI thread
    rather than by the cycle collector on whichever thread it runs on,
    which Tk refuses.
    """
    pump_once = getattr(root, "pump_once", None)
    if pump_once is not None:
        while not finished():
            pump_once(poll_ms)
        return
    import tkinter

    tick = tkinter.BooleanVar(master=root)
    while not finished():
        root.after(poll_ms, tick.set, True)
        root.wait_variable(tick)
