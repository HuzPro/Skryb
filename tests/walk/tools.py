"""What each part of the walk uses: its steps, keys and mouse, a voice, Notepad, Skryb's window and Skryb's log.

The walk is for a machine that is thrown away afterwards: it types, clicks and changes the registry.
"""

import atexit
import ctypes
import datetime
import difflib
import functools
import hashlib
import http.server
import json
import os
import re
import shutil
import socket
import ssl
import string
import subprocess
import sys
import threading
import time
import traceback
import wave
import winreg
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from ctypes import wintypes
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import numpy
import sounddevice
import trustme
from PIL import Image, ImageGrab
from playwright.sync_api import Error as PageError
from playwright.sync_api import Page, sync_playwright
from pycaw.constants import DEVICE_STATE, EDataFlow, ERole
from pycaw.utils import AudioUtilities

PART = Path(sys.argv[0]).stem
OUT = Path("walk-out").resolve()  # the workflow has put the installers there, and keeps the rest when a step is red
SOUNDS = OUT.with_name("walk-sounds")
DATA = Path(os.environ["APPDATA"]) / "Skryb"
APP = Path(os.environ["LOCALAPPDATA"]) / "Programs" / "Skryb"
START_MENU = Path(os.environ["APPDATA"]) / "Microsoft/Windows/Start Menu/Programs"
HOSTS = Path(os.environ["WINDIR"]) / "System32/drivers/etc/hosts"
PORT = 9222

# All that the walk waits for in Skryb's log, word for word, with … for what differs from time to time. Whether the program
# still writes each of them is checked by crates/core/tests/repo_contracts.rs, which reads the lines that begin with LOG_.
LOG_STARTS = "session-start id=… version="
LOG_READY = "Ready to transcribe after … ms."
LOG_READS_ON_THE_CARD = "phonon-2.5-english is ready after …s, run by native_parakeet."
LOG_READS_ON_THE_PROCESSOR = "phonon-2.5-english is ready after …s, run by cpu_parakeet."
LOG_COHERE_READS = "cohere-transcribe-2.0-nano is ready after …s, run by cpu_cohere."
LOG_BEGINS = "Recording started"
LOG_ENDS = "Recording stopped"
LOG_CALLED_OFF = "Recording cancelled."
LOG_HOOK_IS_BACK = "Put the keyboard hook back after missed input"
LOG_CARD_IS_LOST = "Your graphics card stopped answering"
LOG_MODEL_OF_ITS_OWN = "for the meeting: dictation uses another model."
LOG_API = "UI API: "
READY_IN_PYTHON = "Engine ready."  # as the Skryb up to 0.42 says it, for 0_from_python.py

OUT.mkdir(parents=True, exist_ok=True)
user32, kernel32, ntdll = ctypes.WinDLL("user32", use_last_error=True), ctypes.WinDLL("kernel32"), ctypes.WinDLL("ntdll")
user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))


def report(line: str, details: str = "") -> None:
    """Into the job's log, and into the page GitHub shows for the whole run."""
    print(line, *("      " + one for one in details.splitlines()), sep="\n", flush=True)
    if page := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(page, "a", encoding="utf-8") as file:
            file.write(f"{line}\n" + (f"  ```\n  {details.replace(chr(10), chr(10) + '  ')}\n  ```\n" if details else ""))


report(f"\n### {sys.modules['__main__'].__doc__}\n")


# --- Steps -------------------------------------------------------------------------------------------------------------


@contextmanager
def step(sentence: str, expects: tuple[str, ...] = ()) -> Iterator[None]:
    """One line of the walk. Whatever Skryb says went wrong meanwhile fails it, unless *expects* names it."""

    def unexpected() -> list[str]:
        return [what for what in what_went_wrong() if not any(name in what for name in expects)]

    began = time.time()
    WARNINGS.clear()
    try:
        yield
        time.sleep(0.3)
        wrong = unexpected()
        assert not wrong, "\n".join(wrong)
    except (Exception, KeyboardInterrupt) as error:
        what = "\n".join(dict.fromkeys([str(error).strip() or type(error).__name__, *unexpected(), *WARNINGS[-3:]]))
        report(f"- ❌ {sentence} ({time.time() - began:.0f} s)", what)
        keep_what_it_looked_like(sentence, what)
        start_afresh()
        raise SystemExit(1) from None
    report(f"- ✅ {sentence} ({time.time() - began:.0f} s)")


def keep_what_it_looked_like(sentence: str, what: str) -> None:
    """The screen, Skryb's logs, its settings and its window's words, so nobody has to run it again to understand it."""
    folder = OUT / PART
    folder.mkdir(exist_ok=True)
    (folder / "what-failed.txt").write_text(f"{sentence}\n\n{what}\n\n{traceback.format_exc()}", encoding="utf-8")
    ImageGrab.grab(all_screens=True, include_layered_windows=True).save(folder / "screen.png")
    for log in DATA.glob("diagnostics/*/session.log"):
        shutil.copy(log, folder / f"{log.parent.name}.log")
    if (DATA / "config.json").exists():
        shutil.copy(DATA / "config.json", folder)
    if _window and not _window.is_closed():
        (folder / "window.txt").write_text(_window.inner_text("body"), encoding="utf-8")


def start_afresh() -> None:
    """So that one red step isn't followed by others only because of it."""
    subprocess.run(["taskkill", "/f", "/im", "Skryb.exe"], capture_output=True, check=False)
    for hwnd, _ in windows(title="In front"):
        user32.PostMessageW(wintypes.HWND(hwnd), 0x0010, 0, 0)
    with suppress(Exception):
        start_skryb()
        what_went_wrong()


def until(question: Callable[[], Any], seconds: float, what: str) -> Any:
    """Ask again until the answer is yes; the answer."""
    end = time.time() + seconds
    while time.time() < end:
        if answer := question():
            return answer
        time.sleep(0.05)
    raise AssertionError(f"{what}: not within {seconds:.0f} s")


# --- The rule: nothing may go wrong unsaid ------------------------------------------------------------------------------

LOG: list[str] = []
SEEN: list[str] = []  # what went wrong on the screen since the last step
WARNINGS: list[str] = []  # from the log, in this step: no fault, but often the reason for one
_WHERE_I_WAS = OUT / "log-read-until.json"  # each part goes on where the one before it stopped
_read_so_far: dict[str, int] = json.loads(_WHERE_I_WAS.read_text()) if _WHERE_I_WAS.exists() else {}
_checked = 0
_API_ANSWER = re.compile(LOG_API + r'"?(\w+ [^ ?"]+)\S*(?: HTTP[^"]*")? ([45]\d\d)\b')


def log() -> list[str]:
    """Skryb's own log since this part began, over all its starts."""
    for path in sorted(DATA.glob("diagnostics/*/session.log"), key=lambda path: path.parent.name):
        with path.open("rb") as file:
            file.seek(_read_so_far.get(path.parent.name, 0))
            whole_lines = file.read().rpartition(b"\n")[0]
        if whole_lines:
            _read_so_far[path.parent.name] = _read_so_far.get(path.parent.name, 0) + len(whole_lines) + 1
            LOG.extend(whole_lines.decode("utf-8", "replace").splitlines())
    return LOG


def what_went_wrong() -> list[str]:
    """Since it was last asked: refused API calls, error lines in the log, error texts in the window, notices."""
    global _checked
    lines, wrong = log()[_checked:], []
    _checked += len(lines)
    _WHERE_I_WAS.write_text(json.dumps(_read_so_far))
    for line in lines:
        if answer := _API_ANSWER.search(line):
            wrong.append(f"{answer[1]} answered {answer[2]}")
        elif re.search(r" \[(ERROR|CRITICAL) *\] ", line):
            wrong.append(f"in the log: {line}")
        elif " [WARNING] " in line:
            WARNINGS.append(f"a warning in the log: {line[:300]}")
            print("     ", WARNINGS[-1])
    look_for_errors_in_the_window()
    wrong += SEEN
    SEEN.clear()
    wrong += [f"the {name} key is still down" for name, vk in STUCK_KEYS.items() if user32.GetAsyncKeyState(vk) & 0x8000]
    return list(dict.fromkeys(wrong))


def is_in(line: str, *words: str) -> bool:
    """Whether one of them is, with anything where it has …."""
    return any(re.search(".*".join(map(re.escape, one.split("…"))), line) for one in words)


def wait_for_log(words: str, since: int, seconds: float = 60, *others: str) -> str:
    """The first line with *words*, or with one of the others, after the first *since* lines."""
    return until(lambda: next((line for line in log()[since:] if is_in(line, words, *others)), None), seconds, f"“{words}” in Skryb's log")


# --- Windows ------------------------------------------------------------------------------------------------------------

_EACH_WINDOW = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
user32.SendMessageW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, ctypes.c_void_p]
user32.FindWindowExW.argtypes = [wintypes.HWND, wintypes.HWND, wintypes.LPCWSTR, wintypes.LPCWSTR]
user32.FindWindowExW.restype = user32.FindWindowW.restype = user32.GetForegroundWindow.restype = wintypes.HWND
user32.SendMessageW.restype = ctypes.c_ssize_t
user32.GetMenuItemCount.argtypes = [wintypes.HMENU]
user32.GetMenuStringW.argtypes = [wintypes.HMENU, wintypes.UINT, wintypes.LPWSTR, ctypes.c_int, wintypes.UINT]
user32.GetMenuItemRect.argtypes = [wintypes.HWND, wintypes.HMENU, wintypes.UINT, ctypes.c_void_p]
kernel32.OpenProcess.restype = kernel32.GetModuleHandleW.restype = wintypes.HANDLE
user32.SetWindowsHookExW.restype = ctypes.c_void_p
ntdll.NtSuspendProcess.argtypes = ntdll.NtResumeProcess.argtypes = kernel32.CloseHandle.argtypes = [wintypes.HANDLE]


def windows(kind: str = "", title: str = "") -> list[tuple[int, tuple[int, int, int, int]]]:
    """Every visible window of that class or with that title, with its place on the screen."""
    found: list[tuple[int, tuple[int, int, int, int]]] = []

    def look(hwnd: int, _: int) -> bool:
        name, text, box = ctypes.create_unicode_buffer(100), ctypes.create_unicode_buffer(100), wintypes.RECT()
        user32.GetClassNameW(wintypes.HWND(hwnd), name, 100)
        user32.GetWindowTextW(wintypes.HWND(hwnd), text, 100)
        if name.value == (kind or name.value) and text.value == (title or text.value) and user32.IsWindowVisible(wintypes.HWND(hwnd)):
            user32.GetWindowRect(wintypes.HWND(hwnd), ctypes.byref(box))
            found.append((hwnd, (box.left, box.top, box.right, box.bottom)))
        return True

    user32.EnumWindows(_EACH_WINDOW(look), 0)
    return found


def _powershell(script: str, **values: str) -> str:
    """Values go through the environment, so no text needs quoting."""
    return subprocess.run(["powershell", "-NoProfile", "-Command", script], env={**os.environ, **values}, capture_output=True, text=True, check=True).stdout


def shortcut_to(program: Path, arguments: str) -> Path:
    """A link that starts the program with these arguments, for the desktop to open."""
    link = OUT / f"{program.stem}.lnk"
    script = "$link = (New-Object -ComObject WScript.Shell).CreateShortcut($env:WALK_LINK); $link.TargetPath = $env:WALK_PROGRAM; $link.Arguments = $env:WALK_ARGUMENTS; $link.Save()"
    _powershell(script, WALK_LINK=str(link), WALK_PROGRAM=str(program), WALK_ARGUMENTS=arguments)
    return link


def open_as_a_person(what: Path | str) -> None:
    """Through the desktop, so it runs with a person's rights and not with this script's, which are an administrator's."""
    subprocess.run(["explorer.exe", str(what)], check=False)


def processes(name: str) -> list[int]:
    listed = subprocess.run(["tasklist", "/fi", f"imagename eq {name}", "/fo", "csv", "/nh"], capture_output=True, text=True, check=True).stdout
    return [int(line.split('","')[1]) for line in listed.splitlines() if line.startswith('"')]


def prepare_the_machine() -> None:
    """Room on the screen, nothing in the way on the desktop, and a port on which Skryb's window answers."""
    for kind in ("CASCADIA_HOSTING_WINDOW_CLASS", "ConsoleWindowClass"):  # GitHub's own agent; keys must never reach it
        for hwnd, _ in windows(kind):
            user32.ShowWindow(wintypes.HWND(hwnd), 6)
    for hwnd, _ in windows("#32770"):  # Windows itself, about a page file
        user32.PostMessageW(wintypes.HWND(hwnd), 0x0010, 0, 0)
    write_registry(winreg.HKEY_LOCAL_MACHINE, r"Software\Policies\Microsoft\Edge\WebView2\AdditionalBrowserArguments", "Skryb.exe", f"--remote-debugging-port={PORT}")


def write_registry(root: int, path: str, name: str, value: str) -> None:
    with winreg.CreateKey(root, path) as key:
        winreg.SetValueEx(key, name, 0, winreg.REG_SZ, value)


def _output_of(*command: str) -> str:
    return subprocess.run(command, check=True, capture_output=True, text=True).stdout


@contextmanager
def a_silent_server_for(address: str) -> Iterator[None]:
    """Meanwhile this machine is the one the file comes from. It takes every call and never says a word."""
    host = urlsplit(_output_of("curl.exe", "--silent", "--head", "--output", "NUL", "--write-out", "%{redirect_url}", address)).hostname
    before = HOSTS.read_text()
    with socket.create_server(("127.0.0.1", 443)):
        HOSTS.write_text(f"{before}\n127.0.0.1 {host}\n")
        _output_of("ipconfig", "/flushdns")
        try:
            yield
        finally:
            HOSTS.write_text(before)
            _output_of("ipconfig", "/flushdns")


def microphone_for_apps(answer: str) -> None:
    """"Allow" or "Deny", as with the three switches in Windows' settings under Privacy, Microphone."""
    store = r"Software\Microsoft\Windows\CurrentVersion\CapabilityAccessManager\ConsentStore\microphone"
    write_registry(winreg.HKEY_LOCAL_MACHINE, store, "Value", answer)
    write_registry(winreg.HKEY_CURRENT_USER, store, "Value", answer)
    write_registry(winreg.HKEY_CURRENT_USER, store + r"\NonPackaged", "Value", answer)


# --- Keys and mouse ----------------------------------------------------------------------------------------------------


class _Keyboard(ctypes.Structure):
    _fields_ = [("vk", wintypes.WORD), ("scan", wintypes.WORD), ("flags", wintypes.DWORD), ("time", wintypes.DWORD), ("extra", ctypes.c_size_t)]


class _Mouse(ctypes.Structure):
    _fields_ = [("x", wintypes.LONG), ("y", wintypes.LONG), ("data", wintypes.DWORD), ("flags", wintypes.DWORD), ("time", wintypes.DWORD), ("extra", ctypes.c_size_t)]


class _Either(ctypes.Union):
    _fields_ = [("keyboard", _Keyboard), ("mouse", _Mouse)]


class _Input(ctypes.Structure):
    _fields_ = [("type", wintypes.DWORD), ("of", _Either)]


CTRL, ALT, SHIFT, WIN, ESC, ENTER, MIDDLE_BUTTON = 0x11, 0x12, 0x10, 0x5B, 0x1B, 0x0D, 0x04
STUCK_KEYS = {"Ctrl": CTRL, "Alt": ALT, "Shift": SHIFT, "Windows": WIN, "space": ord(" "), **{letter: ord(letter) for letter in string.ascii_uppercase}}
DICTATE = (CTRL, ALT, ord("M"))


def _send(one: _Input) -> None:
    assert user32.SendInput(1, ctypes.byref(one), ctypes.sizeof(_Input)) == 1, "Windows refused a key press"


def key(vk: int, up: bool = False) -> None:
    if vk == MIDDLE_BUTTON:
        _send(_Input(0, _Either(mouse=_Mouse(0, 0, 0, 0x40 if up else 0x20, 0, 0))))
        return
    _send(_Input(1, _Either(keyboard=_Keyboard(vk, user32.MapVirtualKeyW(vk, 0), 2 if up else 0, 0, 0))))


@contextmanager
def held(*keys: int) -> Iterator[None]:
    """Down one after the other, up in reverse; the last one repeats meanwhile, as a key does under a finger."""
    let_go = threading.Event()

    def repeat() -> None:
        let_go.wait(0.4)
        while not let_go.wait(0.033) and keys[-1] != MIDDLE_BUTTON:
            key(keys[-1])

    for vk in keys:
        key(vk)
        time.sleep(0.02)
    finger = threading.Thread(target=repeat)
    finger.start()
    try:
        yield
    finally:
        let_go.set()
        finger.join()
        for vk in reversed(keys):
            key(vk, up=True)
            time.sleep(0.01)


def press(*keys: int) -> None:
    with held(*keys):
        time.sleep(0.05)


def type_text(text: str) -> None:
    for letter in text:
        for flag in (4, 4 | 2):  # KEYEVENTF_UNICODE, then up
            _send(_Input(1, _Either(keyboard=_Keyboard(0, ord(letter), flag, 0, 0))))
        time.sleep(0.01)


def type_fast(text: str) -> None:
    """With the keys themselves, and as quick typists do: the next one is down before the last one is up."""
    last = None
    for letter in text:
        vk, with_shift = user32.VkKeyScanW(ord(letter)) & 0xFF, user32.VkKeyScanW(ord(letter)) >> 8 & 1
        if last == vk or with_shift and last:
            key(last, up=True)
            last = None
        if with_shift:
            key(SHIFT)
        key(vk)
        if last:
            key(last, up=True)
        if with_shift:
            key(SHIFT, up=True)
        last = vk
        time.sleep(0.03)
    key(last, up=True)


def click(x: float, y: float, right: bool = False) -> None:
    user32.SetCursorPos(int(x), int(y))
    time.sleep(0.15)
    for flag in (8, 16) if right else (2, 4):
        _send(_Input(0, _Either(mouse=_Mouse(0, 0, 0, flag, 0, 0))))
        time.sleep(0.04)


def drag(start: tuple[int, int], end: tuple[int, int]) -> None:
    """With the left button, as slowly as a hand does it."""
    user32.SetCursorPos(*start)
    time.sleep(0.15)
    _send(_Input(0, _Either(mouse=_Mouse(0, 0, 0, 2, 0, 0))))
    for n in range(1, 21):
        time.sleep(0.02)
        user32.SetCursorPos(*(int(a + (b - a) * n / 20) for a, b in zip(start, end, strict=True)))
    time.sleep(0.2)
    _send(_Input(0, _Either(mouse=_Mouse(0, 0, 0, 4, 0, 0))))
    time.sleep(0.2)


# --- A voice -----------------------------------------------------------------------------------------------------------

DAVID, ZIRA = "Microsoft David Desktop", "Microsoft Zira Desktop"
_SPEAK = """
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Speech
$voice = New-Object System.Speech.Synthesis.SpeechSynthesizer
$format = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(48000, 'Sixteen', 'Mono')
while ($null -ne ($line = [Console]::In.ReadLine())) {
    $job = $line | ConvertFrom-Json
    $voice.SelectVoice($job.who)
    $voice.SetOutputToWaveFile($job.file, $format)
    $voice.Speak($job.words)
    $voice.SetOutputToNull()
    [Console]::Out.WriteLine('OK')
    [Console]::Out.Flush()
}
$voice.Dispose()
"""
_speaker_process: subprocess.Popen[str] | None = None


def _finish_speaker(process: subprocess.Popen[str]) -> None:
    if process.stdin is not None:
        process.stdin.close()
    process.wait(timeout=5)


def _close_speaker() -> None:
    global _speaker_process
    process, _speaker_process = _speaker_process, None
    if process is None:
        return
    try:
        _finish_speaker(process)
    except (OSError, subprocess.TimeoutExpired):
        process.kill()
        process.wait(timeout=5)
    for stream in (process.stdout, process.stderr):
        if stream is not None:
            stream.close()


def _speaker() -> subprocess.Popen[str]:
    global _speaker_process
    if _speaker_process is None or _speaker_process.poll() is not None:
        _speaker_process = subprocess.Popen(
            ["powershell", "-NoProfile", "-Command", _SPEAK],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="ascii",
        )
    return _speaker_process


atexit.register(_close_speaker)


def voice(words: str, who: str = ZIRA) -> Path:
    """The words as a sound file, spoken by a voice that comes with Windows."""
    file = SOUNDS / f"{hashlib.md5((who + words).encode()).hexdigest()}.wav"
    if not file.exists():
        file.parent.mkdir(exist_ok=True)
        process = _speaker()
        assert process.stdin is not None and process.stdout is not None
        process.stdin.write(json.dumps({"who": who, "file": str(file), "words": words}, ensure_ascii=True) + "\n")
        process.stdin.flush()
        if process.stdout.readline().strip() != "OK":
            error = process.stderr.read().strip() if process.stderr is not None else ""
            _close_speaker()
            file.unlink(missing_ok=True)
            raise RuntimeError(f"Windows speech synthesis failed: {error or 'speaker exited unexpectedly'}")
    return file


# Two cables: what goes into one end of the first comes out of Skryb's microphone. The second is where the PC plays its own sound.
MICROPHONE, LOUDSPEAKER = "VB-Audio Virtual Cable", "VB-Audio Hi-Fi Cable"


def cable(name: str, end: str) -> int:
    """The number of its end to play into ("output") or to record from ("input")."""
    wasapi = next(n for n, api in enumerate(sounddevice.query_hostapis()) if "WASAPI" in api["name"])
    return next(n for n, one in enumerate(sounddevice.query_devices())
                if one["hostapi"] == wasapi and one[f"max_{end}_channels"] and name in one["name"] and "16 Ch" not in one["name"])


def make_it_windows_own_microphone(name: str) -> None:
    """The one for every app that doesn't ask for another, as chosen in Windows' settings under Sound."""
    one = next(one for one in AudioUtilities.GetAllDevices(EDataFlow.eCapture.value, DEVICE_STATE.ACTIVE.value) if name in one.FriendlyName)
    AudioUtilities.SetDefaultDevice(one.id, [ERole.eConsole, ERole.eMultimedia, ERole.eCommunications])


def what_the_loudspeaker_plays(seconds: float) -> float:
    """The loudest moment, from 0 to 1."""
    end = cable(LOUDSPEAKER, "input")
    rate = int(sounddevice.query_devices(end)["default_samplerate"])
    return float(numpy.abs(sounddevice.rec(int(rate * seconds), rate, channels=2, device=end, blocking=True)).max())


def say(words: str, who: str = ZIRA, to: str = MICROPHONE) -> None:
    """Out loud, into the microphone, or as something the PC plays."""
    with wave.open(str(voice(words, who))) as file:
        rate, sound = file.getframerate(), numpy.frombuffer(file.readframes(file.getnframes()), numpy.int16)
    with sounddevice.OutputStream(rate, device=cable(to, "output"), channels=2, dtype="int16") as output:
        output.write(numpy.repeat(sound[:, None], 2, axis=1))
        time.sleep(output.latency)


def assert_same_words(text: str, *said: str) -> None:
    """The text has what was said: all of it, in order, and once. A recogniser may get one word in ten wrong."""
    got, wanted = (re.findall(r"[a-z0-9]+", words.lower().replace("'", "").replace("’", "")) for words in (text, " ".join(said)))
    kept = sum(block.size for block in difflib.SequenceMatcher(None, wanted, got, autojunk=False).get_matching_blocks())
    wrong = max(1, len(wanted) // 10)
    assert kept >= len(wanted) - wrong and len(got) <= len(wanted) + wrong, f"It said “{' '.join(said)}”, and the text is “{text}”"


# --- Notepad -----------------------------------------------------------------------------------------------------------


def notepad() -> int:
    """An empty Notepad in front with the cursor in it; the window its text is in."""
    if not windows("Notepad"):
        open_as_a_person(Path(os.environ["WINDIR"]) / "notepad.exe")
    hwnd, _ = until(lambda: windows("Notepad"), 20, "Notepad on the screen")[0]
    user32.ShowWindow(wintypes.HWND(hwnd), 9)
    user32.MoveWindow(wintypes.HWND(hwnd), 60, 60, 900, 480, True)
    time.sleep(0.5)
    box = user32.FindWindowExW(hwnd, None, "Edit", None)
    user32.SendMessageW(box, 0x000C, 0, ctypes.create_unicode_buffer(""))  # WM_SETTEXT
    click_into_notepad()
    return box


def click_into_notepad() -> None:
    click(120, 300)  # left of Skryb's window, which may be open in the middle
    until(lambda: user32.GetForegroundWindow() == windows("Notepad")[0][0], 5, "Notepad in front")


def text_in(box: int) -> str:
    length = user32.SendMessageW(box, 0x000E, 0, None)  # WM_GETTEXTLENGTH
    text = ctypes.create_unicode_buffer(length + 1)
    user32.SendMessageW(box, 0x000D, length + 1, text)  # WM_GETTEXT
    return text.value.replace("\r\n", "\n")


class InFront:
    """A window of the walk's own with a box to write in, which notes the keys and middle clicks that Skryb lets through to it."""

    def __init__(self) -> None:
        self._notes, self._read = OUT / "in-front.jsonl", 0
        self._notes.unlink(missing_ok=True)
        its_code = Path(__file__).with_name("in_front.py")
        open_as_a_person(shortcut_to(Path(sys.executable).with_name("pythonw.exe"), f'"{its_code}" "{self._notes}"'))
        self._hwnd, _ = until(lambda: windows(title="In front"), 20, "The walk's own window")[0]
        self.come_back()

    def step_aside(self) -> None:
        user32.ShowWindow(wintypes.HWND(self._hwnd), 6)

    def come_back(self) -> None:
        user32.ShowWindow(wintypes.HWND(self._hwnd), 9)
        time.sleep(0.5)
        click(120, 300)
        until(lambda: user32.GetForegroundWindow() == self._hwnd, 5, "The walk's own window in front")

    def text(self) -> str:
        return next((one["text"] for one in reversed(self._noted()) if "text" in one), "")

    def keys(self) -> list[int]:
        """Each time one went down in it, since this was last asked. All of them have come up again."""
        noted = self._noted()
        since, self._read = [one for one in noted[self._read:] if "key" in one], len(noted)
        still_down = [vk for vk, is_down in {one["key"]: one["down"] for one in since}.items() if is_down]
        assert not still_down, f"Still down in the program in front: {still_down}"
        return [one["key"] for one in since if one["down"]]

    def close(self) -> None:
        user32.PostMessageW(wintypes.HWND(self._hwnd), 0x0010, 0, 0)

    def _noted(self) -> list[dict[str, Any]]:
        return [json.loads(line) for line in self._notes.read_text(encoding="utf-8").splitlines()] if self._notes.exists() else []


class _Focus(ctypes.Structure):
    _fields_ = [
        ("size", wintypes.DWORD), ("flags", wintypes.DWORD), ("active", wintypes.HWND), ("focus", wintypes.HWND), ("capture", wintypes.HWND),
        ("menu", wintypes.HWND), ("moved", wintypes.HWND), ("caret", wintypes.HWND), ("caret_at", wintypes.RECT),
    ]


def choose_in_windows_file_dialog(file: Path) -> None:
    """Type its name and look at what is there before Enter: while the dialog comes up, it can lose the first letters."""

    def typed() -> bool:
        front, kind = _Focus(ctypes.sizeof(_Focus)), ctypes.create_unicode_buffer(100)
        user32.GetGUIThreadInfo(0, ctypes.byref(front))
        user32.GetClassNameW(wintypes.HWND(front.focus), kind, 100)
        if kind.value != "Edit":
            return False
        user32.SendMessageW(front.focus, 0x000C, 0, ctypes.create_unicode_buffer(""))  # WM_SETTEXT
        type_text(str(file))
        time.sleep(0.3)
        return text_in(front.focus) == str(file)

    until(lambda: windows("#32770"), 10, "Windows' file dialog")
    until(typed, 20, "The name of the file in Windows' dialog")
    press(ENTER)


def text_that_lands(box: int, seconds: float = 30) -> str:
    """What comes into the box, and whatever still follows within a moment."""
    until(lambda: text_in(box), seconds, "a text in Notepad")
    time.sleep(1.5)
    return text_in(box)


_PASSWORD_BOX = """
Add-Type -AssemblyName System.Windows.Forms
$window = New-Object Windows.Forms.Form -Property @{ Text = 'Sign in'; StartPosition = 'Manual'; Location = '480, 160'; TopMost = $true }
$window.Controls.Add((New-Object Windows.Forms.TextBox -Property @{ UseSystemPasswordChar = $true; Dock = 'Top' }))
[void]$window.ShowDialog()
"""


@contextmanager
def a_password_box() -> Iterator[None]:
    """Meanwhile there is a small window with one, and the cursor is in it."""
    script = OUT / "password-box.ps1"
    script.write_text(_PASSWORD_BOX, encoding="utf-8")
    powershell = Path(os.environ["WINDIR"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
    open_as_a_person(shortcut_to(powershell, f'-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File "{script}"'))
    hwnd, (left, top, _, _) = until(lambda: windows(title="Sign in"), 30, "The window with the password box")[0]
    time.sleep(0.5)
    click(left + 80, top + 42)
    until(lambda: user32.GetForegroundWindow() == hwnd, 5, "The password box in front")
    try:
        yield
    finally:
        user32.PostMessageW(wintypes.HWND(hwnd), 0x0010, 0, 0)


def clipboard() -> str:
    return _powershell("Get-Clipboard -Raw").strip()


def put_on_the_clipboard(text: str) -> None:
    _powershell("Set-Clipboard $env:WALK_TEXT", WALK_TEXT=text)


# --- Skryb -------------------------------------------------------------------------------------------------------------


class _IconId(ctypes.Structure):
    _fields_ = [("size", wintypes.DWORD), ("hwnd", wintypes.HWND), ("id", wintypes.UINT), ("guid", ctypes.c_byte * 16)]


def icon() -> tuple[float, float] | None:
    """Where Skryb's icon by the clock is, or None while there isn't one."""
    asked = _IconId(ctypes.sizeof(_IconId), user32.FindWindowW("SkrybTray", None), 1)
    box = wintypes.RECT()
    if not asked.hwnd or ctypes.windll.shell32.Shell_NotifyIconGetRect(ctypes.byref(asked), ctypes.byref(box)):
        return None
    return (box.left + box.right) / 2, (box.top + box.bottom) / 2


def its_process() -> int:
    """The number of the Skryb whose icon that is, or 0."""
    process = wintypes.DWORD()
    user32.GetWindowThreadProcessId(wintypes.HWND(user32.FindWindowW("SkrybTray", None)), ctypes.byref(process))
    return process.value


def skrybs() -> list[int]:
    """Every Skryb that runs or waits for its turn, by its number. Its window is a process of its own, and not meant."""
    listed = _powershell("Get-CimInstance Win32_Process -Filter \"Name='Skryb.exe'\" | ForEach-Object { \"$($_.ProcessId) $($_.CommandLine)\" }")
    return [int(line.split()[0]) for line in listed.splitlines() if line and "--settings-window" not in line]


_NAMES_BY_THE_CLOCK = """
Add-Type -AssemblyName UIAutomationClient, UIAutomationTypes
$every = [System.Windows.Automation.Condition]::TrueCondition
foreach ($bar in [System.Windows.Automation.AutomationElement]::RootElement.FindAll('Children', $every)) {
    if ($bar.Current.ClassName -notin 'Shell_TrayWnd', 'TopLevelWindowForOverflowXamlIsland') { continue }
    foreach ($one in $bar.FindAll('Descendants', $every)) { "$($one.Current.ClassName) $($one.Current.AutomationId) | $($one.Current.Name)" }
}
"""


def icons() -> int:
    """How many icons of Skryb's there are by the clock, as a screen reader finds them. One that was left behind is there, too."""
    return sum("NotifyItemIcon | Skryb" in name for name in _powershell(_NAMES_BY_THE_CLOCK).splitlines())


def icon_picture() -> bytes:
    x, y = icon()
    return ImageGrab.grab((int(x) - 10, int(y) - 10, int(x) + 10, int(y) + 10)).tobytes()


def _read_registry_value(key: winreg.HKEYType, name: str) -> Any:
    return winreg.QueryValueEx(key, name)[0]


def _registry_value(key: winreg.HKEYType, name: str) -> Any:
    try:
        return _read_registry_value(key, name)
    except OSError:
        return None


_ICONS = r"Control Panel\NotifyIconSettings"


def pinned() -> dict[str, bool]:
    """Each icon that Windows knows of Skryb's, and whether it is on the taskbar and not behind the arrow."""
    found = {}
    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, _ICONS) as icons:
        for n in range(winreg.QueryInfoKey(icons)[0]):
            name = winreg.EnumKey(icons, n)
            with winreg.OpenKey(icons, name) as one:
                its_program = _registry_value(one, "ExecutablePath")
                if isinstance(its_program, str) and its_program.endswith("Skryb.exe"):
                    found[name] = _registry_value(one, "IsPromoted") == 1
    return found


def put_the_icon_on_the_taskbar() -> None:
    """As if it had been dragged out from behind the arrow, where Windows puts every new icon."""
    known = until(pinned, 10, "Skryb's icon in Windows' list of icons")
    behind_the_arrow = [name for name, is_pinned in known.items() if not is_pinned]
    for name in behind_the_arrow:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, rf"{_ICONS}\{name}", 0, winreg.KEY_SET_VALUE) as one:
            winreg.SetValueEx(one, "IsPromoted", 0, winreg.REG_DWORD, 1)
    if behind_the_arrow:
        time.sleep(1.5)


def start_skryb(seconds: float = 60) -> None:
    """By its entry in the Start menu, until it can write."""
    began, before = time.time(), len(log())
    open_as_a_person(next(START_MENU.rglob("Skryb.lnk")))
    wait_for_log(LOG_READY, before, seconds, READY_IN_PYTHON)
    print(f"      Skryb was ready {time.time() - began:.1f} s after its start")
    until(icon, 10, "Skryb's icon by the clock")
    put_the_icon_on_the_taskbar()


def its_folder() -> Path:
    """Where the version lies that the next start runs. It is called what the version is."""
    return APP / (APP / "starts.txt").read_text(encoding="utf-8").split()[0]


@contextmanager
def held_up(seconds: float) -> Iterator[None]:
    """From now on Skryb stands still for so long, as a program does that waits for a disk or for its memory."""
    all_of_it = [kernel32.OpenProcess(0x0800, False, process) for process in processes("Skryb.exe")]  # PROCESS_SUSPEND_RESUME
    goes_on = threading.Timer(seconds, lambda: [ntdll.NtResumeProcess(process) for process in all_of_it])
    for process in all_of_it:
        ntdll.NtSuspendProcess(process)
    goes_on.start()
    try:
        yield
    finally:
        goes_on.join()
        for process in all_of_it:
            kernel32.CloseHandle(process)


@contextmanager
def unasked() -> Iterator[None]:
    """From now on no other program's keyboard hook is asked about a key, as after Windows has taken it out: this one is newer and passes nothing on."""
    hook_type = ctypes.WINFUNCTYPE(ctypes.c_ssize_t, ctypes.c_int, wintypes.WPARAM, wintypes.LPARAM)
    thread, is_in, keep_nothing = [], threading.Event(), hook_type(lambda *_: 0)

    def listen() -> None:
        thread.append(kernel32.GetCurrentThreadId())
        hook = user32.SetWindowsHookExW(13, keep_nothing, wintypes.HMODULE(kernel32.GetModuleHandleW(None)), 0)  # WH_KEYBOARD_LL
        assert hook, ctypes.get_last_error()
        is_in.set()
        while user32.GetMessageW(ctypes.byref(wintypes.MSG()), None, 0, 0) > 0:
            pass
        user32.UnhookWindowsHookEx(ctypes.c_void_p(hook))

    listener = threading.Thread(target=listen)
    listener.start()
    assert is_in.wait(5)
    try:
        yield
    finally:
        user32.PostThreadMessageW(thread[0], 0x0012, 0, 0)  # WM_QUIT
        listener.join()


def settings() -> dict[str, object]:
    """Everything I can set, by its file and name, and my names and replacements."""
    found: dict[str, object] = {}

    def collect(name: str, value: Any) -> None:
        if isinstance(value, dict) and value:
            for one, its_value in value.items():
                collect(f"{name}, {one}", its_value)
        elif not name.startswith("config.json, hardware"):  # what Skryb has found out about the PC, and every version anew
            found[name] = value

    for file in ("config.json", "dictionary.json", "people.json"):
        if (DATA / file).exists():
            collect(file, json.loads((DATA / file).read_text(encoding="utf-8")))
    return found


def assert_settings_are(before: dict[str, object]) -> None:
    now = settings()
    changed = [f"{name}: it was {value!r}, and is {now.get(name)!r}" for name, value in before.items() if now.get(name) != value]
    assert not changed, "\n".join(changed)


def quit_skryb() -> None:
    choose_by_the_clock("Quit")
    until(lambda: not processes("Skryb.exe"), 20, "No Skryb left")
    window_is_gone()


def menu_by_the_clock() -> dict[str, tuple[float, float]]:
    """A right click on Skryb's icon: the lines of its menu, and where each is."""
    click(*icon(), right=True)
    menu = until(lambda: windows("#32768"), 5, "The menu by the clock")[0][0]
    time.sleep(0.3)
    items, handle = {}, user32.SendMessageW(menu, 0x01E1, 0, None)  # MN_GETHMENU
    for n in range(user32.GetMenuItemCount(handle)):
        text, box = ctypes.create_unicode_buffer(200), wintypes.RECT()
        user32.GetMenuStringW(handle, n, text, 200, 0x400)
        user32.GetMenuItemRect(None, handle, n, ctypes.byref(box))
        if text.value:
            items[text.value] = (box.left + box.right) / 2, (box.top + box.bottom) / 2
    return items


def choose_by_the_clock(label: str) -> None:
    menu = menu_by_the_clock()
    assert label in menu, f"“{label}” isn't in the menu by the clock: {list(menu)}"
    click(*menu[label])


def dictate(words: str, to: str = MICROPHONE, shortcut: tuple[int, ...] = DICTATE) -> None:
    """Tap the shortcut, say it, tap again."""
    voice(words)
    press(*shortcut)
    time.sleep(0.6)
    say(words, to=to)
    time.sleep(0.4)
    press(*shortcut)


# --- A GitHub of its own ------------------------------------------------------------------------------------------------

_SITE = OUT.with_name("walk-github")
_github: http.server.ThreadingHTTPServer | None = None


class _Downloads(http.server.SimpleHTTPRequestHandler):
    """Gives a part of a file to whoever asks for one, as Skryb does."""

    def do_GET(self) -> None:
        file, part = Path(self.translate_path(self.path)), re.fullmatch(r"bytes=(\d+)-(\d*)", self.headers.get("Range", ""))
        if not part or not file.is_file():
            super().do_GET()
            return
        size = file.stat().st_size
        first, last = int(part[1]), min(int(part[2] or size - 1), size - 1)
        if first > last:
            self.send_error(416)
            return
        self.send_response(206)
        self.send_header("Content-Range", f"bytes {first}-{last}/{size}")
        self.send_header("Content-Length", str(last - first + 1))
        self.end_headers()
        with file.open("rb") as content:
            content.seek(first)
            left = last - first + 1
            while left:
                sent = content.read(min(left, 1 << 20))
                self.wfile.write(sent)
                left -= len(sent)

    def log_message(self, *_: object) -> None:
        pass


def cut_off_github() -> None:
    """From now on this machine is github.com, and until play_github nobody answers there."""
    if "github.com" not in HOSTS.read_text():
        with HOSTS.open("a") as file:
            file.write("\n127.0.0.1 github.com\n")
        _output_of("ipconfig", "/flushdns")


def play_github(setup: Path) -> str:
    """This machine answers for github.com, with one release: this setup, and the latest.json that its build has put beside it. Its version."""
    global _github
    version = setup.stem.rpartition("-")[2]
    release, latest = (_SITE / "HuzPro/Skryb/releases" / one for one in (f"download/v{version}", "latest/download"))
    for folder, file in ((release, setup), (latest, setup.with_name("latest.json"))):
        folder.mkdir(parents=True, exist_ok=True)
        shutil.copy(file, folder)
    if _github:
        return version

    authority = trustme.CA()
    its_certificate = _SITE / "authority.pem"
    authority.cert_pem.write_to_path(str(its_certificate))
    _output_of("certutil", "-f", "-addstore", "Root", str(its_certificate))
    if everyone_else := next(APP.glob("*/Lib/site-packages/certifi/cacert.pem"), None):  # a Skryb in Python doesn't ask Windows whom to trust
        trusted = _SITE / "trusted.pem"
        trusted.write_bytes(everyone_else.read_bytes() + authority.cert_pem.bytes())
        _output_of("setx", "REQUESTS_CA_BUNDLE", str(trusted))
    cut_off_github()

    _github = http.server.ThreadingHTTPServer(("127.0.0.1", 443), functools.partial(_Downloads, directory=str(_SITE)))
    secured = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    authority.issue_cert("github.com").configure_cert(secured)
    _github.socket = secured.wrap_socket(_github.socket, server_side=True)
    threading.Thread(target=_github.serve_forever, daemon=True).start()
    return version


# --- Its window --------------------------------------------------------------------------------------------------------

_playwright: Any = None
_window: Page | None = None
_WATCH_FOR_ERRORS = """() => {
  if (window.walkErrors) return;
  window.walkErrors = [];
  const look = () => {
    for (const e of document.querySelectorAll('[role=alert], .text-destructive')) {
      const words = (e.innerText || '').trim();  // an icon has none
      if (/[a-z]{2}/i.test(words) && !e.closest('button, [role=menuitem], .pill') && !window.walkErrors.includes(words)) window.walkErrors.push(words);
    }
  };
  new MutationObserver(look).observe(document, {subtree: true, childList: true, characterData: true, attributes: true, attributeFilter: ['class', 'role']});
  look();
}"""


def window(seconds: float = 30) -> Page:
    """Skryb's window, to read and to click."""
    global _playwright, _window
    if _window and not _window.is_closed():
        return _window
    _playwright = _playwright or sync_playwright().start()

    def connect() -> Page | None:
        try:
            pages = _playwright.chromium.connect_over_cdp(f"http://127.0.0.1:{PORT}").contexts[0].pages
        except PageError:
            return None
        return next((page for page in pages if "tauri" in page.url), None)

    _window = until(connect, seconds, "Skryb's window")
    _window.set_default_timeout(15_000)
    _window.on("pageerror", lambda error: SEEN.append(f"the window's own code failed: {error}"))
    _window.wait_for_selector("h1")
    _window.evaluate(_WATCH_FOR_ERRORS)
    return _window


def look_for_errors_in_the_window() -> None:
    """Every error text it has shown since the last look, even one that is gone again."""
    if _window and not _window.is_closed():
        try:
            SEEN.extend(f"in the window: {words}" for words in _window.evaluate("() => window.walkErrors.splice(0)"))
        except PageError:
            pass  # it closed in between


def open_skryb() -> Page:
    """A click on its icon by the clock, as a person does."""
    click(*until(icon, 10, "Skryb's icon by the clock"))  # for a moment it has no place while Windows moves it
    return window()


def go_to(page_name: str, mode: str = "") -> Page:
    """Click a page's name on the left, of Dictation or of Meetings."""
    page = window()
    if mode:
        page.get_by_role("radiogroup", name="Mode").get_by_role("radio", name=re.compile(f"^{mode}")).click()
        time.sleep(0.5)
    link = page.locator("aside").first.get_by_role("link", name=page_name, exact=True)
    if link.get_attribute("aria-current") != "page":
        page.evaluate("() => document.querySelector('h1')?.setAttribute('data-walk', 'the page before')")
        link.click()
        page.locator("h1[data-walk]").wait_for(state="detached")
    page.get_by_role("heading", level=1).wait_for()
    return page


def save_settings() -> None:
    """The bar at the bottom, until it is gone again."""
    page = window()
    page.get_by_role("button", name="Save", exact=True).click()
    page.locator("[role=status][inert]").wait_for(state="attached")


def close_the_window() -> None:
    look_for_errors_in_the_window()
    window().get_by_role("button", name="Close", exact=True).click()
    window_is_gone()


def window_on_the_screen() -> bool:
    return any(right - left > 300 for _, (left, _, right, _) in windows(title="Skryb"))


def window_is_gone(seconds: float = 15) -> None:
    global _window
    until(lambda: not window_on_the_screen(), seconds, "Skryb's window closed")
    _window = None


# --- Notices -----------------------------------------------------------------------------------------------------------


def _watch_for_notices() -> None:
    """Skryb's messages above the pill are drawn, not written: a picture of each. The ones that warn have an amber dot in front."""
    shown: set[tuple[int, int]] = set()
    while True:
        now = {(hwnd, right - left) for hwnd, (left, _, right, _) in windows("SkrybRecordingOverlay") if right - left > 300}  # the pill is narrower
        for hwnd, width in now - shown:
            time.sleep(0.5)  # until it has faded in, and moved up if the pill is there
            place = dict(windows("SkrybRecordingOverlay")).get(hwnd)
            if place is None:  # gone again already
                continue
            picture = ImageGrab.grab(place, all_screens=True, include_layered_windows=True)
            name = f"{PART}-notice-{datetime.datetime.now():%H%M%S}.png"
            picture.save(OUT / name)
            if has_an_amber_dot(picture):
                SEEN.append(f"a warning above the pill, see {name}")
            else:
                print(f"      a notice, see {name}")
        shown = now
        time.sleep(0.1)


def has_an_amber_dot(notice: Image.Image) -> bool:
    red, green, blue = numpy.asarray(notice.convert("RGB"), int)[:, :40].transpose(2, 0, 1)
    return bool(((red > green + 40) & (green > blue + 20)).sum() > 20)


threading.Thread(target=_watch_for_notices, daemon=True).start()
