"""11. Starting Skryb again while it is open, hangs or closes."""

import ctypes
import subprocess
import threading
import time
from collections.abc import Callable
from ctypes import wintypes

from tools import (
    DICTATE, LOG_READY, START_MENU, assert_same_words, choose_by_the_clock, close_the_window, dictate, icon, icons, its_process, log, notepad, press,
    processes, say, skrybs, start_skryb, step, text_that_lands, until, user32, voice, wait_for_log, window_on_the_screen, windows,
)

FIRST = "The baker opens at seven and sells out of rye bread by ten."
MEANWHILE = "In the afternoon he paints small wooden boats for the harbour fair, and his neighbour the postman carries them down to the pier in a green wheelbarrow."
LINK = next(START_MENU.rglob("Skryb.lnk"))
kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
kernel32.OpenThread.restype = kernel32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
kernel32.GetThreadDescription.argtypes = [wintypes.HANDLE, ctypes.POINTER(ctypes.c_void_p)]
kernel32.LocalFree.argtypes = [ctypes.c_void_p]
for one in (kernel32.SuspendThread, kernel32.ResumeThread, kernel32.CloseHandle):
    one.argtypes = [wintypes.HANDLE]


def start_it_again(times: int) -> None:
    """By its entry in the Start menu, so many times in the same moment."""
    for _ in range(times):
        subprocess.Popen(["explorer.exe", str(LINK)])


def stand_still(thread: int) -> Callable[[], None]:
    """This thread does, and the others go on. What lets it go on, too."""
    handle = kernel32.OpenThread(0x0002, False, thread)  # THREAD_SUSPEND_RESUME
    assert handle and kernel32.SuspendThread(handle) == 0, "It doesn't stand still"
    return lambda: kernel32.ResumeThread(handle)


def let_it_hang() -> None:
    """The thread that has Skryb's icon and answers another start stands still."""
    stand_still(user32.GetWindowThreadProcessId(wintypes.HWND(user32.FindWindowW("SkrybTray", None)), None))


class _Thread(ctypes.Structure):
    _fields_ = [(name, wintypes.DWORD) for name in ("size", "usage", "id", "process", "priority", "more", "flags")]


def thread_called(name: str, process: int) -> int:
    """A thread of this process by the name Skryb gives it, as debuggers show it."""
    every, one = wintypes.HANDLE(kernel32.CreateToolhelp32Snapshot(0x0004, 0)), _Thread(ctypes.sizeof(_Thread))  # TH32CS_SNAPTHREAD
    found, is_one = [], kernel32.Thread32First(every, ctypes.byref(one))
    while is_one:
        if one.process == process:
            handle, its_name = wintypes.HANDLE(kernel32.OpenThread(0x0800, False, one.id)), ctypes.c_void_p()  # THREAD_QUERY_LIMITED_INFORMATION
            if handle and kernel32.GetThreadDescription(handle, ctypes.byref(its_name)) >= 0:
                if ctypes.wstring_at(its_name.value) == name:
                    found.append(one.id)
                kernel32.LocalFree(its_name)
            kernel32.CloseHandle(handle)
        is_one = kernel32.Thread32Next(every, ctypes.byref(one))
    kernel32.CloseHandle(every)
    assert len(found) == 1, f"Skryb has {len(found)} threads called {name}"
    return found[0]


for words in (FIRST, MEANWHILE):
    voice(words)

with step("While I dictate, it is started five times in the same moment: all five go by themselves, and what I say is written down"):
    if not icon():
        start_skryb()
    box, same = notepad(), its_process()
    press(*DICTATE)
    time.sleep(0.6)
    say(FIRST)
    start_it_again(times=5)
    say(MEANWHILE)
    until(lambda: skrybs() == [same], 15, "All five gone")
    until(window_on_the_screen, 15, "Skryb's window, as after every start while it is open")
    notepad()
    press(*DICTATE)
    assert_same_words(text_that_lands(box), FIRST, MEANWHILE)
    assert its_process() == same, "It is another Skryb"
    close_the_window()

with step("Skryb hangs, and I start it twice in a hurry: one takes the place of the one that hangs, the other goes by itself, and the shortcut works"):
    before, stuck, began = len(log()), its_process(), time.time()
    let_it_hang()
    start_it_again(times=2)
    until(lambda: its_process() not in (0, stuck) and icon(), 90, "Another Skryb by the clock")
    print(f"      another Skryb is there {time.time() - began:.0f} s after the start")
    wait_for_log(LOG_READY, before)
    until(lambda: skrybs() == [its_process()], 40, "One Skryb")
    print(f"      it is the only one after {time.time() - began:.0f} s")
    assert not windows("#32770", "Skryb"), "A message of Skryb's is on the screen"
    box = notepad()
    dictate(FIRST)
    assert_same_words(text_that_lands(box), FIRST)

with step("Skryb takes two seconds to close, and I open it meanwhile: another one is there as soon as it is gone, and the shortcut works"):
    before, closing = len(log()), its_process()
    goes_on = stand_still(thread_called("dictation", closing))  # Skryb waits for it before it goes, in case I still dictate
    choose_by_the_clock("Quit")
    threading.Timer(2, goes_on).start()
    start_it_again(times=1)
    until(lambda: len(processes("Skryb.exe")) == 2, 2, "The next one, while the first closes")
    until(lambda: closing not in processes("Skryb.exe"), 5, "The first one is gone")
    gone = time.time()
    until(lambda: its_process() and icon(), 10, "Another Skryb by the clock")
    print(f"      another Skryb is there {time.time() - gone:.1f} s after the first one was gone")
    wait_for_log(LOG_READY, before)
    box = notepad()
    dictate(FIRST)
    assert_same_words(text_that_lands(box), FIRST)
    assert skrybs() == [its_process()] and icons() == 1, f"{skrybs()}, and the icon is of {its_process()}"
    assert not window_on_the_screen(), "Its window has opened by itself"
