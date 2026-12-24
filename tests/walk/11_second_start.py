"""11. Starting Skryb again while it is open."""

import ctypes
import subprocess
import time
from ctypes import wintypes

from tools import (
    DICTATE, START_MENU, assert_same_words, close_the_window, dictate, icon, its_process, log, notepad, press, say, skrybs, start_skryb, step, text_that_lands,
    until, user32, voice, wait_for_log, window_on_the_screen, windows,
)

FIRST = "The baker opens at seven and sells out of rye bread by ten."
MEANWHILE = "In the afternoon he paints small wooden boats for the harbour fair, and his neighbour the postman carries them down to the pier in a green wheelbarrow."
LINK = next(START_MENU.rglob("Skryb.lnk"))


def start_it_again(times: int) -> None:
    """By its entry in the Start menu, so many times in the same moment."""
    for _ in range(times):
        subprocess.Popen(["explorer.exe", str(LINK)])


def let_it_hang() -> None:
    """The thread that has Skryb's icon and answers another start stands still. The others go on."""
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.OpenThread.restype = wintypes.HANDLE
    its_thread = user32.GetWindowThreadProcessId(wintypes.HWND(user32.FindWindowW("SkrybTray", None)), None)
    assert kernel32.SuspendThread(wintypes.HANDLE(kernel32.OpenThread(2, False, its_thread))) == 0, "It doesn't stand still"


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
    wait_for_log("Engine ready.", before)
    until(lambda: skrybs() == [its_process()], 40, "One Skryb")
    print(f"      it is the only one after {time.time() - began:.0f} s")
    assert not windows("#32770", "Skryb"), "A message of Skryb's is on the screen"
    box = notepad()
    dictate(FIRST)
    assert_same_words(text_that_lands(box), FIRST)
