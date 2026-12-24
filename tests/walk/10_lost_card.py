"""10. A graphics card that stops answering, as one does once its driver had to start anew. GitHub's machines have none, so here the model fails as it does on one."""

import os
import re
import sys
import time
from pathlib import Path

from tools import (
    APP, DICTATE, OUT, START_MENU, a_silent_server_for, assert_same_words, click, close_the_window, dictate, go_to, icon, icons, its_process, log, notepad,
    open_as_a_person, open_skryb, press, processes, quit_skryb, save_settings, say, skrybs, start_skryb, step, text_that_lands, until, voice, wait_for_log,
    window_is_gone, windows,
)

sys.path.append(str(Path(__file__).parents[2]))
from skryb.recording.pill import notice_layout  # noqa: E402 - a notice is drawn, and this knows where its buttons are

LOST = "The clockmaker's daughter repairs the tower clock every spring."
AT_ONCE = "Her brother waits below with a ladder and a bag of apples."
KEPT = "On Friday the ferry takes the new bell across the lake."
MODEL = "https://huggingface.co/moondream/parakeet-ultra/resolve/main/model.safetensors"
GONE = OUT / "the-card-is-gone.txt"
LAST_RESTART = Path(os.environ["LOCALAPPDATA"]) / "Skryb/restarted-for-the-card.txt"
FAILS = ("Transcription failed", "a warning above the pill")

# Python reads a file of this name at every start. The Skryb whose number is in GONE has a model that only fails from then on, as AMD's and NVIDIA's do.
# It is the model from 1_first_start.py, so this part comes before 5_meetings.py, which gives dictation another one.
IN_SKRYBS_PYTHON = APP / (APP / "starts.txt").read_text(encoding="utf-8").split()[0] / "Lib/site-packages/sitecustomize.py"
AS_ON_SUCH_A_CARD = f"""
import os, sys, threading, time

def gone_since():
    try:
        process, since = open({str(GONE)!r}).read().split()
    except OSError:
        return 0
    return float(since) if int(process) == os.getpid() else 0

def play_the_card():
    while not hasattr(sys.modules.get("skryb.transcription.cpu_parakeet_adapter"), "CpuParakeetAdapter"):
        time.sleep(0.05)
    from skryb.core.exceptions import GpuEngineError
    from skryb.transcription.cpu_parakeet_adapter import CpuParakeetAdapter as Model
    load_model, transcribe = Model.load_model, Model.transcribe

    def load(self):
        load_model(self)
        self.loaded = time.time()

    def read(self, *heard):
        if getattr(self, "loaded", 0) < gone_since():
            raise GpuEngineError("Parakeet stopped with an error. hipStreamSynchronize(s): unspecified launch failure")
        return transcribe(self, *heard)

    Model.load_model, Model.transcribe = load, read

threading.Thread(target=play_the_card, daemon=True).start()
"""


def the_card_stops_answering() -> int:
    """From now on, for the Skryb there is. Its number."""
    process = its_process()
    GONE.write_text(f"{process} {time.time()}")
    return process


def eleven_minutes_later() -> None:
    os.utime(LAST_RESTART, (time.time() - 660,) * 2)


def what_it_says(before: int) -> str:
    """The notice, which is in the log word for word."""
    line = wait_for_log("Your graphics card stopped answering", before)
    return line[line.index("Your graphics card"):]


def until_there_is_another(than: int) -> None:
    began = time.time()
    until(lambda: its_process() not in (0, than) and icon(), 40, "Another Skryb by the clock")
    print(f"      another Skryb is there {time.time() - began:.1f} s after the notice")


def press_in_the_notice(*labels: str) -> None:
    """The first of its buttons."""
    layout = notice_layout("", labels, warning=True)
    left, _, right, _ = layout.buttons[0]
    until(lambda: _notices(), 15, f"A notice with “{labels[0]}”")
    time.sleep(1)  # until it has faded in
    _, (_, top, end, bottom) = _notices()[0]
    click(end - layout.width + (left + right) / 2, (top + bottom) / 2)


def _notices() -> list[tuple[int, tuple[int, int, int, int]]]:
    return [one for one in windows("SkrybRecordingOverlay") if one[1][2] - one[1][0] > 300]  # the pill is narrower


for words in (LOST, AT_ONCE, KEPT):
    voice(words)

with step("Skryb's window is open and the graphics card stops answering: Skryb says so, promises no recording as it keeps none, and is back. The shortcut works at once", expects=FAILS):
    quit_skryb()
    IN_SKRYBS_PYTHON.write_text(AS_ON_SUCH_A_CARD, encoding="utf-8")
    start_skryb()
    open_skryb()
    go_to("Settings").get_by_role("switch", name="Check for updates every hour").click()  # it doesn't restart while it fetches one
    save_settings()
    box, before, old = notepad(), len(log()), the_card_stops_answering()
    dictate(LOST)
    said = what_it_says(before)
    assert said == "Your graphics card stopped answering, so Skryb is restarting.", said
    until_there_is_another(than=old)
    before, pressed = len(log()), time.time()
    press(*DICTATE)
    wait_for_log("Recording started", before)
    print(f"      it records {time.time() - pressed:.1f} s after the shortcut")
    say(AT_ONCE)
    time.sleep(0.4)
    press(*DICTATE)
    assert_same_words(text_that_lands(box), AT_ONCE)

with step("The window is closed, and there is one Skryb with one icon"):
    window_is_gone()
    until(lambda: not processes("msedgewebview2.exe"), 10, "No WebView2 left")
    assert skrybs() == [its_process()], f"{skrybs()}, and the icon is of {its_process()}"
    assert icons() == 1, "Not one icon"

with step("It stops answering again within ten minutes: Skryb stays, the processor takes over, and “Try again” writes down what I said", expects=FAILS):
    box, before, same = notepad(), len(log()), the_card_stops_answering()
    dictate(LOST)
    wait_for_log("[swap] complete", before)
    press_in_the_notice("Try again", "Open history")
    assert_same_words(text_that_lands(box), LOST)
    assert its_process() == same, "It is another Skryb"

with step("With “Save my dictations” on, it says that the recording is saved, and after the restart one click writes it down", expects=FAILS):
    open_skryb()
    page = go_to("History", "Dictation")
    page.get_by_role("button", name="History settings").click()
    page.get_by_role("switch", name="Save my dictations").click()
    page.get_by_role("dialog").get_by_role("button", name="Save", exact=True).click()
    page.get_by_role("dialog").wait_for(state="hidden")
    close_the_window()
    eleven_minutes_later()
    box, before, old = notepad(), len(log()), the_card_stops_answering()
    dictate(KEPT)
    said = what_it_says(before)
    assert said == "Your graphics card stopped answering, so Skryb is restarting. Your recording is saved.", said
    until_there_is_another(than=old)
    press_in_the_notice("Transcribe", "Open history")
    assert_same_words(text_that_lands(box), KEPT)
    open_skryb()
    listed = go_to("History", "Dictation").get_by_role("listbox", name="Dictations").get_by_role("option")
    listed.filter(has_text="ferry").wait_for()
    found = [listed.filter(has_text=words).count() for words in ("ferry", "Skryb closed before it wrote this down")]
    assert found == [1, 1], f"History has {listed.all_inner_texts()}"
    close_the_window()

with step("However often I start it by hand while it restarts, there is one Skryb with one icon afterwards", expects=FAILS):
    eleven_minutes_later()
    before, old, link = len(log()), the_card_stops_answering(), next(START_MENU.rglob("Skryb.lnk"))
    dictate(LOST)
    what_it_says(before)
    until(lambda: open_as_a_person(link) or its_process() not in (0, old), 40, "Another Skryb by the clock")
    until(lambda: len(skrybs()) == 1, 90, "One Skryb")
    time.sleep(3)
    assert skrybs() == [its_process()] and icons() == 1, f"{skrybs()}, and the icon is of {its_process()}"
    box = notepad()
    dictate(AT_ONCE)
    assert_same_words(text_that_lands(box), AT_ONCE)

with step("While it downloads a model it doesn't restart, but asks me to. Then it has the recording, too", expects=FAILS):
    eleven_minutes_later()
    open_skryb()
    card = go_to("Model").get_by_role("radio", name=re.compile("^Parakeet Ultra")).locator("xpath=ancestor::div[contains(@class,'surface')][1]")
    with a_silent_server_for(MODEL):
        card.get_by_role("button", name="Download").click()
        card.get_by_role("button", name="Pause").wait_for()
        before, same = len(log()), the_card_stops_answering()
        notepad()
        dictate(KEPT)
        said = what_it_says(before)
        assert said == "Your graphics card stopped answering. Restart Skryb when you can. Your recording is saved.", said
        time.sleep(8)
        assert its_process() == same, "It restarted all the same"
        card.get_by_role("button", name="Pause").click()
        card.get_by_role("button", name="Cancel").click()
    quit_skryb()
    IN_SKRYBS_PYTHON.unlink()
    start_skryb()
    box = notepad()
    press_in_the_notice("Transcribe", "Open history")
    assert_same_words(text_that_lands(box), KEPT)
