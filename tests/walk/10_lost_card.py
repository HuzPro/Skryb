"""10. A graphics card that stops answering, as one does once its driver had to start anew. GitHub's machines have none, so here the processor plays one."""

import atexit
import json
import os
import re
import subprocess
import time
from pathlib import Path

from PIL import ImageFont

from tools import (
    DATA, DICTATE, LOG_BEGINS, LOG_CARD_IS_LOST, LOG_READS_ON_THE_CARD, LOG_READS_ON_THE_PROCESSOR, OUT, START_MENU, a_silent_server_for,
    assert_same_words, click, close_the_window, dictate, go_to, icon, icons, its_folder, its_process, log, notepad, open_as_a_person, open_skryb, press,
    processes, quit_skryb, save_settings, say, skrybs, start_skryb, step, text_that_lands, until, voice, wait_for_log, window_is_gone, windows,
)

LOST = "The clockmaker's daughter repairs the tower clock every spring."
AT_ONCE = "Her brother waits below with a ladder and a bag of apples."
KEPT = "On Friday the ferry takes the new bell across the lake."
MODEL = "https://huggingface.co/moondream/parakeet-ultra/resolve/main/model.safetensors"
LAST_RESTART = Path(os.environ["LOCALAPPDATA"]) / "Skryb/restarted-for-the-card.txt"
FAILS = ("Transcription failed", "a warning above the pill")

# Built from crates/engine/examples/stand_in_card.rs, and in no installer: an engine for NVIDIA's cards that has the processor
# read. From the moment GONE has the number of its Skryb in it, it only fails, as AMD's and NVIDIA's do. The one it takes the
# place of is put back at the end, and so is what Skryb has noted about this PC.
# The model is the one from 1_first_start.py, so this part comes before 5_meetings.py, which gives dictation another one.
STAND_IN = OUT / "setup/stand-in/stand_in_card.dll"
ENGINE = its_folder() / "npk_cuda.dll"
THE_REAL_ONE = ENGINE.with_suffix(".away")
GONE = ENGINE.with_name("the-card-is-gone.txt")
A_CARD = {"kind": "nvidia_cuda", "device_name": "NVIDIA GeForce RTX 4060", "gfx_arch": "sm_89", "problem": None}
CONFIG = DATA / "config.json"
no_card: dict[str, object] = {}


def note_about_this_pc(**what: object) -> dict[str, object]:
    """What Skryb has found out about the graphics card, with this changed. What it was before."""
    settings = json.loads(CONFIG.read_text(encoding="utf-8"))
    noted = settings["hardware"]["probe"]
    settings["hardware"]["probe"] = {**noted, **what}
    CONFIG.write_text(json.dumps(settings, indent=2, ensure_ascii=False), encoding="utf-8")
    return noted


def start_with_a_card() -> None:
    """Skryb starts on a PC whose graphics card works."""
    quit_skryb()
    if not no_card:
        stand_in = STAND_IN.read_bytes()
        ENGINE.rename(THE_REAL_ONE)
        ENGINE.write_bytes(stand_in)
        no_card.update(note_about_this_pc())
        assert no_card["fingerprint"] and no_card["checked_by"] == its_folder().name, f"Skryb would look for a card anew: {no_card}"
    note_about_this_pc(**{**no_card, **A_CARD})
    before = len(log())
    start_skryb(240)  # the first time it packs the model for the card
    wait_for_log(LOG_READS_ON_THE_CARD, before, 5)


def take_the_card_out() -> None:
    """While no Skryb is there."""
    if no_card:
        THE_REAL_ONE.replace(ENGINE)
        GONE.unlink(missing_ok=True)
        note_about_this_pc(**no_card)
        no_card.clear()


@atexit.register
def leave_none_behind() -> None:
    """After a red step, for the parts that follow."""
    if no_card:
        subprocess.run(["taskkill", "/f", "/im", "Skryb.exe"], capture_output=True, check=False)
        until(lambda: not processes("Skryb.exe"), 10, "No Skryb left")
        take_the_card_out()
        start_skryb()


def the_card_stops_answering() -> int:
    """From now on, for the Skryb there is. Its number."""
    process = its_process()
    GONE.write_text(str(process))
    return process


def eleven_minutes_later() -> None:
    os.utime(LAST_RESTART, (time.time() - 660,) * 2)


def what_it_says(before: int) -> str:
    """The notice, which is in the log word for word."""
    line = wait_for_log(LOG_CARD_IS_LOST, before)
    return line[line.index(LOG_CARD_IS_LOST):]


def until_there_is_another(than: int) -> None:
    began = time.time()
    until(lambda: its_process() not in (0, than) and icon(), 40, "Another Skryb by the clock")
    print(f"      another Skryb is there {time.time() - began:.1f} s after the notice")


def press_in_the_notice(*labels: str) -> None:
    """The first of its buttons. A notice is drawn, so where they are comes from the measures in crates/pill/src/card.rs, from the right."""
    margin, padding, gap, close, font = 1, 8, 6, 32, ImageFont.truetype("seguisb.ttf", 3 * 12)
    widths = [font.getlength(label) / 3 + 2 * 14 for label in labels]
    from_the_right = margin + padding + close + sum(width + gap for width in widths) - widths[0] / 2
    until(lambda: _notices(), 15, f"A notice with “{labels[0]}”")
    time.sleep(1)  # until it has faded in
    _, (_, top, end, bottom) = _notices()[0]
    click(end - from_the_right, (top + bottom) / 2)


def _notices() -> list[tuple[int, tuple[int, int, int, int]]]:
    return [one for one in windows("SkrybRecordingOverlay") if one[1][2] - one[1][0] > 300]  # the pill is narrower


for words in (LOST, AT_ONCE, KEPT):
    voice(words)

with step("Skryb's window is open and the graphics card stops answering: Skryb says so, promises no recording as it keeps none, and is back. The shortcut works at once", expects=FAILS):
    start_with_a_card()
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
    wait_for_log(LOG_BEGINS, before)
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
    wait_for_log(LOG_READS_ON_THE_PROCESSOR, before)
    press_in_the_notice("Try again", "Open history")
    assert_same_words(text_that_lands(box), LOST)
    assert its_process() == same, "It is another Skryb"

with step("With “Save my dictations” on, it says that the recording is saved, and after the restart one click writes it down", expects=FAILS):
    start_with_a_card()  # as it works again once the PC was started anew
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
    take_the_card_out()
    start_skryb()
    box = notepad()
    press_in_the_notice("Transcribe", "Open history")
    assert_same_words(text_that_lands(box), KEPT)
