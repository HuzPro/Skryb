"""6. "Restart and update", from a GitHub that this machine plays itself, while a dictation is being written. And two that go wrong."""

import os
import subprocess
import time
from pathlib import Path

from tools import (
    DATA, DICTATE, LOG_READY, LOG_STARTS, OUT, assert_same_words, assert_settings_are, close_the_window, dictate, go_to, icon, its_folder, log, notepad,
    open_skryb, play_github, press, processes, put_the_icon_on_the_taskbar, quit_skryb, say, settings, start_skryb, step, text_that_lands, until, voice,
    wait_for_log, window,
)

NEWER = next(OUT.glob("setup/Skryb-Setup-newer/*.exe"))
VERSION = NEWER.stem.rpartition("-")[2]
SPOKEN = (
    "The old lighthouse has a new keeper, and she has asked us to help with the painting. We start on Monday with the railing, then we do the door and the window "
    "frames, and on Friday we carry the big lamp up the stairs. Whoever is afraid of heights can make sandwiches in the kitchen. There are blankets in the "
    "cupboard under the stairs, and a kettle that whistles in two different voices. If the fog comes in, we wait for it to pass and play cards at the long table. "
    "The boat back to the village leaves at six, and it never waits for anybody."
)
AFTERWARDS = "The village bakery is closed until the new oven arrives."
PROGRESS = Path(os.environ["LOCALAPPDATA"]) / "Skryb/updates/install-progress.json"
IN_THE_WINDOWS_OWN_FOLDER = Path(os.environ["LOCALAPPDATA"]) / "com.skryb.ui" / "put there before the update"


def setup_waits_for_skryb() -> bool:
    try:
        return '"ready"' in PROGRESS.read_text(encoding="utf-8")
    except OSError:  # not there yet, or setup is writing it
        return False


def saved_dictations() -> list[str]:
    return sorted(str(file.relative_to(DATA)) for file in DATA.rglob("*.flac"))


voice(SPOKEN), voice(AFTERWARDS)

with step(f"Skryb finds version {VERSION}, downloads it and offers it"):
    quit_skryb()
    play_github(NEWER)
    start_skryb()
    open_skryb()
    page = go_to("Settings")
    page.get_by_role("main").get_by_role("button", name="Check for updates", exact=True).click()
    page.get_by_role("button", name="Restart and update", exact=True).wait_for(timeout=60_000)

with step("Setup is ended while it waits for my dictation: Skryb stays open, writes it, and says that the update didn't finish", expects=("didn't finish",)):
    box = notepad()
    page.get_by_role("button", name="Restart and update", exact=True).click()
    until(lambda: processes("Skryb-Setup*"), 60, "Setup")
    press(*DICTATE)
    until(setup_waits_for_skryb, 120, "Setup is ready")
    subprocess.run(["taskkill", "/f", "/fi", "imagename eq Skryb-Setup*"], check=True, capture_output=True)
    say(SPOKEN)
    time.sleep(0.4)
    press(*DICTATE)
    assert_same_words(text_that_lands(box, 60), SPOKEN)
    page.get_by_text(f"Skryb {VERSION} didn't finish installing").first.wait_for()
    page.get_by_role("main").get_by_role("button", name="Check for updates", exact=True).click()
    page.get_by_role("button", name="Restart and update", exact=True).wait_for()

with step("“Restart and update” waits for the dictation that is just being written"):
    mine, dictations, before = settings(), saved_dictations(), len(log())
    IN_THE_WINDOWS_OWN_FOLDER.touch()
    box = notepad()
    press(*DICTATE)
    time.sleep(0.6)
    say(SPOKEN)
    time.sleep(0.4)
    press(*DICTATE)
    page.get_by_role("button", name="Restart and update", exact=True).click()
    assert_same_words(text_that_lands(box, 60), SPOKEN)

with step("It closes, installs and is back by itself"):
    started = wait_for_log(LOG_STARTS, before, 240)
    wait_for_log(LOG_READY, before, 60)
    until(icon, 10, "Skryb's icon by the clock")
    # The setup that was ended has left half of a folder of that name, so this one has taken another.
    assert its_folder().name == f"{VERSION}.2" and started.endswith(f"version={VERSION}"), f"Skryb {VERSION} isn't what has come up: {started}"

with step("If the new version can't start, I have the one before, Settings says so and it isn't offered again", expects=("couldn't start on this PC",)):
    put_the_icon_on_the_taskbar()
    updated = its_folder()
    skryb, away = updated / "skryb_host.dll", updated / "skryb_host is away"
    quit_skryb()
    (updated / "works").unlink()  # what it wrote when it came up
    skryb.rename(away)
    start_skryb()
    open_skryb()
    page = go_to("Settings")
    page.get_by_text(f"Skryb {VERSION} couldn't start on this PC").first.wait_for()
    page.get_by_role("main").get_by_role("button", name="Check for updates", exact=True).click()
    time.sleep(4)
    page.get_by_text(f"Skryb {VERSION} couldn't start on this PC").first.wait_for()
    assert not page.get_by_role("button", name="Restart and update", exact=True).count(), "It offers the one that can't start"
    quit_skryb()
    away.rename(skryb)
    (updated / "works").touch()
    start_skryb()
    open_skryb()
    go_to("Settings")

with step("Everything of mine is still there, and it dictates"):
    assert_settings_are(mine)
    assert dictations and set(dictations) <= set(saved_dictations()), f"Of {dictations} it has kept {saved_dictations()}"
    assert IN_THE_WINDOWS_OWN_FOLDER.exists(), "What the window keeps for itself is gone"
    put_the_icon_on_the_taskbar()
    window().get_by_text(VERSION).first.wait_for()
    close_the_window()
    box = notepad()
    dictate(AFTERWARDS)
    assert_same_words(text_that_lands(box), AFTERWARDS)
