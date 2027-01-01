"""1. A new PC: install Skryb, go through its setup, dictate the first sentence."""

import os
import re
import time

from tools import (
    APP, CTRL, DATA, DICTATE, LOG_READY, OUT, WIN, a_silent_server_for, assert_same_words, dictate, held, icon, key, log, look_for_errors_in_the_window, microphone_for_apps,
    notepad, open_as_a_person, prepare_the_machine, press, put_the_icon_on_the_taskbar, say, shortcut_to, step, text_that_lands, until, user32, voice, wait_for_log,
    window, window_is_gone,
)

SETUP = next(OUT.glob("setup/Skryb-Setup/*.exe"))
SETUP_LOG = OUT / "setup.log"
FIRST = "The weather is lovely this morning, so we will walk to the old market by the river."
SECOND = "Please water the tomatoes tonight and leave the garden gate open for the children."
MODEL = "https://huggingface.co/FermionResearch/Phonon-2.5-English/resolve/main/phonon-2.5-en.bps.tar.zst"
AT_ONCE = 3_000  # milliseconds, on a machine that may be busy


def _skip_stall_check() -> bool:
    return os.environ.get("WALK_SKIP_STALL_CHECK", "").strip().lower() in ("1", "true", "yes")


prepare_the_machine()
microphone_for_apps("Deny")

with step("Skryb's setup installs it without a question"):
    open_as_a_person(shortcut_to(SETUP, f'/SILENT /SUPPRESSMSGBOXES /LOG="{SETUP_LOG}"'))
    voice(FIRST), voice(SECOND)
    until(lambda: SETUP_LOG.exists() and "Log closed." in SETUP_LOG.read_text(encoding="utf-8-sig", errors="replace"), 400, "The end of setup")
    assert "Installation process succeeded." in SETUP_LOG.read_text(encoding="utf-8-sig", errors="replace"), "Setup didn't succeed"
    assert (APP / "python" / "Skryb.exe").exists(), "Skryb.exe isn't there"

with step("Skryb starts by itself, and its first page says that Windows blocks the microphone", expects=("Windows is blocking the microphone",)):
    page = window()
    page.get_by_text("One thing to fix first").wait_for()
    microphone_for_apps("Allow")
    page.get_by_role("button", name="Check again").click()
    page.get_by_text("Your PC is ready").wait_for()

page.get_by_role("button", name="Continue").click()
button = page.get_by_role("radio", name=re.compile("^Phonon 2.5 English")).locator("xpath=..").get_by_role("button")
download = button.filter(has_text="Download")
if not _skip_stall_check() and not any(DATA.glob("models/models--*")):  # or the workflow has put the files there, and Skryb asks the server for none
    with step("While the model's server sends nothing, the page says so, and Pause and Cancel are done at once"), a_silent_server_for(MODEL):
        download.click()
        page.get_by_text("Nothing is coming from the server right now, but Skryb keeps trying.").wait_for(timeout=40_000)
        button.filter(has_text="Pause").click()
        button.filter(has_text="Resume").click(timeout=AT_ONCE)
        button.filter(has_text="Cancel").click()
        download.wait_for(timeout=AT_ONCE)
        assert not any(DATA.glob("models/*")), "Cancel left something of it"

with step("The model it suggests is downloaded"):
    download.click()
    page.get_by_role("radio", name=re.compile("^Phonon 2.5 English.*installed$")).click(timeout=300_000)

with step("A sentence said into the microphone comes back as text"):
    page.get_by_role("button", name="Continue").click()
    page.get_by_role("radio", name=re.compile("CABLE Output")).click()
    page.get_by_text("Say something.", exact=True).wait_for()
    page.get_by_role("button", name="Start", exact=True).click()
    page.get_by_text("Listening. Say a sentence").wait_for()
    say(FIRST)
    page.get_by_role("button", name="Stop", exact=True).click()
    page.get_by_text("It works.").wait_for(timeout=60_000)
    assert_same_words(page.get_by_role("group", name="What Skryb heard").inner_text(), FIRST)

with step("I record Ctrl and Windows as the shortcut and let go of Windows last: the Start menu stays closed. Then I record the usual one again"):
    prompt, in_front = page.get_by_text("Press the keys or a mouse button"), user32.GetForegroundWindow()
    page.get_by_role("button", name="Record", exact=True).click()
    prompt.wait_for()
    time.sleep(0.5)  # until it hears the keys
    key(CTRL)
    with held(WIN):
        time.sleep(0.5)
        key(CTRL, up=True)
        prompt.wait_for(state="hidden")
        time.sleep(0.5)
        assert not user32.GetAsyncKeyState(WIN) & 0x8000, "Windows heard its key go down"
    time.sleep(1.5)
    assert user32.GetForegroundWindow() == in_front, "Something else has come in front"
    page.get_by_role("button", name="Record", exact=True).click()
    prompt.wait_for()
    time.sleep(0.5)
    press(*DICTATE)
    prompt.wait_for(state="hidden")

with step("Setup finishes: the window closes, and Skryb is ready by the clock"):
    before = len(log())
    page.get_by_role("button", name="Continue").click()
    look_for_errors_in_the_window()
    page.get_by_role("button", name="Finish").click()
    window_is_gone()
    wait_for_log(LOG_READY, before)
    until(icon, 10, "Skryb's icon by the clock")
    put_the_icon_on_the_taskbar()

with step("The first dictation lands in Notepad: the sentence, and once"):
    box = notepad()
    dictate(SECOND)
    assert_same_words(text_that_lands(box), SECOND)
