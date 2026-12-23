"""1. A new PC: install Skryb, go through its setup, dictate the first sentence."""

import os
import re
import socket
import subprocess
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import urlsplit

from tools import (
    APP, DATA, OUT, assert_same_words, dictate, icon, log, look_for_errors_in_the_window, microphone_for_apps, notepad, open_as_a_person,
    prepare_the_machine, put_the_icon_on_the_taskbar, say, shortcut_to, step, text_that_lands, until, voice, wait_for_log, window, window_is_gone,
)

SETUP = next(OUT.glob("setup/Skryb-Setup/*.exe"))
SETUP_LOG = OUT / "setup.log"
FIRST = "The weather is lovely this morning, so we will walk to the old market by the river."
SECOND = "Please water the tomatoes tonight and leave the garden gate open for the children."
MODEL = "https://huggingface.co/FermionResearch/Phonon-2.5-English/resolve/main/phonon-2.5-en.bps.tar.zst"
HOSTS = Path(os.environ["WINDIR"]) / "System32/drivers/etc/hosts"


def output_of(*command: str) -> str:
    return subprocess.run(command, check=True, capture_output=True, text=True).stdout


@contextmanager
def a_silent_server_for(address: str) -> Iterator[None]:
    """Meanwhile this machine is the one the file comes from. It takes every call and never says a word."""
    host = urlsplit(output_of("curl.exe", "--silent", "--head", "--output", "NUL", "--write-out", "%{redirect_url}", address)).hostname
    before = HOSTS.read_text()
    with socket.create_server(("127.0.0.1", 443)):
        HOSTS.write_text(f"{before}\n127.0.0.1 {host}\n")
        output_of("ipconfig", "/flushdns")
        try:
            yield
        finally:
            HOSTS.write_text(before)
            output_of("ipconfig", "/flushdns")


prepare_the_machine()
microphone_for_apps("Deny")

with step("Skryb's setup installs it without a question"):
    voice(FIRST), voice(SECOND)
    open_as_a_person(shortcut_to(SETUP, f'/SILENT /SUPPRESSMSGBOXES /LOG="{SETUP_LOG}"'))
    until(lambda: SETUP_LOG.exists() and "Log closed." in SETUP_LOG.read_text(encoding="utf-8-sig", errors="replace"), 400, "The end of setup")
    assert "Installation process succeeded." in SETUP_LOG.read_text(encoding="utf-8-sig", errors="replace"), "Setup didn't succeed"
    assert (APP / "python" / "Skryb.exe").exists(), "Skryb.exe isn't there"

with step("Skryb starts by itself, and its first page says that Windows blocks the microphone", expects=("Windows is blocking the microphone",)):
    page = window()
    page.get_by_text("One thing to fix first").wait_for()
    microphone_for_apps("Allow")
    page.get_by_role("button", name="Check again").click()
    page.get_by_text("Your PC is ready").wait_for()

with step("The model it suggests is downloaded, and while the server sends nothing the page says so"):
    page.get_by_role("button", name="Continue").click()
    download = page.get_by_role("radio", name=re.compile("^Phonon 2.5 English")).locator("xpath=..").get_by_role("button", name="Download")
    if any(DATA.glob("models/models--*")):  # the workflow has put the files there, so Skryb asks the server for none
        download.click()
    else:
        with a_silent_server_for(MODEL):
            download.click()
            page.get_by_text("Nothing is coming from the server right now, but Skryb keeps trying.").wait_for(timeout=40_000)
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

with step("Setup finishes: the window closes, and Skryb is ready by the clock"):
    before = len(log())
    page.get_by_role("button", name="Continue").click()
    look_for_errors_in_the_window()
    page.get_by_role("button", name="Finish").click()
    window_is_gone()
    wait_for_log("Engine ready.", before)
    until(icon, 10, "Skryb's icon by the clock")
    put_the_icon_on_the_taskbar()

with step("The first dictation lands in Notepad: the sentence, and once"):
    box = notepad()
    dictate(SECOND)
    assert_same_words(text_that_lands(box), SECOND)
