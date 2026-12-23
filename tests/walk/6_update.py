"""6. "Restart and update", from a GitHub that this machine plays itself, while a dictation is being written."""

import functools
import http.server
import os
import shutil
import ssl
import subprocess
import sys
import threading
import time
from pathlib import Path

import trustme

from tools import (
    APP, DATA, DICTATE, OUT, assert_same_words, assert_settings_are, close_the_window, dictate, go_to, icon, log, notepad, open_skryb, press,
    put_the_icon_on_the_taskbar, quit_skryb, say, settings, start_skryb, step, text_that_lands, until, voice, wait_for_log, window,
)

NEWER = next(OUT.glob("setup/Skryb-Setup-newer/*.exe"))
VERSION = NEWER.stem.rpartition("-")[2]
HOSTS = Path(os.environ["WINDIR"]) / "System32/drivers/etc/hosts"
SPOKEN = (
    "The old lighthouse has a new keeper, and she has asked us to help with the painting. We start on Monday with the railing, then we do the door and the window "
    "frames, and on Friday we carry the big lamp up the stairs. Whoever is afraid of heights can make sandwiches in the kitchen. There are blankets in the "
    "cupboard under the stairs, and a kettle that whistles in two different voices. If the fog comes in, we wait for it to pass and play cards at the long table. "
    "The boat back to the village leaves at six, and it never waits for anybody."
)
AFTERWARDS = "The village bakery is closed until the new oven arrives."
IN_THE_WINDOWS_OWN_FOLDER = Path(os.environ["LOCALAPPDATA"]) / "com.skryb.ui" / "put there before the update"


def play_github() -> None:
    """This machine answers for github.com, with one release: the newer setup."""
    site = OUT.with_name("walk-github")
    release = site / "HuzPro/Skryb/releases/download" / f"v{VERSION}"
    latest = site / "HuzPro/Skryb/releases/latest/download"
    release.mkdir(parents=True)
    latest.mkdir(parents=True)
    shutil.copy(NEWER, release)
    subprocess.run([sys.executable, "-m", "release.latest_manifest", VERSION, str(release)], check=True)  # as the release itself does
    shutil.move(release / "latest.json", latest)

    authority = trustme.CA()
    everyone_else = (APP / "python/Lib/site-packages/certifi/cacert.pem").read_bytes()
    trusted = site / "trusted.pem"
    trusted.write_bytes(everyone_else + authority.cert_pem.bytes())
    subprocess.run(["setx", "REQUESTS_CA_BUNDLE", str(trusted)], check=True, capture_output=True)
    with HOSTS.open("a") as file:
        file.write("\n127.0.0.1 github.com\n")
    subprocess.run(["ipconfig", "/flushdns"], check=True, capture_output=True)

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 443), functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(site)))
    secured = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    authority.issue_cert("github.com").configure_cert(secured)
    server.socket = secured.wrap_socket(server.socket, server_side=True)
    threading.Thread(target=server.serve_forever, daemon=True).start()


def saved_dictations() -> list[str]:
    return sorted(str(file.relative_to(DATA)) for file in DATA.rglob("*.flac"))


voice(SPOKEN), voice(AFTERWARDS)

with step(f"Skryb finds version {VERSION}, downloads it and offers it"):
    quit_skryb()
    play_github()
    start_skryb()
    open_skryb()
    page = go_to("Settings")
    page.get_by_role("main").get_by_role("button", name="Check for updates", exact=True).click()
    page.get_by_role("button", name="Restart and update", exact=True).wait_for(timeout=60_000)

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
    wait_for_log("session-start", before, 240)
    wait_for_log("Engine ready.", before, 60)
    until(icon, 10, "Skryb's icon by the clock")
    assert (APP / f"python/Lib/site-packages/skryb-{VERSION}.dist-info").exists(), f"Skryb {VERSION} isn't what is installed"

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
