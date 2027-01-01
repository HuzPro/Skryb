"""0. From 0.42.2, the last Skryb in Python, to this one with "Restart and update": all that is mine is still there. Then to one that can't start here."""

import hashlib
import json
import queue
import re
import subprocess
import threading
import time
import urllib.request
from contextlib import suppress
from pathlib import Path

import sounddevice
from playwright.sync_api import Error as PageError
from playwright.sync_api import Page, expect

from tools import (
    ALT, APP, CTRL, DATA, DAVID, ESC, LOG_BEGINS, LOG_CALLED_OFF, LOG_READY, LOG_STARTS, LOUDSPEAKER, MICROPHONE, OUT, READY_IN_PYTHON, START_MENU, ZIRA,
    assert_same_words, assert_settings_are, close_the_window, cut_off_github, dictate, drag, go_to, icon, icons, its_folder, its_process, log,
    microphone_for_apps, notepad, open_as_a_person, open_skryb, pinned, play_github, prepare_the_machine, press, put_the_icon_on_the_taskbar, quit_skryb,
    save_settings, say, settings, shortcut_to, skrybs, start_skryb, step, text_that_lands, until, voice, wait_for_log, window, window_is_gone,
    window_on_the_screen, windows,
)

PYTHONS = "0.42.2"
ADDRESS = f"https://github.com/HuzPro/Skryb/releases/download/v{PYTHONS}/Skryb-Setup-{PYTHONS}.exe"
SHA256 = "e0a9b11757b5179a3584617c026948465d9e0bd9727336d1b3196d708dadc3be"
ITS_SETUP = OUT / "setup" / PYTHONS / f"Skryb-Setup-{PYTHONS}.exe"
NEW, CANT_START = (next(OUT.glob(f"setup/{which}/*.exe")) for which in ("Skryb-Setup", "Skryb-Setup-newer"))
VERSION, BROKEN = (setup.stem.rpartition("-")[2] for setup in (NEW, CANT_START))
CONFIG, SETUP_LOG = DATA / "config.json", OUT / "setup.log"
ON_THE_DESKTOP = Path.home() / "Desktop" / "Skryb.lnk"
AT_SIGN_IN = START_MENU / "Startup" / "Skryb.lnk"

SHORTCUT = (CTRL, ALT, ord("U"))
SAID = "The old lighthouse has a new keeper who bakes bread on Sundays."
WITH_MY_WORDS = "We meet at bright water on Friday, so please send the boxes to the usual address."
AFTERWARDS = "The village bakery is closed until the new oven arrives."
FOR_THE_NEXT_ONE = "I want to know who brings the tables, and by when."
THEM_AND_ME = (
    (ZIRA, LOUDSPEAKER, "Good afternoon, and welcome to the kite club. The first race starts at ten o'clock on Sunday."),
    (DAVID, MICROPHONE, "I can bring the lemonade and two folding tables."),
)


class Assistant:
    """A program that has started `skryb mcp` and keeps it, as they do for as long as they are open."""

    def __init__(self) -> None:
        # Without the walk's console: whoever closes this one, as an uninstall does, sends Ctrl+C to all that share its console.
        self._skryb = subprocess.Popen(
            [str(APP / "python/skryb-cli.exe"), "mcp"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8",
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        self._answers: queue.Queue[str] = queue.Queue()
        self._asked = 0
        threading.Thread(target=lambda: [self._answers.put(line) for line in self._skryb.stdout], daemon=True).start()
        self._ask("initialize", protocolVersion="2025-06-18", capabilities={}, clientInfo={"name": "walk", "version": "1"})
        self._send(method="notifications/initialized")

    def uses(self, tool: str, **arguments: object) -> str:
        """What the tool says."""
        answer = self._ask("tools/call", name=tool, arguments=arguments)
        said = "\n".join(part["text"] for part in answer["content"])
        assert not answer.get("isError"), f"{tool} says: {said}"
        return said

    def finds_what_i_said(self) -> None:
        meetings, dictations = self.uses("search_meetings", query="lemonade"), self.uses("list_dictations", query="lighthouse")
        assert "folding tables" in meetings and "bakes bread" in dictations, f"The meetings: {meetings}\nThe dictations: {dictations}"

    def ends(self) -> None:
        self._skryb.stdin.close()
        self._skryb.wait(10)

    def _ask(self, method: str, **params: object) -> dict:
        self._asked += 1
        self._send(id=self._asked, method=method, params=params)
        try:
            answer = json.loads(self._answers.get(timeout=30))
        except queue.Empty:
            raise AssertionError(f"`skryb mcp` doesn't answer {method}. It {'runs' if self._skryb.poll() is None else 'has ended'}") from None
        assert answer.get("id") == self._asked and "result" in answer, f"`skryb mcp` answers {method} with {answer}"
        return answer["result"]

    def _send(self, **message: object) -> None:
        self._skryb.stdin.write(json.dumps({"jsonrpc": "2.0", **message}) + "\n")
        self._skryb.stdin.flush()


def install(setup: Path) -> None:
    SETUP_LOG.unlink(missing_ok=True)
    open_as_a_person(shortcut_to(setup, f'/SILENT /SUPPRESSMSGBOXES /TASKS=desktopicon /LOG="{SETUP_LOG}"'))
    until(lambda: SETUP_LOG.exists() and "Log closed." in SETUP_LOG.read_text(encoding="utf-8-sig", errors="replace"), 400, "The end of setup")
    assert "Installation process succeeded." in SETUP_LOG.read_text(encoding="utf-8-sig", errors="replace"), "Setup didn't succeed"


def turn_on(page: Page, name: str) -> None:
    switch = page.get_by_role("switch", name=name, exact=True)
    if switch.get_attribute("aria-checked") != "true":
        switch.click()


def the_pill() -> tuple[int, int, int, int]:
    """Where it is while I dictate. A notice is wider."""
    pill = until(lambda: [box for _, box in windows("SkrybRecordingOverlay") if 0 < box[2] - box[0] <= 300], 10, "The pill")
    return pill[0]


def while_i_record(do: object = None) -> tuple[int, int, int, int]:
    """Where the pill is at the end. Nothing is written."""
    before = len(log())
    press(*SHORTCUT)
    wait_for_log(LOG_BEGINS, before, 10)
    time.sleep(1)  # until it has its size
    if callable(do):
        do()
    pill = the_pill()
    press(ESC)
    wait_for_log(LOG_CALLED_OFF, before, 10)
    return pill


def drag_the_pill() -> None:
    left, top, right, bottom = the_pill()
    a_third = left + (right - left) // 3, (top + bottom) // 2  # its buttons are at its ends
    drag(a_third, (a_third[0] - 400, a_third[1] - 300))


def models() -> dict[str, tuple[int, int]]:
    """Every file of them by its size and age. Only Python needed the folders that are left out, and the new Skryb deletes them."""
    folder = DATA / "models"
    files = [file for file in folder.rglob("*") if file.is_file() and not {"pytorch", ".phonon2"} & set(file.relative_to(folder).parts)]
    return {str(file.relative_to(folder)): (file.stat().st_size, file.stat().st_mtime_ns) for file in files}


def let_it_find_the_update() -> Page:
    """It looks by itself as well, and may have been quicker."""
    if not window_on_the_screen():
        open_skryb()
    page = go_to("Settings")
    offer = page.get_by_role("button", name="Restart and update", exact=True)
    check = page.get_by_role("main").get_by_role("button", name="Check for updates", exact=True)
    offer.or_(check).first.wait_for()
    with suppress(PageError):
        check.click(timeout=3_000)
    offer.wait_for(timeout=120_000)
    return page


def make_it_fail_to_start(version: str, was_first: list[bool]) -> None:
    """The moment setup has made this version the one to start, its code is gone, as when a virus scanner takes it."""
    starts, code = APP / "starts.txt", APP / version / "skryb_host.dll"
    seen, end = starts.stat().st_mtime_ns, time.time() + 400
    while time.time() < end:
        time.sleep(0.002)
        with suppress(OSError):  # setup is just writing it. Only looked at, as it couldn't replace a file that is open here
            if starts.stat().st_mtime_ns == seen:
                continue
            seen = starts.stat().st_mtime_ns
            if starts.read_text(encoding="utf-8").split()[0] == version:
                break
    code.rename(code.with_name("skryb_host is away"))
    was_first.append(not (APP / version / "tried").exists())


for who, _, words in THEM_AND_ME:
    voice(words, who)
for words in (SAID, WITH_MY_WORDS, AFTERWARDS):
    voice(words)

with step(f"Skryb {PYTHONS}, the last one in Python, is downloaded from GitHub, installed and set up"):
    ITS_SETUP.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(ADDRESS, ITS_SETUP)
    digest = hashlib.sha256(ITS_SETUP.read_bytes()).hexdigest()
    assert digest == SHA256, f"The SHA-256 of {ITS_SETUP.name} is {digest}"
    cut_off_github()  # or it finds the newest release of all
    prepare_the_machine()
    microphone_for_apps("Allow")
    install(ITS_SETUP)
    page = window()
    page.get_by_text("Your PC is ready").wait_for()
    page.get_by_role("button", name="Continue").click()
    phonon = page.get_by_role("radio", name=re.compile("^Phonon 2.5 English"))
    phonon.locator("xpath=..").get_by_role("button").filter(has_text="Download").click()
    page.get_by_role("radio", name=re.compile("^Phonon 2.5 English.*installed$")).click(timeout=300_000)
    page.get_by_role("button", name="Continue").click()
    page.get_by_role("radio", name=re.compile("CABLE Output")).click()
    before = len(log())
    page.get_by_role("button", name="Continue").click()
    page.get_by_role("button", name="Finish").click()
    window_is_gone()
    wait_for_log(READY_IN_PYTHON, before)
    time.sleep(5)  # 0.42.2 can crash right after its first setup, where the keyboard hook of the setup is still asked
    if its_process():
        put_the_icon_on_the_taskbar()
    else:
        start_skryb()

with step("I make it mine: another shortcut, a name, a replacement, my dictations kept, and assistants may read them"):
    open_skryb()
    page = go_to("Shortcuts", "Dictation")
    page.get_by_role("button", name="Record", exact=True).first.click()
    page.get_by_text("Press the keys or a mouse button").wait_for()
    time.sleep(0.5)  # until it hears the keys
    press(*SHORTCUT)
    page.get_by_text("Press the keys or a mouse button").wait_for(state="hidden")
    save_settings()
    go_to("Dictionary")
    page.get_by_role("textbox", name="Right spelling").fill("Brightwater")
    page.get_by_role("textbox", name="Comes out as").fill("bright water")
    page.get_by_role("textbox", name="Right spelling").press("Enter")
    page.get_by_text("Brightwater", exact=True).wait_for()
    page.get_by_role("textbox", name="When I say").fill("the usual address")
    page.get_by_role("textbox", name="Type this").fill("12 Harbour Lane, Fernhill")
    page.get_by_role("textbox", name="When I say").press("Enter")
    page.get_by_text("12 Harbour Lane, Fernhill", exact=True).wait_for()
    go_to("History")
    page.get_by_role("button", name="History settings").click()
    turn_on(page, "Save my dictations")
    page.get_by_role("dialog").get_by_role("button", name="Save", exact=True).click()
    page.get_by_role("dialog").wait_for(state="hidden")
    go_to("Settings")
    page.get_by_role("radio", name="Privacy", exact=True).click()
    turn_on(page, "Let them read my meetings")
    turn_on(page, "Let them read my dictations too")
    save_settings()
    close_the_window()

with step("The pill goes where I drag it"):
    was = while_i_record()
    pill = while_i_record(drag_the_pill)
    assert abs(pill[0] - was[0] + 400) < 20 and abs(pill[1] - was[1] + 300) < 20, f"The pill was at {was} and is at {pill}"
    assert ON_THE_DESKTOP.exists(), "Skryb isn't on the desktop"

with step("I dictate a sentence, record a meeting, and write down what I want from the next one"):
    box = notepad()
    dictate(SAID, shortcut=SHORTCUT)
    assert "lighthouse" in text_that_lands(box)  # 0.42.2 can leave out a space
    open_skryb()
    page = go_to("Home", "Meetings")
    page.get_by_role("button", name="Download", exact=True).click()
    expect(page.get_by_role("button", name="Start meeting")).to_be_enabled(timeout=400_000)
    call = sounddevice.OutputStream(channels=2, callback=lambda out, *_: out.fill(0))  # the loudspeaker stays in use, as in every call
    call.start()
    page.get_by_role("button", name="Start meeting").click()
    page.get_by_role("button", name="Stop recording").wait_for(timeout=60_000)
    time.sleep(1)
    for who, where, words in THEM_AND_ME:
        say(words, who, where)
        time.sleep(0.8)
    page.get_by_text("lemonade").first.wait_for(timeout=120_000)
    page.get_by_role("button", name="Stop recording").click()
    call.close()
    page.get_by_text("Saved", exact=True).first.wait_for(timeout=240_000)
    go_to("History", "Meetings")
    go_to("Home", "Meetings")
    page.get_by_label("What do you want from this meeting?").fill(FOR_THE_NEXT_ONE)
    page.get_by_text("Saved", exact=True).wait_for()
    close_the_window()

with step("An assistant finds both"):
    assistant = Assistant()
    assistant.finds_what_i_said()

with step(f"It finds {VERSION}, and after “Restart and update” that one is there by itself"):
    quit_skryb()
    mine, my_config, my_models = settings(), CONFIG.read_bytes(), models()
    play_github(NEW)
    start_skryb()
    page, before = let_it_find_the_update(), len(log())
    page.get_by_role("button", name="Restart and update", exact=True).click()
    window_is_gone(400)
    started = wait_for_log(LOG_STARTS, before, 120)
    wait_for_log(LOG_READY, before, 120)
    until(icon, 10, "Skryb's icon by the clock")
    assert its_folder().name == VERSION and started.endswith(f"version={VERSION}"), f"Skryb {VERSION} isn't what has come up: {started}"
    until(window_on_the_screen, 20, "Skryb's window, as it was open before the update")
    window().get_by_text(VERSION).first.wait_for()

with step("My settings are as they were, no model is downloaded again, and its icon is where it was"):
    assert_settings_are(mine)
    now = models()
    changed = [name for name, file in my_models.items() if now.get(name) != file]
    assert not changed, f"Of the models it has changed {changed}"
    assert pinned() and all(pinned().values()), f"Beside the clock are {pinned()}"
    assert icons() == 1 and skrybs() == [its_process()], f"{icons()} icons, and {skrybs()}"

with step("The dictation and the meeting are in their lists, and what I want from the next one is still there"):
    page = go_to("History", "Dictation")
    page.get_by_role("listbox", name="Dictations").get_by_role("option").filter(has_text="lighthouse").wait_for()
    page = go_to("Home", "Meetings")
    expect(page.get_by_label("What do you want from this meeting?")).to_have_value(FOR_THE_NEXT_ONE)
    go_to("History", "Meetings")
    listed = page.get_by_role("navigation", name="Past meetings").get_by_role("link")
    until(lambda: listed.count() == 1, 10, "The meeting in the list")
    listed.first.click()
    page.get_by_text("lemonade").first.wait_for()
    close_the_window()

with step("My shortcut, my name, my replacement and the place of the pill are used"):
    box = notepad()
    dictate(WITH_MY_WORDS, shortcut=SHORTCUT)
    text = text_that_lands(box)
    assert "Brightwater" in text and "12 Harbour Lane, Fernhill" in text, f"The text is “{text}”"
    place = while_i_record()
    assert all(abs(now - before) <= 4 for now, before in zip(place, pill, strict=True)), f"The pill was at {pill}, and is at {place}"

with step("The assistant that was there before the update goes on finding both, and so does a new one. `skryb --doctor` answers in a terminal"):
    assistant.finds_what_i_said()
    another = Assistant()
    another.finds_what_i_said()
    for one in (assistant, another):
        one.ends()
    answer = subprocess.run([str(APP / "bin/skryb.cmd"), "--doctor"], capture_output=True, text=True, encoding="utf-8", timeout=60)
    assert answer.returncode == 0 and f"Skryb {VERSION}" in answer.stdout, f"It ended with {answer.returncode}: {answer.stdout}\n{answer.stderr}"

with step("The link on the desktop opens it, and after `skryb --enable-autostart` Windows starts it when I sign in"):
    open_as_a_person(ON_THE_DESKTOP)
    until(window_on_the_screen, 20, "Skryb's window")
    window()
    close_the_window()
    quit_skryb()
    subprocess.run([str(APP / "bin/skryb.cmd"), "--enable-autostart"], check=True, timeout=60)
    before = len(log())
    open_as_a_person(AT_SIGN_IN)
    wait_for_log(LOG_READY, before)
    until(icon, 10, "Skryb's icon by the clock")
    assert skrybs() == [its_process()] and not window_on_the_screen(), f"{skrybs()}, and the window is {'' if window_on_the_screen() else 'not '}open"

with step(f"Once more from {PYTHONS}, with my settings as they were"):
    quit_skryb()
    play_github(CANT_START)
    open_as_a_person(shortcut_to(APP / "unins000.exe", "/SILENT /SUPPRESSMSGBOXES"))
    until(lambda: not APP.exists(), 120, "The end of the uninstall")
    assert not AT_SIGN_IN.exists(), "Windows would still start Skryb when I sign in"
    CONFIG.write_bytes(my_config)
    before = len(log())
    install(ITS_SETUP)
    wait_for_log(READY_IN_PYTHON, before, 120)
    until(icon, 10, "Skryb's icon by the clock")
    put_the_icon_on_the_taskbar()

with step(f"{BROKEN} can't start on this PC: {PYTHONS} is back by itself, says so, and doesn't offer it again", expects=("couldn't start on this PC",)):
    page, before = let_it_find_the_update(), len(log())
    was_first: list[bool] = []
    breaker = threading.Thread(target=make_it_fail_to_start, args=(BROKEN, was_first))
    breaker.start()
    page.get_by_role("button", name="Restart and update", exact=True).click()
    window_is_gone(400)
    wait_for_log(READY_IN_PYTHON, before, 120)
    until(icon, 10, "Skryb's icon by the clock")
    breaker.join()
    assert was_first == [True] and its_folder().name == BROKEN, f"{BROKEN} had started before its code was gone, or wasn't installed"
    if not window_on_the_screen():
        open_skryb()
    page = window()
    go_to("Settings")
    page.get_by_text(f"Skryb {BROKEN} couldn't start on this PC, so you have {PYTHONS} again").first.wait_for()
    page.get_by_role("main").get_by_role("button", name="Check for updates", exact=True).click()
    time.sleep(4)
    page.get_by_text(f"Skryb {BROKEN} couldn't start on this PC").first.wait_for()
    assert not page.get_by_role("button", name="Restart and update", exact=True).count(), "It offers the one that can't start"

with step("All that is mine is still there, and it dictates"):
    assert_settings_are(mine)
    close_the_window()
    box = notepad()
    dictate(AFTERWARDS, shortcut=SHORTCUT)
    assert_same_words(text_that_lands(box), AFTERWARDS)
