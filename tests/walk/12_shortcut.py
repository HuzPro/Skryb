"""12. The shortcut: every press counts once, also while Skryb is held up, after a change in the window and on a mouse button."""

import subprocess
import threading
import time
from collections.abc import Callable

from tools import (
    ALT, CTRL, DICTATE, ESC, LOG_BEGINS, LOG_CALLED_OFF, LOG_ENDS, LOG_HOOK_IS_BACK, MIDDLE_BUTTON, START_MENU, InFront, assert_same_words,
    close_the_window, go_to, held, held_up, icon, is_in, log, notepad, open_skryb, press, quit_skryb, save_settings, say, step, text_in, type_fast, unasked,
    until, user32, voice, wait_for_log,
)

HOLD, NEW, F9 = (CTRL, ALT, ord("J")), (CTRL, ALT, ord("U")), 0x78
WORDS = "The old garden gate is open again."
TYPED = (
    "Mrs Hammond will bring the big kettle, the mugs and a jug of milk. We begin at half past six, so please come by the back gate, hang your coat in the hall "
    "and help Keith with the heavy benches. Kim makes the hot soup, Matthew keeps the money, and nobody goes home hungry."
)

voice(WORDS)
front = InFront()


def happened(since: int) -> list[str]:
    """What Skryb has done with recordings since then, in order."""
    return [what for line in log()[since:] for what in (LOG_BEGINS, LOG_ENDS, LOG_CALLED_OFF) if is_in(line, what)]


def dictated(begin: Callable[[], None], end: Callable[[], None]) -> list[int]:
    """It begins once, ends once, and its text lands once. The keys that went down for the program in front."""
    since, text = len(log()), front.text()
    front.keys()
    begin()
    wait_for_log(LOG_BEGINS, since, 10)
    time.sleep(0.6)
    say(WORDS)
    time.sleep(0.4)
    assert happened(since) == [LOG_BEGINS], f"Before the end: {happened(since)}"
    end()
    wait_for_log(LOG_ENDS, since, 10)
    until(lambda: front.text() != text, 30, "The text in the program in front")
    time.sleep(1.5)
    assert happened(since) == [LOG_BEGINS, LOG_ENDS], f"After the end: {happened(since)}"
    assert_same_words(front.text().removeprefix(text), WORDS)
    return front.keys()


def tapped(*keys: int) -> Callable[[], None]:
    return lambda: press(*keys)


def twice() -> None:
    press(*HOLD)
    time.sleep(0.08)
    press(*HOLD)


def while_held_up(seconds: float, do: Callable[[], None]) -> Callable[[], None]:
    def do_it() -> None:
        with held_up(seconds):
            do()
    return do_it


def when_unasked(do: Callable[[], None]) -> Callable[[], None]:
    def do_it() -> None:
        with unasked():
            do()
            time.sleep(0.5)
    return do_it


def start_skryb_in_the_middle_of_a_tap() -> None:
    subprocess.Popen(["explorer.exe", str(next(START_MENU.rglob("Skryb.lnk")))])
    with held(CTRL, ALT):
        assert not icon(), "Skryb was there before Ctrl and Alt went down"
        until(icon, 20, "Skryb's icon by the clock")
        time.sleep(1)
        press(ord("M"))


def change_the_shortcut(row: int, *keys: int, hold: bool = False) -> None:
    """The first one, or a new one below it."""
    open_skryb()
    page = go_to("Shortcuts")
    if row:
        page.get_by_role("button", name="Add another").click()
    else:
        page.get_by_role("button", name="Record", exact=True).first.click()
    page.get_by_text("Press the keys or a mouse button").wait_for()
    press(*keys)
    page.get_by_text("Press the keys or a mouse button").wait_for(state="hidden")
    mode = page.get_by_role("combobox", name="Tap or hold")
    mode = mode.last if row else mode.first
    if hold != ("Hold" in mode.inner_text()):
        mode.click()
        page.get_by_role("option", name="Hold" if hold else "Tap", exact=True).click()
    save_settings()
    close_the_window()
    front.come_back()


with step("A tap begins one recording and the next one ends it, and the program in front hears nothing of the M"):
    for _ in range(2):
        assert ord("M") not in dictated(tapped(*DICTATE), tapped(*DICTATE))

with step("A new one to hold, Ctrl, Alt and J: it records once, from the first moment until I let go"):
    change_the_shortcut(1, *HOLD, hold=True)
    finger = held(*HOLD)
    assert ord("J") not in dictated(finger.__enter__, lambda: finger.__exit__(None, None, None))

with step("Tapped twice, it goes on by itself, and one more press ends it"):
    assert ord("J") not in dictated(twice, tapped(*HOLD))

with step("Esc calls a recording off, once and for Skryb alone; the next Esc is for the program in front"):
    since, text = len(log()), front.text()
    press(*DICTATE)
    wait_for_log(LOG_BEGINS, since, 10)
    front.keys()
    press(ESC)
    wait_for_log(LOG_CALLED_OFF, since, 10)
    time.sleep(1)
    assert ESC not in front.keys()
    press(ESC)
    time.sleep(1)
    assert front.keys() == [ESC]
    assert happened(since) == [LOG_BEGINS, LOG_CALLED_OFF] and front.text() == text

for seconds in (0.5, 2):
    with step(f"Skryb is held up for {seconds} s when I tap to begin, and when I tap to end: each tap is heard once"):
        dictated(while_held_up(seconds, tapped(*DICTATE)), tapped(*DICTATE))
        dictated(tapped(*DICTATE), while_held_up(seconds, tapped(*DICTATE)))

    with step(f"Skryb is held up for {seconds} s when I press the one to hold, and when I let go: it begins once and ends once"):
        finger = held(*HOLD)
        dictated(while_held_up(seconds, finger.__enter__), lambda: finger.__exit__(None, None, None))
        finger = held(*HOLD)
        dictated(finger.__enter__, while_held_up(seconds, lambda: finger.__exit__(None, None, None)))

with step("Windows doesn't ask Skryb about keys any more, and right then I tap to begin, and to end: each tap is heard once"):
    since = len(log())
    dictated(when_unasked(tapped(*DICTATE)), when_unasked(tapped(*DICTATE)))
    came_back = [line for line in log()[since:] if is_in(line, LOG_HOOK_IS_BACK)]
    assert len(came_back) == 2, came_back

with step("The same while Skryb is held up for 2 s, and I tap the one to hold twice: it goes on by itself, and one more press ends it"):
    dictated(when_unasked(while_held_up(2, twice)), tapped(*HOLD))

with step("I type fast in Notepad while Skryb is held up again and again: no letter is missing, doubled or stuck"):
    front.step_aside()
    since, box, done = len(log()), notepad(), threading.Event()

    def hold_it_up() -> None:
        while not done.wait(0.4):
            for seconds in (0.5, 2, 0.1):
                with held_up(seconds):
                    pass

    meanwhile = threading.Thread(target=hold_it_up)
    meanwhile.start()
    type_fast(TYPED)
    done.set()
    meanwhile.join()
    time.sleep(1)
    assert text_in(box) == TYPED, f"“{TYPED}” became “{text_in(box)}”"
    assert not happened(since), happened(since)
    front.come_back()

with step("While the window records a shortcut, the old one begins no recording"):
    since = len(log())
    open_skryb()
    page = go_to("Shortcuts")
    page.get_by_role("button", name="Record", exact=True).first.click()
    page.get_by_text("Press the keys or a mouse button").wait_for()
    press(*DICTATE)
    page.get_by_text("Press the keys or a mouse button").wait_for(state="hidden")
    time.sleep(1)
    assert not happened(since), happened(since)
    close_the_window()
    front.come_back()

with step("Changed in the window, the new shortcut works at once, and the old one is for the program in front again"):
    change_the_shortcut(0, *NEW)
    since = len(log())
    front.keys()
    press(*DICTATE)
    time.sleep(1.5)
    assert not happened(since) and front.keys().count(ord("M")) == 1
    assert NEW[-1] not in dictated(tapped(*NEW), tapped(*NEW))

with step("On the middle mouse button: tapped it begins and ends, held it records until I let go, and nobody else hears of it"):
    change_the_shortcut(0, MIDDLE_BUTTON)
    assert MIDDLE_BUTTON not in dictated(tapped(MIDDLE_BUTTON), tapped(MIDDLE_BUTTON))
    change_the_shortcut(0, MIDDLE_BUTTON, hold=True)
    finger = held(MIDDLE_BUTTON)
    assert MIDDLE_BUTTON not in dictated(finger.__enter__, lambda: finger.__exit__(None, None, None))

with step("F9, recorded again and held on, begins nothing and reaches no other program, and J alone begins nothing, as Ctrl and Alt came up meanwhile"):
    change_the_shortcut(0, F9)
    since = len(log())
    open_skryb()
    page = go_to("Shortcuts")
    with held(CTRL, ALT):
        page.get_by_role("button", name="Record", exact=True).first.click()
        page.get_by_text("Press the keys or a mouse button").wait_for()
        time.sleep(0.5)  # until it hears the keys
    with held(F9):
        page.get_by_text("Press the keys or a mouse button").wait_for(state="hidden")
        time.sleep(1.5)
        assert not user32.GetAsyncKeyState(F9) & 0x8000, "Windows heard of F9"
    close_the_window()
    front.come_back()
    front.keys()
    press(ord("J"))
    time.sleep(1.5)
    assert not happened(since), happened(since)
    assert front.keys() == [ord("J")]
    assert F9 not in dictated(tapped(F9), tapped(F9))

with step("The first shortcut is back, and works as before, also while Skryb is held up"):
    change_the_shortcut(0, *DICTATE)
    assert ord("M") not in dictated(tapped(*DICTATE), tapped(*DICTATE))
    dictated(while_held_up(0.5, tapped(*DICTATE)), while_held_up(0.5, tapped(*DICTATE)))

with step("Ctrl and Alt go down while Skryb still starts, and M once it is there: the tap counts, and the next one ends it"):
    quit_skryb()
    front.come_back()
    assert ord("M") not in dictated(start_skryb_in_the_middle_of_a_tap, tapped(*DICTATE))
front.close()
