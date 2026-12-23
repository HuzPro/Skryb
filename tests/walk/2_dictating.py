"""2. Dictating: held, locked by a double tap, called off, pasted again, a long one, and the next while the last is written."""

import time

from tools import (
    CTRL, DICTATE, ESC, WIN, assert_same_words, choose_by_the_clock, clipboard, close_the_window, go_to, held, log, notepad, open_skryb, press, put_on_the_clipboard,
    save_settings, say, step, text_in, text_that_lands, until, voice, wait_for_log,
)

HOLD = (CTRL, WIN)
HELD = "The baker sells warm bread before sunrise."
LOCKED = "Our uncle painted the garden door green."
CALLED_OFF = "Nobody should ever read this sentence about purple elephants."
LONG = (
    "Good morning everyone, and thank you for coming to the garden meeting. First, we need three volunteers to water the tomatoes while the school is closed. "
    "Second, the old wooden fence behind the shed has fallen over again, and this time we should build a proper one out of stone. Third, the bakery on the corner "
    "has offered us flour and butter for the summer party, as long as we return the big mixing bowls on Monday. After the party we will wash the tables, fold the "
    "chairs, and carry everything back to the church hall. Please remember that the hall closes at nine, and that the caretaker lives far away. If it rains, we "
    "move the music and the games into the barn, where there is room for sixty people and a small stage. The children would like to perform their play about the "
    "lost whale, so somebody has to paint a large blue curtain before the end of June. Whoever still has a key to the shed, please hang it on the nail behind the "
    "door, because we have only two left. The ladder stays at the farm until Easter, and the farmer is glad to lend us a saw and a box of nails as well. Finally, "
    "my cousin is looking for a home for four kittens, and she says that the black one catches mice."
)
NEXT = "Now the second message starts, and it talks about a red kite above the hill."
MINE = "something of my own, copied before"

for words in (HELD, LOCKED, CALLED_OFF, LONG, NEXT):
    voice(words)

# While only Ctrl is down, the page already says that Ctrl alone won't do.
with step("A second shortcut is recorded in the window: Ctrl and Windows, to hold", expects=("in the window: Ctrl needs another key with it.",)):
    open_skryb()
    page = go_to("Shortcuts")
    page.get_by_role("button", name="Add another").click()
    page.get_by_text("Press the keys or a mouse button").wait_for()
    press(*HOLD)
    page.get_by_role("combobox", name="Tap or hold").nth(1).click()
    page.get_by_role("option", name="Hold", exact=True).click()
    save_settings()
    close_the_window()

with step("Held, it records until the keys are let go, and my clipboard is as it was"):
    box = notepad()
    put_on_the_clipboard(MINE)
    with held(*HOLD):
        time.sleep(0.6)
        say(HELD)
        time.sleep(0.3)
    assert_same_words(text_that_lands(box), HELD)
    assert clipboard() == MINE, f"The clipboard has “{clipboard()}”"

with step("Tapped twice, it goes on without a hand on the keys, until the next tap"):
    box = notepad()
    press(*HOLD)
    time.sleep(0.08)
    press(*HOLD)
    time.sleep(0.6)
    say(LOCKED)
    time.sleep(0.4)
    press(*HOLD)
    assert_same_words(text_that_lands(box), LOCKED)

with step("Esc calls a recording off, and nothing is written"):
    box, before = notepad(), len(log())
    press(*DICTATE)
    time.sleep(0.6)
    say(CALLED_OFF)
    press(ESC)
    wait_for_log("Recording cancelled.", before, 5)
    time.sleep(3)
    assert not text_in(box), f"Notepad has “{text_in(box)}”"

with step("“Paste the last dictation again” in the menu by the clock does so"):
    choose_by_the_clock("Paste the last dictation again")
    assert_same_words(text_that_lands(box), LOCKED)

with step("More than a minute of talking, and the next dictation begun while it is still written: both land whole, in order"):
    box = notepad()
    press(*DICTATE)
    time.sleep(0.6)
    say(LONG)
    time.sleep(0.4)
    press(*DICTATE)
    time.sleep(0.1)
    press(*DICTATE)
    time.sleep(0.6)
    say(NEXT)
    time.sleep(0.4)
    press(*DICTATE)
    until(lambda: "kite" in text_in(box), 60, "The second text")
    time.sleep(1.5)
    assert_same_words(text_in(box), LONG, NEXT)
