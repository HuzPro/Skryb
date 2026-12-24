"""4. What was said is kept and found again, and the names and replacements I add are used at once."""

import time

from tools import (
    DATA, DICTATE, a_password_box, assert_same_words, click_into_notepad, clipboard, close_the_window, dictate, go_to, notepad, open_skryb, press,
    put_on_the_clipboard, say, step, text_that_lands, voice, what_the_loudspeaker_plays,
)

BOAT = "The boat leaves the island at noon and comes back before dark."
SOUP = "Grandmother cooks a big pot of lentil soup every Thursday."
SECRET = "Nine purple lanterns float down the quiet river."

with step("History keeps my dictations once I tell it to"):
    open_skryb()
    page = go_to("History", "Dictation")
    page.get_by_role("button", name="History settings").click()
    page.get_by_role("switch", name="Save my dictations").click()
    page.get_by_role("dialog").get_by_role("button", name="Save", exact=True).click()
    page.get_by_role("dialog").wait_for(state="hidden")
    close_the_window()
    for words in (BOAT, SOUP):
        box = notepad()
        dictate(words)
        assert_same_words(text_that_lands(box), words)

with step("Both are in the list, and a search finds the one"):
    open_skryb()
    page = go_to("History", "Dictation")
    listed = page.get_by_role("listbox", name="Dictations").get_by_role("option")
    listed.filter(has_text="island").wait_for()
    listed.filter(has_text="soup").wait_for()
    page.get_by_role("textbox", name="Search history").fill("island")
    listed.filter(has_text="soup").wait_for(state="detached")
    assert listed.count() == 1 and "island" in listed.inner_text(), f"The search for “island” found {listed.all_inner_texts()}"

with step("Play plays it, and Copy copies it"):
    page.get_by_role("button", name="Play", exact=True).click()
    loudest = what_the_loudspeaker_plays(3)
    assert loudest > 0.02, f"The loudspeaker stayed silent, {loudest:.4f} at most"
    page.get_by_role("button", name="Stop", exact=True).or_(page.get_by_role("button", name="Play", exact=True)).click()
    put_on_the_clipboard("nothing yet")
    page.get_by_role("button", name="Copy", exact=True).click()
    page.get_by_text("Copied.").wait_for()
    assert_same_words(clipboard(), BOAT)

with step("Delete takes it away for good"):
    page.get_by_role("button", name="Delete", exact=True).click()
    page.get_by_role("dialog").get_by_role("button", name="Delete", exact=True).click()
    page.get_by_role("textbox", name="Search history").fill("")
    listed.filter(has_text="soup").wait_for()
    listed.filter(has_text="island").wait_for(state="detached")  # the list as it was shows for a moment
    close_the_window()

with step("What I say with the cursor in a password box is kept nowhere, though I go on to Notepad before I end it"):
    voice(SECRET)
    box, sounds = notepad(), sorted(DATA.glob("diagnostics/*/audio/*"))
    with a_password_box():
        press(*DICTATE)
        time.sleep(0.6)
        say(SECRET)
        click_into_notepad()
        press(*DICTATE)
        assert_same_words(text_that_lands(box), SECRET)
    assert sorted(DATA.glob("diagnostics/*/audio/*")) == sounds, "Its sound is saved"
    open_skryb()
    page = go_to("History", "Dictation")
    newest = page.get_by_role("listbox", name="Dictations").get_by_role("option").first.inner_text()
    assert "Not saved" in newest and "lanterns" not in newest, f"The newest in History is “{newest}”"

with step("A name and a replacement I add are used in the next dictation"):
    go_to("Dictionary")
    page.get_by_role("textbox", name="Right spelling").fill("Brightwater")
    page.get_by_role("textbox", name="Comes out as").fill("bright water")
    page.get_by_role("textbox", name="Right spelling").press("Enter")
    page.get_by_text("Brightwater", exact=True).wait_for()
    page.get_by_role("textbox", name="When I say").fill("the usual address")
    page.get_by_role("textbox", name="Type this").fill("12 Harbour Lane, Fernhill")
    page.get_by_role("textbox", name="When I say").press("Enter")
    page.get_by_text("12 Harbour Lane, Fernhill", exact=True).wait_for()
    close_the_window()
    box = notepad()
    dictate("We meet at bright water on Friday, so please send the boxes to the usual address.")
    text = text_that_lands(box)
    assert "Brightwater" in text and "12 Harbour Lane, Fernhill" in text, f"The text is “{text}”"
