"""9. Another model: Cohere's small one is downloaded on the Model page and picked there, and from then on it dictates."""

import re

from tools import (
    LOG_COHERE_READS, assert_same_words, close_the_window, dictate, go_to, log, notepad, open_skryb, save_settings, step, text_that_lands, voice, wait_for_log,
)

NANO = "Cohere Transcribe 2.0 Nano, "
WORDS = "The night train to the mountains leaves from the last platform, and the dining car is open until midnight."

voice(WORDS)

with step("Cohere's small model is downloaded, picked and saved"):
    open_skryb()
    page = go_to("Model")
    card = page.get_by_role("radio", name=NANO).locator("xpath=ancestor::div[contains(@class,'surface')][1]")
    card.get_by_role("button", name="Download").click()
    page.get_by_role("radio", name=re.compile(f"^{re.escape(NANO)}.*installed$")).click(timeout=400_000)
    before = len(log())
    save_settings()
    wait_for_log(LOG_COHERE_READS, before)
    close_the_window()

with step("What I say lands in Notepad, written by it"):
    box = notepad()
    dictate(WORDS)
    assert_same_words(text_that_lands(box), WORDS)
