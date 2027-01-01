"""5. Meetings: a sound file and a live one, from the start until each is saved, with the real models of a PC without a graphics card."""

import json
import re
import time
import wave
from pathlib import Path

import sounddevice
from playwright.sync_api import expect

from tools import (
    DAVID, ESC, LOG_COHERE_READS, LOG_MODEL_OF_ITS_OWN, LOUDSPEAKER, MICROPHONE, ZIRA, assert_same_words, choose_in_windows_file_dialog, dictate,
    go_to, icon_picture, is_in, log, make_it_windows_own_microphone, menu_by_the_clock, notepad, open_skryb, press, save_settings, say, step, text_that_lands, until, voice,
    wait_for_log, what_the_loudspeaker_plays,
)

REPORT = (
    (ZIRA, "Hello, this is a short report from the allotment. We planted forty tulips along the path, and the rain did the rest."),
    (DAVID, "The wheelbarrow is back in the shed, next to the blue watering can. Somebody has oiled the wheel."),
    (ZIRA, "On Thursday the school visits us, so please leave the gate open. Thank you, and see you next week."),
)
THEM_AND_ME = (
    (ZIRA, LOUDSPEAKER, "Good afternoon, and welcome to the kite club. The first race starts at ten o'clock on Sunday."),
    (DAVID, MICROPHONE, "I can bring the lemonade and two folding tables."),
    (ZIRA, LOUDSPEAKER, "Thank you. Please bring a warm coat, because the hill is windy in the morning."),
    (DAVID, MICROPHONE, "Then I will pack the red kite as well."),
)
MEANWHILE = "The caretaker keeps the spare key under the green flowerpot."


def one_file(lines: tuple[tuple[str, str], ...], name: str) -> Path:
    """What they say one after the other, as one sound file."""
    together = voice(lines[0][1], lines[0][0]).with_name(name)
    with wave.open(str(together), "wb") as out:
        for n, (who, words) in enumerate(lines):
            with wave.open(str(voice(words, who))) as one:
                if n == 0:
                    out.setparams(one.getparams())
                out.writeframes(one.readframes(one.getnframes()) + bytes(one.getframerate()))
    return together


def newest_meeting() -> dict:
    kept = [file for folder in (Path("D:/Meetings"), Path.home() / "Documents" / "Skryb Meetings") for file in folder.glob("*/transcript.json")]
    return json.loads(max(kept, key=lambda file: file.stat().st_mtime).read_text(encoding="utf-8"))


report = one_file(REPORT, "allotment report.wav")
for who, _, words in THEM_AND_ME:
    voice(words, who)
voice(MEANWHILE)
make_it_windows_own_microphone(LOUDSPEAKER)  # it hears only the others, so what I say is there only if the one picked in Skryb is recorded

with step("The models a meeting needs are downloaded"):
    open_skryb()
    page = go_to("Home", "Meetings")
    page.get_by_role("button", name="Download", exact=True).click()
    expect(page.get_by_role("button", name="Start meeting")).to_be_enabled(timeout=400_000)

with step("A sound file becomes a saved meeting: every word, and the two voices told apart"):
    page.get_by_role("button", name="Choose file").click()
    choose_in_windows_file_dialog(report)
    page.get_by_text("Saved", exact=True).wait_for(timeout=240_000)
    meeting = newest_meeting()
    assert_same_words(" ".join(line["text"] for line in meeting["entries"]), *(words for _, words in REPORT))
    speakers = {line["speaker"] for line in meeting["entries"]}
    assert len(speakers) == 2, f"Two people spoke, and Skryb heard {len(speakers)}"

with step("Dictation gets the model that wrote it down"):
    go_to("Model", "Dictation").get_by_role("radio", name=re.compile(r"^Cohere Transcribe 2\.0 Nano.*installed$")).click()
    before = len(log())
    save_settings()
    wait_for_log(LOG_COHERE_READS, before)

with step("A live meeting shows both sides as they talk, and so does the icon"):
    go_to("History", "Meetings")
    go_to("Home", "Meetings")
    at_rest = icon_picture()
    # As in every call, the loudspeaker stays in use while nobody talks. Else the meeting would move to the cable I speak into, and miss what comes next.
    call = sounddevice.OutputStream(channels=2, callback=lambda out, *_: out.fill(0))
    call.start()
    page.get_by_role("button", name="Start meeting").click()
    page.get_by_role("button", name="Stop recording").wait_for(timeout=60_000)
    time.sleep(1)
    for who, where, words in THEM_AND_ME:
        say(words, who, where)
        time.sleep(0.8)
    page.get_by_text("lemonade").first.wait_for(timeout=120_000)
    assert icon_picture() != at_rest, "The icon looks as it does at rest"
    assert "Stop recording the meeting" in menu_by_the_clock(), "The menu by the clock doesn't offer to stop it"
    press(ESC)

with step("A dictation in the middle of it lands in Notepad"):
    box = notepad()
    dictate(MEANWHILE)
    assert_same_words(text_that_lands(box, 60), MEANWHILE)

with step("Stopped, it is saved with every word"):
    page.get_by_role("button", name="Stop recording").click()
    call.close()
    page.get_by_text("Saved", exact=True).wait_for(timeout=240_000)
    meeting = newest_meeting()
    assert_same_words(" ".join(line["text"] for line in sorted(meeting["entries"], key=lambda line: line["start"])), *(words for *_, words in THEM_AND_ME), MEANWHILE)
    until(lambda: icon_picture() == at_rest, 10, "The icon as it is at rest")
    assert not any(is_in(line, LOG_MODEL_OF_ITS_OWN) for line in log()[before:]), "The meeting loaded a model of its own"

with step("Both are in the list, and one can be opened and played"):
    go_to("History", "Meetings")
    listed = page.get_by_role("navigation", name="Past meetings").get_by_role("link")
    until(lambda: listed.count() == 2, 10, "Two meetings in the list")
    listed.last.click()
    page.get_by_text("wheelbarrow").first.wait_for()
    page.get_by_role("button", name="Play", exact=True).first.click()
    loudest = what_the_loudspeaker_plays(3)
    assert loudest > 0.02, f"The loudspeaker stayed silent, {loudest:.4f} at most"
