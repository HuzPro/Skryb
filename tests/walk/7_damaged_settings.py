"""7. A power cut left the settings full of zeros."""

import subprocess
import winreg

from tools import APP, DATA, LOUDSPEAKER, SEEN, assert_same_words, dictate, notepad, quit_skryb, start_skryb, step, text_that_lands, until

CONFIG = DATA / "config.json"
WORDS = "The postman brought a parcel with holes in the lid."

with step("Skryb starts with its defaults, says so, and keeps the damaged file", expects=("a warning above the pill", "The settings can't be read, so Skryb starts with its defaults")):
    quit_skryb()
    good = CONFIG.read_bytes()
    zeros = bytes(len(good))
    CONFIG.write_bytes(zeros)
    start_skryb()
    until(lambda: any("a warning above the pill" in seen for seen in SEEN), 15, "A notice about it")
    kept = [file.name for file in DATA.glob("config-*.json") if file.read_bytes() == zeros]
    assert len(kept) == 1, f"The damaged file isn't kept: {[file.name for file in DATA.glob('config*')]}"

with step("It dictates all the same, now with the microphone Windows uses"):
    box = notepad()
    dictate(WORDS, to=LOUDSPEAKER)
    assert_same_words(text_that_lands(box), WORDS)

with step("My own settings work again once they are back"):
    quit_skryb()
    CONFIG.write_bytes(good)
    start_skryb()
    box = notepad()
    dictate(WORDS)
    assert_same_words(text_that_lands(box), WORDS)

with step("“skryb --doctor” answers in a terminal"):
    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as environment:
        assert str(APP / "bin") in winreg.QueryValueEx(environment, "Path")[0], "The skryb command isn't on the path"
    answer = subprocess.run([str(APP / "bin" / "skryb.cmd"), "--doctor"], capture_output=True, text=True, timeout=60)
    print("      " + answer.stdout.strip().replace("\n", "\n      "))
    assert answer.returncode == 0 and answer.stdout.strip() and not answer.stderr.strip(), f"It ended with {answer.returncode}: {answer.stdout}\n{answer.stderr}"
