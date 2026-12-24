"""A window with a box to write in, for the walk to have in front. It notes every key and middle click that reaches it, and its text."""

import json
import sys
import tkinter

notes = open(sys.argv[1], "a", encoding="utf-8", buffering=1)
window = tkinter.Tk()
window.title("In front")
window.geometry("900x480+60+60")
box = tkinter.Text(window)
box.pack(fill="both", expand=True)


def note(**what: object) -> None:
    notes.write(json.dumps(what) + "\n")


def look_at_the_text(before: str = "") -> None:
    box.mark_set("insert", "end")  # wherever a click has put it
    if (text := box.get("1.0", "end-1c")) != before:
        note(text=text)
    window.after(50, look_at_the_text, text)


for event, is_down in (("Press", True), ("Release", False)):
    box.bind_class("notes", f"<Key{event}>", lambda key, is_down=is_down: note(key=key.keycode, down=is_down))
    box.bind_class("notes", f"<Button{event}-2>", lambda _, is_down=is_down: note(key=4, down=is_down))
box.bindtags(("notes", *box.bindtags()))
box.focus_force()
look_at_the_text()
window.mainloop()
