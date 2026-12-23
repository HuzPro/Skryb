"""3. Every page opens, and every switch can be turned and stays turned after a restart."""

import time
from collections.abc import Iterator

from playwright.sync_api import Locator, Page

from tools import assert_settings_are, close_the_window, go_to, open_skryb, quit_skryb, save_settings, settings, start_skryb, step, window


def every_page() -> Iterator[Page | Locator]:
    """Each page on the left, of Dictation and of Meetings, with History's own settings, and both halves of Settings."""
    page = window()
    for mode in ("Dictation", "Meetings"):
        go_to("Home", mode)
        for name in page.get_by_role("navigation", name="Pages").get_by_role("link").all_inner_texts():
            yield go_to(name.strip(), mode)
            if (mode, name.strip()) == ("Dictation", "History"):
                page.get_by_role("button", name="History settings").click()
                yield page.get_by_role("dialog")
                page.get_by_role("dialog").get_by_role("button", name="Done").or_(page.get_by_role("dialog").get_by_role("button", name="Save", exact=True)).click()
                page.get_by_role("dialog").wait_for(state="hidden")
    go_to("Settings")
    for half in ("General", "Privacy"):
        page.get_by_role("radio", name=half, exact=True).click()
        yield page


def turn_every_switch() -> dict[str, bool]:
    """Each once, wherever it is first met, and saved page by page. What each was before."""
    was: dict[str, bool] = {}
    for place in every_page():
        while True:
            now = {one.get_attribute("aria-label") or "?": one for one in place.get_by_role("switch").all()}
            is_on = {name: one.get_attribute("aria-checked") == "true" for name, one in now.items()}
            wrong = [name for name in now if name in was and now[name].is_enabled() and is_on[name] == was[name]]
            assert not wrong, f"Turned, and yet as before: {wrong}"
            # From the last to the first, as some work only while the one above them is on.
            still_to_turn = [name for name in reversed(now) if name not in was and now[name].is_enabled()]
            if not still_to_turn:
                break
            was[still_to_turn[0]] = is_on[still_to_turn[0]]
            now[still_to_turn[0]].click()
            time.sleep(0.2)
        if isinstance(place, Page) and place.get_by_role("button", name="Save", exact=True).is_visible():
            save_settings()
    return was


with step("Every page opens"):
    open_skryb()
    for _ in every_page():
        time.sleep(0.5)

with step("Every switch can be turned"):
    at_first = settings()
    was = turn_every_switch()
    print(f"      {len(was)} switches: {', '.join(was)}")

with step("Skryb is started again, and each is as I left it; I turn it back"):
    close_the_window()
    quit_skryb()
    start_skryb()
    open_skryb()
    later = turn_every_switch()
    forgotten = [name for name in was if later.get(name) == was[name]]
    assert not forgotten and later.keys() == was.keys(), f"Not as I left them: {forgotten}, or only there once: {later.keys() ^ was.keys()}"

with step("The settings are what they were at first"):
    close_the_window()
    assert_settings_are(at_first)
