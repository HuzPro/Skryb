"""8. Quit, and uninstall."""

import os
import re
import shutil
import time
import winreg
from pathlib import Path

from tools import (
    APP, DATA, OUT, START_MENU, a_silent_server_for, choose_by_the_clock, go_to, open_as_a_person, open_skryb, processes, shortcut_to, start_skryb, step,
    until,
)

LOCAL = Path(os.environ["LOCALAPPDATA"])
UNINSTALL = r"Software\Microsoft\Windows\CurrentVersion\Uninstall"
MODEL = "https://huggingface.co/moondream/parakeet-ultra/resolve/main/model.safetensors"
# My settings, models and logs, for the day I install it again, and what belongs to this PC alone.
STAYS = {DATA, LOCAL / "Skryb"}


def in_windows_list() -> list[str]:
    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, UNINSTALL) as programs:
        names = [winreg.EnumKey(programs, n) for n in range(winreg.QueryInfoKey(programs)[0])]
    return [name for name in names if "9187E2EA-14AD-4006-88AB-4E230B8FF89C" in name]


with step("Quit leaves nothing running, and doesn't wait for a download whose server sends nothing"):
    open_skryb()
    card = go_to("Model").get_by_role("radio", name=re.compile("^Parakeet Ultra")).locator("xpath=ancestor::div[contains(@class,'surface')][1]")
    with a_silent_server_for(MODEL):
        card.get_by_role("button", name="Download").click()
        card.get_by_role("button", name="Pause").wait_for()
        time.sleep(3)  # its small files have come from another server by then
        choose_by_the_clock("Quit")
        until(lambda: not processes("Skryb.exe"), 5, "No Skryb left")
    until(lambda: not processes("msedgewebview2.exe"), 10, "No WebView2 left")

with step("Uninstalled while its window is open, it closes, and only my own things stay"):
    start_skryb()
    open_skryb()
    shutil.copytree(DATA / "diagnostics", OUT / "logs-before-the-uninstall", dirs_exist_ok=True)
    assert in_windows_list(), "Skryb isn't in Windows' list of programs"
    open_as_a_person(shortcut_to(APP / "unins000.exe", "/SILENT /SUPPRESSMSGBOXES"))
    until(lambda: not APP.exists() and not in_windows_list(), 120, "The end of the uninstall")
    left = {one for folder in (DATA.parent, LOCAL, LOCAL / "Programs", START_MENU, Path.home() / "Desktop") for one in folder.iterdir() if "skryb" in one.name.lower()}
    for one in sorted(left):
        print(f"      left: {one}, {sum(file.stat().st_size for file in one.rglob('*') if file.is_file()) / 1e6:.1f} MB")
    assert left == STAYS, f"Left on the PC: {sorted(map(str, left))}"
    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as environment:
        assert "Skryb" not in winreg.QueryValueEx(environment, "Path")[0], "The path still names its folder"
