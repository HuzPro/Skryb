"""Do setup and the uninstaller leave everything alone that isn't Skryb's? They really run, so only on a PC that is thrown away.

python scripts/check_setup.py <the folder with a setup and a newer one>
"""

import _winapi
import contextlib
import os
import re
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterable
from pathlib import Path

SOMEBODYS = (
    "notes.txt", "20.1.0/node.exe", "bin/backup.cmd", "deleted-photos/lake.jpg", "requirements/garden.txt", "tools/saw.exe", "wheels/bicycle.txt",
)
A_PYTHON = ("python/python.exe", "python/pythonw.exe", "python/python3.dll", "python/python312.dll", "python/DLLs/_ssl.pyd", "python/Lib/os.py")
SKRYB_035 = (
    *A_PYTHON, "python/Lib/site-packages/skryb/__init__.py", "python/Scripts/.empty", "python/Scripts/pip.exe", "python/Skryb.exe",
    "python/skryb-cli.exe", "requirements/requirements-amd.txt", "tools/release/__init__.py", "tools/release/notices.py",
    "wheels/skryb-0.35.1-py3-none-any.whl", "installed.ini", "LICENSE.txt", "NOTICE.txt", "THIRD-PARTY-NOTICES.txt", "skryb.ico",
)


def put(folder: Path, files: Iterable[str]) -> None:
    for name in files:
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_text(f"{folder.name}: {name}", encoding="utf-8")


def everything(folder: Path) -> dict[str, bytes]:
    """Also by the links to other folders."""
    found = {}
    for inside, folders, files in os.walk(folder, followlinks=True):
        found.update({os.path.join(inside, name): b"" for name in folders})
        for name in files:
            with contextlib.suppress(FileNotFoundError, PermissionError):  # the uninstaller is just deleting it
                found[os.path.join(inside, name)] = Path(inside, name).read_bytes()
    return found


def run(program: Path, *switches: str) -> None:
    subprocess.run([str(program), "/VERYSILENT", "/SUPPRESSMSGBOXES", "/NORESTART", *switches], check=True, timeout=300)
    subprocess.run(["taskkill", "/f", "/t", "/im", "Skryb.exe"], capture_output=True)  # setup has started it


def _still_uninstalling(skryb: Path, before: dict[str, bytes]) -> bool:
    if (skryb / "unins000.exe").exists() or (skryb / "unins000.dat").exists():
        return True
    return str(skryb) not in before and skryb.exists()


def uninstall(skryb: Path, before: dict[str, bytes]) -> None:
    run(skryb / "unins000.exe")
    for _ in range(150):  # it deletes itself once it has ended
        if not _still_uninstalling(skryb, before):
            now = everything(place)
            if now == before:
                return
        time.sleep(0.2)
    now = everything(place)
    raise SystemExit(
        f"Gone: {sorted(before.keys() - now.keys())}\nStill there: {sorted(now.keys() - before.keys())}\n"
        f"Changed: {sorted(name for name in before.keys() & now.keys() if before[name] != now[name])}"
    )


def _setup_sort_key(path: Path) -> tuple[tuple[int, ...], float]:
    version = path.stem.rpartition("-")[2]
    return tuple(int(part) for part in re.findall(r"\d+", version)), os.path.getmtime(path)


setup, newer = sorted(Path(sys.argv[1]).resolve().glob("*.exe"), key=_setup_sort_key)
place = Path(tempfile.mkdtemp()).resolve()
photos, pytorch = place / "Photos", place / "PyTorch, as drive C is full"
put(photos, ["2025/lake.jpg"])
put(pytorch, ["lib/torch_cpu.dll"])

typed = place / "My programs"
put(typed, [*SOMEBODYS, *A_PYTHON, "python/Lib/site-packages/requests/__init__.py", "LICENSE.txt"])
_winapi.CreateJunction(str(photos), str(typed / "photos"))
before = everything(place)
run(setup, f"/DIR={typed}")
run(newer)
assert (typed / "Skryb" / "starts.txt").read_text(encoding="utf-8").startswith(newer.stem.rpartition("-")[2])
uninstall(typed / "Skryb", before)
print("It gets a folder of its own among other things, and only that one goes.")

shared = place / "Tools"  # setups up to 0.35 took it as it was
put(shared, [*SOMEBODYS, "python/sort photos.py", "python/scripts/rename.ps1", "tools/release/publish.py"])
_winapi.CreateJunction(str(photos), str(shared / "python" / "photos"))
before = everything(place)
put(shared, SKRYB_035)
_winapi.CreateJunction(str(pytorch), str(shared / "python/Lib/site-packages/torch"))
run(setup, f"/DIR={shared}")
assert (shared / "starts.txt").exists()
uninstall(shared, before)
print("Where an older one shares a folder with other things, it is updated there and goes alone.")
