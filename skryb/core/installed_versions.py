r"""The versions of Skryb in the folder it is installed in, and which of them starts.

    {app}\python\Skryb.exe, skryb-cli.exe   what shortcuts, the taskbar and agents start (native/host/skryb.c)
    {app}\starts.txt                        the folder those two run and, in its second line, the one before the last update
    {app}\0.36.0\                           one version, whole, with its own Python

An update changes no file of the Skryb that is there. Setup unpacks the new one beside it and asks its Python whether it
can read all of itself (``check``). Then it has the new one take over (``take-over``). Each step of that puts one file in
the place of another, which has happened or hasn't, whenever the PC goes off. The version before stays until the new one
has come up.

Up to 0.35 all of Skryb was in {app}\python. That folder is the version before then, and what it holds of PyTorch, OpenVINO
and AMD's runtime stays there for as long as something needs it.
"""

import contextlib
import logging
import os
import re
import shutil
import sys
import time
from collections.abc import Collection, Iterator
from pathlib import Path

from skryb.core.text_file import put_on_disk, write_whole

_logger = logging.getLogger(__name__)

PROGRAMS = "python"
SKRYB = "Skryb.exe"
IN_A_TERMINAL = "skryb-cli.exe"
_HOST = "skryb_host.dll"
_WINDOW = "Lib/site-packages/skryb/ui-bin/skryb_ui.dll"
_STARTS = "starts.txt"
_TRIED = "tried"
_WORKS = "works"
_DELETED = "deleted-"
_LOOKED_AT_BY_035 = "python3.dll"
_PYTHON_OF_035 = (3, 12)
_STAYS_FOR_NOW = "An older Skryb in %s is still in use, so it stays for now."
_A_VERSION = re.compile(r"[0-9]+\.[0-9]+\.[0-9]+(\.[0-9]+)?")
_LEFT_BY_SETUPS_UP_TO_035 = (
    "requirements", "tools", "wheels", "installed.ini", "LICENSE.txt", "NOTICE.txt", "THIRD-PARTY-NOTICES.txt",
    # Beside a PyTorch that is still in use: Skryb itself, and AMD's compiler of 1.7 GB, which PyTorch does without.
    "python/Lib/site-packages/skryb", "python/Lib/site-packages/_rocm_sdk_core/lib/llvm",
)
# Ten seconds for a virus scanner, or for a settings window that is closing.
_TRIES, _SECONDS_BETWEEN_TRIES = 40, 0.25
# A folder no start was ever meant to use is from a Setup that was ended. One that is still unpacking is younger.
_FORGOTTEN_AFTER_SECONDS = 24 * 3600.0


def program(name: str, version: Path = Path(sys.prefix)) -> Path:
    """Skryb.exe or skryb-cli.exe of this installed copy, where every update leaves it."""
    return version.parent / PROGRAMS / name


def packages_of_035(version: Path = Path(sys.prefix)) -> Path:
    """Where a Skryb up to 0.35 has left its libraries, if there was one before this."""
    return version.parent / PROGRAMS / "Lib" / "site-packages"


def use_packages_of_035(version: Path = Path(sys.prefix)) -> None:
    """Have this process find PyTorch or OpenVINO where a Skryb up to 0.35 has them. What this one came with goes first."""
    packages = packages_of_035(version)
    if sys.version_info[:2] == _PYTHON_OF_035 and (version / _HOST).is_file() and packages.is_dir():
        sys.path.append(str(packages))


def check(version: Path) -> None:
    """Fail unless this Python can run all of Skryb, and have the disk hold it before anything starts it."""
    import ctypes
    import tkinter

    import skryb.bootstrap  # noqa: F401 - with every library it needs

    tkinter.Tcl()
    for library in (_HOST, _WINDOW):
        ctypes.CDLL(str(version / library))
    _have_the_disk_hold(version)


def take_over(new: Path) -> None:
    """Have every start from now on run *new*, and go back to the version that works today if it never comes up."""
    app = new.parent
    before = _the_one_that_works(app)
    write_whole(app / _STARTS, "".join(f"{name}\n" for name in (new.name, before) if name))
    (app / PROGRAMS).mkdir(exist_ok=True)
    try:
        put_programs_in_place(new)
    except PermissionError:
        # A Skryb.exe from an update before runs this version too. The one of 0.35 runs only itself.
        if before == PROGRAMS or not program(SKRYB, new).exists():
            raise


def put_programs_in_place(version: Path) -> None:
    """Skryb.exe last: before it, a shortcut still starts all of 0.35."""
    _put_in_place(version / "programs" / IN_A_TERMINAL, program(IN_A_TERMINAL, version), may_be_away=True)
    _put_in_place(version / "programs" / SKRYB, program(SKRYB, version))


def it_works(version: Path = Path(sys.prefix)) -> None:
    """Skryb is up, so its next start is this version again, whatever ends it."""
    if (version / _HOST).is_file():
        with contextlib.suppress(OSError):  # a folder only an administrator can write to
            (version / _WORKS).touch()


def be_found_by_setups_up_to_035(version: Path = Path(sys.prefix)) -> int | None:
    """Keep a file open until Skryb ends, which such a Setup looks at before it copies anything: whatever has it open is closed.

    Somebody can run one to go back. It would leave a Skryb open that runs from another folder, and every start after it
    would only bring that one to the front.
    """
    library = version.parent / PROGRAMS / _LOOKED_AT_BY_035
    if not (version / _HOST).is_file():
        return None
    try:
        if not library.exists():
            shutil.copy(version / _LOOKED_AT_BY_035, library)
        return os.open(library, os.O_RDONLY)
    except OSError:
        return None


def did_not_come_up(version: Path = Path(sys.prefix)) -> str:
    """The number of the update that Skryb came back from to this version, or ""."""
    starts = _read_starts(version.parent)
    if len(starts) < 2 or starts[1] != version.name:
        return ""
    update = version.parent / starts[0]
    return ".".join(starts[0].split(".")[:3]) if (update / _TRIED).exists() and not (update / _WORKS).exists() else ""


def tidy_up(keep: Collection[Path] = (), version: Path = Path(sys.prefix)) -> None:
    """Delete the versions this one took over from, but for *keep*, which it still uses. What is in use stays for next time."""
    app = version.parent
    starts = _read_starts(app)
    if starts[:1] != [version.name] or not (version / _WORKS).exists():
        return  # an update is about to take over, or Skryb came back to this version
    with _at_low_priority():
        if len(starts) > 1:
            write_whole(app / _STARTS, f"{version.name}\n")
        for folder in _no_longer_started(app, version, starts):
            _delete_at_once(folder)
        if _same(version / "programs" / SKRYB, program(SKRYB, version)):  # else its own Setup is putting 0.35 back there
            _delete_035(app, {program(SKRYB, version), program(IN_A_TERMINAL, version), *keep})


def _have_the_disk_hold(folder: Path) -> None:
    """Without this a power cut soon after can leave files with only zeros in them.

    Windows writes out each file and leaves the drive's own memory for later: starts.txt asks for that, once for all.
    """
    if sys.platform != "win32":
        return
    for path in folder.rglob("*"):
        if path.is_file():
            try:
                _write_out(path)
            except OSError as exc:
                _logger.warning("A power cut could still empty %s: %s", path, exc)


def _write_out(path: Path) -> None:
    """Opened to append and not to write, which Windows refuses for the libraries this Python itself is running."""
    import _winapi
    import ctypes

    append, shared_with_all, that_exists, but_not_the_drive = 0x4, 0x7, 3, 0x2  # the last one is FLUSH_FLAGS_NO_SYNC
    flush = ctypes.WinDLL("ntdll").NtFlushBuffersFileEx
    flush.argtypes = [ctypes.c_void_p, ctypes.c_ulong, ctypes.c_void_p, ctypes.c_ulong, ctypes.c_void_p]
    file = _winapi.CreateFile(str(path), append, shared_with_all, 0, that_exists, 0, 0)
    try:
        if status := flush(file, but_not_the_drive, None, 0, (ctypes.c_void_p * 2)()):
            raise OSError(f"Windows says {status & 0xFFFFFFFF:#x}")
    finally:
        _winapi.CloseHandle(file)


def _the_one_that_works(app: Path) -> str:
    """The version to go back to, or "" where Skryb is installed for the first time."""
    listed = [name for name in _read_starts(app) if (app / name / _HOST).is_file()]
    works = [name for name in listed if (app / name / _WORKS).exists()]
    if (app / PROGRAMS / "pythonw.exe").is_file():
        # It starts itself, and not what is listed, where its own Setup was run again to go back to it.
        starts_itself = not any(_same(app / PROGRAMS / SKRYB, app / name / "programs" / SKRYB) for name in listed)
        works.insert(0 if starts_itself else len(works), PROGRAMS)
    return next(iter([*works, *listed]), "")


def _same(one: Path, other: Path) -> bool:
    return one.is_file() and other.is_file() and one.read_bytes() == other.read_bytes()


def _read_starts(app: Path) -> list[str]:
    try:
        return (app / _STARTS).read_text(encoding="utf-8").split()[:2]
    except (OSError, ValueError):
        return []


def _put_in_place(source: Path, target: Path, *, may_be_away: bool = False) -> None:
    """Replace *target* unless it is the same already. Windows does that at once, but not while the program runs.

    One that *may be away* for a moment gets another name first, which Windows allows: an agent can have it running for days.
    """
    if _same(source, target):
        return
    staged = target.with_name(f"{target.name}.new")
    with staged.open("wb") as file:
        file.write(source.read_bytes())
        put_on_disk(file)
    if may_be_away and target.exists():
        with contextlib.suppress(OSError):
            target.rename(target.with_name(f"{target.name}.{time.time_ns()}.old"))
    for left in reversed(range(_TRIES)):
        try:
            os.replace(staged, target)
            return
        except PermissionError:
            if not left:
                raise
            time.sleep(_SECONDS_BETWEEN_TRIES)


def _no_longer_started(app: Path, version: Path, starts: list[str]) -> Iterator[Path]:
    for folder in app.iterdir():
        if folder.name.startswith(_DELETED) or folder.name in starts[1:] and folder.name != PROGRAMS:
            yield folder
        elif _A_VERSION.fullmatch(folder.name) and folder != version:
            if time.time() - folder.stat().st_mtime > _FORGOTTEN_AFTER_SECONDS:
                yield folder


def _delete_at_once(folder: Path) -> None:
    """Under another name first: half of it must never pass for a version or a library, and Windows renames none that is in use."""
    try:
        if not folder.name.startswith(_DELETED):
            folder = folder.rename(folder.with_name(_DELETED + folder.name))
    except OSError:
        _logger.info(_STAYS_FOR_NOW, folder)
        return
    _delete(folder)


def _delete_035(app: Path, keep: Collection[Path]) -> None:
    its_python = app / PROGRAMS / "python312.dll"
    _delete(its_python)
    if its_python.exists():  # Windows keeps what a program has loaded: an agent still talks to that Skryb
        _logger.info(_STAYS_FOR_NOW, app / PROGRAMS)
        return
    _delete_all_but(app / PROGRAMS, keep)
    for name in _LEFT_BY_SETUPS_UP_TO_035:
        _delete(app / name)


def _delete_all_but(folder: Path, keep: Collection[Path]) -> None:
    """Skryb goes on meanwhile and may ask for a library, so what tells Python that it is there goes before the library."""
    for entry in sorted(folder.iterdir(), key=lambda entry: entry.suffix != ".dist-info"):
        if entry in keep:
            continue
        if any(entry in kept.parents for kept in keep):
            _delete_all_but(entry, keep)
        elif entry.is_dir():
            _delete_at_once(entry)
        else:
            _delete(entry)


def _delete(path: Path) -> None:
    if path.is_dir():
        shutil.rmtree(path, ignore_errors=True)
    else:
        with contextlib.suppress(OSError):
            path.unlink(missing_ok=True)


@contextlib.contextmanager
def _at_low_priority() -> Iterator[None]:
    """Thousands of files, while somebody works: Windows lets every other program have the disk and the processor first."""
    if sys.platform != "win32":
        yield
        return
    import ctypes

    kernel32 = ctypes.WinDLL("kernel32")
    kernel32.GetCurrentThread.restype = ctypes.c_void_p
    kernel32.SetThreadPriority.argtypes = [ctypes.c_void_p, ctypes.c_int]
    begin, end = 0x00010000, 0x00020000  # THREAD_MODE_BACKGROUND_BEGIN, _END
    kernel32.SetThreadPriority(kernel32.GetCurrentThread(), begin)
    try:
        yield
    finally:
        kernel32.SetThreadPriority(kernel32.GetCurrentThread(), end)


def _main(step: str) -> None:
    if step == "check":
        check(Path(sys.prefix))
    elif step == "take-over":
        take_over(Path(sys.prefix))
    else:
        raise SystemExit(f"No such step: {step}")


if __name__ == "__main__":
    _main(sys.argv[1])
