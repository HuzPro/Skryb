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

Up to 0.35 setup also took any folder that was typed, with whatever was in it: a "python" there can be somebody's own, or have
their scripts in it. So here only what is Skryb's is deleted, by name.
"""

import contextlib
import functools
import itertools
import logging
import os
import re
import shutil
import stat
import sys
import threading
import time
from collections.abc import Callable, Collection, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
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
_DELETED = "skryb-deleted-"
_LOOKED_AT_BY_035 = "python3.dll"
_PYTHON_OF_035 = (3, 12)
_STAYS_FOR_NOW = "An older Skryb in %s is still in use, so it stays for now."
_A_VERSION = re.compile(r"[0-9]+\.[0-9]+\.[0-9]+(\.[0-9]+)?")
_PYTHONS_OWN = "python312.dll"
_HALF_A_FILE = "is-*.tmp"  # which a setup was writing when it was ended
# The uninstaller goes by these two lists as well (release/installer.py). A folder in the first one goes only when it's empty.
_THE_REST_IS_THERE = "tools/release/notices.py"
LEFT_BY_SETUPS_UP_TO_035 = (
    *(f"{folder}/{_HALF_A_FILE}" for folder in ("wheels", "requirements", "tools/release")),
    f"{PROGRAMS}/Scripts/*.exe", f"{PROGRAMS}/Scripts/.empty", f"{PROGRAMS}/Scripts",
    "wheels/skryb-*.whl", "wheels",
    "requirements/requirements-amd.txt", "requirements/requirements-cpu.txt", "requirements/requirements-nvidia.txt",
    "requirements/requirements-all.txt", "requirements/requirements.txt", "requirements",
    "installed.ini", "LICENSE.txt", "NOTICE.txt", "THIRD-PARTY-NOTICES.txt",
    "tools/release/__pycache__/*.cpython-312.pyc", "tools/release/__pycache__", "tools/release/__init__.py", "tools/release/startup_file.py",
    _THE_REST_IS_THERE, "tools/release", "tools",
)
PYTHON_UP_TO_035 = (
    "DLLs", "Lib", "include", "libs", "share", "tcl", "LICENSE.txt", "python.exe", "python.pdb", "python3.dll", "python3.pdb",
    _PYTHONS_OWN, "python312.pdb", "python312.zip", "pythonw.exe", "pythonw.pdb", "vcruntime140.dll", "vcruntime140_1.dll",
)
# 1.7 GB, and a PyTorch that is still in use does without it.
_AMDS_COMPILER = "_rocm_sdk_core/lib/llvm"
# Ten seconds for a virus scanner, or for a settings window that is closing.
_TRIES, _SECONDS_BETWEEN_TRIES = 40, 0.25
# A folder no start was ever meant to use is from a Setup that was ended. One that is still unpacking is younger.
_FORGOTTEN_AFTER_SECONDS = 24 * 3600.0
_FILE_APPEND_DATA = 0x4
_FILE_SHARE_ALL = 0x7
_OPEN_EXISTING = 3
_FLUSH_FLAGS_NO_SYNC = 0x2
_FLUSH_BATCH_SIZE = 64


def program(name: str, version: Path = Path(sys.prefix)) -> Path:
    """Skryb.exe or skryb-cli.exe of this installed copy, where every update leaves it."""
    return version.parent / PROGRAMS / name


def packages_of_035(version: Path = Path(sys.prefix)) -> Path:
    """Where a Skryb up to 0.35 has left its libraries, if there was one before this."""
    return version.parent / PROGRAMS / "Lib" / "site-packages"


def have_skryb(packages: Path) -> bool:
    """Or else they are those of somebody's own Python."""
    return (packages / "skryb").is_dir()


def use_packages_of_035(version: Path = Path(sys.prefix)) -> None:
    """Have this process find PyTorch or OpenVINO where a Skryb up to 0.35 has them. What this one came with goes first."""
    packages = packages_of_035(version)
    if sys.version_info[:2] == _PYTHON_OF_035 and (version / _HOST).is_file() and have_skryb(packages):
        sys.path.append(str(packages))


def _verify_runtime_imports(version: Path) -> None:
    import ctypes
    import tkinter

    import skryb.bootstrap  # noqa: F401 - with every library it needs

    tkinter.Tcl()
    for library in (_HOST, _WINDOW):
        ctypes.CDLL(str(version / library))


def check(version: Path) -> None:
    """Fail unless this Python can run all of Skryb, and have the disk hold it before anything starts it."""
    with ThreadPoolExecutor(max_workers=1) as pool:
        flush_future = pool.submit(_have_the_disk_hold, version)
        try:
            _verify_runtime_imports(version)
        finally:
            flush_future.result()


def take_over(new: Path) -> None:
    """Have every start from now on run *new*, and go back to the version that works today if it never comes up."""
    app = new.parent
    before = _the_one_that_works(app)
    if program(SKRYB, new).exists() and not (app / _STARTS).exists() and not have_skryb(packages_of_035(new)):
        # A setup up to 0.35 was ended halfway. By these two, which came late, what it left is known for Skryb's.
        (packages_of_035(new) / "skryb").mkdir(parents=True)
        (app / _THE_REST_IS_THERE).parent.mkdir(parents=True, exist_ok=True)
        (app / _THE_REST_IS_THERE).touch()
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
            _delete_035(app, keep)


@functools.lru_cache(maxsize=1)
def _nt_flush_buffers_ex() -> Callable[..., int]:
    import ctypes

    flush = ctypes.WinDLL("ntdll").NtFlushBuffersFileEx
    flush.argtypes = [ctypes.c_void_p, ctypes.c_ulong, ctypes.c_void_p, ctypes.c_ulong, ctypes.c_void_p]
    return flush


def _is_junction(entry: os.DirEntry[str]) -> bool:
    is_junction = getattr(entry, "is_junction", None)
    if is_junction is not None:
        return bool(is_junction())
    if sys.platform == "win32":
        attributes = getattr(entry.stat(follow_symlinks=False), "st_file_attributes", 0)
        return bool(attributes & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0))
    return False


def _iter_files(folder: Path) -> Iterator[str]:
    """Yield every file path under *folder* without following folder links."""
    stack = [str(folder)]
    while stack:
        with os.scandir(stack.pop()) as entries:
            for entry in entries:
                if entry.is_dir(follow_symlinks=False):
                    if not _is_junction(entry):
                        stack.append(entry.path)
                elif entry.is_file(follow_symlinks=False):
                    yield entry.path


def _flush_file_or_warn(path: str, flush: Callable[..., int], io_status: object) -> None:
    try:
        _write_out(path, flush=flush, io_status=io_status)
    except OSError as exc:
        _logger.warning("A power cut could still empty %s: %s", path, exc)


def _flush_worker(files: Iterator[str], next_batch_lock: threading.Lock, flush: Callable[..., int]) -> None:
    import ctypes

    io_status = (ctypes.c_void_p * 2)()
    while True:
        with next_batch_lock:
            batch = list(itertools.islice(files, _FLUSH_BATCH_SIZE))
        if not batch:
            return
        for path in batch:
            _flush_file_or_warn(path, flush, io_status)


def _have_the_disk_hold(folder: Path) -> None:
    """Without this a power cut soon after can leave files with only zeros in them.

    Windows writes out each file and leaves the drive's own memory for later: starts.txt asks for that, once for all.
    """
    if sys.platform != "win32" or not folder.is_dir():
        return
    flush = _nt_flush_buffers_ex()
    files = _iter_files(folder)
    next_batch_lock = threading.Lock()
    workers = min(8, max(2, os.cpu_count() or 4))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_flush_worker, files, next_batch_lock, flush) for _ in range(workers)]
        for future in futures:
            future.result()


def _flush_open_handle(handle: int, flush: Callable[..., int], io_status: object) -> None:
    if status := flush(handle, _FLUSH_FLAGS_NO_SYNC, None, 0, io_status):
        raise OSError(f"Windows says {status & 0xFFFFFFFF:#x}")


def _write_out(
    path: Path | str,
    *,
    flush: Callable[..., int] | None = None,
    io_status: object | None = None,
) -> None:
    """Opened to append and not to write, which Windows refuses for the libraries this Python itself is running."""
    import _winapi

    if flush is None:
        flush = _nt_flush_buffers_ex()
    if io_status is None:
        import ctypes

        io_status = (ctypes.c_void_p * 2)()
    file = _winapi.CreateFile(str(path), _FILE_APPEND_DATA, _FILE_SHARE_ALL, 0, _OPEN_EXISTING, 0, 0)
    try:
        _flush_open_handle(file, flush, io_status)
    finally:
        _winapi.CloseHandle(file)


def _the_one_that_works(app: Path) -> str:
    """The version to go back to, or "" where Skryb is installed for the first time."""
    listed = [name for name in _read_starts(app) if (app / name / _HOST).is_file()]
    works = [name for name in listed if (app / name / _WORKS).exists()]
    if all((app / PROGRAMS / file).is_file() for file in ("pythonw.exe", "Lib/site-packages/skryb/__init__.py")):
        # It starts itself, and not what is listed, where its own Setup was run again to go back to it.
        starts_itself = not any(_same(app / PROGRAMS / SKRYB, app / name / "programs" / SKRYB) for name in listed)
        works.insert(0 if starts_itself else len(works), PROGRAMS)
    return next(iter([*works, *listed]), "")


def _stat_regular_file_size(path: Path) -> int | None:
    info = path.stat()
    return info.st_size if stat.S_ISREG(info.st_mode) else None


def _file_size(path: Path) -> int | None:
    try:
        return _stat_regular_file_size(path)
    except OSError:
        return None


def _same(one: Path, other: Path) -> bool:
    one_size, other_size = _file_size(one), _file_size(other)
    return one_size is not None and one_size == other_size and one.read_bytes() == other.read_bytes()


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
        elif _A_VERSION.fullmatch(folder.name) and (folder / _HOST).is_file() and folder != version:  # of Skryb, and not of Node.js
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
    python, packages = app / PROGRAMS, app / PROGRAMS / "Lib" / "site-packages"
    left = [path for pattern in (f"{SKRYB}.*", f"{IN_A_TERMINAL}.*", f"{_DELETED}*", _HALF_A_FILE) for path in python.glob(pattern)]
    if have_skryb(packages):
        _delete(python / _PYTHONS_OWN)
        if (python / _PYTHONS_OWN).exists():  # Windows keeps what a program has loaded: an agent still talks to that Skryb
            _logger.info(_STAYS_FOR_NOW, python)
            return
        left += [python / name for name in PYTHON_UP_TO_035]
    # Skryb itself goes last: it says that the rest is Skryb's too, at the next start as well if this one ends here.
    itself = packages / "skryb" / "__init__.py"
    _delete_all_but([itself, *keep], left)
    if packages in keep:
        _delete_all_but([itself], [packages / "skryb"])
        _delete(packages / _AMDS_COMPILER)
    if not keep and have_skryb(packages):
        _delete_all_but([], [python / "Lib"])
    if (app / _THE_REST_IS_THERE).exists():  # and once it's gone, files with such names are somebody's own
        _delete_by_name(app, LEFT_BY_SETUPS_UP_TO_035)


def _delete_all_but(keep: Collection[Path], entries: Iterable[Path]) -> None:
    """Skryb goes on meanwhile and may ask for a library, so what tells Python that it is there goes before the library."""
    for entry in sorted(entries, key=lambda entry: entry.suffix != ".dist-info"):
        if entry in keep:
            continue
        if any(entry in kept.parents for kept in keep):
            _delete_all_but(keep, entry.iterdir())
        elif entry.is_dir():
            _delete_at_once(entry)
        else:
            _delete(entry)


def _delete_by_name(app: Path, names: Iterable[str]) -> None:
    for path in (path for name in names for path in app.glob(name)):
        with contextlib.suppress(OSError):
            if not path.is_dir():
                path.unlink()
            elif not any(path.iterdir()):
                path.rmdir()


def _delete(path: Path) -> None:
    """A link to another folder goes, and nothing in that one."""
    try:
        path.unlink(missing_ok=True)
    except OSError:
        shutil.rmtree(path, ignore_errors=True)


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
