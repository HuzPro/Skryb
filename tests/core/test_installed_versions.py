"""Which version of an installed Skryb starts, on a folder laid out as Setup leaves it, with empty files for the big ones."""

import contextlib
import ctypes
import importlib.metadata
import os
import re
import shutil
import sys
import threading
import time
from pathlib import Path

import pytest

from skryb.core import installed_versions
from skryb.core.installed_versions import (
    be_found_by_setups_up_to_035,
    did_not_come_up,
    it_works,
    packages_of_035,
    program,
    put_programs_in_place,
    take_over,
    tidy_up,
    use_packages_of_035,
)

_A_DAY_AND_A_BIT = 25 * 3600


@pytest.fixture
def app(tmp_path: Path) -> Path:
    folder = tmp_path / "Zoë O'Hara" / "Programs" / "Skryb"
    folder.mkdir(parents=True)
    (folder / "unins000.exe").write_bytes(b"MZ uninstaller")
    return folder


@pytest.fixture(autouse=True)
def _no_waiting(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(installed_versions, "_SECONDS_BETWEEN_TRIES", 0)


def _unpacked(app: Path, name: str, programs: bytes = b"MZ programs 1.0") -> Path:
    """What Setup unpacks: one version, whole, with the two programs that every shortcut starts."""
    version = app / name
    for file in ("skryb_host.dll", "python312.dll", "python3.dll", "pythonw.exe", "Lib/site-packages/skryb/__init__.py"):
        (version / file).parent.mkdir(parents=True, exist_ok=True)
        (version / file).write_text(f"{name} {file}", encoding="utf-8")
    (version / "programs").mkdir()
    for exe in ("Skryb.exe", "skryb-cli.exe"):
        (version / "programs" / exe).write_bytes(programs)
    return version


def _skryb_035(app: Path) -> Path:
    """An install as Setup made it up to 0.35, everything in one folder, with PyTorch in it."""
    python = app / "python"
    for file in (
        "Skryb.exe", "skryb-cli.exe", "python.exe", "pythonw.exe", "python312.dll", "DLLs/_ssl.pyd", "Scripts/.empty", "Scripts/pip.exe",
        "Lib/site-packages/skryb/__init__.py", "Lib/site-packages/numpy/__init__.py",
        "Lib/site-packages/torch/__init__.py", "Lib/site-packages/torch/lib/torch_cpu.dll",
    ):
        (python / file).parent.mkdir(parents=True, exist_ok=True)
        (python / file).write_text(f"0.35.0 {file}", encoding="utf-8")
    for file in (
        "wheels/skryb-0.35.0-py3-none-any.whl", "requirements/requirements-amd.txt", "requirements/requirements.txt",
        "tools/release/__init__.py", "tools/release/notices.py", "tools/release/__pycache__/notices.cpython-312.pyc",
        "installed.ini", "LICENSE.txt", "NOTICE.txt", "THIRD-PARTY-NOTICES.txt", "bin/skryb.cmd",
    ):
        (app / file).parent.mkdir(parents=True, exist_ok=True)
        (app / file).write_text(f"0.35.0 {file}", encoding="utf-8")
    return python


def _link(link: Path, folder: Path) -> None:
    """To another folder, as Windows' mklink /J makes one without an administrator."""
    if sys.platform == "win32":
        import _winapi

        _winapi.CreateJunction(str(folder), str(link))
    else:
        link.symlink_to(folder, target_is_directory=True)


@pytest.fixture
def mine(app: Path) -> dict[str, bytes]:
    """What somebody keeps in the folder that Skryb was installed into, with a link to a folder elsewhere. By its full path."""
    elsewhere = app.parent / "Photos 2025"
    for file in (
        app / "Notes für Zoë.txt", app / "20.1.0" / "node.exe", app / "deleted-photos" / "beach.jpg", app / "bin" / "ffmpeg.exe",
        app / "tools" / "hammer.exe", app / "tools" / "release" / "publish.py", app / "requirements" / "mine.txt",
        app / "wheels" / "numpy-2.5.5-cp312-cp312-win_amd64.whl", app / "python" / "backup photos.py", app / "python" / "scraper" / "main.py",
        app / "python" / "Scripts" / "rename.ps1",
        elsewhere / "2025-07" / "lake.jpg",
    ):
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(f"mine: {file.name}", encoding="utf-8")
    for link in (app / "photos", app / "python" / "photos"):
        _link(link, elsewhere)
    long_ago = time.time() - _A_DAY_AND_A_BIT
    os.utime(app / "20.1.0", (long_ago, long_ago))
    return _by_path(app.parent)


def _by_path(folder: Path) -> dict[str, bytes]:
    found = {}
    for inside, _folders, files in os.walk(folder, followlinks=True):
        found.update({os.path.join(inside, name): Path(inside, name).read_bytes() for name in files})
    return found


def _assert_all_is_there(mine: dict[str, bytes], folder: Path) -> None:
    now = _by_path(folder)
    assert {name: now.get(name) for name in mine} == mine


def _starts(app: Path) -> list[str]:
    return (app / "starts.txt").read_text(encoding="utf-8").splitlines()


def _files(folder: Path) -> dict[str, bytes]:
    return {path.relative_to(folder).as_posix(): path.read_bytes() for path in folder.rglob("*") if path.is_file()}


def test_after_the_first_install_the_programs_run_that_version_and_there_is_none_to_go_back_to(app: Path) -> None:
    version = _unpacked(app, "0.36.0")

    take_over(version)

    assert _starts(app) == ["0.36.0"]
    assert program("Skryb.exe", version).read_bytes() == program("skryb-cli.exe", version).read_bytes() == b"MZ programs 1.0"
    assert program("Skryb.exe", version) == app / "python" / "Skryb.exe"


def test_an_update_from_035_leaves_all_of_it_as_it_was_but_for_the_two_programs(app: Path) -> None:
    before = _files(_skryb_035(app))

    take_over(_unpacked(app, "0.36.0"))

    after = _files(app / "python")
    changed = {name for name in before if after.get(name) != before[name]}
    assert changed == {"Skryb.exe", "skryb-cli.exe"}
    assert _starts(app) == ["0.36.0", "python"]


def test_nothing_of_the_version_before_goes_until_the_new_one_has_come_up(app: Path) -> None:
    _skryb_035(app)
    version = _unpacked(app, "0.36.0")
    take_over(version)
    before = _files(app)

    tidy_up(version=version)

    assert _files(app) == before


def test_once_the_new_one_has_come_up_only_what_it_still_uses_of_035_stays(app: Path) -> None:
    _skryb_035(app)
    version = _unpacked(app, "0.36.0")
    take_over(version)
    it_works(version)

    tidy_up([packages_of_035(version) / "torch"], version)

    assert sorted(_files(app / "python")) == [
        "Lib/site-packages/skryb/__init__.py",  # which says whose Python this is, for as long as there is something of it
        "Lib/site-packages/torch/__init__.py", "Lib/site-packages/torch/lib/torch_cpu.dll", "Skryb.exe", "skryb-cli.exe",
    ]
    assert sorted(entry.name for entry in app.iterdir()) == ["0.36.0", "bin", "python", "starts.txt", "unins000.exe"]
    assert _starts(app) == ["0.36.0"]

    tidy_up(version=version)  # a later start, when nothing runs on PyTorch any more

    assert sorted(_files(app / "python")) == ["Skryb.exe", "skryb-cli.exe"]


def _with_openvino_and_what_says_that_pytorch_is_there(app: Path) -> Path:
    packages = _skryb_035(app) / "Lib" / "site-packages"
    for file in ("torch-2.9.1+cpu.dist-info/METADATA", "torch-2.9.1+cpu.dist-info/licenses/NOTICE", "openvino/__init__.py"):
        (packages / file).parent.mkdir(parents=True, exist_ok=True)
        (packages / file).write_text("Name: torch\nVersion: 2.9.1+cpu\n", encoding="utf-8")
    return packages


@pytest.mark.parametrize("still_needed", ["openvino", ""])
def test_a_library_of_035_is_there_whole_or_not_at_all_while_the_rest_is_deleted(
    app: Path, monkeypatch: pytest.MonkeyPatch, still_needed: str,
) -> None:
    packages = _with_openvino_and_what_says_that_pytorch_is_there(app)
    version = _unpacked(app, "0.36.0")
    take_over(version)
    it_works(version)
    seen: set[tuple[str, str]] = set()
    delete = shutil.rmtree

    def look() -> None:
        about = next((str(torch.version) for torch in importlib.metadata.distributions(name="torch", path=[str(packages)])), "not installed")
        files = [(packages / "torch" / file).exists() for file in ("__init__.py", "lib/torch_cpu.dll")]
        seen.add((about, "whole" if all(files) else "half" if any(files) else "gone"))

    def rmtree(folder: Path, **options: bool) -> None:
        files = sorted(path for path in folder.rglob("*") if path.is_file())
        next((path for path in files if "torch" in path.parts[-2]), files[0]).unlink()
        look()
        delete(folder, **options)
        look()

    monkeypatch.setattr(shutil, "rmtree", rmtree)
    tidy_up([packages / still_needed] if still_needed else [], version)

    # Skryb may ask for it at any time. The page of meetings failed while its version was gone and the rest wasn't.
    assert seen <= {("2.9.1+cpu", "whole"), ("not installed", "whole"), ("not installed", "gone")}
    assert ("not installed", "gone") in seen
    assert sorted(path.name for path in packages.iterdir()) == [still_needed, "skryb"] if still_needed else not packages.exists()


@pytest.mark.parametrize("folders_that_went", range(6))
def test_what_a_power_cut_left_of_035_goes_at_the_next_start(app: Path, monkeypatch: pytest.MonkeyPatch, folders_that_went: int) -> None:
    packages = _with_openvino_and_what_says_that_pytorch_is_there(app)
    version = _unpacked(app, "0.36.0")
    take_over(version)
    it_works(version)
    delete, went = shutil.rmtree, []

    def rmtree(folder: Path, **options: bool) -> None:
        if len(went) == folders_that_went:
            raise KeyboardInterrupt
        went.append(folder)
        delete(folder, **options)

    monkeypatch.setattr(shutil, "rmtree", rmtree)
    with contextlib.suppress(KeyboardInterrupt):
        tidy_up([packages / "openvino"], version)
    monkeypatch.setattr(shutil, "rmtree", delete)
    tidy_up([packages / "openvino"], version)

    assert sorted(path.name for path in (app / "python").iterdir()) == ["Lib", "Skryb.exe", "skryb-cli.exe"]
    assert sorted(path.name for path in packages.iterdir()) == ["openvino", "skryb"]


def test_a_pytorch_that_is_still_in_use_stays_with_all_it_needs_but_without_skryb_and_amds_compiler(app: Path) -> None:
    packages = _skryb_035(app) / "Lib" / "site-packages"
    for file in (
        "_rocm_sdk_core/bin/amdhip64_7.dll", "_rocm_sdk_core/lib/hiprtc.lib", "_rocm_sdk_core/lib/llvm/bin/clang.exe", "skryb/transcription/qasr.dll",
        "sympy/__init__.py",
    ):
        (packages / file).parent.mkdir(parents=True, exist_ok=True)
        (packages / file).touch()
    version = _unpacked(app, "0.36.0")
    take_over(version)
    it_works(version)

    tidy_up([packages], version)

    assert sorted(_files(packages)) == [
        "_rocm_sdk_core/bin/amdhip64_7.dll", "_rocm_sdk_core/lib/hiprtc.lib", "numpy/__init__.py", "skryb/__init__.py", "sympy/__init__.py",
        "torch/__init__.py", "torch/lib/torch_cpu.dll",
    ]
    assert sorted(entry.name for entry in (app / "python").iterdir()) == ["Lib", "Skryb.exe", "skryb-cli.exe"]


@pytest.mark.skipif(sys.platform != "win32", reason="only Windows keeps a library that runs from being written to")
def test_a_power_cut_cannot_empty_the_libraries_either_that_run_while_the_new_version_is_checked(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    library = tmp_path / "Zoë" / "0.36.0" / "python312.dll"
    library.parent.mkdir(parents=True)
    shutil.copy(Path(os.environ["SYSTEMROOT"], "System32", "version.dll"), library)
    running = ctypes.WinDLL(str(library))
    with pytest.raises(PermissionError):
        library.open("r+b")

    installed_versions._have_the_disk_hold(tmp_path)

    assert not caplog.records
    ctypes.WinDLL("kernel32").FreeLibrary(ctypes.c_void_p(running._handle))


def test_an_import_finds_what_035_has_after_everything_the_new_version_came_with(app: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(installed_versions, "_PYTHON_OF_035", sys.version_info[:2])
    monkeypatch.setattr(sys, "path", ["its own"])
    version = _unpacked(app, "0.36.0")
    use_packages_of_035(version)
    assert sys.path == ["its own"]

    _skryb_035(app)
    use_packages_of_035(version)
    assert sys.path == ["its own", str(packages_of_035(version))]

    use_packages_of_035(app / "venv")  # a source checkout, whatever is in the folder beside it
    assert len(sys.path) == 2

    monkeypatch.setattr(installed_versions, "_PYTHON_OF_035", (3, 1))  # a later Skryb, whose Python can't load them
    use_packages_of_035(version)
    assert len(sys.path) == 2


def test_035_stays_whole_while_an_agent_still_talks_to_it_and_the_log_says_so(
    app: Path, monkeypatch: pytest.MonkeyPatch, app_caplog: pytest.LogCaptureFixture,
) -> None:
    app_caplog.set_level("INFO")
    python = _skryb_035(app)
    version = _unpacked(app, "0.36.0")
    take_over(version)
    it_works(version)
    before = _files(python)
    delete = installed_versions._delete
    # Windows deletes no library that a program has loaded.
    monkeypatch.setattr(installed_versions, "_delete", lambda path: None if path.name == "python312.dll" else delete(path))

    tidy_up(version=version)

    assert _files(python) == before
    assert f"An older Skryb in {python} is still in use" in app_caplog.text


def test_the_next_update_goes_back_to_the_version_that_works_and_then_deletes_it(app: Path) -> None:
    first = _unpacked(app, "0.36.0")
    take_over(first)
    it_works(first)
    second = _unpacked(app, "0.37.0")

    take_over(second)
    assert _starts(app) == ["0.37.0", "0.36.0"]
    it_works(second)
    tidy_up(version=second)

    assert _starts(app) == ["0.37.0"]
    assert not first.exists()


def test_an_update_that_never_came_up_is_never_what_the_next_one_goes_back_to(app: Path) -> None:
    working = _unpacked(app, "0.36.0")
    take_over(working)
    it_works(working)
    take_over(_unpacked(app, "0.37.0"))  # and it doesn't start

    take_over(_unpacked(app, "0.37.0.2"))

    assert _starts(app) == ["0.37.0.2", "0.36.0"]


def test_the_update_after_going_back_to_035_with_its_own_setup_goes_back_to_that_one(app: Path) -> None:
    _skryb_035(app)
    newer = _unpacked(app, "0.36.0")
    take_over(newer)
    it_works(newer)
    _skryb_035(app)  # its Setup again, which knows of no other version and puts its own programs back

    take_over(_unpacked(app, "0.37.0"))

    assert _starts(app) == ["0.37.0", "python"]


def test_a_newer_skryb_that_still_runs_deletes_nothing_of_the_035_that_somebody_is_going_back_to(app: Path) -> None:
    _skryb_035(app)
    version = _unpacked(app, "0.36.0")
    take_over(version)
    it_works(version)
    before = _files(_skryb_035(app))  # its own Setup is at work

    tidy_up(version=version)

    assert _files(app / "python") == before


@pytest.mark.parametrize("left_by_035", [b"its own python3.dll", None])
def test_035s_own_setup_finds_the_skryb_that_runs_by_a_file_it_looks_at(app: Path, left_by_035: bytes | None) -> None:
    version = _unpacked(app, "0.36.0")
    take_over(version)
    library = app / "python" / "python3.dll"
    if left_by_035:
        library.write_bytes(left_by_035)

    held = be_found_by_setups_up_to_035(version)

    assert held is not None and os.read(held, 100) == library.read_bytes() == (left_by_035 or (version / "python3.dll").read_bytes())
    os.close(held)


def test_a_source_checkout_makes_no_file_for_setups_to_find(app: Path) -> None:
    (app / "venv").mkdir()

    assert be_found_by_setups_up_to_035(app / "venv") is None
    assert not (app / "python").exists()


@pytest.mark.parametrize(("folder", "number"), [("0.37.0", "0.37.0"), ("0.37.0.2", "0.37.0")])
def test_the_version_skryb_went_back_to_knows_which_update_did_not_start(app: Path, folder: str, number: str) -> None:
    old = _unpacked(app, "0.36.0")
    take_over(old)
    it_works(old)
    new = _unpacked(app, folder)
    take_over(new)
    assert did_not_come_up(old) == ""  # nobody has started it yet, or setup had to stop here

    (new / "tried").touch()  # as Skryb.exe leaves it
    assert did_not_come_up(old) == number
    assert did_not_come_up(new) == ""

    it_works(new)  # and later the user starts the older one by hand
    assert did_not_come_up(old) == ""


def test_the_version_skryb_went_back_to_deletes_nothing(app: Path) -> None:
    old = _unpacked(app, "0.36.0")
    take_over(old)
    it_works(old)
    take_over(_unpacked(app, "0.37.0"))
    before = _files(app)

    tidy_up(version=old)

    assert _files(app) == before


def test_what_a_setup_that_was_ended_left_goes_after_a_day_and_nothing_else_does(app: Path) -> None:
    version = _unpacked(app, "0.36.0")
    take_over(version)
    it_works(version)
    for name in ("0.37.0", "0.37.0.2", "skryb-deleted-0.35.9", "deleted-photos", "bin", "My notes", "3.12", "20.1.0", "0.36.0 as it was"):
        (app / name / "Lib").mkdir(parents=True)
        (app / name / "Lib" / "file.txt").touch()
    for name in ("0.37.0", "0.37.0.2", "0.36.0 as it was"):  # Setup unpacks this one first
        (app / name / "skryb_host.dll").touch()
    long_ago = time.time() - _A_DAY_AND_A_BIT
    for name in ("0.37.0", "bin", "My notes", "3.12", "20.1.0", "0.36.0", "0.36.0 as it was"):
        os.utime(app / name, (long_ago, long_ago))

    tidy_up(version=version)

    # The second one may be another Setup, unpacking right now. The numbers without Skryb in them are other programs' versions.
    assert sorted(entry.name for entry in app.iterdir() if entry.is_dir()) == [
        "0.36.0", "0.36.0 as it was", "0.37.0.2", "20.1.0", "3.12", "My notes", "bin", "deleted-photos", "python",
    ]


@pytest.mark.parametrize("still_needed", [["Lib/site-packages"], []])
def test_of_an_older_skryb_among_other_things_only_skryb_goes(app: Path, mine: dict[str, bytes], still_needed: list[str]) -> None:
    """Setup installed into any folder that was typed, D:\\Projects too, with a "python" and "tools" of somebody's own in it."""
    _skryb_035(app)
    version = _unpacked(app, "0.36.0")
    take_over(version)
    it_works(version)

    tidy_up([app / "python" / name for name in still_needed], version)

    _assert_all_is_there(mine, app.parent)
    left = {Path(name).relative_to(app).as_posix() for name in set(_by_path(app)) - set(mine)}
    of_035 = {name for name in left if not name.startswith(("0.36.0/", "python/Lib/"))}
    assert of_035 == {"starts.txt", "bin/skryb.cmd", "python/Skryb.exe", "python/skryb-cli.exe"}
    assert bool(still_needed) == (app / "python" / "Lib" / "site-packages" / "torch").is_dir()

    # Later somebody has files with the names of those that went.
    for file in ("LICENSE.txt", "requirements/requirements.txt", "tools/release/startup_file.py"):
        (app / file).write_text("mine", encoding="utf-8")
    tidy_up([app / "python" / name for name in still_needed], version)

    assert [(app / file).read_text(encoding="utf-8") for file in ("LICENSE.txt", "requirements/requirements.txt", "tools/release/startup_file.py")] == ["mine"] * 3


def _a_python_of_ones_own(app: Path) -> Path:
    python = app / "python"
    for file in ("python.exe", "pythonw.exe", "python3.dll", "python312.dll", "DLLs/_ssl.pyd", "Lib/site-packages/torch/__init__.py", "Scripts/pip.exe"):
        (python / file).parent.mkdir(parents=True, exist_ok=True)
        (python / file).write_text(f"mine {file}", encoding="utf-8")
    return python


@pytest.mark.parametrize("comes", ["before Skryb", "after Skryb"])
def test_somebodys_own_python_is_no_older_skryb(app: Path, monkeypatch: pytest.MonkeyPatch, comes: str) -> None:
    monkeypatch.setattr(installed_versions, "_PYTHON_OF_035", sys.version_info[:2])
    monkeypatch.setattr(sys, "path", ["its own"])
    python = _a_python_of_ones_own(app) if comes == "before Skryb" else app / "python"
    first = _unpacked(app, "0.36.0")
    take_over(first)
    it_works(first)
    mine = _files(_a_python_of_ones_own(app))

    tidy_up(version=first)
    use_packages_of_035(first)
    assert {name: content for name, content in _files(python).items() if name in mine} == mine
    assert sys.path == ["its own"]

    take_over(_unpacked(app, "0.37.0"))  # and later an update
    assert _starts(app) == ["0.37.0", "0.36.0"]
    assert {name: content for name, content in _files(python).items() if name in mine} == mine


@pytest.mark.parametrize("not_there_yet", [("python/Lib/site-packages/skryb",), ("python/Lib", "python/pythonw.exe", "python/python312.dll", "tools")])
def test_what_a_setup_of_035_that_was_ended_halfway_left_goes_too(app: Path, not_there_yet: tuple[str, ...]) -> None:
    """Skryb itself came last, after minutes of downloading the rest."""
    python = _skryb_035(app)
    for name in not_there_yet:
        shutil.rmtree(app / name) if (app / name).is_dir() else (app / name).unlink()
    for name in ("python/is-UWQHOWJG60.tmp", "requirements/is-OQYYWWZ1N2.tmp"):  # what it was just writing
        (app / name).touch()
    version = _unpacked(app, "0.36.0")

    take_over(version)
    assert _starts(app) == ["0.36.0"]  # that one can't start
    it_works(version)
    tidy_up(version=version)

    assert sorted(_files(python)) == ["Skryb.exe", "skryb-cli.exe"]
    assert sorted(entry.name for entry in app.iterdir()) == ["0.36.0", "bin", "python", "starts.txt", "unins000.exe"]


def test_a_library_of_035_that_is_only_a_link_goes_without_what_it_leads_to(app: Path) -> None:
    """Whoever was short of room put PyTorch on another drive."""
    packages = _skryb_035(app) / "Lib" / "site-packages"
    elsewhere = app.parent / "On another drive"
    (packages / "torch").rename(elsewhere)
    _link(packages / "torch", elsewhere)
    kept = _files(elsewhere)
    version = _unpacked(app, "0.36.0")
    take_over(version)
    it_works(version)

    tidy_up([packages / "numpy"], version)

    assert _files(elsewhere) == kept
    assert sorted(path.name for path in packages.iterdir()) == ["numpy", "skryb"]


@pytest.mark.parametrize("damage", [b"", b"\x00\x00\x00\x00", b"\xff\xfe0\x00", b"no such folder\n"])
def test_a_damaged_list_of_what_starts_never_stops_an_update(app: Path, damage: bytes) -> None:
    _skryb_035(app)
    (app / "starts.txt").write_bytes(damage)

    take_over(_unpacked(app, "0.36.0"))

    assert _starts(app) == ["0.36.0", "python"]


def _keep_open(monkeypatch: pytest.MonkeyPatch, *names: str) -> None:
    """Windows replaces no program that is running."""
    replace = os.replace

    def refuse(source: Path, target: Path) -> None:
        if Path(target).name in names:
            raise PermissionError(5, "Access is denied", str(target))
        replace(source, target)

    monkeypatch.setattr(os, "replace", refuse)


def test_an_update_from_035_fails_while_its_skryb_exe_can_not_be_replaced(app: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    before = _files(_skryb_035(app))
    _keep_open(monkeypatch, "Skryb.exe")

    with pytest.raises(PermissionError):
        take_over(_unpacked(app, "0.36.0"))

    assert _files(app / "python")["Skryb.exe"] == before["Skryb.exe"]


def test_an_install_fails_when_it_would_leave_no_skryb_exe(app: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The first one, and one that is to repair a Skryb whose program a virus scanner took away."""
    first = _unpacked(app, "0.36.0")
    with monkeypatch.context() as while_a_scanner_refuses_it:
        _keep_open(while_a_scanner_refuses_it, "Skryb.exe")
        with pytest.raises(PermissionError):
            take_over(first)
    take_over(first)
    it_works(first)

    program("Skryb.exe", first).unlink()
    _keep_open(monkeypatch, "Skryb.exe")
    with pytest.raises(PermissionError):
        take_over(_unpacked(app, "0.36.0.2"))


def test_an_update_can_do_without_newer_programs_and_the_next_one_puts_them_in_place(app: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    first = _unpacked(app, "0.36.0")
    take_over(first)
    it_works(first)
    second = _unpacked(app, "0.37.0", programs=b"MZ programs 1.1")
    with monkeypatch.context() as while_a_window_is_open:
        _keep_open(while_a_window_is_open, "Skryb.exe")
        take_over(second)

    assert _starts(app) == ["0.37.0", "0.36.0"]
    assert program("Skryb.exe", second).read_bytes() == b"MZ programs 1.0"

    it_works(second)
    take_over(_unpacked(app, "0.38.0", programs=b"MZ programs 1.1"))

    assert program("Skryb.exe", second).read_bytes() == b"MZ programs 1.1"


def test_the_program_agents_have_running_for_days_only_gets_another_name(app: Path) -> None:
    _skryb_035(app)
    version = _unpacked(app, "0.36.0")

    put_programs_in_place(version)

    aside = [path for path in (app / "python").iterdir() if path.name.startswith("skryb-cli.exe.")]
    assert [path.read_text(encoding="utf-8") for path in aside] == ["0.35.0 skryb-cli.exe"]
    assert program("skryb-cli.exe", version).read_bytes() == b"MZ programs 1.0"


def test_a_source_checkout_leaves_no_marks(tmp_path: Path) -> None:
    it_works(tmp_path / "venv")
    tidy_up(version=tmp_path / "venv")

    assert list(tmp_path.iterdir()) == []


def test_skryb_exe_goes_by_the_same_names() -> None:
    source = (Path(__file__).resolve().parents[2] / "native" / "host" / "skryb.c").read_text(encoding="utf-8")

    for name in (installed_versions._STARTS, installed_versions.PROGRAMS):
        assert f'L"{name}"' in source
    for name in (installed_versions._TRIED, installed_versions._WORKS, installed_versions._HOST):
        assert rf'L"\\{name}"' in source
    # The folders it runs: nothing that leads anywhere else.
    allowed = re.search(r'strspn\(at, "([^"]+)"\)', source)
    assert allowed is not None and set("0123456789.python") <= set(allowed[1]) and not set("\\/:") & set(allowed[1])


def test_have_the_disk_hold_flushes_nested_files_and_logs_per_file_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, app_caplog: pytest.LogCaptureFixture,
) -> None:
    root = tmp_path / "version"
    outside = tmp_path / "outside"
    expected = {root / "top.dll", root / "Lib" / "pkg" / "mod.py", root / "Lib" / "broken.dll"}
    for path in (*expected, outside / "linked.txt"):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("data", encoding="utf-8")
    _link(root / "linked_dir", outside)

    flushed: set[Path] = set()
    lock = threading.Lock()
    fake_flush = object()
    seen_flush_fns: set[int] = set()

    def fake_write_out(path: Path | str, *, flush: object = None, io_status: object = None) -> None:
        assert io_status is not None
        with lock:
            seen_flush_fns.add(id(flush))
            flushed.add(Path(path))
        if Path(path).name == "broken.dll":
            raise OSError("disk busy")

    monkeypatch.setattr(installed_versions.sys, "platform", "win32")
    monkeypatch.setattr(installed_versions, "_nt_flush_buffers_ex", lambda: fake_flush)
    monkeypatch.setattr(installed_versions, "_write_out", fake_write_out)

    installed_versions._have_the_disk_hold(root)

    assert flushed == expected
    assert seen_flush_fns == {id(fake_flush)}
    assert "A power cut could still empty" in app_caplog.text
    assert "disk busy" in app_caplog.text


def test_check_overlaps_disk_flush_with_runtime_imports_and_waits_for_flush(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    barrier = threading.Barrier(2, timeout=5)
    flush_finished = threading.Event()

    def fake_flush(_version: Path) -> None:
        barrier.wait()
        flush_finished.set()

    def fake_verify(_version: Path) -> None:
        barrier.wait()

    monkeypatch.setattr(installed_versions, "_have_the_disk_hold", fake_flush)
    monkeypatch.setattr(installed_versions, "_verify_runtime_imports", fake_verify)

    installed_versions.check(tmp_path)

    assert flush_finished.is_set()

    flush_finished.clear()
    barrier.reset()

    def failing_verify(_version: Path) -> None:
        barrier.wait()
        raise RuntimeError("broken import")

    monkeypatch.setattr(installed_versions, "_verify_runtime_imports", failing_verify)

    with pytest.raises(RuntimeError, match="broken import"):
        installed_versions.check(tmp_path)

    assert flush_finished.is_set()


def test_same_skips_reading_bytes_when_file_sizes_differ(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    short = tmp_path / "short.bin"
    long = tmp_path / "long.bin"
    same_size_diff = tmp_path / "same_size_diff.bin"
    same_size_equal = tmp_path / "same_size_equal.bin"
    short.write_bytes(b"abc")
    long.write_bytes(b"abcdef")
    same_size_diff.write_bytes(b"xyz")
    same_size_equal.write_bytes(b"abc")

    assert installed_versions._same(short, same_size_equal) is True
    assert installed_versions._same(short, same_size_diff) is False
    assert installed_versions._same(short, tmp_path / "missing.bin") is False
    assert installed_versions._same(short, tmp_path) is False

    def fail_if_read(_self: Path) -> bytes:
        raise AssertionError("read_bytes should not run when file sizes differ")

    monkeypatch.setattr(Path, "read_bytes", fail_if_read)

    assert installed_versions._same(short, long) is False
