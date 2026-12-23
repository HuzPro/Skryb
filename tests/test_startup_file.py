"""The one file an installed Skryb starts from is only ever a faster way to run exactly the sources on disk."""

import json
import os
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import pytest

_REPO = Path(__file__).parents[1]
_INSTALLED_AT = 1_766_000_000
_WHY_NOT = "from skryb._bundle import unused_because as answer"
_FROM_THE_FILE = (
    "answer = sorted(name for name, module in sys.modules.items() if '_bundle' in type(getattr(module, '__loader__', None)).__module__)"
)


class Installed:
    """A small Skryb with the real reader, beside a stand-in for NumPy, in the folder of somebody called Zoë."""

    def __init__(self, folder: Path) -> None:
        self.site = folder / "Zoë Müller" / "Skryb" / "python" / "Lib" / "site-packages"
        self.file = self.site / "skryb" / "modules.bin"
        for name in ("__init__.py", "_bundle.py", "__main__.py"):
            self.put(f"skryb/{name}", (_REPO / "skryb" / name).read_text(encoding="utf-8"))
        self.put("skryb/greeting.py", "WORDS = 'guten Tag'\n")
        self.put("skryb/ui/__init__.py", "")
        self.put("skryb/ui/window.py", "from skryb.greeting import WORDS\n\n\ndef crash():\n    raise ValueError(WORDS)\n")
        self.put("skryb/ui/words.txt", "Grüße")
        self.put("numpy/__init__.py", "from numpy import arrays\n")
        self.put("numpy/arrays.py", "WORDS = 'one two'\n")
        self.put("skryb-0.41.0.dist-info/METADATA", "Name: skryb\nVersion: 0.41.0\n")

    def put(self, path: str, text: str, written_at: int = _INSTALLED_AT) -> None:
        source = self.site / path
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_text(text, encoding="utf-8")
        os.utime(source, (written_at, written_at))

    def write_the_file(self) -> None:
        """What Setup does after every install and update."""
        self._run(_REPO / "release" / "startup_file.py")

    def start(self, *lines: str) -> object:
        """What *lines* leave in ``answer``, in a Python that has only just started."""
        script = self.site.parent / "start.py"
        script.write_text("\n".join(["import json, sys", *lines, "print(json.dumps(answer))"]), encoding="utf-8")
        return json.loads(self._run(script))

    def _run(self, script: Path) -> str:
        environment = {**os.environ, "PYTHONPATH": str(self.site), "PYTHONIOENCODING": "utf-8"}
        return subprocess.run(
            [sys.executable, "-B", str(script)], env=environment, cwd=self.site.parent,
            check=True, capture_output=True, encoding="utf-8",
        ).stdout


@pytest.fixture()
def installed(tmp_path: Path) -> Installed:
    return Installed(tmp_path)


def test_a_start_takes_skryb_and_the_libraries_it_opens_with_from_the_one_file(installed: Installed) -> None:
    installed.write_the_file()

    assert installed.start("import skryb.ui.window, numpy", _FROM_THE_FILE) == [
        "numpy", "numpy.arrays", "skryb.greeting", "skryb.ui", "skryb.ui.window",
    ]


def test_what_comes_from_the_file_knows_its_place_on_disk_and_fails_with_its_own_line(installed: Installed) -> None:
    installed.write_the_file()

    assert installed.start(
        "import importlib.resources, traceback, skryb.ui.window as window",
        "try: window.crash()",
        "except ValueError: told = traceback.format_exc()",
        "answer = [window.__file__, importlib.resources.files('skryb.ui').joinpath('words.txt').read_text('utf-8'), told]",
    )[:2] == [str(installed.site / "skryb" / "ui" / "window.py"), "Grüße"]
    assert "raise ValueError(WORDS)" in installed.start(
        "import traceback, skryb.ui.window as window",
        "try: window.crash()",
        "except ValueError: answer = traceback.format_exc()",
    )


def test_in_a_checkout_there_is_no_such_file_and_everything_is_imported_as_ever(installed: Installed) -> None:
    assert not (_REPO / "skryb" / "modules.bin").exists()
    assert installed.start("import skryb.ui.window, numpy", _FROM_THE_FILE) == []
    assert installed.start("from skryb.ui.window import WORDS as answer") == "guten Tag"


def _the_same_size_a_second_later(installed: Installed) -> None:
    installed.put("skryb/greeting.py", "WORDS = 'good day!'\n", _INSTALLED_AT + 1)


def _another_size_at_the_same_time(installed: Installed) -> None:
    installed.put("skryb/greeting.py", "WORDS =    'good day!'\n")


def _an_older_version_put_back(installed: Installed) -> None:
    installed.put("skryb/greeting.py", "WORDS = 'good day!'\n", _INSTALLED_AT - 86_400)


def _another_version_with_the_same_size_and_time(installed: Installed) -> None:
    installed.put("skryb/greeting.py", "WORDS = 'good day!'\n")
    (installed.site / "skryb-0.41.0.dist-info").rename(installed.site / "skryb-0.42.0.dist-info")


def _a_whole_update_whose_setup_never_wrote_the_file_again(installed: Installed) -> None:
    for source in installed.site.rglob("*.py"):
        installed.put(source.relative_to(installed.site).as_posix(), source.read_text(encoding="utf-8"), _INSTALLED_AT + 9_000)
    installed.put("skryb/greeting.py", "WORDS = 'good day!'\n", _INSTALLED_AT + 9_000)


@pytest.mark.parametrize("change", [
    _the_same_size_a_second_later, _another_size_at_the_same_time, _an_older_version_put_back,
    _another_version_with_the_same_size_and_time, _a_whole_update_whose_setup_never_wrote_the_file_again,
])
def test_a_source_that_is_not_the_one_the_file_was_made_from_is_what_runs(
    installed: Installed, change: Callable[[Installed], None],
) -> None:
    installed.write_the_file()

    change(installed)

    assert installed.start("from skryb.ui.window import WORDS as answer") == "good day!"


def test_a_changed_library_and_a_module_that_is_gone_count_too(installed: Installed) -> None:
    installed.write_the_file()
    installed.put("numpy/arrays.py", "WORDS = 'one two three'\n")
    assert installed.start("import skryb; from numpy.arrays import WORDS as answer") == "one two three"

    installed.write_the_file()
    (installed.site / "skryb" / "greeting.py").unlink()
    assert installed.start(
        "import skryb",
        "try: import skryb.greeting; answer = 'still there'",
        "except ModuleNotFoundError as error: answer = error.name",
    ) == "skryb.greeting"


@pytest.mark.parametrize("damage", [
    lambda whole: b"",
    lambda whole: whole[:7],
    lambda whole: whole[:200],
    lambda whole: whole[:len(whole) // 2],
    lambda whole: whole[:-1],
    lambda whole: b"\0\0\r\n" + whole[4:],
])
def test_a_file_cut_short_or_made_by_another_python_is_left_alone(
    installed: Installed, damage: Callable[[bytes], bytes],
) -> None:
    installed.write_the_file()
    installed.file.write_bytes(damage(installed.file.read_bytes()))

    assert installed.start("import skryb.ui.window, numpy", _FROM_THE_FILE) == []
    assert installed.start(_WHY_NOT) != ""


def test_a_start_knows_why_it_could_not_use_the_file(installed: Installed) -> None:
    assert "modules.bin" in installed.start(_WHY_NOT)

    installed.write_the_file()
    assert installed.start(_WHY_NOT) == ""

    (installed.site / "skryb" / "greeting.py").unlink()
    assert "greeting.py" in installed.start(_WHY_NOT)


def test_a_skryb_copied_to_another_folder_still_starts_from_its_file_and_names_its_own_sources(
    installed: Installed, tmp_path: Path,
) -> None:
    installed.write_the_file()
    old_place, installed.site = installed.site, tmp_path / "Lib" / "site-packages"
    shutil.copytree(old_place, installed.site)

    told = installed.start(
        "import traceback, skryb.ui.window as window",
        "try: window.crash()",
        "except ValueError: answer = traceback.format_exc()",
    )

    assert installed.start("import skryb.ui.window", _FROM_THE_FILE) == ["skryb.greeting", "skryb.ui", "skryb.ui.window"]
    assert str(installed.site / "skryb" / "ui" / "window.py") in told


def test_writing_it_again_takes_in_what_is_new(installed: Installed) -> None:
    installed.write_the_file()
    installed.put("skryb/greeting.py", "from skryb.names import NAME\nWORDS = 'good day ' + NAME\n", _INSTALLED_AT + 9_000)
    installed.put("skryb/names.py", "NAME = 'Łukasz'\n", _INSTALLED_AT + 9_000)

    installed.write_the_file()

    assert installed.start("from skryb.ui.window import WORDS as answer") == "good day Łukasz"
    assert "skryb.names" in installed.start("import skryb.ui.window", _FROM_THE_FILE)
    assert [file.name for file in installed.file.parent.glob("modules.bin*")] == ["modules.bin"]
