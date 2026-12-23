"""PyTorch, which comes along with the first model that runs on it."""

import hashlib
import importlib.util
import json
import os
import re
import sys
from importlib.machinery import PathFinder
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from skryb.transcription import openvino_files, pytorch_files
from skryb.transcription.engine_factory import build_engine_registry
from skryb.transcription.engine_types import HardwareProfile
from skryb.transcription.pytorch_files import (
    FILES,
    can_run_pytorch,
    delete_unneeded_pytorch,
    pytorch_is_needed,
    pytorch_job,
    use_downloaded_pytorch,
)
from tests.fakes.config import FakeConfig

_RX_9070 = HardwareProfile("amd_rocm", "AMD Radeon RX 9070", "gfx1201")
_RX_6600 = HardwareProfile("amd_rocm", "AMD Radeon RX 6600", "gfx1032")
_RTX_4060 = HardwareProfile("nvidia_cuda", "NVIDIA GeForce RTX 4060", "sm_89")
_GTX_1080 = HardwareProfile("nvidia_cuda", "NVIDIA GeForce GTX 1080", "sm_61")
_NO_CARD = HardwareProfile("cpu", "CPU", None)
_REPO = Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def _on_windows_with_setups_python(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pytorch_files, "FOR_THIS_PYTHON", True)
    monkeypatch.setattr(sys, "path", list(sys.path))
    for name in ("torchvision", "rocm_sdk", "rocm_sdk._dist_info"):
        monkeypatch.setitem(sys.modules, name, None)  # both lines: whatever a test leaves there is undone
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setenv("ROCM_SDK_TARGET_FAMILY", "")
    monkeypatch.delenv("ROCM_SDK_TARGET_FAMILY")


@pytest.fixture
def installed(monkeypatch: pytest.MonkeyPatch) -> set[str]:
    """The names of the cards the installed PyTorch runs on."""
    cards: set[str] = set()
    monkeypatch.setattr(pytorch_files, "pytorch_runs_on", lambda hardware: hardware.device_name in cards)
    return cards


def _downloaded(models_dir: Path, *kinds: str) -> None:
    for kind in kinds:
        package = models_dir / "pytorch" / kind / "torch"
        package.mkdir(parents=True)
        (package / "__init__.py").write_text(f"kind = {kind!r}\n", encoding="utf-8")


def _package(folder: Path, name: str) -> None:
    (folder / name).mkdir(parents=True)
    (folder / name / "__init__.py").touch()


def _imported_from(name: str) -> Path:
    found = PathFinder.find_spec(name)
    assert found is not None and found.origin is not None
    return Path(found.origin).parents[1]


def _kinds_left(models_dir: Path) -> list[str]:
    return sorted(folder.name for folder in (models_dir / "pytorch").glob("*"))


@pytest.mark.parametrize("card", [_RX_9070, _RTX_4060])
def test_a_card_gets_the_build_for_its_maker(installed: set[str], tmp_path: Path, card: HardwareProfile) -> None:
    job = pytorch_job(tmp_path, card, MagicMock())

    assert job is not None and not job.done
    assert job.target == tmp_path / "pytorch" / card.kind
    assert 1_900_000_000 < job.total_bytes < 2_300_000_000


@pytest.mark.parametrize("card", [_RX_6600, _GTX_1080, _NO_CARD, None])
def test_nothing_is_downloaded_for_a_card_pytorch_has_no_code_for(
    installed: set[str], tmp_path: Path, card: HardwareProfile | None,
) -> None:
    assert pytorch_job(tmp_path, card, MagicMock()) is None
    assert can_run_pytorch(card) is False


def test_nothing_is_downloaded_where_skrybs_install_brought_a_pytorch_that_runs_on_the_card(installed: set[str], tmp_path: Path) -> None:
    installed.add(_RX_9070.device_name)

    assert pytorch_job(tmp_path, _RX_9070, MagicMock()) is None
    assert can_run_pytorch(_RX_9070) is True


def test_a_downloaded_one_is_kept_in_use_though_it_now_counts_as_installed(installed: set[str], tmp_path: Path) -> None:
    _downloaded(tmp_path, "amd_rocm")
    installed.add(_RX_9070.device_name)

    job = pytorch_job(tmp_path, _RX_9070, MagicMock())

    assert job is not None and job.done


def test_another_python_than_setups_never_downloads_it(monkeypatch: pytest.MonkeyPatch, installed: set[str], tmp_path: Path) -> None:
    monkeypatch.setattr(pytorch_files, "FOR_THIS_PYTHON", False)

    assert pytorch_job(tmp_path, _RX_9070, MagicMock()) is None
    assert can_run_pytorch(_RX_9070) is False


def test_another_python_than_setups_never_uses_it_either(monkeypatch: pytest.MonkeyPatch, installed: set[str], tmp_path: Path) -> None:
    """A source checkout beside an installed Skryb has the same models folder."""
    monkeypatch.setattr(pytorch_files, "FOR_THIS_PYTHON", False)
    _downloaded(tmp_path, "amd_rocm")
    before = list(sys.path)

    use_downloaded_pytorch(tmp_path, _RX_9070)

    assert sys.path == before


def test_amds_pytorch_is_told_the_family_of_the_card_or_it_opens_a_terminal_window_to_find_out(installed: set[str], tmp_path: Path) -> None:
    _downloaded(tmp_path, "amd_rocm")
    _package(tmp_path / "pytorch" / "amd_rocm", "rocm_sdk")
    (tmp_path / "pytorch" / "amd_rocm" / "rocm_sdk" / "_dist_info.py").write_text("AVAILABLE_TARGET_FAMILIES = ['custom']\n", encoding="utf-8")

    use_downloaded_pytorch(tmp_path, _RX_9070)

    assert os.environ["ROCM_SDK_TARGET_FAMILY"] == "custom"


@pytest.mark.parametrize("installed_for_another_card", [False, True])
def test_an_import_finds_the_downloaded_pytorch_and_a_library_a_newer_skryb_was_installed_with(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, installed_for_another_card: bool,
) -> None:
    libraries, models = tmp_path / "site-packages", tmp_path / "models"
    for name in ("pydantic", *(["torch", "torchvision"] if installed_for_another_card else [])):
        _package(libraries, name)
    monkeypatch.setattr(sys, "path", [str(libraries)])
    use_downloaded_pytorch(models, _RX_9070)
    assert sys.path == [str(libraries)]

    _downloaded(models, "amd_rocm", "nvidia_cuda")
    for name in ("pydantic", "transformers"):
        _package(models / "pytorch" / "amd_rocm", name)
    use_downloaded_pytorch(models, _RX_9070)
    use_downloaded_pytorch(models, _RX_9070)

    brought = models / "pytorch" / "amd_rocm"
    assert _imported_from("torch") == _imported_from("transformers") == brought
    assert _imported_from("pydantic") == (brought if installed_for_another_card else libraries)
    assert importlib.util.find_spec("torchvision") is None
    assert sorted(sys.path) == sorted([str(libraries), str(brought)])


def test_a_pytorch_that_was_installed_for_this_card_is_used_and_an_earlier_download_goes(installed: set[str], tmp_path: Path) -> None:
    _downloaded(tmp_path, "amd_rocm")
    installed.add(_RX_9070.device_name)

    use_downloaded_pytorch(tmp_path, _RX_9070)
    delete_unneeded_pytorch(tmp_path, _RX_9070, needed=True)

    assert str(tmp_path / "pytorch" / "amd_rocm") not in sys.path
    assert _kinds_left(tmp_path) == []


def test_one_that_is_in_use_stays_until_the_next_start(installed: set[str], tmp_path: Path) -> None:
    _downloaded(tmp_path, "amd_rocm", "nvidia_cuda")
    use_downloaded_pytorch(tmp_path, _RX_9070)
    installed.add(_RX_9070.device_name)  # it counts as installed from here on

    delete_unneeded_pytorch(tmp_path, _RX_9070, needed=False)

    assert _kinds_left(tmp_path) == ["amd_rocm"]


def test_the_finished_download_is_used_without_a_restart(installed: set[str], tmp_path: Path) -> None:
    _downloaded(tmp_path, "amd_rocm")
    job = pytorch_job(tmp_path, _RX_9070, MagicMock())
    assert job is not None

    job.run(lambda _done, _total: None, MagicMock(), MagicMock())

    assert str(tmp_path / "pytorch" / "amd_rocm") in sys.path


@pytest.mark.parametrize(("card", "needed", "left"), [
    (_RX_9070, False, []),
    (_NO_CARD, False, []),
    (_RX_9070, True, ["amd_rocm", "downloads"]),
    (_RTX_4060, True, ["downloads", "nvidia_cuda"]),            # the card was swapped
    (_NO_CARD, True, ["amd_rocm", "downloads", "nvidia_cuda"]),  # the card is out for now
    (None, True, ["amd_rocm", "downloads", "nvidia_cuda"]),
])
def test_what_no_model_and_no_card_needs_is_deleted(
    installed: set[str], tmp_path: Path, card: HardwareProfile | None, needed: bool, left: list[str],
) -> None:
    _downloaded(tmp_path, "amd_rocm", "nvidia_cuda")
    (tmp_path / "pytorch" / "downloads").mkdir()  # one that was paused

    delete_unneeded_pytorch(tmp_path, card, needed)

    assert _kinds_left(tmp_path) == left
    assert [folder.name for folder in tmp_path.iterdir()] == (["pytorch"] if left else [])


@pytest.mark.parametrize(("settings", "needed"), [
    ({}, False),
    ({"transcription.engine": "auto", "transcription.mode": "batch"}, False),
    ({"transcription.mode": "streaming"}, True),
    ({"transcription.engine": "qwen3_asr"}, True),  # picked under "Runs on"
    ({"transcription.engine": "native_qwen3_asr"}, False),
    ({"hardware.needs_pytorch": True}, True),  # Skryb's own engine can't use the card
    ({"hardware.needs_pytorch": False}, False),
])
def test_what_somebody_chose_or_the_card_needs_keeps_it(tmp_path: Path, settings: dict, needed: bool) -> None:
    assert pytorch_is_needed(FakeConfig(settings), tmp_path) is needed


def test_every_engine_that_runs_on_it_keeps_it_once_picked() -> None:
    on_it = {descriptor.engine_id for descriptor in build_engine_registry().all_descriptors() if descriptor.requires_torch}

    assert set(pytorch_files._ENGINES_ON_IT) == on_it


def test_a_pc_that_never_downloaded_it_has_nothing_to_delete(installed: set[str], tmp_path: Path) -> None:
    delete_unneeded_pytorch(tmp_path, _RX_9070, needed=False)
    delete_unneeded_pytorch(tmp_path, _RX_9070, needed=True)

    assert list(tmp_path.iterdir()) == []


def test_the_files_are_those_of_the_pytorch_in_the_requirements() -> None:
    listed = {kind: " ".join(file["url"] for file in files) for kind, files in json.loads(FILES.read_text(encoding="utf-8")).items()}
    amd = (_REPO / "requirements-amd.txt").read_text(encoding="utf-8")
    nvidia = (_REPO / "requirements-nvidia.txt").read_text(encoding="utf-8")

    for package, version in re.findall(r"^(torch|torchaudio|rocm|rocm-sdk-core|rocm-sdk-libraries-custom)==(\S+)$", amd, re.MULTILINE):
        assert f"/{package.replace('-', '_')}-{version.replace('+', '%2B')}" in listed["amd_rocm"]
    index = re.search(r"^--extra-index-url \S+/(cu\d+)$", nvidia, re.MULTILINE)
    assert index is not None and re.search(rf"/{index[1]}/torch-[\d.]+%2B{index[1]}-cp312-cp312-win_amd64\.whl", listed["nvidia_cuda"])


def test_the_transformers_that_comes_along_starts_with_the_libraries_of_an_old_install() -> None:
    """From 5.25 on it asks for a newer huggingface_hub than pip leaves in place at an update, and refuses to start."""
    for files in json.loads(FILES.read_text(encoding="utf-8")).values():
        assert [file["url"].rsplit("/", 1)[1] for file in files if "/transformers-" in file["url"]] == ["transformers-5.24.1-py3-none-any.whl"]


@pytest.mark.parametrize(("files", "looked_at"), [(FILES, "3478db840956"), (openvino_files.FILES, "e8667b40c0d3")])
def test_a_new_list_of_files_is_looked_at_with_those_in_mind_who_have_the_old_ones(files: Path, looked_at: str) -> None:
    """They keep what they have: nothing but its folder is looked at. Where the new Skryb can't use that, because a library
    or the Python is another one, the folder needs a new name and the old one has to go. Then put the new number here."""
    now = hashlib.sha256(json.dumps(json.loads(files.read_text(encoding="utf-8")), sort_keys=True).encode()).hexdigest()

    assert now.startswith(looked_at)


def test_every_file_can_be_fetched_and_checked() -> None:
    for files in json.loads(FILES.read_text(encoding="utf-8")).values():
        assert len({file["url"] for file in files}) == len(files)
        for file in files:
            assert file["url"].startswith("https://") and file["size"] > 1_000
            assert re.fullmatch(r"[0-9a-f]{64}", file["sha256"])
            # A build for another Python or system can't be imported.
            assert re.search(r"(-none-any|-win_amd64)\.whl$|\.tar\.gz$", file["url"])
            assert not re.search(r"-cp3(?!12-|\d+-abi3-)", file["url"])
