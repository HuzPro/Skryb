"""AMD's runtime for a Radeon whose driver comes without one: which cards those are, and how the two files are fetched."""

import threading
from pathlib import Path

import pytest

from skryb.downloads.archives import InstallError
from skryb.transcription import amd_runtime
from skryb.transcription.amd_runtime import amd_runtime_job, radeon_here, still_to_come
from tests.fakes.amd_package import RUNTIME, AmdsServer


def _adapter(ids: str) -> str:
    return rf"PCI\{ids}&SUBSYS_04E11043&REV_C7"


@pytest.mark.parametrize(("name", "ids"), [
    ("AMD Radeon RX 5700 XT", "VEN_1002&DEV_731F"),
    ("AMD Radeon RX 5500 XT", "VEN_1002&DEV_7340"),
    ("AMD Radeon RX 6900 XT", "VEN_1002&DEV_73BF"),
    ("AMD Radeon RX 6800", "VEN_1002&DEV_73A5"),
    ("AMD Radeon RX 6700 XT", "VEN_1002&DEV_73DF"),
    ("AMD Radeon RX 6600", "VEN_1002&DEV_73FF"),
    ("AMD Radeon PRO W6600", "VEN_1002&DEV_73E3"),
    ("AMD Radeon RX 6400", "VEN_1002&DEV_743F"),
    ("AMD Radeon(TM) 680M", "VEN_1002&DEV_1681"),
    ("AMD Radeon RX 7900 XTX", "VEN_1002&DEV_744C"),
    ("AMD Radeon RX 7800 XT", "VEN_1002&DEV_747E"),
    ("AMD Radeon RX 7600", "VEN_1002&DEV_7480"),
    ("AMD Radeon 780M Graphics", "ven_1002&dev_15bf"),
    ("AMD Radeon(TM) 890M Graphics", "VEN_1002&DEV_150E"),
    ("AMD Radeon RX 9070 XT", "VEN_1002&DEV_7550"),
    ("AMD Radeon RX 9060 XT", "VEN_1002&DEV_7590"),
])
def test_a_radeon_that_the_engines_have_code_for_is_known_by_its_number(monkeypatch: pytest.MonkeyPatch, name: str, ids: str) -> None:
    monkeypatch.setattr(amd_runtime, "display_adapters", lambda: [("Microsoft Remote Display Adapter", ""), (name, _adapter(ids)), (name, _adapter(ids))])

    assert radeon_here() == name


@pytest.mark.parametrize(("name", "ids"), [
    ("AMD Radeon(TM) Graphics", _adapter("VEN_1002&DEV_164E")),  # the two cores in a desktop Ryzen
    ("AMD Radeon(TM) Graphics", _adapter("VEN_1002&DEV_1638")),
    ("Radeon RX 580 Series", _adapter("VEN_1002&DEV_67DF")),
    ("AMD Radeon VII", _adapter("VEN_1002&DEV_66AF")),
    ("AMD Radeon Pro V520", _adapter("VEN_1002&DEV_7362")),
    ("NVIDIA GeForce RTX 3060", _adapter("VEN_10DE&DEV_7480")),
    ("Intel(R) UHD Graphics 770", _adapter("VEN_8086&DEV_4680")),
    ("Microsoft Basic Display Adapter", r"ROOT\BasicDisplay"),
])
def test_other_cards_get_nothing(monkeypatch: pytest.MonkeyPatch, name: str, ids: str) -> None:
    monkeypatch.setattr(amd_runtime, "display_adapters", lambda: [(name, ids)])

    assert radeon_here() is None


def test_a_laptops_card_is_named_before_the_graphics_in_its_processor(monkeypatch: pytest.MonkeyPatch) -> None:
    built_in, card = ("AMD Radeon 780M Graphics", _adapter("VEN_1002&DEV_15BF")), ("AMD Radeon RX 7600M XT", _adapter("VEN_1002&DEV_7480"))
    monkeypatch.setattr(amd_runtime, "display_adapters", lambda: [built_in, built_in, card])

    assert radeon_here() == "AMD Radeon RX 7600M XT"


def test_the_sentence_names_the_card_and_what_it_takes() -> None:
    assert still_to_come("AMD Radeon RX 6600") == (
        "Skryb needs another 44 MB to use your AMD Radeon RX 6600, and gets them when you're online."
    )


def _run(server: AmdsServer) -> None:
    amd_runtime_job(server).run(lambda _done, _total: None, threading.Event(), threading.Event())


def test_only_the_beginning_of_amds_package_is_fetched_and_both_files_come_out_of_it(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    server, folder = AmdsServer(), tmp_path / "Zoë Łukasz" / "amd-runtime" / "bin"
    server.stands_in_for_amds(monkeypatch, amd_runtime, folder)

    _run(server)

    assert {path.name: path.read_bytes() for path in folder.iterdir()} == RUNTIME
    assert max(end for _start, end in server.asked_for) == server.needed - 1
    assert [path.name for path in folder.parent.iterdir()] == ["bin"]  # nothing of the download is left
    assert amd_runtime_job(server).done


def test_a_package_that_is_no_longer_the_same_is_not_used(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    server, folder = AmdsServer(), tmp_path / "amd-runtime" / "bin"
    server.stands_in_for_amds(monkeypatch, amd_runtime, folder)
    server.has_another_build()

    with pytest.raises(InstallError, match="damaged"):
        _run(server)

    assert not folder.exists()
