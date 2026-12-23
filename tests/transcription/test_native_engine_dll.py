import sys
from pathlib import Path

import pytest

from skryb.transcription import native_engine_dll as finder


@pytest.fixture()
def places(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    shipped = tmp_path / "site-packages" / "skryb" / "transcription" / "qasr.dll"
    dev = tmp_path / "checkout" / "native" / "engine" / "build" / "qasr.dll"
    monkeypatch.setattr(finder, "SHIPPED_DLL", shipped)
    monkeypatch.setattr(finder, "DEV_BUILD_DLL", dev)
    return shipped, dev


def _make(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"MZ")
    return path


def test_an_installed_copy_uses_the_dll_shipped_in_its_wheel(places):
    shipped, dev = places
    _make(shipped)
    _make(dev)

    assert finder.native_engine_dll({}) == shipped


def test_a_source_checkout_uses_the_dll_build_sh_made(places):
    _, dev = places
    _make(dev)

    assert finder.native_engine_dll({}) == dev


def test_there_is_none_when_neither_exists(places):
    assert finder.native_engine_dll({}) is None


def test_qasr_dll_overrides_both(places, tmp_path):
    shipped, _ = places
    _make(shipped)
    chosen = _make(tmp_path / "my builds" / "qasr ü.dll")

    assert finder.native_engine_dll({"QASR_DLL": str(chosen)}) == chosen


def test_a_qasr_dll_that_does_not_exist_never_falls_back(places, tmp_path):
    shipped, _ = places
    _make(shipped)

    assert finder.native_engine_dll({"QASR_DLL": str(tmp_path / "missing.dll")}) is None


@pytest.mark.parametrize("blank", ["", "   "])
def test_a_blank_qasr_dll_counts_as_unset(places, blank):
    shipped, _ = places
    _make(shipped)

    assert finder.native_engine_dll({"QASR_DLL": blank}) == shipped


def test_the_parakeet_engine_is_found_the_same_way(tmp_path, monkeypatch):
    shipped = tmp_path / "site-packages" / "skryb" / "transcription" / "npk.dll"
    dev = _make(tmp_path / "checkout" / "native" / "parakeet" / "build" / "npk.dll")
    monkeypatch.setattr(finder, "SHIPPED_PARAKEET_DLL", shipped)
    monkeypatch.setattr(finder, "DEV_BUILD_PARAKEET_DLL", dev)

    assert finder.native_parakeet_dll({}) == dev
    assert finder.native_parakeet_dll({"NPK_DLL": str(tmp_path / "missing.dll")}) is None
    _make(shipped)
    assert finder.native_parakeet_dll({}) == shipped
    assert finder.native_parakeet_dll({"QASR_DLL": str(dev)}) == shipped


def test_the_diarizer_engine_is_found_the_same_way(tmp_path, monkeypatch):
    shipped = tmp_path / "site-packages" / "skryb" / "transcription" / "nd.dll"
    dev = _make(tmp_path / "checkout" / "native" / "diar" / "build" / "nd.dll")
    monkeypatch.setattr(finder, "SHIPPED_DIARIZER_DLL", shipped)
    monkeypatch.setattr(finder, "DEV_BUILD_DIARIZER_DLL", dev)

    assert finder.native_diarizer_dll({}) == dev
    assert finder.native_diarizer_dll({"ND_DLL": str(tmp_path / "missing.dll")}) is None
    _make(shipped)
    assert finder.native_diarizer_dll({}) == shipped


def test_the_nvidia_build_sits_beside_the_amd_one_and_is_asked_for_by_name(tmp_path, monkeypatch):
    shipped = tmp_path / "site-packages" / "skryb" / "transcription" / "npk.dll"
    monkeypatch.setattr(finder, "SHIPPED_PARAKEET_DLL", shipped)
    monkeypatch.setattr(finder, "DEV_BUILD_PARAKEET_DLL", tmp_path / "checkout" / "npk.dll")
    _make(shipped)

    assert finder.native_parakeet_dll({}, cuda=True) is None
    nvidia = _make(shipped.with_name("npk_cuda.dll"))
    assert finder.native_parakeet_dll({}, cuda=True) == nvidia
    assert finder.native_parakeet_dll({}) == shipped


def test_each_build_has_its_own_override(tmp_path, places):
    shipped, _ = places
    _make(shipped)
    _make(shipped.with_name("qasr_cuda.dll"))
    chosen = _make(tmp_path / "mine" / "qasr_cuda.dll")

    assert finder.native_engine_dll({"QASR_CUDA_DLL": str(chosen)}, cuda=True) == chosen
    assert finder.native_engine_dll({"QASR_CUDA_DLL": str(chosen)}) == shipped
    assert finder.native_engine_dll({"QASR_DLL": str(chosen)}, cuda=True) == shipped.with_name("qasr_cuda.dll")


@pytest.fixture()
def runtimes(tmp_path, monkeypatch):
    """Where AMD's runtime comes from: the graphics driver's folder and the one installed with Skryb, each with its version."""
    driver, installed = tmp_path / "System32" / "amdhip64_7.dll", tmp_path / "_rocm_sdk_core" / "bin" / "amdhip64_7.dll"
    versions = {driver: (10, 0, 3683, 0), installed: (10, 0, 3581, 0)}
    monkeypatch.setattr(finder, "SYSTEM32", driver.parent)
    monkeypatch.setattr(finder, "_installed_hip_folder", lambda: installed.parent)
    monkeypatch.setattr(finder, "_file_version", versions.__getitem__)
    return driver, installed, versions


def test_the_newer_of_amds_two_runtimes_comes_first_so_an_old_driver_changes_nothing(runtimes):
    driver, installed, versions = runtimes
    _make(driver)
    _make(installed)
    assert list(finder.hip_runtimes().items()) == [("driver", driver), ("installed", installed)]

    versions[driver] = (10, 0, 3570, 12)
    assert list(finder.hip_runtimes()) == ["installed", "driver"]


def test_only_a_runtime_that_is_there_counts(runtimes, monkeypatch):
    driver, installed, _versions = runtimes
    assert finder.hip_runtimes() == {}

    _make(installed)
    assert list(finder.hip_runtimes()) == ["installed"]

    _make(driver)
    monkeypatch.setattr(finder, "_installed_hip_folder", lambda: None)
    assert list(finder.hip_runtimes()) == ["driver"]


def test_the_runtime_an_older_skryb_was_installed_with_is_found_by_a_python_that_cannot_import_from_there(tmp_path, monkeypatch):
    packages = tmp_path / "Zoë" / "python" / "Lib" / "site-packages"
    monkeypatch.setattr(finder, "packages_of_035", lambda: packages)
    monkeypatch.setattr(finder.importlib.util, "find_spec", lambda _name: None)
    assert finder._installed_hip_folder() is None

    runtime = _make(packages / "_rocm_sdk_core" / "bin" / "amdhip64_7.dll")

    assert finder._installed_hip_folder() == runtime.parent


@pytest.mark.skipif(sys.platform != "win32", reason="AMD's runtime for Windows")
def test_the_runtime_skryb_has_downloaded_is_used_where_no_older_skryb_has_left_one(tmp_path, monkeypatch):
    monkeypatch.setenv("APPDATA", str(tmp_path / "Zoë"))
    monkeypatch.setattr(finder, "packages_of_035", lambda: tmp_path / "python" / "Lib" / "site-packages")
    monkeypatch.setattr(finder.importlib.util, "find_spec", lambda _name: None)
    downloaded = _make(finder.downloaded_hip_folder() / "amdhip64_7.dll")

    assert finder._installed_hip_folder() == downloaded.parent == tmp_path / "Zoë" / "Skryb" / "models" / "amd-runtime" / "bin"

    left = _make(tmp_path / "python" / "Lib" / "site-packages" / "_rocm_sdk_core" / "bin" / "amdhip64_7.dll")
    assert finder._installed_hip_folder() == left.parent


@pytest.mark.skipif(sys.platform != "win32", reason="reads what Windows keeps in a program's file")
def test_a_files_version_is_the_one_windows_shows_and_a_file_without_one_is_older_than_any(tmp_path):
    assert finder._file_version(Path(sys.executable))[:2] == sys.version_info[:2]
    assert finder._file_version(_make(tmp_path / "amdhip64_7.dll")) == () < (10, 0, 3581, 0)
