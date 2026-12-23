"""The graphics driver's own answer, read through stand-ins for NVIDIA's and AMD's driver libraries, and what is made
of a card that crashes or hangs when it is tried."""

import ctypes
import json
import os
import sys
from dataclasses import asdict, replace
from pathlib import Path

import pytest

from skryb.transcription import driver_hardware_detector
from skryb.transcription.driver_hardware_detector import (
    _run,
    amd_card,
    card_with_amds_runtime,
    checked_card,
    hide_cards,
    native_card,
    nvidia_card,
    try_card,
    use_card,
)
from skryb.transcription.engine_types import HardwareProfile

_RX_6800 = HardwareProfile("amd_rocm", "AMD Radeon RX 6800 XT", "gfx1030", hip_runtime="installed", hip_device="0")
_RX_7600 = HardwareProfile("amd_rocm", "AMD Radeon RX 7600", "gfx1102", hip_runtime="driver", hip_device="0")
_RTX_3060 = HardwareProfile("nvidia_cuda", "NVIDIA GeForce RTX 3060", "sm_86")


class _NvidiaDriver:
    def __init__(self, name: bytes = b"NVIDIA GeForce RTX 4060", capability: tuple[int, int] = (8, 9), fails: str = "") -> None:
        self._name, self._capability, self._fails = name, capability, fails

    def cuInit(self, _flags: int) -> int:
        return 100 if self._fails == "cuInit" else 0  # CUDA_ERROR_NO_DEVICE

    def cuDeviceGet(self, device: object, _ordinal: int) -> int:
        return 101 if self._fails == "cuDeviceGet" else 0

    def cuDeviceGetName(self, name: ctypes.Array, _size: int, _device: object) -> int:
        name.value = self._name
        return 0

    def cuDeviceGetAttribute(self, value: object, attribute: int, _device: object) -> int:
        value._obj.value = self._capability[{75: 0, 76: 1}[attribute]]
        return 0


class _AmdDriver:
    """AMD's runtime on a PC with *cards*, each a name, a chip and whether it is built into the processor."""

    def __init__(self, *cards: tuple[bytes, bytes, bool], error: int = 0) -> None:
        self._cards = cards or ((b"AMD Radeon RX 9070 XT", b"gfx1201", False),)
        self._error = error

    def hipGetDeviceCount(self, count: object) -> int:
        count._obj.value = 0 if self._error else len(self._cards)
        return self._error

    def hipGetDevicePropertiesR0600(self, properties: ctypes.Array, device: int) -> int:
        name, chip, _built_in = self._cards[device]
        said = name.ljust(1160, b"\0") + chip
        properties[:len(said)] = said
        return 0

    def hipDeviceGetAttribute(self, value: object, attribute: int, device: int) -> int:
        assert attribute == 16
        value._obj.value = self._cards[device][2]
        return 0


@pytest.fixture
def drivers(monkeypatch):
    installed: dict[str, object] = {}
    monkeypatch.setattr(driver_hardware_detector, "_library", lambda path: installed.get(path.name))
    monkeypatch.setattr(driver_hardware_detector, "hip_runtimes", lambda: {"driver": Path("amdhip64_7.dll")})
    monkeypatch.delenv("HIP_VISIBLE_DEVICES", raising=False)
    return installed


def test_an_nvidia_card_is_named_by_its_compute_capability(drivers):
    drivers["nvcuda.dll"] = _NvidiaDriver()

    assert nvidia_card() == HardwareProfile("nvidia_cuda", "NVIDIA GeForce RTX 4060", "sm_89")
    assert native_card(None) == nvidia_card()


def test_an_amd_card_is_named_by_its_chip(drivers):
    drivers["amdhip64_7.dll"] = _AmdDriver()

    assert amd_card("driver") == HardwareProfile(
        "amd_rocm", "AMD Radeon RX 9070 XT", "gfx1201", hip_runtime="driver", hip_device="0",
    )
    assert native_card("driver") == amd_card("driver")
    assert native_card(None) is None


def test_a_real_card_is_chosen_before_one_built_into_the_processor_wherever_it_is_on_the_list(drivers):
    built_in, real = (b"AMD Radeon 780M Graphics", b"gfx1103", True), (b"AMD Radeon RX 7600M XT", b"gfx1102", False)

    drivers["amdhip64_7.dll"] = _AmdDriver(built_in, real)
    assert (amd_card("driver").device_name, amd_card("driver").hip_device) == ("AMD Radeon RX 7600M XT", "1")

    drivers["amdhip64_7.dll"] = _AmdDriver(real, built_in)
    assert (amd_card("driver").device_name, amd_card("driver").hip_device) == ("AMD Radeon RX 7600M XT", "0")

    drivers["amdhip64_7.dll"] = _AmdDriver(built_in)
    assert (amd_card("driver").device_name, amd_card("driver").hip_device) == ("AMD Radeon 780M Graphics", "0")


def test_an_rx_5000_card_is_chosen_though_amds_runtime_puts_a_setting_behind_the_name_of_its_chip(drivers):
    built_in, real = (b"AMD Radeon 780M Graphics", b"gfx1103", True), (b"AMD Radeon RX 5700 XT", b"gfx1010:xnack-", False)
    drivers["amdhip64_7.dll"] = _AmdDriver(built_in, real)

    assert native_card("driver") == HardwareProfile(
        "amd_rocm", "AMD Radeon RX 5700 XT", "gfx1010", hip_runtime="driver", hip_device="1",
    )


def test_a_card_built_into_the_processor_is_better_than_a_real_one_the_engines_have_no_code_for(drivers):
    drivers["amdhip64_7.dll"] = _AmdDriver((b"AMD Radeon RX 580", b"gfx803", False), (b"AMD Radeon 890M Graphics", b"gfx1150", True))

    assert (amd_card("driver").gfx_arch, amd_card("driver").hip_device) == ("gfx1150", "1")


def test_a_user_who_chose_the_cards_themselves_gets_the_first_one_on_their_list(drivers, monkeypatch):
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "1,0")
    drivers["amdhip64_7.dll"] = _AmdDriver((b"AMD Radeon 780M Graphics", b"gfx1103", True), (b"AMD Radeon RX 7600M XT", b"gfx1102", False))

    assert (amd_card("driver").device_name, amd_card("driver").hip_device) == ("AMD Radeon 780M Graphics", None)


def test_a_card_the_native_engines_have_no_code_for_is_left_to_pytorch(drivers):
    drivers["nvcuda.dll"] = _NvidiaDriver(b"NVIDIA GeForce GTX 980", (5, 2))
    drivers["amdhip64_7.dll"] = _AmdDriver((b"AMD Radeon(TM) Graphics", b"gfx1036", True))

    assert native_card("driver") is None


def test_an_amd_card_is_still_found_beside_an_nvidia_card_that_is_too_old(drivers):
    drivers["nvcuda.dll"] = _NvidiaDriver(b"NVIDIA GeForce GTX 980", (5, 2))
    drivers["amdhip64_7.dll"] = _AmdDriver((b"AMD Radeon RX 9060 XT", b"gfx1200", False))

    assert native_card("driver").gfx_arch == "gfx1200"


@pytest.mark.parametrize("installed", [
    {},
    {"nvcuda.dll": _NvidiaDriver(fails="cuInit")},
    {"nvcuda.dll": _NvidiaDriver(fails="cuDeviceGet")},
    {"amdhip64_7.dll": _AmdDriver(error=100)},
])
def test_a_driver_that_is_missing_or_answers_with_an_error_names_no_card(drivers, installed):
    drivers.update(installed)

    assert native_card("driver") is None


@pytest.fixture
def trial(monkeypatch):
    """Sets what the child process printed and how it ended."""
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(driver_hardware_detector, "hip_runtimes", lambda: {"installed": Path("amdhip64_7.dll")})

    def ends(*said: str, code: int | None = 0) -> None:
        monkeypatch.setattr(driver_hardware_detector, "_run", lambda _command, _environment: (list(said), code))
        checked_card.cache_clear()

    return ends


@pytest.fixture
def trials(monkeypatch):
    """A PC with both copies of AMD's runtime, the driver's the newer one. Sets how the trial with each ends, and lists the trials."""
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(driver_hardware_detector, "hip_runtimes", lambda: {"driver": Path("new.dll"), "installed": Path("old.dll")})
    monkeypatch.delenv("HIP_VISIBLE_DEVICES", raising=False)
    checked_card.cache_clear()
    held: list[tuple[str, str | None]] = []

    def end(**outcomes: tuple[list[str], int | None]) -> list[tuple[str, str | None]]:
        def run(command: list[str], environment: dict[str, str]) -> tuple[list[str], int | None]:
            held.append((command[-1], environment.get("HIP_VISIBLE_DEVICES")))
            return outcomes[command[-1]]

        monkeypatch.setattr(driver_hardware_detector, "_run", run)
        return held

    return end


def _named(card: HardwareProfile) -> str:
    return json.dumps(asdict(card))


def test_the_runtime_of_the_graphics_driver_is_used_where_the_card_passes_with_it(trials):
    held = trials(driver=(["started", _named(_RX_7600), "passed"], 0))

    assert checked_card() == _RX_7600
    assert held == [("driver", None)]


@pytest.mark.parametrize(("said", "code"), [
    ([], 0xC0000409),
    (["HIP: hipErrorIllegalState"], None),
    (["'gpu self-check failed: attention'", "gave wrong answers"], 0),
    (["'[WinError 127] The specified procedure could not be found'", "gave wrong answers"], 0),
])
def test_a_card_that_has_trouble_with_the_drivers_runtime_is_used_with_the_one_installed_with_skryb(trials, said, code):
    card = replace(_RX_7600, hip_runtime="installed")
    held = trials(driver=(["started", _named(_RX_7600), *said], code), installed=(["started", _named(card), "passed"], 0))

    assert checked_card() == card
    assert held == [("driver", None), ("installed", None)]


def test_a_card_that_only_the_installed_runtime_lists_is_used_with_that_one(trials):
    trials(driver=(["started", "passed"], 0), installed=(["started", _named(_RX_6800), "passed"], 0))

    assert checked_card() == _RX_6800


def test_a_card_that_crashes_with_both_runtimes_is_left_alone(trials):
    crashed = ["started", _named(_RX_7600)]
    trials(driver=(crashed, 0xC0000005), installed=(crashed, 0xC0000005))

    assert checked_card().kind == "cpu"
    assert checked_card().problem.startswith("Skryb isn't using your AMD Radeon RX 7600, because its driver crashed")


def test_a_card_that_gives_wrong_answers_with_both_runtimes_is_named_so_the_engine_can_say_what_is_wrong(trials):
    said = ["started", _named(_RX_6800), "'gpu self-check failed: attention'", "gave wrong answers"]
    trials(driver=(said, 0), installed=(said, 0))

    assert checked_card() == _RX_6800


@pytest.mark.parametrize("ending", [["gave wrong answers"], []])
def test_an_nvidia_card_is_tried_once_because_amds_runtime_changes_nothing_for_it(trials, ending):
    held = trials(driver=(["started", _named(_RTX_3060), *ending], 1))

    assert checked_card().kind == ("nvidia_cuda" if ending else "cpu")
    assert held == [("driver", None)]


def test_a_card_that_is_not_the_first_is_tried_in_a_process_that_sees_only_that_one(trials):
    second = replace(_RX_7600, hip_device="1")
    held = trials(driver=(["started", _named(second), "passed"], 0))

    assert checked_card() == second
    assert held == [("driver", None), ("driver", "1")]


@pytest.mark.parametrize(("listed", "told"), [("1,skryb", None), ("1,0", "1,0")])
def test_a_trial_is_told_the_cards_a_user_chose_and_not_the_one_skryb_did(trials, monkeypatch, listed, told):
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", listed)
    held = trials(driver=(["started", _named(_RX_7600), "passed"], 0))

    assert checked_card() == _RX_7600
    assert held == [("driver", told)]
    assert os.environ["HIP_VISIBLE_DEVICES"] == listed  # Skryb.exe may be loading a model with it


def test_after_a_card_failed_in_use_only_the_runtimes_that_were_not_tried_yet_are(trials):
    card = replace(_RX_7600, hip_runtime="installed")
    held = trials(installed=(["started", _named(card), "passed"], 0))

    assert checked_card("driver") == card
    assert checked_card("installed") is None
    assert held == [("installed", None)]


def test_a_card_that_gets_through_its_trial_is_used(trial):
    trial("started", json.dumps(asdict(_RX_6800)), "passed")

    assert checked_card() == _RX_6800


@pytest.mark.parametrize(("pytorch_is_for_cards", "found"), [(True, None), (False, HardwareProfile("cpu", "CPU", None))])
def test_a_pc_with_no_card_for_the_native_engines_leaves_the_question_only_to_a_pytorch_that_could_find_one(
    trial, monkeypatch, pytorch_is_for_cards, found,
):
    monkeypatch.setattr(driver_hardware_detector, "gpu_pytorch_installed", lambda: pytorch_is_for_cards)
    trial("started", "passed")

    assert checked_card() == found


@pytest.fixture
def an_rx_6600(monkeypatch, trial):
    """A PC with that card and the runtimes a test gives it, none of which finds it. Windows itself knows its name."""
    monkeypatch.setattr(driver_hardware_detector, "gpu_pytorch_installed", lambda: False)
    monkeypatch.setattr(driver_hardware_detector, "radeon_here", lambda: "AMD Radeon RX 6600")

    def has(*runtimes: str) -> None:
        monkeypatch.setattr(driver_hardware_detector, "hip_runtimes", lambda: {runtime: Path("amdhip64_7.dll") for runtime in runtimes})
        trial("started", "passed")

    return has


@pytest.mark.parametrize("runtimes", [(), ("driver",)])
def test_a_radeon_that_only_amds_own_runtime_could_find_waits_for_that_and_says_so(an_rx_6600, runtimes):
    an_rx_6600(*runtimes)

    assert checked_card() == HardwareProfile(
        "cpu", "CPU", None, problem="Skryb needs another 44 MB to use your AMD Radeon RX 6600, and gets them when you're online.",
    )


def test_a_radeon_that_not_even_amds_own_runtime_finds_needs_another_driver(an_rx_6600):
    an_rx_6600("installed", "driver")

    assert checked_card().problem == (
        "Skryb isn't using your AMD Radeon RX 6600, because its driver was too old when Skryb tried it. "
        "Update the driver, and Skryb will try again."
    )


def test_a_pytorch_for_cards_is_asked_before_a_radeon_is_given_up(an_rx_6600, monkeypatch):
    monkeypatch.setattr(driver_hardware_detector, "gpu_pytorch_installed", lambda: True)
    an_rx_6600("installed")

    assert checked_card() is None


def test_wrong_answers_with_the_drivers_runtime_leave_the_card_alone_until_amds_own_has_come(trials, monkeypatch):
    monkeypatch.setattr(driver_hardware_detector, "hip_runtimes", lambda: {"driver": Path("new.dll")})
    card = replace(_RX_7600, hip_runtime="installed")
    held = trials(
        driver=(["started", _named(_RX_7600), "'gpu self-check failed: attention'", "gave wrong answers"], 0),
        installed=(["started", _named(card), "passed"], 0),
    )
    assert checked_card().problem.startswith("Skryb isn't using your AMD Radeon RX 7600, because its driver gave wrong answers")

    assert card_with_amds_runtime() == card
    assert held == [("driver", None), ("installed", None)]


def test_a_card_that_waited_for_amds_runtime_is_known_from_then_on_though_a_model_fails_on_it_later(an_rx_6600, monkeypatch):
    an_rx_6600()
    assert "another 44 MB" in checked_card().problem

    card = HardwareProfile("amd_rocm", "AMD Radeon RX 6600", "gfx1032", hip_runtime="installed", hip_device="0")
    monkeypatch.setattr(driver_hardware_detector, "hip_runtimes", lambda: {"installed": Path("amdhip64_7.dll")})
    monkeypatch.setattr(driver_hardware_detector, "_run", lambda _command, _environment: (["started", _named(card), "passed"], 0))

    assert card_with_amds_runtime() == card
    assert checked_card() == card  # what Skryb asks again after such a failure


@pytest.mark.parametrize(("code", "what"), [
    (0xC0000005, "crashed"),
    (-1073740791, "crashed"),
    (None, "stopped responding"),
])
def test_a_card_that_crashes_or_hangs_is_not_used_and_the_reason_names_it(trial, code, what):
    trial("started", json.dumps(asdict(_RX_6800)), "HIP: page fault", code=code)

    assert checked_card() == HardwareProfile(
        "cpu", "CPU", None,
        problem=f"Skryb isn't using your AMD Radeon RX 6800 XT, because its driver {what} when Skryb tried it. "
        "Update the driver, and Skryb will try again.",
    )


def test_a_driver_that_crashes_before_it_names_a_card_is_not_used_either(trial):
    trial("started", code=0xC0000005)

    assert checked_card().kind == "cpu"
    assert checked_card().problem.startswith("Skryb isn't using your graphics card, because")


def test_a_driver_that_only_crashes_once_the_trial_is_over_counts_as_passed(trial):
    trial("started", json.dumps(asdict(_RX_6800)), "passed", code=0xC0000005)

    assert checked_card() == _RX_6800


def test_where_no_child_process_can_run_the_driver_is_asked_in_this_one(trial, drivers):
    drivers["amdhip64_7.dll"] = _AmdDriver()
    trial("[WinError 5] Access is denied", code=None)

    assert checked_card() == amd_card("driver")


def test_the_child_names_the_card_before_it_runs_anything_on_it(drivers, monkeypatch, capsys):
    drivers["amdhip64_7.dll"] = _AmdDriver((b"AMD Radeon RX 7600", b"gfx1102", False))

    def crash(cuda: bool) -> None:
        raise OSError("exception: access violation reading 0x0000000000000010")

    monkeypatch.setattr(driver_hardware_detector, "_run_self_checks", crash)
    with pytest.raises(OSError, match="access violation"):
        try_card("driver")

    assert capsys.readouterr().out.splitlines() == ["started", _named(_RX_7600)]


def test_the_child_runs_the_engines_only_on_the_first_card_because_they_take_no_other(drivers, monkeypatch, capsys):
    built_in, real = (b"AMD Radeon(TM) Graphics", b"gfx1036", True), (b"AMD Radeon RX 7600", b"gfx1102", False)
    monkeypatch.setattr(driver_hardware_detector, "_run_self_checks", lambda cuda: ["Falsche Antwort in \u6ce8\u610f"])

    drivers["amdhip64_7.dll"] = _AmdDriver(built_in, real)
    try_card("driver")
    assert capsys.readouterr().out.splitlines() == ["started", _named(replace(_RX_7600, hip_device="1")), "passed"]

    drivers["amdhip64_7.dll"] = _AmdDriver(real, built_in)
    try_card("driver")
    said = capsys.readouterr().out
    assert said.isascii(), "the child writes in whatever code page Windows has"
    assert said.splitlines()[-1] == "gave wrong answers"


def test_an_engine_is_content_with_a_card_once_it_misses_its_model(monkeypatch, tmp_path):
    says = {"npk.dll": b"npk_load: cannot open no model", "qasr.dll": b"gpu self-check failed: attention"}

    class Engine:
        def __init__(self, dll: Path) -> None:
            if dll.name == "nd.dll":
                raise OSError("[WinError 127] The specified procedure could not be found")
            self._why = says[dll.name]

        def __getitem__(self, _function: str):
            def load(*arguments: object) -> None:
                arguments[-2].value = self._why
            return load

    monkeypatch.setattr(driver_hardware_detector, "open_native_engine", Engine)
    for name, dll in (("native_parakeet_dll", "npk.dll"), ("native_engine_dll", "qasr.dll"), ("native_diarizer_dll", "nd.dll")):
        monkeypatch.setattr(driver_hardware_detector, name, lambda cuda, dll=dll: tmp_path / dll)

    assert driver_hardware_detector._run_self_checks(cuda=False) == [
        "gpu self-check failed: attention", "[WinError 127] The specified procedure could not be found",
    ]


def test_a_child_that_never_ends_is_stopped_and_what_it_said_is_kept(monkeypatch):
    monkeypatch.setattr(driver_hardware_detector, "_CHILD_SECONDS", 3.0)

    said, code = _run([sys.executable, "-c", "import time; print('started', flush=True); time.sleep(60)"], os.environ)

    assert (said, code) == (["started"], None)


def test_a_child_that_dies_is_reported_with_its_exit_code_and_a_missing_program_with_the_reason(tmp_path):
    said, code = _run([sys.executable, "-c", "import os; print('started', flush=True); os._exit(7)"], os.environ)
    assert (said, code) == (["started"], 7)

    said, code = _run([str(tmp_path / "no python here.exe")], os.environ)
    assert len(said) == 1
    assert code is None


def test_a_failed_card_is_hidden_from_pytorch_until_one_passes_and_a_users_own_choice_stays(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    monkeypatch.delenv("HIP_VISIBLE_DEVICES", raising=False)
    hide_cards(False)
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "1"

    hide_cards(True)
    assert (os.environ["CUDA_VISIBLE_DEVICES"], os.environ["HIP_VISIBLE_DEVICES"]) == ("-1,skryb", "-1,skryb")

    hide_cards(False)
    assert "CUDA_VISIBLE_DEVICES" not in os.environ
    assert "HIP_VISIBLE_DEVICES" not in os.environ


@pytest.fixture
def process(monkeypatch, tmp_path):
    """What this process is told and which libraries it loads, in order. No list of cards is set."""
    steps: list[tuple[str, str]] = []
    installed = tmp_path / "Zoë Łukasz" / "_rocm_sdk_core" / "bin"
    installed.mkdir(parents=True)
    (installed / "amd_comgr0702.dll").touch()
    monkeypatch.setattr(driver_hardware_detector, "hip_runtimes", lambda: {
        "driver": Path("System32") / "amdhip64_7.dll", "installed": installed / "amdhip64_7.dll",
    })
    monkeypatch.setattr(driver_hardware_detector, "_tell_libraries", lambda variable, value: steps.append((variable, value)))
    monkeypatch.setattr(driver_hardware_detector, "_library", lambda path: steps.append((path.parent.name, path.name)))
    for variable in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES"):
        monkeypatch.setenv(variable, "")  # and put back after the test
        monkeypatch.delenv(variable)
    return steps


def test_the_drivers_runtime_is_loaded_before_anything_can_bring_another_and_after_it_is_told_the_card(process):
    use_card(replace(_RX_7600, hip_device="1"))

    assert process == [("HIP_VISIBLE_DEVICES", "1,skryb"), ("System32", "amdhip64_7.dll")]


def test_the_installed_runtime_gets_its_compiler_first_as_it_cant_find_that_in_every_users_folder(process):
    use_card(_RX_6800)

    assert process == [("HIP_VISIBLE_DEVICES", "0,skryb"), ("bin", "amd_comgr0702.dll"), ("bin", "amdhip64_7.dll")]


def test_a_start_goes_on_when_the_runtime_it_remembers_has_been_uninstalled(process, monkeypatch):
    monkeypatch.setattr(driver_hardware_detector, "hip_runtimes", lambda: {})
    use_card(_RX_6800)

    assert process == [("HIP_VISIBLE_DEVICES", "0,skryb")]


def test_programs_that_skryb_starts_are_not_told_a_card_because_they_may_count_them_differently(process):
    use_card(_RX_7600)

    assert "HIP_VISIBLE_DEVICES" not in os.environ


def test_the_number_of_the_card_is_never_gone_while_skryb_exe_loads_a_model_with_it(process, monkeypatch):
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "1,skryb")
    taken_away: list[str] = []
    monkeypatch.setattr(os, "unsetenv", taken_away.append)

    use_card(replace(_RX_7600, hip_device="1"))

    assert taken_away == []
    assert process == [("System32", "amdhip64_7.dll")]


def test_a_list_of_cards_from_the_skryb_that_started_this_one_goes_and_a_users_own_stays(process, monkeypatch):
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "1,skryb")
    use_card(_RTX_3060)
    assert "HIP_VISIBLE_DEVICES" not in os.environ
    assert process == []

    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "1,0")
    use_card(_RX_7600)
    assert os.environ["HIP_VISIBLE_DEVICES"] == "1,0"
    assert process == [("System32", "amdhip64_7.dll")]


@pytest.mark.skipif(sys.platform != "win32", reason="a Windows call")
def test_a_library_finds_what_it_is_told_and_python_does_not(monkeypatch):
    monkeypatch.delenv("SKRYB_TEST_CARDS", raising=False)
    kernel32, found = ctypes.WinDLL("kernel32"), ctypes.create_unicode_buffer(40)

    driver_hardware_detector._tell_libraries("SKRYB_TEST_CARDS", "1,skryb")
    kernel32.GetEnvironmentVariableW("SKRYB_TEST_CARDS", found, 40)
    kernel32.SetEnvironmentVariableW("SKRYB_TEST_CARDS", None)

    assert found.value == "1,skryb"
    assert "SKRYB_TEST_CARDS" not in os.environ
