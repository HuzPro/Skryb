import importlib.metadata
from dataclasses import replace
from pathlib import Path

import pytest

from tests.fakes.config import FakeConfig
from tests.fakes.hardware import FakeHardwareDetector
from skryb.core.build_info import app_version
from skryb.core.config import ConfigurationStore
from skryb.core.json_config_adapter import JsonConfigAdapter
from skryb.transcription import cached_hardware_detector
from skryb.transcription.cached_hardware_detector import (
    CachedHardwareDetector,
)
from skryb.transcription.engine_types import HardwareProfile

_RX_9060 = HardwareProfile(
    kind="amd_rocm", device_name="AMD Radeon RX 9060 XT", gfx_arch="gfx1200",
)
_RTX_4090 = HardwareProfile(
    kind="nvidia_cuda", device_name="NVIDIA GeForce RTX 4090", gfx_arch="sm_89",
)
_AMD_DESKTOP = "AMD Radeon RX 9060 XT|AMD Radeon(TM) Graphics"
_NVIDIA_DESKTOP = "NVIDIA GeForce RTX 4090|Écran Radeon™ intégré"
_CORE_5_320 = HardwareProfile(kind="cpu", device_name="CPU", gfx_arch=None)
_LAPTOP = "Intel(R) Graphics"


def _no_npu() -> None:
    return None


def _launch(
    config_path: Path, probe: FakeHardwareDetector, fingerprint: str,
) -> CachedHardwareDetector:
    config = JsonConfigAdapter(config_path)
    config.load()
    return CachedHardwareDetector(probe, config, lambda: fingerprint, _no_npu)


def test_a_probe_is_reused_after_a_restart_while_the_display_adapters_are_unchanged(
    tmp_path: Path,
) -> None:
    config_path = tmp_path / "config.json"
    assert _launch(
        config_path, FakeHardwareDetector(_RX_9060, probed=False), _AMD_DESKTOP,
    ).detect() == _RX_9060

    next_probe = FakeHardwareDetector(_RX_9060, probed=False)
    detector = _launch(config_path, next_probe, _AMD_DESKTOP)

    assert detector.peek() == _RX_9060
    assert detector.detect() == _RX_9060
    assert next_probe.detect_calls == 0


def test_a_changed_display_adapter_forces_a_fresh_probe_that_replaces_the_memory(
    tmp_path: Path,
) -> None:
    config_path = tmp_path / "config.json"
    _launch(
        config_path, FakeHardwareDetector(_RX_9060, probed=False), _AMD_DESKTOP,
    ).detect()

    swapped_probe = FakeHardwareDetector(_RTX_4090, probed=False)
    detector = _launch(config_path, swapped_probe, _NVIDIA_DESKTOP)

    assert detector.peek() is None
    assert detector.detect() == _RTX_4090
    assert swapped_probe.detect_calls == 1
    later_probe = FakeHardwareDetector(_RX_9060, probed=False)
    assert _launch(config_path, later_probe, _NVIDIA_DESKTOP).detect() == _RTX_4090
    assert later_probe.detect_calls == 0


def test_an_empty_fingerprint_never_remembers_or_reuses_a_probe() -> None:
    config = FakeConfig({
        "hardware.probe.kind": "amd_rocm",
        "hardware.probe.device_name": "AMD Radeon RX 9060 XT",
        "hardware.probe.gfx_arch": "gfx1200",
        "hardware.probe.fingerprint": "",
    })
    probe = FakeHardwareDetector(_RTX_4090, probed=False)
    detector = CachedHardwareDetector(probe, config, lambda: "", _no_npu)

    assert detector.peek() is None
    assert detector.detect() == _RTX_4090
    assert probe.detect_calls == 1
    assert config.save_count == 0
    assert config.get("hardware.probe.kind") == "amd_rocm"


def test_a_hand_edited_hardware_kind_is_probed_again() -> None:
    config = FakeConfig({
        "hardware.probe.kind": "quantum",
        "hardware.probe.device_name": "",
        "hardware.probe.fingerprint": _AMD_DESKTOP,
    })
    probe = FakeHardwareDetector(_RX_9060, probed=False)

    assert CachedHardwareDetector(probe, config, lambda: _AMD_DESKTOP, _no_npu).detect() == (
        _RX_9060
    )
    assert probe.detect_calls == 1
    assert config.get("hardware.probe.kind") == "amd_rocm"


def test_an_nvidia_probe_remembered_without_its_compute_capability_is_probed_again() -> None:
    config = FakeConfig({
        "hardware.probe.kind": "nvidia_cuda",
        "hardware.probe.device_name": "NVIDIA GeForce RTX 5060",
        "hardware.probe.gfx_arch": None,
        "hardware.probe.fingerprint": _NVIDIA_DESKTOP,
    })
    rtx_5060 = HardwareProfile(kind="nvidia_cuda", device_name="NVIDIA GeForce RTX 5060", gfx_arch="sm_120")
    probe = FakeHardwareDetector(rtx_5060, probed=False)

    assert CachedHardwareDetector(probe, config, lambda: _NVIDIA_DESKTOP, _no_npu).detect() == rtx_5060
    assert probe.detect_calls == 1
    assert config.get("hardware.probe.gfx_arch") == "sm_120"


class _ReadOnlyConfig(FakeConfig):
    def save(self) -> None:
        raise PermissionError("config.json is read-only")


def test_the_probe_still_answers_when_the_config_cannot_be_saved() -> None:
    probe = FakeHardwareDetector(_RX_9060, probed=False)
    detector = CachedHardwareDetector(probe, _ReadOnlyConfig(), lambda: _AMD_DESKTOP, _no_npu)

    assert detector.detect() == _RX_9060
    assert detector.peek() == _RX_9060


def test_a_tuned_npu_is_reported_on_a_fresh_probe_and_on_a_remembered_one(tmp_path: Path) -> None:
    config = JsonConfigAdapter(tmp_path / "config.json")
    config.load()
    fresh = CachedHardwareDetector(
        FakeHardwareDetector(_CORE_5_320, probed=False), config, lambda: _LAPTOP, lambda: "FD3E",
    )

    assert fresh.detect().npu == "FD3E"

    remembered = CachedHardwareDetector(
        FakeHardwareDetector(_CORE_5_320, probed=False), config, lambda: _LAPTOP, lambda: "FD3E",
    )
    assert remembered.peek().npu == "FD3E"
    assert remembered.detect().npu == "FD3E"


def test_an_npu_skryb_was_not_tuned_on_is_reported_too(tmp_path: Path) -> None:
    config = JsonConfigAdapter(tmp_path / "config.json")
    config.load()
    detector = CachedHardwareDetector(
        FakeHardwareDetector(_CORE_5_320, probed=False), config, lambda: _LAPTOP, _no_npu, has_npu=lambda: True,
    )

    for hardware in (detector.detect(), detector.peek()):
        assert (hardware.npu, hardware.has_npu) == (None, True)


def test_the_npu_is_read_fresh_each_time_and_never_saved_in_the_config(tmp_path: Path) -> None:
    config = JsonConfigAdapter(tmp_path / "config.json")
    config.load()
    CachedHardwareDetector(
        FakeHardwareDetector(_CORE_5_320, probed=False), config, lambda: _LAPTOP, lambda: "FD3E",
    ).detect()

    later = CachedHardwareDetector(FakeHardwareDetector(_CORE_5_320, probed=False), config, lambda: _LAPTOP, _no_npu)

    assert later.detect().npu is None
    assert "FD3E" not in (tmp_path / "config.json").read_text(encoding="utf-8")


_NO_CARD = HardwareProfile(kind="cpu", device_name="CPU", gfx_arch=None)


def _remembering_no_card(pytorch: str | None, tried_by: str | None = None) -> FakeConfig:
    return FakeConfig({
        "hardware.probe.kind": "cpu",
        "hardware.probe.device_name": "CPU",
        "hardware.probe.gfx_arch": None,
        "hardware.probe.fingerprint": _NVIDIA_DESKTOP,
        "hardware.probe.pytorch": pytorch,
        "hardware.probe.checked_by": tried_by or app_version(),
    })


def test_the_graphics_driver_is_believed_over_a_remembered_no_card_and_over_pytorch() -> None:
    config = _remembering_no_card(importlib.metadata.version("torch"), tried_by="0.29.0")
    probe = FakeHardwareDetector(_NO_CARD, probed=False)
    detector = CachedHardwareDetector(probe, config, lambda: _NVIDIA_DESKTOP, _no_npu, lambda: _RTX_4090)

    assert detector.detect_without_pytorch() == _RTX_4090
    assert detector.peek() == _RTX_4090
    assert detector.detect() == _RTX_4090
    assert probe.detect_calls == 0
    assert (config.get("hardware.probe.kind"), config.get("hardware.probe.gfx_arch")) == ("nvidia_cuda", "sm_89")


def test_a_remembered_no_card_is_asked_again_once_pytorch_has_changed() -> None:
    for remembered_with in (None, "2.15.0"):  # None: remembered by a Skryb from before this was noted
        config = _remembering_no_card(remembered_with)
        probe = FakeHardwareDetector(_RTX_4090, probed=False)
        detector = CachedHardwareDetector(probe, config, lambda: _NVIDIA_DESKTOP, _no_npu)

        assert detector.peek() is None
        assert detector.detect() == _RTX_4090
        assert probe.detect_calls == 1
        assert config.get("hardware.probe.pytorch") == importlib.metadata.version("torch")


def test_a_remembered_no_card_stays_after_the_pytorch_that_said_so_is_gone(monkeypatch: pytest.MonkeyPatch) -> None:
    config = _remembering_no_card("2.14.0+cpu")
    monkeypatch.setattr(cached_hardware_detector, "_pytorch_version", lambda: None)
    probe = FakeHardwareDetector(_NO_CARD, probed=False)

    assert CachedHardwareDetector(probe, config, lambda: _NVIDIA_DESKTOP, _no_npu).detect_without_pytorch() == _NO_CARD
    assert (probe.detect_calls, config.save_count) == (0, 0)


def test_a_remembered_no_card_still_saves_the_probe_while_pytorch_is_the_same() -> None:
    config = _remembering_no_card(importlib.metadata.version("torch"))
    probe = FakeHardwareDetector(_RTX_4090, probed=False)
    detector = CachedHardwareDetector(probe, config, lambda: _NVIDIA_DESKTOP, _no_npu)

    assert detector.peek() == _NO_CARD
    assert detector.detect() == _NO_CARD
    assert probe.detect_calls == 0
    assert config.save_count == 0


class _Trials:
    """Stands in for trying the card in a process of its own, and counts how often that happens."""

    def __init__(self, result: HardwareProfile | None) -> None:
        self.result = result
        self.count = 0

    def __call__(self) -> HardwareProfile | None:
        self.count += 1
        return self.result


def _start(config: ConfigurationStore, trials: _Trials, fingerprint: str = _AMD_DESKTOP) -> CachedHardwareDetector:
    return CachedHardwareDetector(
        FakeHardwareDetector(_NO_CARD, probed=False), config, lambda: fingerprint, _no_npu, trials,
    )


def test_a_card_is_tried_once_and_again_after_a_new_skryb_or_graphics_driver(monkeypatch) -> None:
    config, trials = FakeConfig(), _Trials(_RX_9060)

    for _launch_of_the_same_skryb in range(3):
        assert _start(config, trials).detect_without_pytorch() == _RX_9060
    assert trials.count == 1

    monkeypatch.setattr(cached_hardware_detector, "app_version", lambda: "99.0.0")
    assert _start(config, trials).detect_without_pytorch() == _RX_9060
    assert trials.count == 2

    assert _start(config, trials, "AMD Radeon RX 9060 XT 32.0.99999.1").detect_without_pytorch() == _RX_9060
    assert trials.count == 3


def test_a_card_an_engine_failed_on_is_tried_again_at_the_next_start(tmp_path: Path) -> None:
    config, trials = JsonConfigAdapter(tmp_path / "config.json"), _Trials(_RX_9060)
    detector = _start(config, trials)
    detector.detect()

    detector.forget_trial()

    # Still the card for the rest of this run. The engine that takes over asks for it.
    assert detector.peek() == detector.detect() == _RX_9060
    assert trials.count == 1
    after_a_restart = JsonConfigAdapter(tmp_path / "config.json")
    after_a_restart.load()
    assert _start(after_a_restart, trials).detect_without_pytorch() == _RX_9060
    assert trials.count == 2


def test_a_card_that_keeps_taking_skryb_down_is_left_alone_but_gets_another_chance_from_a_newer_skryb(monkeypatch) -> None:
    config, trials = FakeConfig(), _Trials(_RX_9060)
    _start(config, trials).detect()
    monkeypatch.setattr(cached_hardware_detector, "app_version", lambda: "99.0.0")

    updated = _start(config, trials)
    updated.leave_card()
    assert updated.detect() == _RX_9060

    updated.forget_trial()  # an engine failed on it, and what was tried instead took Skryb down
    updated.leave_card()
    assert updated.detect().kind == "cpu"
    assert updated.detect().problem.startswith("Skryb isn't using your AMD Radeon RX 9060 XT, because its driver crashed")


def test_a_card_that_takes_skryb_down_with_one_of_amds_runtimes_is_used_with_the_other_before_it_is_left_alone(tmp_path: Path) -> None:
    with_the_drivers = replace(_RX_9060, hip_runtime="driver", hip_device="1")
    with_the_installed = replace(_RX_9060, hip_runtime="installed", hip_device="0")
    held: list[str | None] = []

    def trials(after: str | None = None) -> HardwareProfile | None:
        held.append(after)
        return {None: with_the_drivers, "driver": with_the_installed}.get(after, _NO_CARD)

    def next_start() -> CachedHardwareDetector:
        saved = JsonConfigAdapter(tmp_path / "config.json")
        saved.load()
        return _start(saved, trials)

    assert next_start().detect() == with_the_drivers
    assert next_start().peek() == with_the_drivers

    next_start().leave_card()
    assert next_start().detect() == with_the_installed

    next_start().leave_card()
    assert next_start().detect().problem.startswith("Skryb isn't using your AMD Radeon RX 9060 XT, because its driver crashed")
    assert held == [None, "driver", "installed"]


def test_it_knows_whether_the_card_was_tried_with_amds_own_runtime_and_takes_what_that_showed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    waits = HardwareProfile("cpu", "CPU", None, problem="Skryb needs another 44 MB to use your AMD Radeon RX 6600.")
    config, trials, runtimes = JsonConfigAdapter(tmp_path / "config.json"), _Trials(waits), {}
    monkeypatch.setattr(cached_hardware_detector, "hip_runtimes", lambda: runtimes)
    before = _start(config, trials)
    assert before.detect() == waits
    assert not before.tried_amds_runtime()

    runtimes["installed"] = Path("amdhip64_7.dll")
    assert not before.tried_amds_runtime()  # it is here, and nothing has been tried with it yet
    before.remember(_RX_9060)

    after_a_restart = JsonConfigAdapter(tmp_path / "config.json")
    after_a_restart.load()
    assert _start(after_a_restart, trials).detect_without_pytorch() == _RX_9060
    assert _start(after_a_restart, trials).tried_amds_runtime()
    assert trials.count == 1


def test_a_card_that_failed_stays_left_alone_with_its_reason_until_a_driver_update_fixes_it() -> None:
    failed = HardwareProfile("cpu", "CPU", None, problem="Skryb isn't using your AMD Radeon RX 9060 XT, because its driver crashed.")
    config, trials = FakeConfig(), _Trials(failed)

    assert _start(config, trials).detect() == failed
    assert _start(config, trials).peek() == failed
    assert trials.count == 1

    trials.result = _RX_9060
    assert _start(config, trials, "AMD Radeon RX 9060 XT 32.0.99999.1").detect() == _RX_9060


def test_a_pc_without_a_card_for_the_native_engines_is_not_tried_at_every_start() -> None:
    config, trials = FakeConfig(), _Trials(None)

    assert _start(config, trials).detect_without_pytorch() is None
    assert _start(config, trials).detect_without_pytorch() is None
    assert _start(config, trials).detect() == _NO_CARD
    assert _start(config, trials).detect_without_pytorch() == _NO_CARD
    assert trials.count == 1


def test_looking_up_the_card_never_waits_for_a_trial() -> None:
    trials = _Trials(_RX_9060)

    assert _start(FakeConfig(), trials).peek() is None
    assert trials.count == 0
