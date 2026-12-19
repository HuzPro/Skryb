"""First-run setup's system check and model fit, through the API a shell would call."""

from pathlib import Path
from types import SimpleNamespace

from skryb.diagnostics import doctor
from skryb.diagnostics.doctor import GB, run_doctor
from skryb.diagnostics.system_check import model_fit
from skryb.transcription.engine_types import HardwareProfile
from skryb.transcription.model_info import ALL_MODELS
from tests.fakes.hardware import FakeHardwareDetector
from tests.ui.rig import PARAKEET

SMALL, LARGE = "phonon-2.5-english", "qwen3-asr-1.7b"
OLDER_RADEON = HardwareProfile(kind="amd_rocm", device_name="AMD Radeon RX 7800 XT", gfx_arch="gfx1101")
NO_GPU = HardwareProfile(kind="cpu", device_name="", gfx_arch=None)
NPU_LAPTOP = HardwareProfile(kind="cpu", device_name="", gfx_arch=None, npu="FD3E")


def _checks(rig, **choices) -> dict[str, dict]:
    bindings = rig.call("GET", "/api/settings")[1]["hotkey_bindings"]
    body = {"bindings": bindings, "input_device": "", **choices}
    status, answer = rig.call("POST", "/api/setup/check", body)
    assert status == 200
    return {check["id"]: check for check in answer["checks"]}


def _models(rig) -> dict[str, dict]:
    return {model["name"]: model for model in rig.call("GET", "/api/models")[1]}


def test_every_row_states_its_real_value_on_a_pc_where_nothing_is_wrong(make_rig, tmp_path) -> None:
    rig = make_rig(first_run=True, installed=(), models_dir=tmp_path / "models", free_bytes=86_400_000_000)

    checks = _checks(rig)

    assert list(checks) == ["graphics", "npu", "memory", "disk", "microphone", "shortcut"]
    assert (checks["graphics"]["value"], checks["graphics"]["status"]) == ("Fake GPU", "ok")
    assert "fast native engine supports" in checks["graphics"]["detail"]
    assert (checks["npu"]["value"], checks["npu"]["status"]) == ("Not found", "absent")
    assert checks["memory"]["value"] == "32.0 GB"
    assert checks["disk"]["value"] == f"86.4 GB free at {tmp_path / 'models'}"
    assert (checks["microphone"]["value"], checks["microphone"]["detail"]) == ("2 found", "Using Windows default.")
    assert checks["shortcut"]["status"] == "ok" and checks["shortcut"]["value"]
    assert not [check for check in checks.values() if check["status"] == "blocker"]


def test_a_card_the_native_engine_was_not_built_for_is_named_with_its_family(make_rig) -> None:
    rig = make_rig(first_run=True, installed=(), hardware=FakeHardwareDetector(OLDER_RADEON))

    graphics = _checks(rig)["graphics"]

    assert (graphics["value"], graphics["status"]) == ("AMD Radeon RX 7800 XT", "warning")
    assert "not built for this card's family (gfx1101)" in graphics["detail"]


def test_a_pc_with_an_intel_npu_and_no_graphics_card_says_so_on_both_rows(make_rig) -> None:
    rig = make_rig(first_run=True, installed=(), hardware=FakeHardwareDetector(NPU_LAPTOP))

    checks = _checks(rig)

    assert checks["graphics"]["status"] == "absent"
    assert (checks["npu"]["value"], checks["npu"]["status"]) == ("Found (device FD3E)", "ok")


def test_the_rows_wait_for_the_hardware_probe_and_the_shell_is_told_when_it_lands(make_rig) -> None:
    rig = make_rig(first_run=True, installed=(), hardware=FakeHardwareDetector(probed=False))
    events = rig.events()

    assert _checks(rig)["graphics"]["status"] == "pending"
    assert events.until("hardware")["device_name"] == "Fake GPU"
    assert _checks(rig)["graphics"]["status"] == "ok"
    events.close()


def test_too_little_disk_for_even_the_smallest_model_is_a_blocker_with_its_numbers(make_rig, tmp_path) -> None:
    rig = make_rig(first_run=True, installed=(), models_dir=tmp_path, free_bytes=1_100_000_000)

    disk = _checks(rig)["disk"]

    assert disk["status"] == "blocker"
    assert "downloads 0.2 GB and Skryb keeps 2 GB free afterwards, but only 1.1 GB is free" in disk["detail"]


def test_low_memory_points_at_the_small_model_and_unreadable_memory_is_not_a_fault(make_rig) -> None:
    assert _checks(make_rig(first_run=True, installed=(), memory_bytes=4 * GB))["memory"]["status"] == "warning"
    unknown = _checks(make_rig(first_run=True, installed=(), memory_bytes=None))["memory"]
    assert (unknown["value"], unknown["status"]) == ("Could not be read", "absent")


def test_the_microphone_row_names_the_one_chosen_by_its_full_label(make_rig) -> None:
    rig = make_rig(first_run=True, installed=())

    row = _checks(rig, input_device="Headset (Jabra Evolve2 65 Mon")["microphone"]

    assert row["detail"] == "Using Headset (Jabra Evolve2 65 Mono)."


def test_a_shortcut_that_clashes_with_another_of_skrybs_is_a_blocker_in_its_own_words(make_rig) -> None:
    rig = make_rig(first_run=True, installed=())
    twice = [
        {"keys": "ctrl+shift+m", "mode": "toggle", "action": "dictate"},
        {"keys": "ctrl+shift+m", "mode": "toggle", "action": "dictate"},
    ]

    shortcut = _checks(rig, bindings=twice)["shortcut"]

    assert (shortcut["value"], shortcut["status"]) == ("Ctrl + Shift + M", "blocker")
    assert "used twice" in shortcut["detail"]


def test_choices_the_core_cannot_read_are_refused(make_rig) -> None:
    rig = make_rig(first_run=True, installed=())

    assert rig.call("POST", "/api/setup/check", {"bindings": "ctrl+m"})[0] == 400


def test_setup_marks_the_model_picked_for_this_pc_and_only_that_one(make_rig, tmp_path) -> None:
    gpu = _models(make_rig(first_run=True, installed=(), models_dir=tmp_path))
    no_gpu = _models(make_rig(first_run=True, installed=(), models_dir=tmp_path, hardware=FakeHardwareDetector(NO_GPU)))

    assert [name for name, model in gpu.items() if model["recommended"]] == [PARAKEET]
    assert [name for name, model in no_gpu.items() if model["recommended"]] == [SMALL]


def test_a_model_no_engine_can_run_here_says_why_and_what_to_use_instead(tmp_path) -> None:
    fit = model_fit(ALL_MODELS[LARGE], NO_GPU, runs_here=False, models_dir=tmp_path, free_bytes=500 * GB)

    assert fit.reason == (
        "No engine for this model runs on the processor alone. "
        "It needs: a GPU with about 4 GB of VRAM free; an Intel NPU runs it more slowly."
    )
    assert (fit.fix, fit.recommended) == (f"Use {SMALL}, which runs on this PC.", False)


def test_a_model_too_big_for_the_free_disk_says_so_with_the_numbers(make_rig, tmp_path) -> None:
    models = _models(make_rig(first_run=True, installed=(), models_dir=tmp_path, free_bytes=3_200_000_000))

    assert models[SMALL]["blocked"] is None
    assert models[PARAKEET]["recommended"] is False
    assert models[LARGE]["blocked"] == {
        "reason": f"Downloads 4.1 GB and Skryb keeps 2 GB free afterwards, but only 3.2 GB is free at {tmp_path}.",
        "fix": "Free up space on that drive, or pick a smaller model.",
    }


def test_the_settings_window_lists_models_without_setups_extras(rig) -> None:
    assert not {"recommended", "blocked"} & set(_models(rig)[PARAKEET])


def test_free_space_is_read_from_the_drive_of_a_folder_not_made_yet(tmp_path: Path, monkeypatch) -> None:
    asked: list[Path] = []

    def usage(place: Path) -> SimpleNamespace:
        asked.append(Path(place))
        return SimpleNamespace(free=7 * GB)

    monkeypatch.setattr(doctor.shutil, "disk_usage", usage)

    assert doctor.free_bytes_at(tmp_path / "Skryb" / "models" / "not-made-yet") == 7 * GB
    assert asked == [tmp_path]


def test_the_doctor_report_names_the_graphics_card_and_the_models_folder() -> None:
    report = run_doctor()

    assert "[Graphics card]" in report and "[Models folder]" in report
