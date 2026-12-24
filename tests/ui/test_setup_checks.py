"""First-run setup's system check, model fit and try-it step, through the API a shell would call."""

import socket
from itertools import count
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from skryb.core.exceptions import MicrophoneError
from skryb.diagnostics import doctor
from skryb.diagnostics.doctor import GB, run_doctor
from skryb.diagnostics.dictation_trial import DictationTrial, TrialTake, trial_problem
from skryb.diagnostics.system_check import model_fit
from skryb.recording.audio_segment import AudioSegment
from skryb.transcription.engine_types import HardwareProfile
from skryb.transcription.model_info import ALL_MODELS
from skryb.transcription.result import TranscriptionResult
from tests.fakes.hardware import FakeHardwareDetector
from tests.fakes.recording import FakeAudioRecorder
from tests.fakes.transcription import FakeTranscriptionEngine
from tests.ui.rig import PARAKEET, QWEN

SMALL, MEDIUM = "phonon-2.5-english", "cohere-transcribe-2.0-nano"
OLDER_RADEON = HardwareProfile(kind="amd_rocm", device_name="AMD Radeon VII", gfx_arch="gfx906")
GEFORCE = HardwareProfile(kind="nvidia_cuda", device_name="NVIDIA GeForce RTX 4070", gfx_arch="sm_89")
NO_GPU = HardwareProfile(kind="cpu", device_name="", gfx_arch=None)
NPU_LAPTOP = HardwareProfile(kind="cpu", device_name="", gfx_arch=None, npu="FD3E")
LAPTOP_WITH_ANOTHER_NPU = HardwareProfile(kind="cpu", device_name="", gfx_arch=None, has_npu=True)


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
    assert "at its fastest on this card" in checks["graphics"]["detail"]
    assert (checks["npu"]["value"], checks["npu"]["status"]) == ("Not found", "absent")
    assert checks["memory"]["value"] == "32.0 GB"
    assert checks["disk"]["value"] == f"86.4 GB free at {tmp_path / 'models'}"
    assert (checks["microphone"]["value"], checks["microphone"]["detail"]) == ("2 found", "Using Windows default.")
    assert checks["shortcut"]["status"] == "ok" and checks["shortcut"]["value"]
    assert not [check for check in checks.values() if check["status"] == "blocker"]


def test_a_card_the_native_engine_was_not_built_for_is_said_to_be_slower(make_rig) -> None:
    rig = make_rig(first_run=True, installed=(), hardware=FakeHardwareDetector(OLDER_RADEON))

    graphics = _checks(rig)["graphics"]

    assert (graphics["value"], graphics["status"]) == ("AMD Radeon VII", "warning")
    assert "isn't tuned for it yet, so it'll be slower" in graphics["detail"]


def test_a_card_whose_driver_crashed_is_named_with_what_to_do_about_it(make_rig) -> None:
    crashed = HardwareProfile("cpu", "CPU", None, problem="Skryb isn't using your AMD Radeon RX 6800 XT. Update the driver.")
    rig = make_rig(first_run=True, installed=(), hardware=FakeHardwareDetector(crashed))

    graphics = _checks(rig)["graphics"]

    assert (graphics["value"], graphics["status"]) == ("Not in use", "warning")
    assert graphics["detail"] == (
        "Skryb isn't using your AMD Radeon RX 6800 XT. Update the driver. Until then your processor does the work."
    )


@pytest.mark.parametrize("laptop", [NPU_LAPTOP, LAPTOP_WITH_ANOTHER_NPU], ids=["Core Series 3", "Core Ultra"])
def test_a_pc_with_an_intel_npu_and_no_graphics_card_says_so_on_both_rows(make_rig, laptop: HardwareProfile) -> None:
    rig = make_rig(first_run=True, installed=(), hardware=FakeHardwareDetector(laptop))

    checks = _checks(rig)

    assert checks["graphics"]["status"] == "absent"
    assert (checks["npu"]["value"], checks["npu"]["status"]) == ("Found", "ok")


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
    assert disk["value"].startswith("1.1 GB free at ") and "You need 2.2 GB free for the smallest model" in disk["detail"]


def test_low_memory_points_at_the_small_model_and_unreadable_memory_is_not_a_fault(make_rig) -> None:
    assert _checks(make_rig(first_run=True, installed=(), memory_bytes=4 * GB))["memory"]["status"] == "warning"
    unknown = _checks(make_rig(first_run=True, installed=(), memory_bytes=None))["memory"]
    assert (unknown["value"], unknown["status"]) == ("Couldn't check", "absent")


def test_the_microphone_row_says_when_windows_blocks_it_and_where_to_change_that(make_rig, monkeypatch) -> None:
    monkeypatch.setattr("skryb.ui.api_handlers.is_blocked_by_windows", lambda: True)
    rig = make_rig(first_run=True, installed=())

    row = _checks(rig)["microphone"]

    assert (row["value"], row["status"]) == ("2 found", "blocker")
    assert row["detail"].startswith("Windows is blocking the microphone for Skryb.")
    assert row["settings"] == "privacy-microphone"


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
    assert "Ctrl + Shift + M twice" in shortcut["detail"]


def test_choices_the_core_cannot_read_are_refused(make_rig) -> None:
    rig = make_rig(first_run=True, installed=())

    assert rig.call("POST", "/api/setup/check", {"bindings": "ctrl+m"})[0] == 400


@pytest.mark.parametrize(("hardware", "windows", "pick"), [
    (FakeHardwareDetector(), {"en"}, MEDIUM),
    (FakeHardwareDetector(), {"cs", "en"}, PARAKEET),
    (FakeHardwareDetector(OLDER_RADEON), {"en"}, PARAKEET),
    (FakeHardwareDetector(GEFORCE), {"en"}, PARAKEET),
    (FakeHardwareDetector(NO_GPU), {"en"}, SMALL),
])
def test_setup_marks_the_model_picked_for_this_pc_and_only_that_one(
    make_rig, tmp_path, monkeypatch, hardware: FakeHardwareDetector, windows: set[str], pick: str,
) -> None:
    monkeypatch.setattr("skryb.transcription.engine_factory.native_engine_dll", lambda cuda=False: tmp_path / "qasr.dll")
    monkeypatch.setattr("skryb.transcription.engine_factory.native_cpu_dll", lambda engine: tmp_path / f"{engine}_cpu_avx2.dll")
    monkeypatch.setattr("skryb.ui.api_handlers.windows_languages", lambda: windows)

    models = _models(make_rig(first_run=True, installed=(), models_dir=tmp_path, hardware=hardware))

    assert [name for name, model in models.items() if model["recommended"]] == [pick]


def test_beside_a_card_that_skrybs_own_engine_doesnt_know_a_cohere_model_can_be_picked_and_runs_on_the_processor(
    make_rig, tmp_path, monkeypatch,
) -> None:
    monkeypatch.setattr("skryb.transcription.engine_factory.native_cpu_dll", lambda engine: tmp_path / f"{engine}_cpu_avx2.dll")
    rig = make_rig(first_run=True, installed=(), models_dir=tmp_path, hardware=FakeHardwareDetector(OLDER_RADEON))

    runs_on = rig.call("GET", f"/api/engines?model={MEDIUM}")[1]["candidates"]

    assert _models(rig)[MEDIUM]["blocked"] is None
    assert [(engine["label"], engine["reason"]) for engine in runs_on] == [("Processor", "Best for your processor.")]


def test_a_model_no_engine_can_run_here_says_why_and_what_to_use_instead(tmp_path) -> None:
    fit = model_fit(ALL_MODELS[QWEN], SMALL, runs_here=False, models_dir=tmp_path, free_bytes=500 * GB)

    assert (fit.reason, fit.fix, fit.recommended) == ("This model won't run on your PC.", "Use Phonon 2.5 English instead.", False)


def test_a_model_that_is_packed_once_it_is_here_needs_the_room_for_that_too(tmp_path) -> None:
    def fits(free_bytes: int) -> bool:
        return not model_fit(ALL_MODELS[MEDIUM], MEDIUM, runs_here=True, models_dir=tmp_path, free_bytes=free_bytes).reason

    assert (fits(3_400_000_000), fits(3_420_000_000)) == (False, True)


def test_a_model_too_big_for_the_free_disk_says_so_with_the_numbers(make_rig, tmp_path) -> None:
    models = _models(make_rig(first_run=True, installed=(), models_dir=tmp_path, free_bytes=3_200_000_000))

    assert models[SMALL]["blocked"] is None
    assert models[PARAKEET]["recommended"] is False
    assert models[QWEN]["blocked"] == {
        "reason": f"You need 6.1 GB free for this, and there's 3.2 GB at {tmp_path}.",
        "fix": "Free up some space, or pick a smaller model.",
    }


class ConnectError(Exception):
    """Named as the HTTP client names its own failure to connect."""


def _no_internet(_name: str) -> None:
    try:
        raise socket.gaierror(11001, "getaddrinfo failed")
    except OSError as cause:
        raise ConnectError("[Errno 11001] getaddrinfo failed") from cause


def test_a_download_with_no_internet_says_so_in_plain_words_and_what_to_do(make_rig) -> None:
    rig = make_rig(first_run=True, installed=())
    rig.manager.download = _no_internet

    assert rig.call("POST", f"/api/models/{SMALL}/download") == (400, {
        "error": f"Skryb couldn't reach the internet to download '{SMALL}'. Check your connection and try again.",
        "detail": "[Errno 11001] getaddrinfo failed",
    })


def test_a_download_that_fails_for_another_reason_still_gives_that_reason(make_rig) -> None:
    rig = make_rig(first_run=True, installed=())

    def refused(_name: str) -> None:
        raise PermissionError(13, "Access is denied", "D:\\Skryb\\models")

    rig.manager.download = refused
    status, answer = rig.call("POST", f"/api/models/{SMALL}/download")

    assert status == 400
    assert answer["error"] == (
        f"Couldn't start downloading '{SMALL}'. Windows won't let Skryb use that file or folder. "
        "Close any program that has it open, or pick another folder."
    )


def test_the_settings_window_lists_models_without_setups_extras(rig) -> None:
    assert not {"recommended", "blocked"} & set(_models(rig)[PARAKEET])


class _Take:
    """A try-it step on a fake microphone and a fake model, as setup wires the real ones."""

    def __init__(self, wrote: str = "", seconds_to_write: float = 0.4) -> None:
        self.recorder = FakeAudioRecorder()
        self.engines: list[FakeTranscriptionEngine] = []
        self.asked: list[str] = []
        self.opened: list[str] = []
        self._wrote = wrote
        ticks = count()
        self.trial = DictationTrial(self._recorder_for, self._engine_for, clock=lambda: next(ticks) * seconds_to_write)

    def _recorder_for(self, device: str) -> FakeAudioRecorder:
        self.opened.append(device)
        return self.recorder

    def _engine_for(self, model: str) -> FakeTranscriptionEngine:
        engine = FakeTranscriptionEngine()
        engine.will_return(TranscriptionResult(self._wrote, "en", 1.0, 0.0))
        self.asked.append(model)
        self.engines.append(engine)
        return engine

    def hear(self, seconds: float, loudness: float) -> None:
        """The microphone delivers *seconds* of noise at *loudness* (its RMS), a block at a time."""
        samples = np.random.default_rng(7).normal(0.0, loudness, int(seconds * 16000)).astype(np.float32)
        for start in range(0, len(samples), 1024):
            self.recorder.captured_on_frame(samples[start:start + 1024])
        self.recorder.will_return(AudioSegment(samples, 16000))


VOICE, ROOM_HUM = 0.1, 0.003
SAID = "Zürich first, then São Paulo and 東京."


def _try(rig, **body) -> tuple[int, dict]:
    return rig.call("POST", "/api/setup/try", {"device": "", "on": False, "model": PARAKEET, **body})


def test_a_take_is_written_by_the_chosen_model_and_timed(make_rig) -> None:
    take = _Take(wrote=SAID, seconds_to_write=0.4)
    rig = make_rig(first_run=True, trial=take.trial)
    events = rig.events()

    assert _try(rig, device="Microphone (Maono PD300X)", on=True)[0] == 204
    take.hear(seconds=4.0, loudness=VOICE)
    assert 0.6 < events.until("meter")["level"] < 0.75
    status, heard = _try(rig)

    assert status == 200
    assert heard == {"text": SAID, "audio_seconds": 4.0, "transcribe_seconds": 0.4, "peak_level": heard["peak_level"], "problem": None}
    assert (take.opened, take.asked) == (["Microphone (Maono PD300X)"], [PARAKEET])
    assert rig.microphones.metered == ""
    events.close()


def test_a_microphone_that_heard_nothing_is_reported_without_loading_the_model(make_rig) -> None:
    take = _Take(wrote=SAID)
    rig = make_rig(first_run=True, trial=take.trial)

    _try(rig, on=True)
    take.hear(seconds=6.0, loudness=ROOM_HUM)
    heard = _try(rig)[1]

    assert (heard["problem"], heard["text"], heard["transcribe_seconds"]) == ("silent", None, None)
    assert heard["peak_level"] < 0.2
    assert take.asked == []


def test_sound_the_model_finds_no_words_in_is_not_called_a_microphone_fault(make_rig) -> None:
    take = _Take(wrote="  \n ")
    rig = make_rig(first_run=True, trial=take.trial)

    _try(rig, on=True)
    take.hear(seconds=3.0, loudness=VOICE)

    assert _try(rig)[1]["problem"] == "no_words"


def test_a_model_that_takes_longer_to_write_than_the_speech_lasted_is_too_slow(make_rig) -> None:
    take = _Take(wrote=SAID, seconds_to_write=9.5)
    rig = make_rig(first_run=True, trial=take.trial)

    _try(rig, on=True)
    take.hear(seconds=4.0, loudness=VOICE)
    heard = _try(rig)[1]

    assert (heard["problem"], heard["audio_seconds"], heard["transcribe_seconds"]) == ("slow", 4.0, 9.5)


@pytest.mark.parametrize("model", ["", SMALL, "no-such-model"])
def test_without_a_downloaded_model_only_the_microphone_is_judged(make_rig, model: str) -> None:
    take = _Take(wrote=SAID)
    rig = make_rig(first_run=True, trial=take.trial)

    _try(rig, on=True, model=model)
    take.hear(seconds=4.0, loudness=VOICE)
    heard = _try(rig, model=model)[1]

    assert (heard["problem"], heard["text"], heard["transcribe_seconds"]) == (None, None, None)
    assert take.asked == []


def test_a_microphone_that_will_not_open_fails_the_try_at_once_and_says_why(make_rig) -> None:
    take = _Take()
    take.recorder.will_fail_start(
        MicrophoneError("Windows is blocking the microphone for Skryb.", settings="privacy-microphone"),
    )
    rig = make_rig(first_run=True, trial=take.trial)

    assert _try(rig, on=True) == (
        400, {"error": "Windows is blocking the microphone for Skryb.", "settings": "privacy-microphone"},
    )
    assert take.recorder.dispose_called


def test_a_model_that_cannot_run_on_this_pc_is_named_with_what_to_do_next(make_rig) -> None:
    take = _Take(wrote=SAID)
    rig = make_rig(first_run=True, trial=take.trial)
    real_engine_for = take.trial._engine_for

    def out_of_memory(model: str) -> FakeTranscriptionEngine:
        engine = real_engine_for(model)
        engine.will_fail(RuntimeError("CUDA out of memory. Tried to allocate 2.30 GiB"))
        return engine

    take.trial._engine_for = out_of_memory
    _try(rig, on=True)
    take.hear(seconds=4.0, loudness=VOICE)
    status, answer = _try(rig)

    assert status == 500
    assert answer["error"] == "Parakeet Ultra didn't run on this PC. Pick another model on step 2 and try again."
    assert take.engines[0].dispose_called


def test_a_request_that_does_not_say_which_model_is_refused(make_rig) -> None:
    rig = make_rig(first_run=True, trial=_Take().trial)

    assert rig.call("POST", "/api/setup/try", {"device": "", "on": True})[0] == 400


def test_the_settings_window_has_no_try_it_step(rig) -> None:
    assert _try(rig, on=True)[0] == 404


def test_trying_again_keeps_the_model_loaded_and_another_choice_replaces_it() -> None:
    take = _Take(wrote=SAID)

    for model in (PARAKEET, PARAKEET, SMALL):
        take.trial.start("", lambda _level: None)
        take.hear(seconds=2.0, loudness=VOICE)
        assert take.trial.stop(model).text == SAID

    assert take.asked == [PARAKEET, SMALL]
    assert [engine.load_model_calls for engine in take.engines] == [1, 1]
    assert (take.engines[0].dispose_called, take.engines[1].dispose_called) == (True, False)
    take.trial.dispose()
    assert take.engines[1].dispose_called


def test_the_loudest_moment_of_a_ten_minute_take_is_what_counts() -> None:
    take = _Take(wrote="word " * 1500)
    levels: list[float] = []

    take.trial.start("", levels.append)
    take.hear(seconds=600.0, loudness=VOICE)
    measured = take.trial.stop(PARAKEET)

    assert len(levels) == 9375
    assert measured.peak_level == max(levels) and measured.audio_seconds == 600.0
    assert trial_problem(measured) is None


def test_leaving_setup_in_the_middle_of_a_take_lets_go_of_the_microphone() -> None:
    take = _Take()

    take.trial.start("", lambda _level: None)
    take.trial.abandon()

    assert (take.recorder.stop_calls, take.recorder.dispose_called) == (1, True)
    assert take.trial.stop(PARAKEET) == TrialTake(audio_seconds=0.0, peak_level=0.0)


@pytest.mark.parametrize(
    ("take", "problem"),
    [
        (TrialTake(4.0, 0.7, "Schedule the review for Thursday at ten.", 0.4), None),
        (TrialTake(4.0, 0.7, "Zürich, 東京 and São Paulo.", 4.0), None),
        (TrialTake(4.0, 0.05, "", 0.3), "silent"),
        (TrialTake(4.0, 0.7, "  \n ", 0.3), "no_words"),
        (TrialTake(4.0, 0.7, "It came back eventually.", 9.5), "slow"),
        (TrialTake(0.6, 0.7, "Okay.", 1.9), None),
        (TrialTake(0.6, 0.7, "Okay.", 2.1), "slow"),
        (TrialTake(3600.0, 0.9, "word " * 9000, 3599.0), None),
    ],
)
def test_a_try_is_judged_silent_then_wordless_then_slow(take: TrialTake, problem: str | None) -> None:
    assert trial_problem(take) == problem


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
