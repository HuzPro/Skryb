import os
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, call, patch

import numpy as np
import pytest

import skryb.bootstrap as bootstrap
from tests.fakes.config import FakeConfig
from tests.fakes.hardware import FakeHardwareDetector
from tests.fakes.licensing import AllowAllLicensePolicy
from tests.fakes.model_manager import FakeModelManager
from tests.fakes.transcription import FakeTranscriptionEngine
from tests.meetings.test_recorder import Rig as MeetingRig
from tests.settings.test_service import _build_service
from skryb.bootstrap import (
    _build_output,
    _build_streaming_engine_for,
    _load_engine_and_attach,
    _load_engine_with_fallback,
    _load_streaming_engine,
    _make_active_engine_provider,
    _build_edit_capture,
    _delivery_reporter,
    _device_of,
    _ignore_delivery,
    _key_observer,
    _warmup_safely,
    apply_settings,
    delete_libraries_nothing_needs,
)
from skryb.core.event_bus import SimpleEventBus
from skryb.core.events import (
    DeliveryFailedEvent,
    DictationBroughtBackEvent,
    EngineLoadFailedEvent,
    EngineLoadStartedEvent,
    SessionChange,
    SessionChangedEvent,
    StateChangedEvent,
)
from skryb.core.exceptions import (
    ConfigurationError,
    EngineDependencyMissingError,
    EngineWarmupError,
    GpuEngineError,
    LicenseNotAcceptedError,
    OutputError,
)
from skryb.core.json_config_adapter import JsonConfigAdapter
from skryb.core.paths import AppPaths
from skryb.core.release_update import UpdateStatus
from skryb.core.state_machine import AppState, AppStateMachine
from skryb.diagnostics.session import SessionDiagnostics
from skryb.history.entries import load_history
from skryb.hotkeys.actions import HotkeyActions
from skryb.edit_capture.delivery_recording_decorator import (
    DeliveryRecordingDecorator,
)
from skryb.output.app_aware_delivery import DeliveryFailure
from skryb.output.caps_lock_uppercase_decorator import (
    CapsLockUppercaseDecorator,
)
from skryb.output.caret_context import NO_CONTEXT, PASSWORD_BOX, CaretContext
from skryb.output.clipboard_adapter import ClipboardAdapter
from skryb.output.clipboard_preserving_decorator import (
    ClipboardPreservingDecorator,
)
from skryb.output.clipboard_write_error import ClipboardWriteError
from skryb.output.gui_thread_output_decorator import (
    GuiThreadOutputDecorator,
)
from skryb.output.dictation_trace import begin_trace, end_trace
from skryb.output.last_dictation import UndoOutcome
from skryb.output.output_mode import OutputMode
from skryb.output.paste_and_clipboard_adapter import PasteAndClipboardAdapter
from skryb.output.paste_memory import PasteMemory
from skryb.output.paste_method import PasteMethod
from skryb.output.receipt_paste import PasteReceipts
from skryb.output.text_filter_decorator import TextFilterDecorator
from skryb.output.text_pipeline import PipelineMode
from skryb.output.tk_gui_thread_dispatcher import TkGuiThreadDispatcher
from skryb.settings.settings_draft import ChangeSet
from skryb.transcription.engine_factory import build_engine_registry
from skryb.transcription.engine_install import make_engine_installer
from skryb.transcription.engine_types import HardwareProfile
from skryb.transcription.license_policy import LicensePolicy
from skryb.transcription.model_info import ALL_MODELS
from skryb.ui.api_server import ApiError

_HARDWARE = MagicMock()
_REGISTRY = MagicMock()
_ALLOW_ALL_LICENCES = AllowAllLicensePolicy()
_DIAGNOSTICS = MagicMock(spec=SessionDiagnostics)

_ROCM_DETECTOR = FakeHardwareDetector(
    HardwareProfile(
        kind="amd_rocm", device_name="AMD Radeon RX 9060 XT",
        gfx_arch="gfx1200",
    )
)


@pytest.fixture(autouse=True)
def fresh_paste_memory(monkeypatch):
    """Keep one test's paste out of the next, and off the real desktop."""
    monkeypatch.setattr(
        bootstrap, "_paste_memory", PasteMemory(lambda: 0, lambda: 0, 0),
    )



def _provider_config(
    model_size: str = "parakeet-ultra", engine: str = "auto",
) -> MagicMock:
    config = MagicMock()
    values = {
        "transcription.model_size": model_size,
        "transcription.engine": engine,
        "transcription.device": "auto",
    }
    config.get.side_effect = lambda key, default=None: values.get(key, default)
    return config


class TestActiveEngineProvider:
    """The provider the composite ModelManager polls must resolve the active
    engine for the configured model the same way the loader does, so the UI
    install state agrees with the loader. Every model now has a single
    compatible engine, so resolution is driven by the configured model.
    """

    def test_should_resolve_parakeet_model_to_nano_parakeet(self, tmp_path):
        provider = _make_active_engine_provider(
            _provider_config(model_size="parakeet-ultra"), _ROCM_DETECTOR,
            build_engine_registry(), tmp_path,
        )

        assert provider() == "nano_parakeet"


class TestLoadEngineWithFallback:
    @patch("skryb.bootstrap.create_engine_for_active_model")
    def test_should_return_engine_when_first_attempt_succeeds(self, mock_create):
        engine = MagicMock()
        mock_create.return_value = engine
        diagnostics = MagicMock(spec=SessionDiagnostics)

        result = _load_engine_with_fallback(
            MagicMock(), MagicMock(), _REGISTRY, _HARDWARE,
            _ALLOW_ALL_LICENCES, diagnostics,
        )

        assert result is engine
        engine.load_model.assert_called_once()
        diagnostics.engine_loaded.assert_called_once()

    @patch("skryb.bootstrap.create_engine_for_active_model")
    def test_should_retry_on_cpu_when_default_load_fails(self, mock_create):
        gpu_engine = MagicMock()
        gpu_engine.load_model.side_effect = RuntimeError("CUDA fail")
        cpu_engine = MagicMock()
        mock_create.side_effect = [gpu_engine, cpu_engine]
        config = MagicMock()
        paths = MagicMock()

        result = _load_engine_with_fallback(
            config, paths, _REGISTRY, _HARDWARE, _ALLOW_ALL_LICENCES,
            _DIAGNOSTICS,
        )

        assert result is cpu_engine
        first_call, second_call = mock_create.call_args_list
        assert first_call.kwargs.get("device_override") is None
        assert second_call.kwargs["device_override"] == "cpu"

    @patch("skryb.bootstrap.create_engine_for_active_model")
    def test_should_catch_os_error_from_missing_model_files(self, mock_create):
        broken_engine = MagicMock()
        broken_engine.load_model.side_effect = OSError("Can't load feature extractor")
        cpu_engine = MagicMock()
        mock_create.side_effect = [broken_engine, cpu_engine]

        result = _load_engine_with_fallback(
            MagicMock(), MagicMock(), _REGISTRY, _HARDWARE,
            _ALLOW_ALL_LICENCES, _DIAGNOSTICS,
        )

        assert result is cpu_engine

    @patch("skryb.bootstrap.create_engine_for_active_model")
    def test_should_propagate_error_when_cpu_fallback_also_fails(self, mock_create):
        gpu_engine = MagicMock()
        gpu_engine.load_model.side_effect = RuntimeError("fail")
        cpu_engine = MagicMock()
        cpu_engine.load_model.side_effect = RuntimeError("fail")
        mock_create.side_effect = [gpu_engine, cpu_engine]
        diagnostics = MagicMock(spec=SessionDiagnostics)

        with pytest.raises(RuntimeError):
            _load_engine_with_fallback(
                MagicMock(), MagicMock(), _REGISTRY, _HARDWARE,
                _ALLOW_ALL_LICENCES, diagnostics,
            )
        diagnostics.engine_load_failed.assert_called_once()

    @patch("skryb.bootstrap.create_engine_for_active_model")
    def test_should_warm_engine_up_after_successful_load(self, mock_create):
        # Warmup runs one inference pass right after ``load_model`` so
        # ROCm/CUDA kernels are compiled before the user's first hotkey
        # press - without it, the first transcription pays a one-off
        # multi-second penalty even after the model is fully resident
        # in VRAM.
        engine = MagicMock()
        mock_create.return_value = engine

        _load_engine_with_fallback(
            MagicMock(), MagicMock(), _REGISTRY, _HARDWARE,
            _ALLOW_ALL_LICENCES, _DIAGNOSTICS,
        )

        engine.load_model.assert_called_once()
        engine.warmup.assert_called_once()
        assert (
            engine.method_calls.index(call.warmup())
            > engine.method_calls.index(call.load_model())
        ), "warmup must follow load_model, never precede it"

    @patch("skryb.bootstrap.create_engine_for_active_model")
    def test_should_swallow_warmup_failures_without_dropping_engine(
        self, mock_create,
    ):
        # Warmup is a latency optimisation - if it fails (e.g. a backend
        # quirk on silent audio), the engine is still usable and the
        # first real transcription just pays the cold-start penalty.
        # The app must continue, not flip to CPU fallback or crash.
        engine = MagicMock()
        engine.warmup.side_effect = RuntimeError("warmup crash")
        mock_create.return_value = engine

        result = _load_engine_with_fallback(
            MagicMock(), MagicMock(), _REGISTRY, _HARDWARE,
            _ALLOW_ALL_LICENCES, _DIAGNOSTICS,
        )

        assert result is engine
        engine.load_model.assert_called_once()
        engine.warmup.assert_called_once()

    @patch("skryb.bootstrap.create_engine_for_active_model")
    def test_should_warm_cpu_fallback_engine_too(self, mock_create):
        gpu_engine = MagicMock()
        gpu_engine.load_model.side_effect = RuntimeError("GPU OOM")
        cpu_engine = MagicMock()
        mock_create.side_effect = [gpu_engine, cpu_engine]

        result = _load_engine_with_fallback(
            MagicMock(), MagicMock(), _REGISTRY, _HARDWARE,
            _ALLOW_ALL_LICENCES, _DIAGNOSTICS,
        )

        assert result is cpu_engine
        cpu_engine.load_model.assert_called_once()
        cpu_engine.warmup.assert_called_once()

    @patch("skryb.bootstrap.create_engine_for_active_model")
    def test_should_never_silently_switch_engines_on_fallback(self, mock_create):
        """CPU fallback must reuse the same engine_id, only changing device.

        Cross-engine fallback would download different model files and
        re-introduce the surprise-re-download bug `feedback_single_engine`
        was created to prevent.
        """
        gpu_engine = MagicMock()
        gpu_engine.load_model.side_effect = RuntimeError("fail")
        cpu_engine = MagicMock()
        mock_create.side_effect = [gpu_engine, cpu_engine]
        config = MagicMock()
        paths = MagicMock()

        _load_engine_with_fallback(
            config, paths, _REGISTRY, _HARDWARE, _ALLOW_ALL_LICENCES,
            _DIAGNOSTICS,
        )

        # Both calls go through the SAME factory function, which routes
        # to the SAME engine_id from config - only device_override differs.
        first_call, second_call = mock_create.call_args_list
        assert first_call.args == (config, paths, _REGISTRY, _HARDWARE)
        assert second_call.args == (config, paths, _REGISTRY, _HARDWARE)
        assert second_call.kwargs["device_override"] == "cpu"
        assert first_call.kwargs["license_policy"] is (
            second_call.kwargs["license_policy"]
        )


class TestTheWayDownFromAFailedEngine:
    """Native engine, then PyTorch on the same card, then the processor, and the engine says where it ended up and why."""

    _SELF_CHECK = GpuEngineError("Parakeet didn't start on your graphics card. GPU self-check failed: gemm 600x64x64 off by 0.31")

    @pytest.fixture(autouse=True)
    def _there_is_no_pytorch_to_download(self, monkeypatch):
        """Else it depends on the Python the tests run on what is offered."""
        monkeypatch.setattr("skryb.transcription.pytorch_files.FOR_THIS_PYTHON", False)

    @staticmethod
    def _engine(device: str, failing_with: Exception | None = None) -> FakeTranscriptionEngine:
        engine = FakeTranscriptionEngine()
        engine.encoder_device = device
        engine.load_model = MagicMock(side_effect=failing_with)
        return engine

    @staticmethod
    def _load(monkeypatch, engines, *, pytorch_for_the_card: bool, hardware=_ROCM_DETECTOR, settings=None):
        create, diagnostics = MagicMock(side_effect=engines), MagicMock(spec=SessionDiagnostics)
        monkeypatch.setattr(bootstrap, "create_engine_for_active_model", create)
        by_pytorch = _ROCM_DETECTOR.peek() if pytorch_for_the_card else HardwareProfile("cpu", "CPU", None)
        monkeypatch.setattr(bootstrap, "TorchHardwareDetector", lambda: FakeHardwareDetector(by_pytorch))
        monkeypatch.setattr(bootstrap, "resolve_device", lambda *_args: "auto")
        monkeypatch.setattr(bootstrap, "selectable_engine_ids", lambda *_args: ())
        loaded = _load_engine_with_fallback(
            FakeConfig(settings), MagicMock(), build_engine_registry(), hardware, _ALLOW_ALL_LICENCES, diagnostics,
        )
        tried = [call.kwargs.get("device_override") for call in create.call_args_list]
        return loaded, tried, diagnostics.engine_loaded.call_args.args[1]

    def test_pytorch_takes_over_on_the_same_card_when_it_has_code_for_it(self, monkeypatch):
        native, pytorch = self._engine("GPU", self._SELF_CHECK), self._engine("GPU")

        loaded, tried, device = self._load(monkeypatch, [native, pytorch], pytorch_for_the_card=True)

        assert loaded is pytorch
        assert (tried, device) == ([None, "cuda"], "cuda")
        assert loaded.fell_back == (
            "Skryb switched to a slower way of using your graphics card. "
            "What went wrong is in Skryb's logs. You can open them in Settings."
        )

    def test_the_processor_is_next_when_pytorch_cannot_use_the_card_either(self, monkeypatch):
        engines = [
            self._engine("GPU", self._SELF_CHECK),
            self._engine("GPU", AssertionError("Torch not compiled with CUDA enabled")),
            self._engine("CPU"),
        ]

        loaded, tried, device = self._load(
            monkeypatch, engines, pytorch_for_the_card=True, settings={"transcription.model_size": "qwen3-asr-1.7b"},
        )

        assert loaded is engines[2]
        assert (tried, device) == ([None, "cuda", "cpu"], "cpu")
        assert loaded.fell_back.startswith(
            "Your processor took over. Phonon 2.5 English is much faster there. What went wrong is in Skryb's logs.",
        )

    @pytest.mark.parametrize("settings", [
        {"transcription.model_size": "phonon-2.5-english"},
        {"transcription.model_size": "cohere-transcribe-2.0-nano"},  # as fast there
        {"transcription.model_size": "cohere-transcribe-2.0", "transcription.language": "ja"},
        {"transcription.model_size": "qwen3-asr-1.7b", "transcription.language": "hi"},
    ])
    def test_the_small_model_is_not_named_to_someone_it_wouldnt_help(self, monkeypatch, settings):
        engines = [self._engine("GPU", self._SELF_CHECK), self._engine("CPU")]

        loaded, _tried, _device = self._load(monkeypatch, engines, pytorch_for_the_card=False, settings=settings)

        assert loaded.fell_back.startswith("Your processor took over. Dictation is slower there. What went wrong is")

    @pytest.mark.parametrize(("failure", "pytorch"), [
        (_SELF_CHECK, False),
        (RuntimeError("CUDA out of memory"), True),  # PyTorch itself failed there
        (OSError("exception: access violation reading 0x0000000000000010"), True),  # the driver is in no state to try again
    ])
    def test_the_card_is_not_tried_again_where_only_the_processor_can_help(self, monkeypatch, failure, pytorch):
        engines = [self._engine("GPU", failure), self._engine("CPU")]

        loaded, tried, device = self._load(monkeypatch, engines, pytorch_for_the_card=pytorch)

        assert loaded is engines[1]
        assert (tried, device) == ([None, "cpu"], "cpu")

    @pytest.mark.parametrize("card", [_ROCM_DETECTOR.peek(), HardwareProfile("nvidia_cuda", "NVIDIA GeForce RTX 4070", "sm_89")])
    @pytest.mark.parametrize(("model", "advice"), [
        ("cohere-transcribe-2.0", "Phonon 2.5 English is much faster there."), ("cohere-transcribe-2.0-nano", "Dictation is slower there."),
    ])
    def test_the_processor_takes_over_a_cohere_model_where_the_card_fails_its_self_check(self, monkeypatch, tmp_path, card, model, advice):
        """All of it but the card and the processor is as in the app, from the engine's own words to the notice."""
        info, on_the_processor, library = ALL_MODELS[model], self._engine("CPU"), MagicMock()
        download = tmp_path / f"models--{info.repo_id.replace('/', '--')}"
        (download / "snapshots" / info.revision).mkdir(parents=True)
        (download / "refs").mkdir()
        (download / "refs" / "main").write_text(info.revision)

        def fails_its_self_check(_file, error, _size):
            error.value = b"GPU self-check failed: attention 160 off by 0.4"

        library.ct_open.side_effect = fails_its_self_check
        monkeypatch.setattr("skryb.transcription.native_cohere_adapter._open_library", lambda _dll: library)
        monkeypatch.setattr("skryb.transcription.cohere_adapter.pack", lambda _snapshot, out, bits: out.tensor("vocab", np.zeros(1, np.uint8)))
        monkeypatch.setattr("skryb.transcription.engine_factory.native_engine_dll", lambda cuda=False: tmp_path / "qasr.dll")
        monkeypatch.setattr("skryb.transcription.engine_factory.native_cpu_dll", lambda _name: tmp_path / "ct_cpu_avx2.dll")
        monkeypatch.setattr("skryb.transcription.engine_factory._build_cpu_cohere_engine", lambda _spec: on_the_processor)

        loaded = _load_engine_with_fallback(
            FakeConfig({"transcription.model_size": model}), SimpleNamespace(models_dir=tmp_path), build_engine_registry(),
            FakeHardwareDetector(card), _ALLOW_ALL_LICENCES, _DIAGNOSTICS,
        )

        assert (library.ct_open.call_count, loaded) == (1, on_the_processor)
        assert _device_of(loaded) == (
            "CPU", f"Your processor took over. {advice} What went wrong is in Skryb's logs. You can open them in Settings.",
        )

    def test_a_model_that_pytorch_only_runs_on_the_processor_goes_there_at_once_and_pytorch_is_not_kept_for_it(self, monkeypatch):
        config = FakeConfig({"transcription.model_size": "phonon-2.5-english"})
        monkeypatch.setattr(sys.modules[__name__], "FakeConfig", lambda _settings: config)

        _loaded, tried, device = self._load(
            monkeypatch, [self._engine("GPU", self._SELF_CHECK), self._engine("CPU")], pytorch_for_the_card=True,
        )

        assert (tried, device) == ([None, "cpu"], "cpu")
        assert config.get("hardware.needs_pytorch") is None

    def test_an_engine_that_loads_but_cannot_dictate_on_the_card_makes_room_for_the_next_one(self, monkeypatch):
        native, pytorch, card = FakeTranscriptionEngine(), self._engine("GPU"), MagicMock()
        native.will_fail(GpuEngineError("Parakeet stopped with an error. hipMalloc(&p, bytes): out of memory"))
        card.peek.return_value = _ROCM_DETECTOR.peek()

        loaded, tried, _device = self._load(monkeypatch, [native, pytorch], pytorch_for_the_card=True, hardware=card)

        assert (loaded, tried) == (pytorch, [None, "cuda"])
        assert loaded.fell_back == (
            "Skryb switched to a slower way of using your graphics card. There isn't enough graphics memory. "
            "Close a game or another program that uses it, then try again."
        )
        assert native.dispose_called

    @pytest.mark.parametrize(("failure", "again"), [
        (_SELF_CHECK, True),
        (GpuEngineError("Parakeet stopped with an error. hipMalloc(&p, bytes): out of memory"), False),  # a game's
    ])
    def test_the_next_start_tries_out_a_card_that_failed_but_not_one_that_was_only_full(self, monkeypatch, failure, again):
        card = MagicMock()
        card.peek.return_value = _ROCM_DETECTOR.peek()

        self._load(monkeypatch, [self._engine("GPU", failure), self._engine("CPU")], pytorch_for_the_card=False, hardware=card)

        assert card.forget_trial.call_count == again

    _TAKEN_OVER = "Your processor took over. The Model page has a slower way to use your graphics card, as a download. "

    @pytest.mark.parametrize(("settings", "card", "failure", "offered"), [
        ({}, _ROCM_DETECTOR.peek(), _SELF_CHECK, True),
        ({"transcription.model_size": "qwen3-asr-1.7b"}, HardwareProfile("nvidia_cuda", "NVIDIA GeForce RTX 4060", "sm_89"), _SELF_CHECK, True),
        ({"transcription.model_size": "jais-asr"}, _ROCM_DETECTOR.peek(), _SELF_CHECK, False),  # PyTorch doesn't run that model
        ({"transcription.model_size": "phonon-2.5-english"}, HardwareProfile("nvidia_cuda", "NVIDIA GeForce RTX 4060", "sm_89"), _SELF_CHECK, False),
        ({"transcription.model_size": "cohere-transcribe-2.0"}, HardwareProfile("nvidia_cuda", "NVIDIA GeForce RTX 4060", "sm_89"), _SELF_CHECK, False),
        ({}, HardwareProfile("amd_rocm", "AMD Radeon RX 6600", "gfx1032"), _SELF_CHECK, False),  # nor anything on that card
        ({}, _ROCM_DETECTOR.peek(), GpuEngineError("Parakeet stopped with an error. hipMalloc(&p, bytes): out of memory"), False),  # a game's
        ({}, _ROCM_DETECTOR.peek(), OSError("model.safetensors is damaged"), False),
    ])
    def test_a_download_of_pytorch_is_offered_only_where_it_could_use_the_card_that_failed(self, monkeypatch, settings, card, failure, offered):
        monkeypatch.setattr("skryb.transcription.pytorch_files.FOR_THIS_PYTHON", True)
        for module in ("skryb.bootstrap", "skryb.transcription.pytorch_files"):
            monkeypatch.setattr(f"{module}.pytorch_runs_on", lambda _hardware: False)  # there is none yet

        loaded, _tried, device = self._load(
            monkeypatch, [self._engine("GPU", failure), self._engine("CPU")], pytorch_for_the_card=False,
            hardware=FakeHardwareDetector(card), settings=settings,
        )

        assert device == "cpu"
        assert (loaded.pytorch_could_help, loaded.fell_back.startswith(self._TAKEN_OVER)) == (offered, offered)

    def test_the_offer_is_over_once_pytorch_is_here(self, monkeypatch, tmp_path):
        monkeypatch.setattr("skryb.transcription.pytorch_files.FOR_THIS_PYTHON", True)
        monkeypatch.setattr("skryb.transcription.pytorch_files.pytorch_runs_on", lambda _hardware: False)
        engine, card = FakeTranscriptionEngine(), _ROCM_DETECTOR.peek()
        assert bootstrap._pytorch_for_the_card(engine, tmp_path, card) is None
        engine.pytorch_could_help = True
        assert bootstrap._pytorch_for_the_card(engine, tmp_path, card).total_bytes > 1_900_000_000

        (tmp_path / "pytorch" / "amd_rocm" / "torch").mkdir(parents=True)
        (tmp_path / "pytorch" / "amd_rocm" / "torch" / "__init__.py").touch()

        assert bootstrap._pytorch_for_the_card(engine, tmp_path, card) is None

    def test_skryb_remembers_that_this_card_needs_pytorch_until_its_own_engine_runs_there_again(self, monkeypatch):
        config = FakeConfig()
        monkeypatch.setattr(sys.modules[__name__], "FakeConfig", lambda _settings: config)
        failing = [self._engine("GPU", self._SELF_CHECK), self._engine("GPU")]

        self._load(monkeypatch, failing, pytorch_for_the_card=True)
        assert config.get("hardware.needs_pytorch") is True
        saved = config.save_count

        self._load(monkeypatch, [self._engine("GPU", self._SELF_CHECK), self._engine("CPU")], pytorch_for_the_card=False)
        assert config.get("hardware.needs_pytorch") is True  # it didn't help this once

        self._load(monkeypatch, [self._engine("GPU")], pytorch_for_the_card=True)
        assert config.get("hardware.needs_pytorch") is False
        assert (saved, config.save_count) == (1, 2)

    def test_an_engine_that_loads_at_the_first_try_has_nothing_to_explain(self, monkeypatch):
        loaded, tried, _device = self._load(monkeypatch, [self._engine("GPU")], pytorch_for_the_card=True)

        assert tried == [None]
        assert _device_of(loaded) == ("GPU", None)

    def test_a_card_that_failed_its_trial_is_named_beside_the_device_that_runs_instead(self, monkeypatch):
        crashed = HardwareProfile("cpu", "CPU", None, problem="Skryb isn't using your AMD Radeon RX 6800 XT. Update the driver.")

        loaded, tried, _device = self._load(
            monkeypatch, [self._engine("CPU")], pytorch_for_the_card=True, hardware=FakeHardwareDetector(crashed),
            settings={"transcription.model_size": "cohere-transcribe-2.0"},
        )

        assert tried == [None]
        assert _device_of(loaded) == (
            "CPU",
            "Skryb isn't using your AMD Radeon RX 6800 XT. Update the driver. "
            "Until then your processor does the work. Phonon 2.5 English is much faster there.",
        )


class TestLoadEngineAndAttach:
    """The background-load worker swaps the placeholder for the real
    engine and transitions ``LOADING → IDLE`` on success. On failure it
    publishes the failure and recovers to ``IDLE`` (via ``ERROR``) so the
    app stays swappable rather than locking up. Tests run the worker on
    the calling thread - bootstrap spawns the thread separately."""

    @patch("skryb.bootstrap.create_engine_for_active_model")
    def test_should_attach_loaded_engine_to_use_case(self, mock_create):
        bus = SimpleEventBus()
        state_machine = AppStateMachine(bus, initial_state=AppState.LOADING)
        loaded_engine = MagicMock()
        mock_create.return_value = loaded_engine
        use_case = MagicMock()

        _load_engine_and_attach(
            MagicMock(), MagicMock(), _REGISTRY, _HARDWARE,
            _ALLOW_ALL_LICENCES, _DIAGNOSTICS,
            use_case=use_case,
            state_machine=state_machine,
            event_bus=bus,
        )

        use_case.set_engine.assert_called_once_with(loaded_engine)

    @patch("skryb.bootstrap.create_engine_for_active_model")
    def test_should_transition_to_idle_on_successful_load(self, mock_create):
        bus = SimpleEventBus()
        state_machine = AppStateMachine(bus, initial_state=AppState.LOADING)
        mock_create.return_value = MagicMock()

        _load_engine_and_attach(
            MagicMock(), MagicMock(), _REGISTRY, _HARDWARE,
            _ALLOW_ALL_LICENCES, _DIAGNOSTICS,
            use_case=MagicMock(),
            state_machine=state_machine,
            event_bus=bus,
        )

        assert state_machine.state == AppState.IDLE

    @patch("skryb.bootstrap.create_engine_for_active_model")
    def test_should_recover_to_idle_after_load_failure(self, mock_create):
        # A failed initial load must not strand the app in ERROR: the swap
        # guard only permits IDLE/LOADING, so ERROR would reject every later
        # swap. The worker passes through ERROR (for the tray) then settles
        # on IDLE so the user can pick another model without restarting.
        bus = SimpleEventBus()
        state_machine = AppStateMachine(bus, initial_state=AppState.LOADING)
        visited: list[str] = []
        bus.subscribe(StateChangedEvent, lambda e: visited.append(e.new_state))
        broken = MagicMock()
        broken.load_model.side_effect = RuntimeError("VRAM exhausted")
        mock_create.side_effect = [broken, broken]
        use_case = MagicMock()

        _load_engine_and_attach(
            MagicMock(), MagicMock(), _REGISTRY, _HARDWARE,
            _ALLOW_ALL_LICENCES, _DIAGNOSTICS,
            use_case=use_case,
            state_machine=state_machine,
            event_bus=bus,
        )

        assert state_machine.state == AppState.IDLE
        assert visited == [AppState.ERROR.value, AppState.IDLE.value]
        use_case.set_engine.assert_not_called()

    @patch("skryb.bootstrap.create_engine_for_active_model")
    def test_should_not_propagate_load_exception(self, mock_create):
        # Exceptions raised on the background thread would otherwise
        # vanish into thread-default handling; the worker swallows the
        # exception after transitioning the state machine to ERROR so
        # the app's diagnostics (state subscriber + logger) own the
        # failure surface.
        bus = SimpleEventBus()
        state_machine = AppStateMachine(bus, initial_state=AppState.LOADING)
        broken = MagicMock()
        broken.load_model.side_effect = RuntimeError("boom")
        mock_create.side_effect = [broken, broken]

        _load_engine_and_attach(
            MagicMock(), MagicMock(), _REGISTRY, _HARDWARE,
            _ALLOW_ALL_LICENCES, _DIAGNOSTICS,
            use_case=MagicMock(),
            state_machine=state_machine,
            event_bus=bus,
        )


class TestAStartupLoadThatEndsDuringARecording:
    """The recording began before the model was there, and goes on whatever becomes of the model."""

    def _load(self, engine: MagicMock) -> tuple[AppStateMachine, MagicMock, list[str]]:
        bus = SimpleEventBus()
        state_machine = AppStateMachine(bus, initial_state=AppState.LOADING)
        state_machine.transition_to(AppState.RECORDING)
        use_case, failures = MagicMock(), []
        bus.subscribe(EngineLoadFailedEvent, lambda event: failures.append(event.error))
        with patch("skryb.bootstrap.create_engine_for_active_model", return_value=engine):
            _load_engine_and_attach(
                MagicMock(), MagicMock(), _REGISTRY, _HARDWARE, _ALLOW_ALL_LICENCES, _DIAGNOSTICS,
                use_case=use_case, state_machine=state_machine, event_bus=bus,
            )
        return state_machine, use_case, failures

    def test_the_engine_is_installed_for_it(self):
        engine = MagicMock()

        state_machine, use_case, failures = self._load(engine)

        use_case.set_engine.assert_called_once_with(engine)
        engine.dispose.assert_not_called()
        assert (state_machine.state, state_machine.is_loading(), failures) == (AppState.RECORDING, False, [])

    def test_a_failure_is_reported_at_once(self):
        engine = MagicMock()
        engine.load_model.side_effect = PermissionError(13, "Permission denied")

        state_machine, use_case, failures = self._load(engine)

        use_case.set_engine.assert_not_called()
        assert (state_machine.state, state_machine.is_loading()) == (AppState.RECORDING, False)
        [reason] = failures
        assert reason.startswith("Windows won't let Skryb use that file or folder. ")


class TestASettingsSwapDuringTheStartupLoad:
    """The NPU engine's first startup load takes minutes. An engine picked
    in settings meanwhile must go live at once, and the startup engine
    must not replace it when it finally finishes."""

    def test_the_swapped_in_engine_ends_loading_so_a_queued_shortcut_fires_on_it(self):
        bus = SimpleEventBus()
        state_machine = AppStateMachine(bus, initial_state=AppState.LOADING)
        cpu_engine, use_case = MagicMock(), MagicMock()

        bootstrap._ending_startup_load(
            make_engine_installer(cpu_engine, lambda uc, engine: uc.set_engine(engine)),
            state_machine,
        )(use_case)

        use_case.set_engine.assert_called_once_with(cpu_engine)
        assert state_machine.state == AppState.IDLE

    def test_a_swap_after_startup_leaves_the_state_alone(self):
        bus = SimpleEventBus()
        state_machine = AppStateMachine(bus, initial_state=AppState.IDLE)
        visited: list[str] = []
        bus.subscribe(StateChangedEvent, lambda e: visited.append(e.new_state))

        bootstrap._ending_startup_load(
            make_engine_installer(MagicMock(), lambda uc, engine: uc.set_engine(engine)),
            state_machine,
        )(MagicMock())

        assert visited == []

    @patch("skryb.bootstrap.create_engine_for_active_model")
    def test_the_startup_engine_is_disposed_unused_when_a_swap_finished_first(self, mock_create):
        bus = SimpleEventBus()
        state_machine = AppStateMachine(bus, initial_state=AppState.IDLE)
        npu_engine, use_case = MagicMock(), MagicMock()
        mock_create.return_value = npu_engine

        _load_engine_and_attach(
            MagicMock(), MagicMock(), _REGISTRY, _HARDWARE,
            _ALLOW_ALL_LICENCES, _DIAGNOSTICS,
            use_case=use_case,
            state_machine=state_machine,
            event_bus=bus,
        )

        use_case.set_engine.assert_not_called()
        npu_engine.dispose.assert_called_once_with()
        assert state_machine.state == AppState.IDLE

    @patch("skryb.bootstrap.create_engine_for_active_model")
    def test_a_startup_load_that_fails_after_a_swap_replaced_it_shows_no_error(self, mock_create):
        bus = SimpleEventBus()
        state_machine = AppStateMachine(bus, initial_state=AppState.RECORDING)
        broken = MagicMock()
        broken.load_model.side_effect = OSError(5, "Access is denied")
        mock_create.side_effect = [broken, broken]
        failures: list[EngineLoadFailedEvent] = []
        bus.subscribe(EngineLoadFailedEvent, failures.append)

        _load_engine_and_attach(
            MagicMock(), MagicMock(), _REGISTRY, _HARDWARE,
            _ALLOW_ALL_LICENCES, _DIAGNOSTICS,
            use_case=MagicMock(),
            state_machine=state_machine,
            event_bus=bus,
        )

        assert failures == []
        assert state_machine.state == AppState.RECORDING


class TestLoadEngineAndAttachFailureSurface:
    """When the background engine load fails, the worker must publish
    :class:`EngineLoadFailedEvent` carrying the active model name and
    the underlying error message so the tray can show an actionable
    notification balloon instead of just flipping the icon to ERROR.
    """

    @patch("skryb.bootstrap.create_engine_for_active_model")
    def test_should_publish_engine_load_failed_event_when_dependency_missing(
        self, mock_create,
    ):
        bus = SimpleEventBus()
        state_machine = AppStateMachine(bus, initial_state=AppState.LOADING)
        config = MagicMock()
        config.get.return_value = "parakeet-ultra"
        broken = MagicMock()
        broken.load_model.side_effect = EngineDependencyMissingError(
            "nano-parakeet not installed: pip install nano-parakeet"
        )
        # ``_load_engine_with_fallback`` only catches RuntimeError/OSError
        # for CPU fallback; EngineDependencyMissingError propagates
        # straight through and is observed once by mock_create.
        mock_create.side_effect = [broken, broken]
        received: list[EngineLoadFailedEvent] = []
        bus.subscribe(EngineLoadFailedEvent, received.append)

        _load_engine_and_attach(
            config, MagicMock(), _REGISTRY, _HARDWARE,
            _ALLOW_ALL_LICENCES, _DIAGNOSTICS,
            use_case=MagicMock(),
            state_machine=state_machine,
            event_bus=bus,
        )

        assert len(received) == 1
        assert received[0].error == "Part of Skryb is missing. Install Skryb again to get it back."
        assert received[0].model_name == "parakeet-ultra"

    @patch("skryb.bootstrap.create_engine_for_active_model")
    def test_should_publish_event_before_entering_error_then_recover(
        self, mock_create,
    ):
        # The failure event must reach the tray before the icon flips, and
        # the machine must end IDLE having passed through ERROR.
        bus = SimpleEventBus()
        state_machine = AppStateMachine(bus, initial_state=AppState.LOADING)
        config = MagicMock()
        config.get.return_value = "parakeet-ultra"
        broken = MagicMock()
        broken.load_model.side_effect = RuntimeError("VRAM exhausted")
        mock_create.side_effect = [broken, broken]
        timeline: list[str] = []
        bus.subscribe(
            EngineLoadFailedEvent, lambda e: timeline.append("failed"),
        )
        bus.subscribe(
            StateChangedEvent, lambda e: timeline.append(e.new_state),
        )

        _load_engine_and_attach(
            config, MagicMock(), _REGISTRY, _HARDWARE,
            _ALLOW_ALL_LICENCES, _DIAGNOSTICS,
            use_case=MagicMock(),
            state_machine=state_machine,
            event_bus=bus,
        )

        assert timeline == [
            "failed", AppState.ERROR.value, AppState.IDLE.value,
        ]
        assert state_machine.state == AppState.IDLE

    @patch("skryb.bootstrap.create_engine_for_active_model")
    def test_should_not_publish_event_on_successful_load(self, mock_create):
        bus = SimpleEventBus()
        state_machine = AppStateMachine(bus, initial_state=AppState.LOADING)
        mock_create.return_value = MagicMock()
        received: list[EngineLoadFailedEvent] = []
        bus.subscribe(EngineLoadFailedEvent, received.append)

        _load_engine_and_attach(
            MagicMock(), MagicMock(), _REGISTRY, _HARDWARE,
            _ALLOW_ALL_LICENCES, _DIAGNOSTICS,
            use_case=MagicMock(),
            state_machine=state_machine,
            event_bus=bus,
        )

        assert received == []


class TestLicenceGateAtStartupLoad:
    """Startup loads weights, so it is a gated path. The batch loader
    inherits the check from ``create_engine_for_active_model``; the
    streaming loader bypasses that factory entirely and asserts for
    itself, so both are exercised here.
    """

    _GATED = "gated-example"

    @pytest.fixture(autouse=True)
    def _a_gated_model(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from dataclasses import replace

        from skryb.transcription import license_policy
        from skryb.transcription.model_info import ALL_MODELS

        monkeypatch.setitem(ALL_MODELS, self._GATED, replace(ALL_MODELS["parakeet-ultra"], name=self._GATED, label="Gated Example", license_id="example-nc"))
        monkeypatch.setattr(license_policy, "_license_bytes", lambda _license_id: b"Example licence")

    def _gated_config(self) -> FakeConfig:
        return FakeConfig({"transcription.model_size": self._GATED})

    def test_streaming_load_should_refuse_before_building_an_engine(
        self, tmp_path: Path,
    ) -> None:
        paths = SimpleNamespace(models_dir=tmp_path)

        with pytest.raises(LicenseNotAcceptedError, match="Gated Example"):
            _load_streaming_engine(
                self._gated_config(), paths, _HARDWARE,
                LicensePolicy(FakeConfig()), _DIAGNOSTICS,
            )

    def test_streaming_load_should_leave_an_ungated_model_alone(
        self, tmp_path: Path, monkeypatch,
    ) -> None:
        engine = MagicMock()
        monkeypatch.setattr(
            bootstrap, "_build_streaming_engine_for",
            lambda model_info, paths: engine,
        )
        monkeypatch.setattr(bootstrap, "can_run_pytorch", lambda _hardware: True)
        monkeypatch.setattr(bootstrap, "pytorch_runs_on", lambda _hardware: True)
        config = FakeConfig(
            {"transcription.model_size": "nemotron-speech-streaming-en-0.6b"},
        )
        diagnostics = MagicMock(spec=SessionDiagnostics)

        loaded = _load_streaming_engine(
            config, SimpleNamespace(models_dir=tmp_path), _ROCM_DETECTOR,
            LicensePolicy(FakeConfig()), diagnostics,
        )

        assert loaded is engine
        diagnostics.engine_loaded.assert_called_once()

    def test_batch_load_should_publish_the_licence_failure_and_recover(
        self, tmp_path: Path,
    ) -> None:
        bus = SimpleEventBus()
        state_machine = AppStateMachine(bus, initial_state=AppState.LOADING)
        received: list[EngineLoadFailedEvent] = []
        bus.subscribe(EngineLoadFailedEvent, received.append)
        use_case = MagicMock()

        _load_engine_and_attach(
            self._gated_config(),
            SimpleNamespace(models_dir=tmp_path),
            build_engine_registry(),
            _ROCM_DETECTOR,
            LicensePolicy(FakeConfig()),
            _DIAGNOSTICS,
            use_case=use_case,
            state_machine=state_machine,
            event_bus=bus,
        )

        assert len(received) == 1
        assert "You need to accept the licence for Gated Example" in received[0].error
        assert state_machine.state == AppState.IDLE
        use_case.set_engine.assert_not_called()


class TestWarmupSafelyErrorClassification:
    """``_warmup_safely`` distinguishes between transient warmup quirks
    (e.g. ``RuntimeError`` from a backend's first-pass kernel compile on
    silent audio) and unrecoverable errors that imply the engine itself
    will never transcribe (missing backend, missing model file, dead
    device). The transient case is swallowed so the first real
    transcription pays the cold-start cost; the unrecoverable case is
    re-raised as :class:`EngineWarmupError` so the bootstrap surface
    can publish ``EngineLoadFailedEvent`` instead of leaving a half-
    broken engine attached.
    """

    def test_should_swallow_runtime_error_as_transient(self):
        engine = MagicMock()
        engine.warmup.side_effect = RuntimeError("backend kernel glitch")

        _warmup_safely(engine)

    def test_should_reraise_engine_dependency_missing_during_warmup(self):
        engine = MagicMock()
        engine.warmup.side_effect = EngineDependencyMissingError(
            "nano-parakeet not installed: pip install nano-parakeet"
        )

        with pytest.raises(EngineWarmupError, match="Part of Skryb is missing"):
            _warmup_safely(engine)

    def test_should_reraise_import_error_during_warmup(self):
        engine = MagicMock()
        engine.warmup.side_effect = ImportError("CUDA runtime missing")

        with pytest.raises(EngineWarmupError, match="Part of Skryb is missing"):
            _warmup_safely(engine)

    def test_should_reraise_file_not_found_during_warmup(self):
        engine = MagicMock()
        engine.warmup.side_effect = FileNotFoundError("model.bin")

        with pytest.raises(EngineWarmupError, match="That file or folder isn't there"):
            _warmup_safely(engine)

    def test_should_reraise_os_error_during_warmup(self):
        engine = MagicMock()
        engine.warmup.side_effect = OSError("device went away")

        with pytest.raises(EngineWarmupError, match="What went wrong is in Skryb's logs"):
            _warmup_safely(engine)

    def test_should_chain_original_exception_via_from(self):
        original = ImportError("missing cudnn")
        engine = MagicMock()
        engine.warmup.side_effect = original

        with pytest.raises(EngineWarmupError) as exc_info:
            _warmup_safely(engine)

        assert exc_info.value.__cause__ is original


class TestBuildOutput:
    @patch("skryb.bootstrap.Win32ClipboardPreserver")
    def test_should_return_decorator_wrapping_paste_and_clipboard_with_preserver(
        self, mock_preserver_cls
    ):
        dispatcher = MagicMock()

        result = _build_output(OutputMode.DIRECT_PASTE, dispatcher)

        assert isinstance(result, TextFilterDecorator)
        gui_output = result._inner
        assert isinstance(gui_output, GuiThreadOutputDecorator)
        caps_lock = gui_output._inner
        assert isinstance(caps_lock, CapsLockUppercaseDecorator)
        clipboard_preserving = caps_lock._inner
        assert isinstance(clipboard_preserving, ClipboardPreservingDecorator)
        recorded = clipboard_preserving._inner
        assert isinstance(recorded, DeliveryRecordingDecorator)
        assert isinstance(recorded._inner, PasteAndClipboardAdapter)
        mock_preserver_cls.assert_called_once()
        assert clipboard_preserving._preserver is mock_preserver_cls.return_value

    def test_should_return_paste_and_clipboard_adapter_for_paste_and_clipboard_mode(
        self,
    ):
        dispatcher = MagicMock()

        result = _build_output(OutputMode.PASTE_AND_CLIPBOARD, dispatcher)

        assert isinstance(result, TextFilterDecorator)
        assert isinstance(result._inner, GuiThreadOutputDecorator)
        assert isinstance(result._inner._inner, CapsLockUppercaseDecorator)
        recorded = result._inner._inner._inner
        assert isinstance(recorded, DeliveryRecordingDecorator)
        assert isinstance(recorded._inner, PasteAndClipboardAdapter)

    def test_should_return_clipboard_adapter_for_clipboard_only_mode(self):
        dispatcher = MagicMock()

        result = _build_output(OutputMode.CLIPBOARD_ONLY, dispatcher)

        assert isinstance(result, TextFilterDecorator)
        assert isinstance(result._inner, GuiThreadOutputDecorator)
        assert isinstance(result._inner._inner, CapsLockUppercaseDecorator)
        assert isinstance(result._inner._inner._inner, ClipboardAdapter)

    @patch("skryb.bootstrap.caps_lock_enabled", return_value=False)
    @patch("skryb.bootstrap.read_caret_context", return_value=NO_CONTEXT)
    @patch("skryb.bootstrap.Win32KeySender")
    @patch("skryb.bootstrap.Win32ClipboardWriter")
    def test_should_report_a_delivery_when_the_text_is_pasted(
        self, _writer_cls, _sender_cls, _read_context, _caps_lock,
    ):
        reported: list[str] = []
        dispatcher = MagicMock()
        dispatcher.dispatch.side_effect = lambda action: action()
        dispatcher.dispatch_after.side_effect = lambda _seconds, action: action()

        result = _build_output(
            OutputMode.PASTE_AND_CLIPBOARD, dispatcher,
            on_delivered=reported.append,
        )
        result.output("hello there")

        assert reported == ["hello there"]

    @patch("skryb.bootstrap.Win32ClipboardWriter")
    def test_should_report_no_delivery_when_nothing_is_pasted(self, _writer_cls):
        # Edit capture pairs a report with the Ctrl+V that follows it. A mode
        # that never injects one must stay out of that queue entirely.
        reported: list[str] = []
        dispatcher = MagicMock()
        dispatcher.dispatch.side_effect = lambda action: action()
        dispatcher.dispatch_after.side_effect = lambda _seconds, action: action()

        result = _build_output(
            OutputMode.CLIPBOARD_ONLY, dispatcher, on_delivered=reported.append,
        )
        result.output("hello there")

        assert reported == []

    @patch("skryb.bootstrap.read_caret_context", return_value=NO_CONTEXT)
    @patch("skryb.bootstrap.caps_lock_enabled", return_value=False)
    @patch("skryb.bootstrap.Win32ModifierKeyStateReader")
    @patch("skryb.bootstrap.Win32ClipboardPreserver")
    @patch("skryb.bootstrap.Win32KeySender")
    @patch("skryb.bootstrap.Win32ClipboardWriter")
    def test_should_paste_into_our_own_window_before_restoring_the_clipboard(
        self, writer_cls, sender_cls, preserver_cls, modifier_reader_cls,
        _caps_lock, _caret_context, tk_root,
    ):
        # The settings window reads the injected Ctrl+V on the same Tk thread
        # that runs the paste, so it only sees the clipboard once that thread
        # gets back to its event loop.
        clipboard = {"text": "previous clipboard"}
        pasted: list[str] = []
        writer_cls.return_value.set_text.side_effect = (
            lambda text: clipboard.update(text=text)
        )
        preserver_cls.return_value.restore.side_effect = (
            lambda: clipboard.update(text="previous clipboard")
        )
        sender_cls.return_value.send_paste.side_effect = (
            lambda _method, _text: tk_root.after(0, lambda: pasted.append(clipboard["text"]))
        )
        modifier_reader_cls.return_value.any_modifier_down.return_value = False
        dispatcher = TkGuiThreadDispatcher(tk_root)
        output = _build_output(OutputMode.DIRECT_PASTE, dispatcher)

        output.output("hello there")
        deadline = time.monotonic() + 3.0
        while not (pasted and clipboard["text"] == "previous clipboard"):
            if time.monotonic() > deadline:
                break
            tk_root.update()
            time.sleep(0.005)
        dispatcher.cancel()

        assert pasted == ["hello there"]

    @patch("skryb.bootstrap._foreground_process", return_value="notepad.exe")
    @patch("skryb.bootstrap.read_caret_context", return_value=NO_CONTEXT)
    @patch("skryb.bootstrap.caps_lock_enabled", return_value=False)
    @patch("skryb.bootstrap.Win32ClipboardWriter")
    def test_a_text_with_a_dictionary_word_goes_out_before_the_disk_has_saved_how_often_the_rule_has_fired(
        self, writer_cls: MagicMock, _caps_lock: MagicMock, _caret_context: MagicMock, _app: MagicMock, tmp_path: Path,
    ) -> None:
        dictionary = tmp_path / "dictionary.json"
        dictionary.write_text(
            '{"version": 2, "options": {}, "rules": [{"type": "literal", '
            '"spoken": ["git hub"], "replacement": "GitHub"}]}',
            encoding="utf-8",
        )
        disk_answers, saved, counts, dispatcher = threading.Event(), threading.Event(), MagicMock(), MagicMock()
        counts.add.side_effect = lambda _rules: disk_answers.wait(60) and saved.set()
        dispatcher.dispatch.side_effect = lambda action: action()
        output = _build_output(OutputMode.CLIPBOARD_ONLY, dispatcher, dictionary, rule_counts=counts)
        dictation = threading.Thread(target=output.output, args=("Zoë's shop is on git hub.",), daemon=True)

        dictation.start()
        dictation.join(10)
        went_out = not dictation.is_alive()
        disk_answers.set()

        assert went_out
        assert "is on GitHub." in writer_cls.return_value.set_text.call_args.args[0]
        assert saved.wait(10)

    def test_should_wrap_inner_with_gui_thread_dispatcher(self):
        dispatcher = MagicMock()

        result = _build_output(OutputMode.CLIPBOARD_ONLY, dispatcher)

        assert result._inner._dispatcher is dispatcher

    def test_should_build_reduced_pipeline_for_streaming_mode(
        self, tmp_path: Path,
    ) -> None:
        path = tmp_path / "dictionary.json"
        path.write_text(
            '{"version": 2, "options": {"spoken_commands": true}, '
            '"rules": [{"type": "literal", "spoken": ["git hub"], '
            '"replacement": "GitHub"}]}',
            encoding="utf-8",
        )

        result = _build_output(
            OutputMode.CLIPBOARD_ONLY,
            MagicMock(),
            path,
            PipelineMode.STREAMING,
        )

        assert result._pipeline.process("git hub comma next") == (
            "git hub comma next"
        )


class TestHistoryRetryCleanup:
    def test_retried_text_goes_through_the_rules_switched_on_now(self, tmp_path: Path) -> None:
        from skryb.output.dictionary_config import (
            DictionaryConfig,
            DictionaryOptions,
            save_dictionary,
        )
        from skryb.people.terms import Term, update_people, with_terms

        paths = AppPaths(tmp_path)
        heard = "Send twenty five copies to kestrel win"
        before = bootstrap._clean_up_with_current_rules(paths, heard)
        save_dictionary(paths.dictionary_path, DictionaryConfig(options=DictionaryOptions(numbers=True)))
        update_people(paths.people_path, lambda people: with_terms(people, (Term("Kestrelwyn", heard_as=("kestrel win",)),)))

        after = bootstrap._clean_up_with_current_rules(paths, heard)

        assert before == heard
        assert after == "Send 25 copies to Kestrelwyn"

    def test_a_retry_never_reads_the_focused_window_it_is_shown_in(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        def focused_window_read() -> object:
            raise AssertionError("a retry is shown, not typed into the focused window")

        monkeypatch.setattr(bootstrap, "read_caret_context", focused_window_read)
        monkeypatch.setattr(bootstrap, "_foreground_process", focused_window_read)

        assert bootstrap._clean_up_with_current_rules(AppPaths(tmp_path), "Open the data.") == "Open the data. "


class TestApplySettings:
    """Characterize the hot-reload dispatch: apply_settings routes each
    ChangeSet flag to the correct adapter swap so runtime changes take
    effect without an app restart.
    """

    def _make_changes(
        self,
        *,
        engine_reload_required: bool = False,
        hotkey_changed: bool = False,
        output_changed: bool = False,
    ) -> ChangeSet:
        return ChangeSet(
            engine_reload_required=engine_reload_required,
            hotkey_changed=hotkey_changed,
            output_changed=output_changed,
        )

    @patch("skryb.bootstrap._build_output")
    def test_should_rebuild_output_when_output_changed(self, mock_build_output):
        config = MagicMock()
        config.get.return_value = "clipboard_only"
        use_case = MagicMock()
        app = MagicMock()
        dispatcher = MagicMock()
        changes = self._make_changes(output_changed=True)

        apply_settings(changes, config, use_case, app, gui_dispatcher=dispatcher)

        mock_build_output.assert_called_once_with(
            OutputMode.CLIPBOARD_ONLY, dispatcher, None, PipelineMode.BATCH, None,
            _ignore_delivery, hooks=None, people_path=None, rule_counts=None,
        )
        use_case.set_output.assert_called_once_with(mock_build_output.return_value)

    @patch("skryb.bootstrap._build_output")
    def test_should_rebuild_streaming_safe_output_for_streaming_mode(
        self, mock_build_output: MagicMock,
    ) -> None:
        config = MagicMock()
        values = {
            "output.mode": "clipboard_only",
            "transcription.mode": "streaming",
        }
        config.get.side_effect = lambda key, default=None: values.get(key, default)
        use_case = MagicMock()
        changes = self._make_changes(output_changed=True)

        apply_settings(
            changes, config, use_case, MagicMock(), gui_dispatcher=MagicMock(),
        )

        assert mock_build_output.call_args.args[3] is PipelineMode.STREAMING

    @patch("skryb.bootstrap._build_output")
    def test_should_not_rebuild_output_when_output_unchanged(self, mock_build_output):
        config = MagicMock()
        use_case = MagicMock()
        app = MagicMock()
        dispatcher = MagicMock()
        changes = self._make_changes(output_changed=False)

        apply_settings(changes, config, use_case, app, gui_dispatcher=dispatcher)

        mock_build_output.assert_not_called()
        use_case.set_output.assert_not_called()

    @patch("skryb.bootstrap._build_hotkey_listener")
    def test_should_rebuild_hotkey_listener_when_hotkey_changed(
        self, mock_build_listener
    ):
        config = MagicMock()
        use_case = MagicMock()
        app = MagicMock()
        dispatcher = MagicMock()
        changes = self._make_changes(hotkey_changed=True)

        apply_settings(changes, config, use_case, app, gui_dispatcher=dispatcher)

        mock_build_listener.assert_called_once_with(
            config, use_case, bootstrap._hotkey_actions(use_case),
            bootstrap._paste_memory.observe_key,
        )
        app.set_hotkey_listener.assert_called_once_with(
            mock_build_listener.return_value
        )

    @patch("skryb.bootstrap._build_hotkey_listener")
    def test_a_rebuilt_listener_keeps_every_shortcut_action_it_was_given(
        self, mock_build_listener
    ):
        use_case = MagicMock()
        actions = HotkeyActions(
            dictate_activate=use_case.on_hotkey_activated,
            dictate_deactivate=use_case.on_hotkey_deactivated,
            paste_last=MagicMock(),
            copy_last=MagicMock(),
        )

        apply_settings(
            self._make_changes(hotkey_changed=True), MagicMock(), use_case,
            MagicMock(), gui_dispatcher=MagicMock(), hotkey_actions=actions,
        )

        assert mock_build_listener.call_args.args[2] is actions

    @patch("skryb.bootstrap._build_hotkey_listener")
    def test_should_not_rebuild_hotkey_listener_when_hotkey_unchanged(
        self, mock_build_listener
    ):
        config = MagicMock()
        use_case = MagicMock()
        app = MagicMock()
        dispatcher = MagicMock()
        changes = self._make_changes(hotkey_changed=False)

        apply_settings(changes, config, use_case, app, gui_dispatcher=dispatcher)

        mock_build_listener.assert_not_called()
        app.set_hotkey_listener.assert_not_called()

    @patch("skryb.bootstrap._build_hotkey_listener")
    @patch("skryb.bootstrap._build_output")
    def test_should_handle_multiple_changes_in_a_single_call(
        self, mock_build_output, mock_build_listener
    ):
        config = MagicMock()
        use_case = MagicMock()
        app = MagicMock()
        dispatcher = MagicMock()
        changes = self._make_changes(hotkey_changed=True, output_changed=True)

        apply_settings(changes, config, use_case, app, gui_dispatcher=dispatcher)

        use_case.set_output.assert_called_once_with(mock_build_output.return_value)
        app.set_hotkey_listener.assert_called_once_with(
            mock_build_listener.return_value
        )


class TestBuildStreamingEngineRouting:
    def test_should_build_cache_aware_engine_for_nemotron_models(self, tmp_path):
        from skryb.transcription.streaming.cache_aware.engine import (
            CacheAwareStreamingEngine,
        )
        model_info = SimpleNamespace(
            compatible_engines=("nemotron_streaming",),
            repo_id="nvidia/nemotron-speech-streaming-en-0.6b",
        )
        paths = SimpleNamespace(models_dir=tmp_path)

        engine = _build_streaming_engine_for(model_info, paths)

        assert isinstance(engine, CacheAwareStreamingEngine)


class TestTextWhileYouTalkOnACardThatCannot:
    @pytest.mark.parametrize(("hardware", "said"), [
        (HardwareProfile("amd_rocm", "AMD Radeon RX 6600", "gfx1032"), "needs an NVIDIA RTX or GTX 16 card, or an AMD RX 7000"),
        (HardwareProfile("cpu", "CPU", None), "needs an NVIDIA RTX or GTX 16 card, or an AMD RX 7000"),
        (HardwareProfile("cpu", "CPU", None, problem="Update the driver, and Skryb will try again."), "Update the driver"),
    ])
    def test_it_says_which_cards_can_or_what_is_wrong_with_this_one(self, monkeypatch, tmp_path, hardware, said):
        monkeypatch.setattr(bootstrap, "_build_streaming_engine_for", lambda *_args: pytest.fail("it loaded"))
        config = FakeConfig({"transcription.model_size": "nemotron-speech-streaming-en-0.6b"})

        with pytest.raises(ConfigurationError, match=said):
            _load_streaming_engine(
                config, SimpleNamespace(models_dir=tmp_path), FakeHardwareDetector(hardware),
                _ALLOW_ALL_LICENCES, MagicMock(spec=SessionDiagnostics),
            )


    def test_on_a_card_that_came_after_skryb_was_installed_it_says_which_model_brings_what_is_missing(self, monkeypatch, tmp_path):
        monkeypatch.setattr(bootstrap, "_build_streaming_engine_for", lambda *_args: pytest.fail("it loaded"))
        monkeypatch.setattr(bootstrap, "can_run_pytorch", lambda _hardware: True)
        monkeypatch.setattr(bootstrap, "pytorch_runs_on", lambda _hardware: False)
        card = HardwareProfile("nvidia_cuda", "NVIDIA GeForce RTX 4060", "sm_89")

        with pytest.raises(ConfigurationError, match="Download Nemotron Streaming on the Model page"):
            _load_streaming_engine(
                FakeConfig({"transcription.model_size": "parakeet-ultra"}), SimpleNamespace(models_dir=tmp_path),
                FakeHardwareDetector(card), _ALLOW_ALL_LICENCES, MagicMock(spec=SessionDiagnostics),
            )


class TestThePytorchAModelBroughtAlong:
    @pytest.mark.parametrize(("mode", "model", "kept"), [
        ("batch", "nvidia--nemotron-speech-streaming-en-0.6b", True),
        ("batch", "Oriserve--Whisper-Hindi2Hinglish-Apex", True),
        ("batch", "moondream--parakeet-ultra", False),
        ("streaming", "moondream--parakeet-ultra", True),  # which runs on it while it writes along
    ])
    def test_it_is_deleted_at_a_start_once_no_model_runs_on_it(self, monkeypatch, tmp_path, mode, model, kept):
        monkeypatch.setattr("skryb.transcription.pytorch_files.pytorch_runs_on", lambda _hardware: False)  # the installed one
        pytorch = tmp_path / "pytorch" / "amd_rocm"
        pytorch.mkdir(parents=True)
        (tmp_path / f"models--{model}").mkdir()

        delete_libraries_nothing_needs(FakeConfig({"transcription.mode": mode}), tmp_path, _ROCM_DETECTOR.peek(), MagicMock())

        assert pytorch.exists() is kept


def test_what_an_older_skryb_unpacked_of_phonon_is_deleted_at_a_start(tmp_path: Path) -> None:
    snapshot = tmp_path / "models--phonon" / "snapshots" / "abc"
    (snapshot / ".phonon2" / "unpacked").mkdir(parents=True)
    (snapshot / "phonon.bps.tar.zst").write_bytes(b"packed")

    delete_libraries_nothing_needs(FakeConfig({}), tmp_path, _ROCM_DETECTOR.peek(), MagicMock())

    assert [path.name for path in snapshot.iterdir()] == ["phonon.bps.tar.zst"]


def test_a_library_with_a_file_open_waits_for_the_next_start_and_what_was_made_of_the_models_goes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    libraries, snapshot = [tmp_path / name for name in ("pytorch", "openvino")], tmp_path / "models--phonon" / "snapshots" / "abc"
    made = [snapshot / name for name in (".openvino", ".phonon2")]
    for folder in (*libraries, *made):
        folder.mkdir(parents=True)
    monkeypatch.delitem(sys.modules, "openvino", raising=False)
    rename = Path.rename

    def as_windows_does(folder: Path, target: Path) -> Path:
        if folder in libraries:
            raise PermissionError(13, "The process cannot access the file because it is being used by another process", str(folder))
        return rename(folder, target)

    monkeypatch.setattr(Path, "rename", as_windows_does)

    delete_libraries_nothing_needs(FakeConfig({}), tmp_path, _ROCM_DETECTOR.peek(), MagicMock())

    assert all(folder.exists() for folder in libraries) and not any(folder.exists() for folder in made)


def test_an_engine_that_ran_on_an_openvino_just_deleted_cannot_be_picked_any_more(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    openvino = tmp_path / "openvino"
    openvino.mkdir()
    monkeypatch.delitem(sys.modules, "openvino", raising=False)
    monkeypatch.setattr(
        bootstrap.importlib.util, "find_spec", lambda name, *_rest: SimpleNamespace() if name == "openvino" and openvino.exists() else None,
    )
    monkeypatch.setattr("skryb.transcription.engine_factory.native_cpu_dll", lambda name: tmp_path / f"{name}_cpu_avx2.dll")
    registry = build_engine_registry()
    assert registry.descriptor("openvino_parakeet").available

    delete_libraries_nothing_needs(FakeConfig({}), tmp_path, _ROCM_DETECTOR.peek(), registry)

    assert not openvino.exists() and not registry.descriptor("openvino_parakeet").available


class TestTheLibrariesASkrybUpTo035WasInstalledWith:
    @pytest.fixture
    def packages(self, monkeypatch, tmp_path):
        """That Skryb's PyTorch, OpenVINO and AMD's runtime, none of them loaded yet."""
        packages = tmp_path / "Zoë" / "python" / "Lib" / "site-packages"
        for file in (
            "torch/__init__.py", "numpy/__init__.py", "openvino/__init__.py", "openvino-2026.4.1.dist-info/METADATA", "openvino_telemetry/__init__.py",
            "_rocm_sdk_core/bin/amdhip64_7.dll", "_rocm_sdk_core/bin/amd_comgr0702.dll", "_rocm_sdk_core/bin/clinfo.exe",
        ):
            (packages / file).parent.mkdir(parents=True, exist_ok=True)
            (packages / file).touch()
        monkeypatch.setattr(bootstrap, "packages_of_035", lambda: packages)
        for library in ("torch", "openvino"):
            monkeypatch.delitem(sys.modules, library, raising=False)
        found = {name: SimpleNamespace(origin=str(packages / name / "__init__.py")) for name in ("torch", "openvino")}
        monkeypatch.setattr(bootstrap.importlib.util, "find_spec", found.get)
        return packages

    @staticmethod
    def _in_use(packages, settings, hardware):
        kept = bootstrap.libraries_of_035_in_use(FakeConfig(settings), packages.parents[3] / "models", hardware)
        return sorted(path.relative_to(packages).as_posix() for path in kept)

    _CARD = HardwareProfile("amd_rocm", "AMD Radeon RX 9070", "gfx1201", hip_runtime="driver", hip_device="0")
    _ON_ITS_RUNTIME = replace(_CARD, hip_runtime="installed")
    _NO_CARD = HardwareProfile("cpu", "CPU", None)

    def test_all_of_them_go_where_dictation_runs_on_skrybs_own_engines(self, packages):
        assert self._in_use(packages, {}, self._CARD) == self._in_use(packages, {}, self._NO_CARD) == []

    def test_pytorch_stays_with_everything_beside_it_for_whoever_writes_while_talking(self, packages):
        assert self._in_use(packages, {"transcription.mode": "streaming"}, self._CARD) == ["."]

    def test_pytorch_stays_when_this_run_needed_it_for_whatever_reason(self, packages, monkeypatch):
        monkeypatch.setitem(sys.modules, "torch", MagicMock())

        assert self._in_use(packages, {}, self._CARD) == ["."]

    def test_pytorch_stays_for_a_card_that_nothing_else_of_skryb_has_code_for(self, packages):
        gtx_970 = HardwareProfile("nvidia_cuda", "NVIDIA GeForce GTX 970", "sm_52")

        assert self._in_use(packages, {}, gtx_970) == self._in_use(packages, {}, None) == ["."]

    def test_one_that_a_download_has_replaced_goes(self, packages, monkeypatch):
        downloaded = SimpleNamespace(origin=str(packages.parents[3] / "models" / "pytorch" / "amd_rocm" / "torch" / "__init__.py"))
        monkeypatch.setattr(bootstrap.importlib.util, "find_spec", {"torch": downloaded}.get)

        assert self._in_use(packages, {"transcription.mode": "streaming"}, self._CARD) == []

    def test_amds_runtime_stays_for_a_card_whose_driver_has_none_that_works(self, packages):
        assert self._in_use(packages, {}, self._ON_ITS_RUNTIME) == ["_rocm_sdk_core/bin/amd_comgr0702.dll", "_rocm_sdk_core/bin/amdhip64_7.dll"]

    def test_openvino_stays_for_whoever_has_qwen_on_a_processor_without_avx2_with_what_it_made_of_it(self, packages, monkeypatch):
        models = packages.parents[3] / "models"
        made_of_it = models / "models--Qwen--Qwen3-ASR-1.7B-hf" / "snapshots" / "abc" / ".openvino"
        made_of_it.mkdir(parents=True)
        monkeypatch.setattr("skryb.transcription.engine_factory.native_cpu_dll", {name: Path(f"{name}.dll") for name in ("npk", "ct")}.get)

        delete_libraries_nothing_needs(FakeConfig({}), models, self._NO_CARD, MagicMock())

        assert made_of_it.exists()
        assert self._in_use(packages, {}, self._NO_CARD) == ["openvino", "openvino-2026.4.1.dist-info", "openvino_telemetry"]

    def test_openvino_stays_on_a_pc_with_an_npu(self, packages):
        assert self._in_use(packages, {}, replace(self._NO_CARD, has_npu=True)) == ["openvino", "openvino-2026.4.1.dist-info", "openvino_telemetry"]

    def test_nothing_goes_that_could_be_in_use_while_the_card_is_not_known_yet(self, packages, monkeypatch):
        monkeypatch.setattr(bootstrap, "_comes_from", lambda _packages, library: library == "openvino")  # an install without PyTorch

        assert self._in_use(packages, {}, None) == [
            "_rocm_sdk_core/bin/amd_comgr0702.dll", "_rocm_sdk_core/bin/amdhip64_7.dll", "openvino", "openvino-2026.4.1.dist-info", "openvino_telemetry",
        ]


class TestEditCaptureSwitch:
    """Edit capture records keystrokes, so it must stay off unless asked for."""

    def _paths(self, tmp_path: Path) -> AppPaths:
        paths = AppPaths(base=tmp_path)
        paths.ensure_dirs()
        session = paths.diagnostics_dir / "session"
        session.mkdir()
        paths.activate_session(session)
        return paths

    def test_should_stay_off_when_the_setting_is_absent(self, tmp_path: Path):
        capture = _build_edit_capture(FakeConfig(), self._paths(tmp_path))

        assert capture is None

    def test_should_stay_off_when_the_setting_is_merely_truthy(
        self, tmp_path: Path,
    ):
        config = FakeConfig({"diagnostics.capture_edits": "yes"})

        capture = _build_edit_capture(config, self._paths(tmp_path))

        assert capture is None

    def test_should_stay_off_when_diagnostics_are_disabled(self, tmp_path: Path):
        config = FakeConfig({
            "diagnostics.capture_edits": True,
            "diagnostics.enabled": False,
        })

        capture = _build_edit_capture(config, self._paths(tmp_path))

        assert capture is None

    def test_should_stay_off_when_history_is_off_even_with_its_own_switch_on(self, tmp_path: Path):
        config = FakeConfig({
            "diagnostics.capture_edits": True,
            "diagnostics.capture_content": False,
        })

        capture = _build_edit_capture(config, self._paths(tmp_path))

        assert capture is None

    def test_should_write_nothing_while_it_is_off(self, tmp_path: Path):
        paths = self._paths(tmp_path)

        _build_edit_capture(FakeConfig(), paths)

        assert not (paths.session_dir / "edits.jsonl").exists()

    def test_should_start_when_explicitly_enabled(self, tmp_path: Path):
        config = FakeConfig({
            "diagnostics.capture_edits": True,
            "diagnostics.capture_content": True,
        })

        capture = _build_edit_capture(config, self._paths(tmp_path))

        assert capture is not None

    def test_should_hand_the_hotkey_hook_only_the_paste_memory_while_off(self):
        assert _key_observer(None) == bootstrap._paste_memory.observe_key

    def test_should_hand_the_output_chain_a_no_op_reporter_while_off(self):
        reporter = _delivery_reporter(None, PipelineMode.BATCH, OutputMode.DIRECT_PASTE)

        assert reporter is _ignore_delivery


class TestMicrophoneWiring:
    def _audio(self, peak: float):
        import numpy as np

        from skryb.recording.audio_segment import AudioSegment

        data = (np.sin(np.arange(16000) / 5) * peak).astype(np.float32)
        return AudioSegment(data=data, sample_rate=16000)

    def test_boosts_quiet_speech_unless_switched_off(self):
        quiet = self._audio(0.05)

        boosted = bootstrap._prepare_audio(FakeConfig(), quiet)
        untouched = bootstrap._prepare_audio(
            FakeConfig({"audio.boost_quiet_speech": False}), quiet,
        )

        assert float(abs(boosted.data).max()) > 0.4
        assert untouched is quiet

    @pytest.mark.parametrize("saved", [None, "", 0])
    def test_an_unset_microphone_means_the_windows_default(self, saved):
        assert bootstrap._chosen_microphone(FakeConfig({"audio.input_device": saved})) == ""

    def test_the_tray_offers_the_connected_ones_by_their_full_names_and_ticks_the_chosen_one(self):
        microphones = MagicMock()
        microphones.connected_now.return_value = {"Microphone (Maono PD300X Microp": "Microphone (Maono PD300X Microphone)"}

        offered = bootstrap._microphone_menu(FakeConfig({"audio.input_device": "Mikrofon – Büro 🎙"}), microphones)

        assert offered == ([("Microphone (Maono PD300X Microp", "Microphone (Maono PD300X Microphone)")], "Mikrofon – Büro 🎙")

    @pytest.mark.parametrize(("preferred", "chosen", "recorded"), [
        ([], "", ["webcam"]),
        ([], "Mikrofon – Büro 🎙", ["desk", "webcam"]),
        ([], "Webcam", ["webcam"]),
        ([], "Headset (at home)", ["webcam"]),
        (["Headset (at home)", "Microphone (Maono PD300X Microphone)"], "Mikrofon – Büro 🎙", ["maono", "webcam"]),
    ], ids=["none picked", "the picked one", "the picked one is Windows' own", "the picked one isn't plugged in", "a preferred one"])
    def test_a_meeting_records_what_a_dictation_would_and_else_what_windows_uses(self, monkeypatch, preferred, chosen, recorded):
        endpoints = {"Webcam": "webcam", "Mikrofon – Büro 🎙": "desk", "Microphone (Maono PD300X Microp": "maono", "": "webcam"}
        monkeypatch.setattr(bootstrap, "windows_endpoint", endpoints.__getitem__)
        microphones = MagicMock()
        microphones.connected_now.return_value = {
            "Webcam": "Webcam", "Mikrofon – Büro 🎙": "Mikrofon – Büro 🎙", "Microphone (Maono PD300X Microp": "Microphone (Maono PD300X Microphone)",
        }

        settings = FakeConfig({"audio.input_device": chosen, "audio.preferred_devices": preferred})

        assert bootstrap._meeting_microphones(settings, microphones) == recorded


class TestLanguageAndModelInTheTray:
    _QWENS_AND_ULTRAS = [
        ("en", "English"), ("ar", "Arabic"), ("nl", "Dutch"), ("fr", "French"), ("de", "German"), ("el", "Greek"),
        ("it", "Italian"), ("pl", "Polish"), ("pt", "Portuguese"), ("es", "Spanish"),
    ]

    def _service(self, **settings: object):
        service, config, *_ = _build_service(
            installed={"qwen3-asr-1.7b": True, "parakeet-ultra": True},
            models=ALL_MODELS, registry=build_engine_registry(), config_overrides=settings,
        )
        return service, config

    def test_the_tray_offers_what_is_downloaded_and_ticks_what_is_in_use(self):
        service, config = self._service(**{"transcription.language": "ar", "transcription.model_size": "qwen3-asr-1.7b"})

        assert bootstrap._language_menu(config, service) == (self._QWENS_AND_ULTRAS, "ar")
        assert bootstrap._model_menu(service) == (
            [("parakeet-ultra", "Parakeet Ultra"), ("qwen3-asr-1.7b", "Qwen3-ASR 1.7B")], "qwen3-asr-1.7b",
        )

    @pytest.mark.parametrize("saved", [None, "", "auto", "sv", 7])
    def test_a_saved_language_skryb_does_not_know_is_shown_as_english(self, saved):
        service, config = self._service(**{"transcription.language": saved})

        assert bootstrap._language_menu(config, service) == (self._QWENS_AND_ULTRAS, "en")

    def test_while_text_appears_as_you_talk_only_what_can_do_that_is_on_offer(self):
        service, config = self._service(**{"transcription.mode": "streaming"})

        assert ("ar", "Arabic") not in bootstrap._language_menu(config, service)[0]
        assert bootstrap._model_menu(service) == ([("parakeet-ultra", "Parakeet Ultra")], "parakeet-ultra")

    def test_a_pick_that_cannot_be_saved_now_says_why(self):
        api, told = MagicMock(), []
        api.change_settings.side_effect = ApiError(409, "A model is still loading. Try again when it's done.")

        bootstrap._save_choice(api, told.append, lambda draft: draft)

        assert told == ["A model is still loading. Try again when it's done."]


class TestStartupWiring:
    def _paths(self, tmp_path: Path) -> AppPaths:
        paths = AppPaths(base=tmp_path)
        paths.ensure_dirs()
        session = paths.diagnostics_dir / "session"
        session.mkdir()
        paths.activate_session(session)
        return paths

    def test_background_work_starts_on_the_first_idle_and_only_once(self):
        bus = SimpleEventBus()
        started: list[str] = []
        bootstrap._start_once_idle(bus, lambda: started.append("edits"), lambda: started.append("other"))

        bus.publish(StateChangedEvent(old_state="loading", new_state="error"))
        assert started == []
        bus.publish(StateChangedEvent(old_state="error", new_state="idle"))
        bus.publish(StateChangedEvent(old_state="recording", new_state="idle"))

        assert started == ["edits", "other"]

    def test_every_shortcut_action_reaches_the_use_case(self):
        use_case = MagicMock()

        actions = bootstrap._hotkey_actions(use_case)

        assert actions.paste_last is use_case.paste_last
        assert actions.copy_last is use_case.copy_last
        assert actions.dictate_activate is use_case.on_hotkey_activated

    def test_notices_wait_until_the_pc_is_unlocked_even_if_it_sleeps_and_wakes_up_locked(self):
        notice = MagicMock()

        for change in (SessionChange.LOCKED, SessionChange.ASLEEP, SessionChange.AWAKE):
            bootstrap._hold_notices_while_locked(notice, SessionChangedEvent(change=change))
        assert notice.hold_back.call_args_list == [call(True)]

        bootstrap._hold_notices_while_locked(notice, SessionChangedEvent(change=SessionChange.UNLOCKED))
        assert notice.hold_back.call_args_list == [call(True), call(False)]

class TestAppAwareOutputChain:
    @pytest.fixture(autouse=True)
    def _a_plain_editor_has_focus(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The chain asks about the window in front; a browser or an administrator window there would change the result."""
        monkeypatch.setattr("skryb.bootstrap._foreground_process", lambda: "notepad.exe")
        monkeypatch.setattr("skryb.bootstrap.window_in_front_refuses_keys", lambda: False)

    def _hooks(self, failures: list, method=None):
        from skryb.output.app_aware_delivery import DeliveryHooks
        from skryb.output.last_dictation import LastDictation
        from skryb.output.paste_method import PasteMethod

        return DeliveryHooks(
            last_dictation=LastDictation(),
            paste_method=method or (lambda: PasteMethod.CTRL_V),
            on_failed=lambda failure, text: failures.append((failure.value, text)),
        )

    @patch("skryb.bootstrap.text_field_focused", return_value=False)
    @patch("skryb.bootstrap.read_caret_context", return_value=NO_CONTEXT)
    @patch("skryb.bootstrap.Win32ClipboardPreserver")
    @patch("skryb.bootstrap.Win32KeySender")
    @patch("skryb.bootstrap.Win32ClipboardWriter")
    def test_with_no_text_field_the_text_goes_to_the_clipboard_and_nothing_is_typed(
        self, writer_cls, sender_cls, preserver_cls, _context, _field,
    ):
        failures: list = []
        dispatcher = MagicMock()
        dispatcher.dispatch.side_effect = lambda action: action()
        dispatcher.dispatch_after.side_effect = lambda _seconds, action: action()
        hooks = self._hooks(failures)

        output = _build_output(OutputMode.DIRECT_PASTE, dispatcher, hooks=hooks)
        output.output("Meeting moved to Thursday.")

        writer_cls.return_value.set_text.assert_called_once_with("Meeting moved to Thursday. ")
        sender_cls.return_value.send_paste.assert_not_called()
        preserver_cls.return_value.restore.assert_not_called()
        assert failures == [("no_text_field", "Meeting moved to Thursday. ")]
        assert hooks.last_dictation.text() == "Meeting moved to Thursday. "

    @patch("skryb.bootstrap.caps_lock_enabled", return_value=False)
    @patch("skryb.bootstrap.Win32ModifierKeyStateReader")
    @patch("skryb.bootstrap.text_field_focused", return_value=True)
    @patch("skryb.bootstrap.read_caret_context", return_value=NO_CONTEXT)
    @patch("skryb.bootstrap.Win32ClipboardPreserver")
    @patch("skryb.bootstrap.Win32KeySender")
    @patch("skryb.bootstrap.Win32ClipboardWriter")
    def test_a_text_field_gets_the_paste_with_the_method_for_its_app(
        self, writer_cls, sender_cls, preserver_cls, _context, _field,
        modifier_reader_cls, _caps,
    ):
        from skryb.output.paste_method import PasteMethod

        failures: list = []
        dispatcher = MagicMock()
        dispatcher.dispatch.side_effect = lambda action: action()
        dispatcher.dispatch_after.side_effect = lambda _seconds, action: action()
        modifier_reader_cls.return_value.any_modifier_down.return_value = False
        hooks = self._hooks(failures, method=lambda: PasteMethod.SHIFT_INSERT)

        output = _build_output(OutputMode.DIRECT_PASTE, dispatcher, hooks=hooks)
        output.output("ls -la")
        hooks.last_dictation.paste()

        assert sender_cls.return_value.send_paste.call_args_list == [
            call(PasteMethod.SHIFT_INSERT, "ls -la"),
            call(PasteMethod.SHIFT_INSERT, "ls -la"),
        ]
        assert preserver_cls.return_value.restore.call_count == 2
        assert failures == []

    @patch("skryb.bootstrap.caps_lock_enabled", return_value=False)
    @patch("skryb.bootstrap.Win32ModifierKeyStateReader")
    @patch("skryb.bootstrap.text_field_focused", return_value=True)
    @patch("skryb.bootstrap.read_caret_context", return_value=NO_CONTEXT)
    @patch("skryb.bootstrap.Win32DelayedClipboard")
    @patch("skryb.bootstrap.Win32ClipboardPreserver")
    @patch("skryb.bootstrap.Win32KeySender")
    @patch("skryb.bootstrap.Win32ClipboardWriter")
    def test_with_reliable_paste_off_nothing_is_promised_and_the_usual_paste_runs(
        self, writer_cls, sender_cls, preserver_cls, delayed_cls, _context, _field,
        modifier_reader_cls, _caps,
    ):
        dispatcher = MagicMock()
        dispatcher.dispatch.side_effect = lambda action: action()
        dispatcher.dispatch_after.side_effect = lambda _seconds, action: action()
        modifier_reader_cls.return_value.any_modifier_down.return_value = False

        output = _build_output(OutputMode.DIRECT_PASTE, dispatcher, hooks=self._hooks([]))
        output.output("git status")

        delayed_cls.return_value.publish.assert_not_called()
        writer_cls.return_value.set_text.assert_called_once_with("git status")
        preserver_cls.return_value.restore.assert_called_once_with()

    @patch("skryb.bootstrap.caps_lock_enabled", return_value=False)
    @patch("skryb.bootstrap.Win32ModifierKeyStateReader")
    @patch("skryb.bootstrap.text_field_focused", return_value=True)
    @patch("skryb.bootstrap.read_caret_context", return_value=NO_CONTEXT)
    @patch("skryb.bootstrap.Win32DelayedClipboard")
    @patch("skryb.bootstrap.Win32ClipboardPreserver")
    @patch("skryb.bootstrap.Win32KeySender")
    @patch("skryb.bootstrap.Win32ClipboardWriter")
    def test_with_reliable_paste_on_the_text_is_promised_and_pasted_without_the_fixed_wait(
        self, writer_cls, sender_cls, preserver_cls, delayed_cls, _context, _field,
        modifier_reader_cls, _caps,
    ):
        from dataclasses import replace

        from skryb.output.paste_method import PasteMethod
        from skryb.output.receipt_paste import PasteReceipts

        dispatcher = MagicMock()
        dispatcher.dispatch.side_effect = lambda action: action()
        dispatcher.dispatch_after.side_effect = lambda _seconds, action: action()
        modifier_reader_cls.return_value.any_modifier_down.return_value = False
        receipts = PasteReceipts(published_at=0.0)
        delayed_cls.return_value.publish.return_value = receipts
        hooks = replace(
            self._hooks([], method=lambda: PasteMethod.CTRL_SHIFT_V), reliable_paste=lambda: True,
        )

        output = _build_output(OutputMode.DIRECT_PASTE, dispatcher, hooks=hooks)
        output.output("git status")

        delayed_cls.return_value.publish.assert_called_once_with("git status")
        sender_cls.return_value.send_paste.assert_called_once_with(PasteMethod.CTRL_SHIFT_V, "git status")
        assert receipts.paste_sent_at is not None
        writer_cls.return_value.set_text.assert_not_called()
        preserver_cls.return_value.save.assert_not_called()
        assert hooks.last_dictation.text() == "git status"

    @patch("skryb.bootstrap.caps_lock_enabled", return_value=False)
    @patch("skryb.bootstrap.Win32ModifierKeyStateReader")
    @patch("skryb.bootstrap.text_field_focused", return_value=True)
    @patch("skryb.bootstrap.read_caret_context", return_value=NO_CONTEXT)
    @patch("skryb.bootstrap.Win32DelayedClipboard")
    @patch("skryb.bootstrap.Win32ClipboardPreserver")
    @patch("skryb.bootstrap.Win32KeySender")
    @patch("skryb.bootstrap.Win32ClipboardWriter")
    def test_with_reliable_paste_on_but_unable_to_start_the_usual_paste_still_delivers(
        self, writer_cls, sender_cls, preserver_cls, delayed_cls, _context, _field,
        modifier_reader_cls, _caps,
    ):
        from dataclasses import replace

        from skryb.output.clipboard_write_error import ClipboardWriteError
        from skryb.output.paste_method import PasteMethod

        dispatcher = MagicMock()
        dispatcher.dispatch.side_effect = lambda action: action()
        dispatcher.dispatch_after.side_effect = lambda _seconds, action: action()
        modifier_reader_cls.return_value.any_modifier_down.return_value = False
        delayed_cls.return_value.publish.side_effect = ClipboardWriteError("clipboard busy")
        hooks = replace(self._hooks([]), reliable_paste=lambda: True)

        output = _build_output(OutputMode.DIRECT_PASTE, dispatcher, hooks=hooks)
        output.output("git status")

        writer_cls.return_value.set_text.assert_called_once_with("git status")
        sender_cls.return_value.send_paste.assert_called_once_with(PasteMethod.CTRL_V, "git status")
        preserver_cls.return_value.restore.assert_called_once_with()

    @patch("skryb.bootstrap.caps_lock_enabled", return_value=False)
    @patch("skryb.bootstrap.Win32ModifierKeyStateReader")
    @patch("skryb.bootstrap.text_field_focused", return_value=True)
    @patch("skryb.bootstrap.read_caret_context", return_value=NO_CONTEXT)
    @patch("skryb.bootstrap.Win32ClipboardPreserver")
    @patch("skryb.bootstrap.Win32KeySender")
    @patch("skryb.bootstrap.Win32ClipboardWriter")
    def test_undo_and_restore_raw_erase_and_replace_through_the_wired_chain(
        self, writer_cls, sender_cls, preserver_cls, _context, _field,
        modifier_reader_cls, _caps, monkeypatch, tmp_path,
    ):
        from skryb.output.dictation_trace import begin_trace, end_trace
        from skryb.output.dictionary_config import (
            DictionaryConfig,
            DictionaryOptions,
            save_dictionary,
        )
        from skryb.output.last_dictation import UndoOutcome
        from skryb.output.paste_memory import PasteMemory

        dictionary = tmp_path / "dictionary.json"
        save_dictionary(
            dictionary,
            DictionaryConfig(options=DictionaryOptions(remove_fillers=True)),
        )
        memory = PasteMemory(lambda: 101, lambda: 0, 0)
        monkeypatch.setattr("skryb.bootstrap._paste_memory", memory)
        dispatcher = MagicMock()
        dispatcher.dispatch.side_effect = lambda action: action()
        dispatcher.dispatch_after.side_effect = lambda _seconds, action: action()
        modifier_reader_cls.return_value.any_modifier_down.return_value = False
        hooks = self._hooks([])

        output = _build_output(
            OutputMode.DIRECT_PASTE, dispatcher, dictionary_path=dictionary, hooks=hooks,
        )
        begin_trace()
        try:
            output.output("Um, send send the invoice.")
        finally:
            end_trace()

        assert hooks.last_dictation.restore_raw() is True
        assert hooks.last_dictation.undo() is UndoOutcome.UNDONE
        assert sender_cls.return_value.send_backspaces.call_args_list == [
            call(len("Send the invoice. ")),
            call(len("Um, send send the invoice. ")),
        ]

    def test_hotkey_actions_wire_undo_last_and_restore_raw(self):
        from skryb.bootstrap import _hotkey_actions
        from skryb.hotkeys.bindings import BindingAction

        use_case = MagicMock()
        actions = _hotkey_actions(use_case)

        assert actions.for_action(BindingAction.UNDO_LAST) == (use_case.undo_last, None)
        assert actions.for_action(BindingAction.RESTORE_RAW) == (use_case.restore_raw, None)

    @pytest.fixture()
    def windows(self, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
        """The clipboard, the keys and the text box, all working until a test breaks one."""
        dispatcher = MagicMock()
        dispatcher.dispatch.side_effect = lambda action: action()
        dispatcher.dispatch_after.side_effect = lambda _seconds, action: action()
        fakes = SimpleNamespace(
            dispatcher=dispatcher,
            clipboard=MagicMock(),
            preserver=MagicMock(),
            promises=MagicMock(),
            keys=MagicMock(),
            text_field_focused=MagicMock(return_value=True),
            keys_refused=MagicMock(return_value=False),
        )
        fakes.promises.publish.side_effect = lambda text: PasteReceipts(published_at=0.0)
        for name, stand_in in {
            "Win32ClipboardWriter": lambda **_: fakes.clipboard,
            "Win32ClipboardPreserver": lambda **_: fakes.preserver,
            "Win32DelayedClipboard": lambda **_: fakes.promises,
            "Win32KeySender": lambda: fakes.keys,
            "Win32ModifierKeyStateReader": lambda: MagicMock(any_modifier_down=lambda: False),
            "text_field_focused": fakes.text_field_focused,
            "window_in_front_refuses_keys": fakes.keys_refused,
            "read_caret_context": lambda: NO_CONTEXT,
            "caps_lock_enabled": lambda: False,
            "_paste_memory": PasteMemory(lambda: 101, lambda: 0, 0),
        }.items():
            monkeypatch.setattr(f"skryb.bootstrap.{name}", stand_in)
        return fakes

    @pytest.mark.parametrize("box", [PASSWORD_BOX, NO_CONTEXT], ids=["a password box", "any other box"])
    def test_a_password_stays_out_of_the_clipboard_history_edit_capture_and_undo(
        self, windows: SimpleNamespace, box: CaretContext, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        kept_out: list[bool] = []
        captured: list[str] = []

        def clipboard(sleeper: object, keep_out_of_history: Callable[[], bool]) -> MagicMock:
            windows.clipboard.set_text.side_effect = lambda _text: kept_out.append(keep_out_of_history())
            return windows.clipboard

        monkeypatch.setattr("skryb.bootstrap.Win32ClipboardWriter", clipboard)
        monkeypatch.setattr("skryb.bootstrap.read_caret_context", lambda: box)
        hooks = self._hooks([])

        output = _build_output(OutputMode.DIRECT_PASTE, windows.dispatcher, on_delivered=captured.append, hooks=hooks)
        begin_trace()
        output.output("Correct horse battery.")
        end_trace()

        secret = box is PASSWORD_BOX
        assert kept_out == [secret]
        assert captured == ([] if secret else ["Correct horse battery. "])
        assert (bootstrap._paste_memory.take_last_paste() is None) is secret
        assert (hooks.last_dictation.text() == "") is secret

    @pytest.mark.parametrize("reliable", [False, True])
    def test_when_windows_refuses_the_keys_the_text_stays_on_the_clipboard_and_undo_touches_nothing(
        self, windows: SimpleNamespace, reliable: bool,
    ) -> None:
        failures: list = []
        hooks = replace(self._hooks(failures), reliable_paste=lambda: reliable)
        windows.keys.send_paste.side_effect = OutputError("SendInput injected 0 of 4 paste key events.")

        output = _build_output(OutputMode.DIRECT_PASTE, windows.dispatcher, hooks=hooks)
        output.output("Meeting moved to Thursday.")

        assert windows.clipboard.set_text.call_args == call("Meeting moved to Thursday. ")
        windows.preserver.restore.assert_not_called()
        assert failures == [("paste_failed", "Meeting moved to Thursday. ")]
        assert hooks.last_dictation.undo() is not UndoOutcome.UNDONE
        windows.keys.send_backspaces.assert_not_called()

    @pytest.mark.parametrize(("mode", "reported"), [
        (OutputMode.DIRECT_PASTE, ["admin_window"]),
        (OutputMode.PASTE_AND_CLIPBOARD, ["admin_window"]),
        (OutputMode.CLIPBOARD_ONLY, []),
    ])
    def test_an_administrator_window_gets_no_keys_and_copying_alone_is_no_failure(
        self, windows: SimpleNamespace, mode: OutputMode, reported: list[str],
    ) -> None:
        failures: list = []
        windows.keys_refused.return_value = True
        hooks = replace(self._hooks(failures), has_paste_rule=lambda: True)

        output = _build_output(mode, windows.dispatcher, hooks=hooks)
        output.output("Meeting moved to Thursday.")

        windows.clipboard.set_text.assert_called_once_with("Meeting moved to Thursday. ")
        windows.keys.send_paste.assert_not_called()
        windows.preserver.restore.assert_not_called()
        assert [reason for reason, _ in failures] == reported

    def test_an_app_with_a_paste_rule_is_pasted_into_without_looking_for_a_text_box(
        self, windows: SimpleNamespace,
    ) -> None:
        failures: list = []
        hooks = replace(
            self._hooks(failures, method=lambda: PasteMethod.SHIFT_INSERT), has_paste_rule=lambda: True,
        )
        windows.text_field_focused.return_value = False

        _build_output(OutputMode.DIRECT_PASTE, windows.dispatcher, hooks=hooks).output("git status")

        windows.keys.send_paste.assert_called_once_with(PasteMethod.SHIFT_INSERT, "git status")
        assert failures == []

    @pytest.mark.parametrize("program", ["skryb.exe", "skryb-ui.exe"])
    @pytest.mark.parametrize("box_chosen", [True, False])
    def test_skrybs_own_window_is_pasted_into_only_with_a_text_box_chosen_whatever_its_rule_says(
        self, windows: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, program: str, box_chosen: bool,
    ) -> None:
        failures: list = []
        hooks = replace(self._hooks(failures), has_paste_rule=lambda: True)
        monkeypatch.setattr("skryb.bootstrap._foreground_process", lambda: program)
        windows.text_field_focused.return_value = box_chosen

        _build_output(OutputMode.DIRECT_PASTE, windows.dispatcher, hooks=hooks).output("Buy oat milk and lemons.")

        windows.text_field_focused.assert_called_once_with(in_skryb=True)
        assert windows.keys.send_paste.called is box_chosen
        assert [reason for reason, _ in failures] == ([] if box_chosen else ["no_text_field"])

    def test_an_app_told_to_always_be_pasted_into_still_is_after_a_restart(self, tmp_path: Path) -> None:
        path = tmp_path / "config.json"
        config = JsonConfigAdapter(path)
        config.load()
        config.set("output.paste_method_overrides", {"vmconnect.exe": "type"})
        assert bootstrap._foreground_has_paste_rule(config) is False

        bootstrap._always_paste_in(config, "notepad.exe")

        restarted = JsonConfigAdapter(path)
        restarted.load()
        assert bootstrap._foreground_has_paste_rule(restarted) is True
        assert restarted.get("output.paste_method_overrides") == {"vmconnect.exe": "type", "notepad.exe": "ctrl_v"}

    def test_a_failed_paste_is_reported_with_the_app_it_was_meant_for(self) -> None:
        bus = SimpleEventBus()
        reported: list[DeliveryFailedEvent] = []
        bus.subscribe(DeliveryFailedEvent, reported.append)

        bootstrap._publish_delivery_failure(bus, DeliveryFailure.NO_TEXT_FIELD, "Buy milk. ")

        assert [(event.reason, event.process) for event in reported] == [("no_text_field", "notepad.exe")]

    @pytest.mark.parametrize("mode", list(OutputMode))
    def test_a_clipboard_that_stays_busy_is_reported_in_every_mode_and_the_dictation_can_be_pasted_later(
        self, windows: SimpleNamespace, mode: OutputMode,
    ) -> None:
        failures: list = []
        hooks = self._hooks(failures)
        windows.clipboard.set_text.side_effect = ClipboardWriteError("Another app is using the clipboard.")

        output = _build_output(mode, windows.dispatcher, hooks=hooks)
        output.output("Meeting moved to Thursday.")

        assert failures == [("clipboard_busy", "Meeting moved to Thursday. ")]
        windows.keys.send_paste.assert_not_called()
        windows.clipboard.set_text.side_effect = None
        assert hooks.last_dictation.paste() is True
        assert windows.clipboard.set_text.call_args == call("Meeting moved to Thursday. ")
        assert len(failures) == 1

    @pytest.mark.parametrize("live", [True, False], ids=["live text", "copying the last dictation"])
    def test_a_clipboard_that_stays_busy_is_told_for_live_text_and_copying_too_once_the_window_thread_finds_out(
        self, windows: SimpleNamespace, live: bool,
    ) -> None:
        told: list[str] = []
        wake_up: list[Callable[[], None]] = []
        window_thread = TkGuiThreadDispatcher(
            SimpleNamespace(wake=lambda: None, pump_once=lambda _wait: False, set_wake_callback=wake_up.append),
        )
        hooks = replace(self._hooks([]), on_clipboard_failed=lambda error: told.append(str(error)))
        windows.clipboard.set_text.side_effect = ClipboardWriteError("Another app is using the clipboard.")

        output = _build_output(
            OutputMode.DIRECT_PASTE, window_thread,
            pipeline_mode=PipelineMode.STREAMING if live else PipelineMode.BATCH, hooks=hooks,
        )
        if live:
            output.output("Zoë, the figures")
        else:
            hooks.last_dictation.remember("Zoë, the figures are in cell B12. ")
            hooks.last_dictation.copy()
        assert told == []
        wake_up[0]()

        assert told == ["Another app is using the clipboard."]
        windows.keys.send_paste.assert_not_called()

    def test_clipboard_only_and_streaming_never_ask_about_text_fields(self, windows: SimpleNamespace) -> None:
        hooks = self._hooks([])

        _build_output(OutputMode.CLIPBOARD_ONLY, windows.dispatcher, hooks=hooks).output("Buy milk.")
        _build_output(
            OutputMode.DIRECT_PASTE, windows.dispatcher, pipeline_mode=PipelineMode.STREAMING, hooks=hooks,
        ).output("buy milk")
        windows.text_field_focused.assert_not_called()

        _build_output(OutputMode.DIRECT_PASTE, windows.dispatcher, hooks=hooks).output("Buy milk.")
        windows.text_field_focused.assert_called_once_with()

    def test_a_changed_retention_restarts_history_pruning(self):
        pruner = MagicMock()
        changes = ChangeSet(
            engine_reload_required=False, hotkey_changed=False, output_changed=False,
            history_retention_changed=True,
        )

        apply_settings(
            changes, FakeConfig(), MagicMock(), MagicMock(), gui_dispatcher=MagicMock(),
            history_pruner=pruner,
        )

        pruner.prune_now.assert_called_once_with()

    def test_an_unchanged_retention_prunes_nothing(self):
        pruner = MagicMock()
        changes = ChangeSet(
            engine_reload_required=False, hotkey_changed=False, output_changed=False,
        )

        apply_settings(
            changes, FakeConfig(), MagicMock(), MagicMock(), gui_dispatcher=MagicMock(),
            history_pruner=pruner,
        )

        pruner.prune_now.assert_not_called()


def _draft(**overrides):
    from skryb.output.output_mode import OutputMode
    from skryb.settings.settings_draft import SettingsDraft

    fields = {
        "model_size": "qwen3-asr-1.7b",
        "language": "en",
        "device": "auto",
        "engine": "auto",
        "output_mode": OutputMode.DIRECT_PASTE,
    }
    fields.update(overrides)
    return SettingsDraft(**fields)


def test_the_settings_window_is_told_once_when_dictation_moves_to_the_npu_by_itself() -> None:
    stop = threading.Event()
    readings = iter([("CPU", "Preparing the NPU"), ("CPU", "Preparing the NPU"), ("NPU", None), ("NPU", None), ("NPU", None)])
    published: list[str] = []

    def device() -> tuple[str | None, str | None]:
        reading = next(readings, None)
        if reading is None:
            stop.set()
            return "NPU", None
        return reading

    bootstrap._publish_device_changes(device, lambda: published.append("app"), stop, every=0)

    assert published == ["app"]


@pytest.mark.parametrize(("written", "asked_for"), [
    (None, [600.0]), (45, [45.0]), (0, []), (-1, []), ("soon", [600.0]), (True, [600.0]),
])
def test_the_model_rests_after_ten_quiet_minutes_unless_the_settings_file_says_otherwise(
    tmp_path: Path, written: object, asked_for: list[float],
) -> None:
    config = JsonConfigAdapter(tmp_path / "config.json")
    if written is not None:
        config.set("transcription.rest_after_idle_seconds", written)
    stop = threading.Event()
    rests: list[tuple[float, bool]] = []
    window_looks: list[int] = []
    use_case = SimpleNamespace(rest_engine_if_quiet=lambda seconds, in_meeting: rests.append((seconds, in_meeting)))
    looks = iter([False, False, True])
    stop.wait = lambda _seconds: next(looks)

    bootstrap._rest_when_quiet(use_case, config, iter([False, True]).__next__, lambda: window_looks.append(1), stop)

    assert rests == [(seconds, in_meeting) for seconds, in_meeting in zip(asked_for * 2, (False, True), strict=False)]
    assert len(window_looks) == 2  # the closed window has its own ten minutes, whatever the model does


def test_the_model_that_loads_at_the_start_cannot_be_deleted_by_picking_another_one_first(tmp_path: Path) -> None:
    config = FakeConfig({"transcription.model_size": "parakeet-ultra"})
    manager, bus = FakeModelManager(installed={"parakeet-ultra": True}), SimpleEventBus()
    service = bootstrap._build_settings_service(
        config=config, paths=AppPaths(base=tmp_path), event_bus=bus, model_manager=manager, use_case=MagicMock(),
        action_dispatcher=MagicMock(), state_machine=AppStateMachine(bus), registry=build_engine_registry(),
        hardware_detector=FakeHardwareDetector(), license_policy=AllowAllLicensePolicy(), diagnostics=MagicMock(),
    )
    config.set("transcription.model_size", "qwen3-asr-1.7b")

    with pytest.raises(ValueError):
        service.delete_model("parakeet-ultra")

    assert manager.delete_calls == []


def test_a_model_or_a_window_that_could_not_be_sent_to_rest_is_looked_at_again_a_minute_later() -> None:
    use_case, rest_window = MagicMock(), MagicMock(side_effect=[None, OSError("access is denied"), None])
    use_case.rest_engine_if_quiet.side_effect = [OSError("exception: access violation reading 0x18"), None, None]
    config, stop = MagicMock(), MagicMock()
    config.get.return_value = 600.0
    stop.wait.side_effect = [False, False, False, True]

    bootstrap._rest_when_quiet(use_case, config, lambda: False, rest_window, stop)

    assert (use_case.rest_engine_if_quiet.call_count, rest_window.call_count) == (3, 3)


def test_the_urdu_model_kept_for_the_next_voice_note_makes_way_for_a_dictation_model_picked_in_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    given_back: list[str] = []
    monkeypatch.setattr("skryb.meetings.models.release_gpu", lambda: given_back.append("given back"))
    bus = SimpleEventBus()
    kept = bootstrap._urdu_model_between_files(bus)
    kept.keep(MagicMock())

    bus.publish(EngineLoadStartedEvent(model_name="qwen3-asr-1.7b"))

    assert given_back == ["given back"] and kept.take() is None


class TestADictationThatNeverGotItsText:
    """It is in the folder "unfinished" when Skryb starts again after a crash."""

    def _start(
        self, tmp_path: Path, *ages_in_days: float, dictating: tuple[bool, ...] = (False,), **config: object,
    ) -> tuple[SessionDiagnostics, list[DictationBroughtBackEvent], AppPaths]:
        paths = AppPaths(base=tmp_path)
        paths.ensure_dirs()
        session = paths.diagnostics_dir / "20261223T143000Z-0a1b2c3d"
        session.mkdir()
        paths.activate_session(session)
        folder = paths.diagnostics_dir / "unfinished"
        folder.mkdir()
        for number, days in enumerate(ages_in_days):
            path = folder / f"20261222T091500Z-9f8e7d6c-{number:04d}.pcm"
            path.write_bytes(np.full((number + 1) * 16000, 3000, "<i2").tobytes())
            os.utime(path, (time.time() - days * 86400,) * 2)
        settings = FakeConfig({
            "diagnostics.capture_content": True, "transcription.engine": "native_qwen3_asr", "transcription.device": "cpu",
            **config,
        })
        diagnostics = SessionDiagnostics(paths, settings, build_engine_registry(), FakeHardwareDetector(), defer_startup_io=True)
        use_case, bus, told = MagicMock(), SimpleEventBus(), []
        use_case.is_dictating.side_effect = dictating
        bus.subscribe(DictationBroughtBackEvent, told.append)
        bootstrap._bring_back_unfinished(settings, paths, diagnostics, use_case, bus)
        assert use_case.is_dictating.call_count in (0, len(dictating))
        return diagnostics, told, paths

    def test_it_is_offered_once_and_only_when_nobody_dictates(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        waited: list[float] = []
        monkeypatch.setattr("skryb.bootstrap.time.sleep", waited.append)

        _, told, paths = self._start(tmp_path, 0.1, dictating=(True, True, False))

        event, = told
        entry, = load_history(paths.diagnostics_dir)
        assert waited == [1.0, 1.0]
        assert (event.recording, event.audio_seconds) == (entry.audio_path, 1.0)
        assert entry.error == "Skryb closed before it wrote this down."
        assert list((paths.diagnostics_dir / "unfinished").iterdir()) == []

    def test_of_several_only_the_newest_is_offered_and_history_has_them_all(self, tmp_path: Path) -> None:
        _, told, paths = self._start(tmp_path, 3.0, 2.0, 0.5)

        assert [event.audio_seconds for event in told] == [3.0]
        assert [entry.audio_seconds for entry in load_history(paths.diagnostics_dir)] == [3.0, 2.0, 1.0]

    def test_somebody_who_no_longer_saves_their_dictations_hears_nothing_and_it_is_deleted(self, tmp_path: Path) -> None:
        _, told, paths = self._start(tmp_path, 0.1, 0.1, **{"diagnostics.capture_content": False})

        assert told == [] and load_history(paths.diagnostics_dir) == []
        assert list((paths.diagnostics_dir / "unfinished").iterdir()) == []

    def test_what_is_older_than_somebody_keeps_their_history_is_deleted_and_not_offered(self, tmp_path: Path) -> None:
        _, told, paths = self._start(tmp_path, 7.5, 6.5, 8.0, **{"history.retention_days": 7})

        assert [event.audio_seconds for event in told] == [2.0]
        assert [entry.audio_seconds for entry in load_history(paths.diagnostics_dir)] == [2.0]
        assert list((paths.diagnostics_dir / "unfinished").iterdir()) == []

    @pytest.mark.parametrize("saving", [True, False])
    def test_it_goes_at_once_when_save_my_dictations_is_switched_off(self, tmp_path: Path, saving: bool) -> None:
        left = tmp_path / "unfinished" / "20261222T091500Z-9f8e7d6c-0001.pcm"
        left.parent.mkdir()
        left.write_bytes(b"\x01\x02" * 16000)
        changes = ChangeSet(engine_reload_required=False, hotkey_changed=False, output_changed=False, diagnostics_changed=True)

        apply_settings(
            changes, FakeConfig({"diagnostics.capture_content": saving}), MagicMock(), MagicMock(), gui_dispatcher=MagicMock(),
            diagnostics_dir=tmp_path,
        )

        for thread in threading.enumerate():
            if thread.name == "unfinished-delete":
                thread.join(10)
        assert left.exists() is saving

    def test_the_file_of_a_recording_asks_whether_the_box_hides_its_letters_without_telling_the_paste_that_is_under_way(
        self, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(bootstrap, "read_caret_context", lambda: PASSWORD_BOX)
        monkeypatch.setattr(bootstrap._paste_memory, "in_password_box", False)

        assert bootstrap._caret_is_in_password_box()
        assert not bootstrap._paste_memory.in_password_box
        assert bootstrap._into_password_box() and bootstrap._paste_memory.in_password_box


def test_an_update_waits_for_a_dictation_and_for_a_meeting_until_its_last_line_is_written(tmp_path: Path) -> None:
    rig, use_case, last_line = MeetingRig(tmp_path), MagicMock(), threading.Event()
    use_case.is_dictating.return_value = False
    assert not bootstrap._still_writing(use_case, rig.recorder)

    rig.recorder.start()
    assert bootstrap._still_writing(use_case, rig.recorder)

    write = rig.models[-1].transcribe
    rig.models[-1].transcribe = lambda audio, context: last_line.wait(10) and write(audio, context)
    stopping = threading.Thread(target=rig.recorder.stop, daemon=True)
    stopping.start()
    stopping.join(0.3)
    assert not rig.recorder.is_recording()
    assert bootstrap._still_writing(use_case, rig.recorder)

    last_line.set()
    stopping.join(10)
    assert not bootstrap._still_writing(use_case, rig.recorder)

    use_case.is_dictating.return_value = True
    assert bootstrap._still_writing(use_case, rig.recorder)


@pytest.mark.parametrize(("in_meeting", "downloading", "update", "installing", "going_on"), [
    (False, False, None, False, False),
    (False, False, "ready", False, False),
    (False, False, "up_to_date", False, False),
    (False, False, "checking", False, False),
    (True, False, None, False, True),
    (False, True, "off", False, True),
    (False, False, "downloading", False, True),
    (False, False, "checking", True, True),
    (False, False, "installing", True, True),
])
def test_the_closed_window_stays_ready_only_while_a_meeting_a_download_or_an_update_is_under_way(
    in_meeting: bool, downloading: bool, update: str | None, installing: bool, going_on: bool,
) -> None:
    meetings = SimpleNamespace(live=lambda: "a-meeting" if in_meeting else None)
    hub = SimpleNamespace(is_downloading=lambda: downloading)
    updater = None if update is None else SimpleNamespace(
        status=lambda: UpdateStatus(state=update), is_installing=lambda: installing,
    )

    assert bootstrap._something_is_going_on(meetings, hub, updater) is going_on
