import importlib.util
import io
import itertools
import json
import logging
import os
import runpy
import subprocess
import sys
from collections.abc import Callable
from dataclasses import replace
from concurrent.futures import Future
from pathlib import Path
from types import ModuleType
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from tests.fakes.config import FakeConfig
from tests.fakes.installs import without, without_openvino
from skryb.core.events import DownloadCompletedEvent
from skryb.core.paths import AppPaths
from skryb.transcription import load_mark
from skryb.transcription.engine_factory import build_engine_registry
from skryb.transcription.engine_registry import EngineRegistry
from skryb.transcription.engine_types import HardwareProfile
from skryb.transcription.license_policy import LicensePolicy
from skryb.transcription.model_info import DEFAULT_MODEL
from skryb.transcription.cached_hardware_detector import (
    CachedHardwareDetector,
)
from skryb.__main__ import (
    _Startup,
    _apply_hf_cache_env_overrides,
    _apply_torch_env_overrides,
    _configured_model_installed,
    _hardware_without_pytorch,
    _model_to_start_with,
    _prepare_startup,
    _show_error,
    _start_engine_preload,
    _start_torch_prewarm_if_needed,
    _stderr_is_console,
    _take_instance_lock,
    _try_show_error_dialog,
    main,
    _parse_cli,
    _run,
)

windows_startup_only = pytest.mark.skipif(
    sys.platform != "win32",
    reason="drives the Windows startup chain: %APPDATA% and ctypes.windll",
)


@pytest.fixture(autouse=True)
def _app_folders_in_tmp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """``main()`` renames the real VoiceToText folders and writes a session log under %APPDATA%.

    Run on a developer's PC with the real variables, that moved their
    settings and models to Skryb's folders mid-session.
    """
    roaming, local = tmp_path / "Roaming", tmp_path / "Local"
    monkeypatch.setenv("APPDATA", str(roaming))
    monkeypatch.setenv("LOCALAPPDATA", str(local))
    return tmp_path


def test_running_main_leaves_the_real_voicetotext_folders_alone(tmp_path: Path) -> None:
    old = tmp_path / "Roaming" / "VoiceToText"
    old.mkdir(parents=True)
    (old / "config.json").write_text("{}", encoding="utf-8")

    with (
        patch.object(sys, "argv", ["skryb", "--doctor"]),
        patch("sys.stdout", io.StringIO()),
        patch("skryb.__main__._run"),
        patch("skryb.diagnostics.doctor.run_doctor", return_value="ok"),
        pytest.raises(SystemExit),
    ):
        main()

    assert os.environ["APPDATA"] == str(tmp_path / "Roaming")
    assert (tmp_path / "Roaming" / "Skryb" / "config.json").exists()


def _startup(
    registry: EngineRegistry | None = None,
    await_torch_prewarm: Callable[[], None] = lambda: None,
) -> _Startup:
    config = MagicMock()
    config.get.return_value = "parakeet-ultra"
    return _Startup(
        config=config,
        model_was_configured=True,
        registry=registry or MagicMock(name="registry"),
        await_torch_prewarm=await_torch_prewarm,
    )


def _torch_free_registry() -> EngineRegistry:
    """The shipped registry with every engine declaring no torch."""
    return EngineRegistry(
        descriptors=[
            replace(descriptor, requires_torch=False)
            for descriptor in build_engine_registry().all_descriptors()
        ],
        builders={},
    )


def _resolved_prewarm() -> Future[ModuleType]:
    prewarm: Future[ModuleType] = Future()
    prewarm.set_result(ModuleType("torch"))
    return prewarm


class TestStartingTheEnginePreload:
    """Which launches start loading the model before the tray is built."""

    @staticmethod
    def _start(settings: dict[str, object], tmp_path: Path) -> tuple[object, MagicMock]:
        config = FakeConfig({
            "transcription.model_size": "qwen3-asr-1.7b",
            "transcription.engine": "native_qwen3_asr",
            "transcription.language": "en",
            "transcription.mode": "batch",
            **settings,
        })
        with patch(
            "skryb.transcription.engine_preload.EnginePreload.start",
        ) as start:
            result = _start_engine_preload(
                config, SimpleNamespace(models_dir=tmp_path),
                build_engine_registry(), MagicMock(), MagicMock(),
            )
        return result, start

    def test_a_ctranslate2_batch_launch_starts_the_preload(self, tmp_path) -> None:
        result, start = self._start({}, tmp_path)

        start.assert_called_once()
        assert result is start.return_value

    def test_streaming_mode_leaves_the_load_to_the_tray(self, tmp_path) -> None:
        result, start = self._start({"transcription.mode": "streaming"}, tmp_path)

        assert result is None
        start.assert_not_called()

    @pytest.mark.parametrize("legacy_language", [None, "auto", "sv", "ur"])
    def test_a_legacy_language_the_tray_will_migrate_leaves_the_load_to_the_tray(
        self, legacy_language, tmp_path,
    ) -> None:
        result, start = self._start(
            {"transcription.language": legacy_language}, tmp_path,
        )

        assert result is None
        start.assert_not_called()

    def test_a_torch_engine_leaves_the_load_to_the_tray(self, tmp_path) -> None:
        result, start = self._start(
            {
                "transcription.model_size": "parakeet-ultra",
                "transcription.engine": "nano_parakeet",
            },
            tmp_path,
        )

        assert result is None
        start.assert_not_called()

    def test_the_preload_builds_the_engine_for_the_active_model(self, tmp_path) -> None:
        with patch(
            "skryb.transcription.engine_factory.create_engine_for_active_model",
        ) as create:
            _result, start = self._start({}, tmp_path)
            build = start.call_args.args[0]
            assert build() is create.return_value

        assert create.call_args.args[0].get("transcription.model_size") == (
            "qwen3-asr-1.7b"
        )


class TestReadingTheSettingsAtTheStart:
    @staticmethod
    def _started_with(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, transcription: dict[str, object],
        card: HardwareProfile | None = None, downloaded: tuple[str, ...] = (),
    ) -> _Startup:
        monkeypatch.setattr("skryb.__main__._hardware_without_pytorch", lambda _config: card)
        monkeypatch.setattr("skryb.__main__._start_torch_prewarm_if_needed", lambda *_: lambda: None)
        monkeypatch.setattr(
            "skryb.transcription.engine_factory.engines_with_model_on_disk",
            lambda model, _models_dir: frozenset(model.compatible_engines if model.name in downloaded else ()),
        )
        paths = AppPaths(base=tmp_path)
        paths.config_path.write_text(json.dumps({"transcription": transcription}), encoding="utf-8")
        return _prepare_startup(paths)

    @pytest.mark.parametrize(("card", "downloaded", "kept"), [
        (HardwareProfile("amd_rocm", "AMD Radeon RX 7800 XT", "gfx1101"), ("qwen3-asr-1.7b", "phonon-2.5-english"), "qwen3-asr-1.7b"),
        (HardwareProfile("nvidia_cuda", "NVIDIA GeForce RTX 4070", "sm_89"), ("parakeet-ultra",), "parakeet-ultra"),
        (HardwareProfile("cpu", "Intel Core i5-1240P", None), ("phonon-2.5-english",), "phonon-2.5-english"),
        (None, (), "phonon-2.5-english"),
    ])
    def test_who_used_crisperwhisper_goes_on_with_a_model_that_is_already_here(
        self, tmp_path, monkeypatch, card, downloaded, kept,
    ) -> None:
        startup = self._started_with(
            tmp_path, monkeypatch, {"model_size": "crisperwhisper-2.0-turbo", "engine": "crisperwhisper"}, card, downloaded,
        )

        assert startup.config.get("transcription.model_size") == kept
        assert startup.config.get("transcription.engine") == "auto"
        assert startup.model_was_configured is True

    @pytest.mark.parametrize("model", [None, 5, [], {"name": "parakeet-ultra"}])
    @pytest.mark.parametrize("engine", [None, 5, [], "no_such_engine"])
    def test_a_model_and_an_engine_that_are_not_names_count_as_not_picked_yet(
        self, tmp_path, monkeypatch, model, engine,
    ) -> None:
        startup = self._started_with(tmp_path, monkeypatch, {"model_size": model, "engine": engine})

        assert startup.model_was_configured is False
        assert startup.config.get("transcription.engine") == "auto"

    def test_the_model_somebody_picked_is_the_one_that_starts(self, tmp_path, monkeypatch) -> None:
        monkeypatch.setattr("skryb.transcription.engine_factory.native_engine_dll", lambda cuda=False: tmp_path / "qasr.dll")
        startup = self._started_with(tmp_path, monkeypatch, {"model_size": "jais-asr", "engine": "native_jais_asr"})

        assert startup.model_was_configured is True
        assert startup.config.get("transcription.model_size") == "jais-asr"
        assert startup.config.get("transcription.engine") == "native_jais_asr"


@pytest.mark.parametrize(("hardware", "windows", "model"), [
    (HardwareProfile("amd_rocm", "AMD Radeon RX 9060 XT", "gfx1200"), {"en"}, "cohere-transcribe-2.0-nano"),
    (HardwareProfile("nvidia_cuda", "NVIDIA GeForce RTX 4070", "sm_89"), {"de"}, "parakeet-ultra"),
    (HardwareProfile("amd_rocm", "AMD Radeon RX 9060 XT", "gfx1200"), {"cs", "en"}, "parakeet-ultra"),
    (HardwareProfile("amd_rocm", "AMD Radeon VII", "gfx906"), {"en"}, "parakeet-ultra"),
    (HardwareProfile("cpu", "Intel Core i5-1240P", None), {"en"}, "phonon-2.5-english"),
])
def test_a_new_install_starts_with_the_model_for_its_card_and_windows_language(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, hardware: HardwareProfile, windows: set[str], model: str,
) -> None:
    monkeypatch.setattr("skryb.transcription.engine_factory.native_engine_dll", lambda cuda=False: tmp_path / "qasr.dll")
    monkeypatch.setattr("skryb.transcription.engine_factory.native_cpu_dll", lambda engine: tmp_path / f"{engine}_cpu_avx2.dll")
    monkeypatch.setattr("skryb.core.win32_languages.windows_languages", lambda: windows)

    assert _model_to_start_with(hardware, build_engine_registry()) == model


class TestConfiguredModelInstalled:
    def test_should_return_true_when_model_present_on_disk(self):
        config = MagicMock()
        config.get.return_value = "parakeet-ultra"
        model_manager = MagicMock()
        model_manager.is_installed.return_value = True

        assert _configured_model_installed(config, model_manager) is True
        model_manager.is_installed.assert_called_once_with(
            "parakeet-ultra",
        )

    def test_should_return_false_when_model_missing_from_disk(self):
        config = MagicMock()
        config.get.return_value = "nemotron-speech-streaming-en-0.6b"
        model_manager = MagicMock()
        model_manager.is_installed.return_value = False

        assert _configured_model_installed(config, model_manager) is False
        model_manager.is_installed.assert_called_once_with(
            "nemotron-speech-streaming-en-0.6b",
        )

    def test_should_default_to_current_parakeet_when_config_missing(self):
        config = MagicMock()
        config.get.side_effect = lambda key, default=None: default
        model_manager = MagicMock()
        model_manager.is_installed.return_value = True

        _configured_model_installed(config, model_manager)

        model_manager.is_installed.assert_called_once_with(
            "parakeet-ultra",
        )


class TestApplyHfCacheEnvOverrides:
    def test_should_set_hf_hub_cache_to_app_models_dir(self, tmp_path):
        models_dir = tmp_path / "models"
        paths = MagicMock()
        paths.models_dir = models_dir

        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("HF_HUB_CACHE", None)
            _apply_hf_cache_env_overrides(paths)

            assert os.environ.get("HF_HUB_CACHE") == str(models_dir)

    def test_should_not_override_existing_user_value(self, tmp_path):
        paths = MagicMock()
        paths.models_dir = tmp_path / "models"

        with patch.dict(os.environ, {"HF_HUB_CACHE": "C:\\user\\custom\\hf"}):
            _apply_hf_cache_env_overrides(paths)

            assert os.environ.get("HF_HUB_CACHE") == "C:\\user\\custom\\hf"


class TestApplyTorchEnvOverrides:
    """Enable the AOTriton-based flash / mem-efficient attention path
    on AMD ROCm. The env var is a no-op on NVIDIA / CPU, so it is set
    unconditionally before torch is importable.
    """

    def test_should_enable_aotriton_experimental_for_amd_attention(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", None)

            _apply_torch_env_overrides()

            assert (
                os.environ.get("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL")
                == "1"
            )

    def test_amds_runtime_gives_graphics_memory_back_as_soon_as_a_model_lets_go_of_it(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("GPU_RESOURCE_CACHE_SIZE", None)

            _apply_torch_env_overrides()

            assert os.environ["GPU_RESOURCE_CACHE_SIZE"] == "0"

    def test_should_respect_user_override_of_aotriton_flag(self):
        with patch.dict(
            os.environ,
            {"TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL": "0"},
        ):
            _apply_torch_env_overrides()

            assert (
                os.environ.get("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL")
                == "0"
            )


@windows_startup_only
class TestDoctorCli:
    """``skryb --doctor`` must print the diagnostic report and
    exit before any Qt or engine code runs, so a user whose engine
    can't load can still get a usable report from the command line.
    """

    def test_should_print_doctor_report_when_doctor_flag_in_argv(self):
        captured = io.StringIO()
        with (
            patch.object(sys, "argv", ["skryb", "--doctor"]),
            patch("sys.stdout", captured),
            patch("skryb.__main__._run") as mock_run,
            patch(
                "skryb.diagnostics.doctor.run_doctor",
                return_value="[Python]\nok\n[Engine backends]\nok",
            ),
            pytest.raises(SystemExit) as exit_info,
        ):
            main()

        output = captured.getvalue()
        assert "[Python]" in output
        assert "[Engine backends]" in output
        assert exit_info.value.code == 0
        mock_run.assert_not_called()

    def test_the_report_can_be_saved_by_somebody_whose_name_is_in_another_alphabet(self):
        """Into a file, or to an agent, Python writes in the code page of the PC. The report has the user's folder in it."""
        saved = io.BytesIO()
        into_a_file = io.TextIOWrapper(saved, encoding="cp1252")
        with (
            patch.object(sys, "argv", ["skryb", "--doctor"]),
            patch("sys.stdout", into_a_file),
            patch("skryb.diagnostics.doctor.run_doctor", return_value="  executable: C:\\Users\\山本 Şule\\Skryb.exe"),
            pytest.raises(SystemExit) as exit_info,
        ):
            main()

        into_a_file.flush()
        assert exit_info.value.code == 0
        assert "山本 Şule" in saved.getvalue().decode("utf-8")

    def test_the_report_knows_the_libraries_that_a_skryb_up_to_035_has_left_here(self, capsys):
        with (
            patch.object(sys, "argv", ["skryb", "--doctor"]),
            patch("skryb.core.installed_versions.use_packages_of_035") as use_them,
            patch("skryb.diagnostics.doctor.run_doctor", side_effect=lambda: f"found them: {use_them.called}"),
            pytest.raises(SystemExit),
        ):
            main()

        assert "found them: True" in capsys.readouterr().out

    def test_should_call_run_when_doctor_flag_absent(self, tmp_path):
        prewarm: Future[ModuleType] = Future()
        prewarm.set_result(ModuleType("torch"))
        mutex = MagicMock()
        mutex.acquire.return_value = True
        with (
            patch.object(sys, "argv", ["skryb"]),
            patch.dict(os.environ, {"APPDATA": str(tmp_path)}),
            patch("skryb.__main__._run") as mock_run,
            patch(
                "skryb.core.torch_prewarm.start_torch_prewarm",
                return_value=prewarm,
            ),
            patch(
                "skryb.core.single_instance.SingleInstanceMutex",
                return_value=mutex,
            ),
        ):
            main()

        mock_run.assert_called_once()
        paths = mock_run.call_args.args[0]
        assert paths.session_log_path.parent.parent == paths.diagnostics_dir
        assert paths.session_log_path.exists()
        mutex.release.assert_called_once()


@windows_startup_only
def test_a_start_that_fails_closes_skryb_at_once_as_its_model_may_be_loading_on_the_card() -> None:
    with (
        patch.object(sys, "argv", ["skryb"]),
        patch("skryb.core.single_instance.SingleInstanceMutex"),
        patch("skryb.__main__._prepare_startup"),
        patch("skryb.__main__._run", side_effect=RuntimeError("the tray icon couldn't be drawn")),
        patch("skryb.__main__._show_error") as shown,
        patch("skryb.tray.app._exit_now") as exit_now,
    ):
        main()

    assert "the tray icon couldn't be drawn" in shown.call_args.args[0]
    exit_now.assert_called_once_with(1)


class TestMaintenanceStartupIsolation:
    @windows_startup_only
    @pytest.mark.parametrize(
        ("flag", "target"),
        [
            ("--create-shortcut", "create_shortcut"),
            ("--enable-autostart", "enable_autostart"),
            ("--disable-autostart", "disable_autostart"),
        ],
    )
    def test_should_exit_before_tk_prewarm_mutex_and_run(
        self,
        flag: str,
        target: str,
    ) -> None:
        with (
            patch.object(sys, "argv", ["skryb", flag]),
            patch(f"skryb.core.dev_install.{target}", return_value=(True, "ok")),
            patch("skryb.__main__._run") as run,
            patch("skryb.core.torch_prewarm.start_torch_prewarm") as prewarm,
            patch("skryb.core.single_instance.SingleInstanceMutex") as mutex,
            patch("tkinter.Tk") as tk,
            pytest.raises(SystemExit) as exit_info,
        ):
            main()

        assert exit_info.value.code == 0
        run.assert_not_called()
        prewarm.assert_not_called()
        mutex.assert_not_called()
        tk.assert_not_called()

    def test_should_reject_multiple_maintenance_flags(self) -> None:
        with pytest.raises(SystemExit) as exit_info:
            _parse_cli(["--doctor", "--create-shortcut"])

        assert exit_info.value.code == 2


@windows_startup_only
class TestBindingStartupOrder:
    """``_run`` builds everything it can before anything touches the GPU.

    Hardware detection is the expensive step - the probe imports torch -
    so ``_run`` only hands the detector on. Nothing here may call it.
    """

    def test_should_build_the_app_without_ever_probing_hardware(self) -> None:
        timeline: list[str] = []
        root = MagicMock()
        manager = MagicMock()
        manager.is_installed.return_value = True
        app = MagicMock()
        api_server = MagicMock()
        paths = SimpleNamespace(
            config_path=Path("config.json"),
            models_dir=Path("models"),
            is_first_run=lambda: False,
        )
        startup = _startup(
            await_torch_prewarm=lambda: timeline.append("await-prewarm"),
        )
        preload = MagicMock()

        with (
            patch(
                "skryb.__main__._start_engine_preload",
                side_effect=lambda *_args: timeline.append("preload") or preload,
            ),
            patch(
                "skryb.core.win32_event_loop.create_gui_loop",
                side_effect=lambda: timeline.append("loop") or root,
            ),
            patch(
                "skryb.__main__._start_api_server",
                side_effect=lambda _bus: timeline.append("api-server") or api_server,
            ),
            patch(
                "skryb.downloads.download_manager.DownloadManager",
                side_effect=lambda **_kwargs: timeline.append("downloads")
                or MagicMock(),
            ),
            patch(
                "skryb.transcription.engine_factory.create_model_manager",
                side_effect=lambda *_args: timeline.append("manager") or manager,
            ),
            patch(
                "skryb.transcription.torch_hardware_detector."
                "TorchHardwareDetector.detect",
            ) as detect,
            patch(
                "skryb.bootstrap.build_app",
                side_effect=lambda *_args, **_kwargs: timeline.append("build-app")
                or app,
            ) as build_app,
            patch("skryb.core.single_instance.LaunchSignal"),
        ):
            _run(paths, startup)

        # The model starts loading before the window and the tray, which
        # are built while it loads.
        assert timeline == [
            "api-server",
            "downloads",
            "await-prewarm",
            "manager",
            "preload",
            "loop",
            "build-app",
        ]
        assert build_app.call_args.kwargs["preload"] is preload
        # A fresh launch looks for newer code once the tray is up.
        assert build_app.call_args.kwargs["check_for_updates"] is True
        assert build_app.call_args.kwargs["second_launches"] is not None
        detect.assert_not_called()
        assert build_app.call_args.kwargs["registry"] is startup.registry
        assert build_app.call_args.kwargs["api_server"] is api_server
        assert isinstance(
            build_app.call_args.kwargs["hardware_detector"],
            CachedHardwareDetector,
        )
        app.run.assert_called_once_with()


# No model is installed under this path, so selection falls back to the
# top of the ranking - which is what the gate has to answer about.
_NO_MODELS_DIR = Path("nonexistent-models")


class TestTorchPrewarmGate:
    """Torch costs over a second to import, so a launch that will not use
    it must not start the prewarm at all. The engine descriptor is the
    only thing asked - importing the engine to find out would cost the
    very second the gate is protecting.
    """

    def test_should_prewarm_when_the_selected_engine_needs_torch(self) -> None:
        config = FakeConfig({"transcription.model_size": DEFAULT_MODEL})

        with patch(
            "skryb.core.torch_prewarm.start_torch_prewarm",
            return_value=_resolved_prewarm(),
        ) as start:
            wait = _start_torch_prewarm_if_needed(
                config, build_engine_registry(), _NO_MODELS_DIR, None,
            )
            wait()

        start.assert_called_once_with()

    def test_should_skip_prewarm_when_no_selectable_engine_needs_torch(
        self,
    ) -> None:
        config = FakeConfig({"transcription.model_size": DEFAULT_MODEL})

        with patch(
            "skryb.core.torch_prewarm.start_torch_prewarm",
        ) as start:
            wait = _start_torch_prewarm_if_needed(
                config, _torch_free_registry(), _NO_MODELS_DIR, None,
            )
            wait()

        start.assert_not_called()

    def test_should_prewarm_for_an_explicitly_configured_torch_engine(
        self,
    ) -> None:
        config = FakeConfig(
            {
                "transcription.model_size": DEFAULT_MODEL,
                "transcription.engine": "qwen3_asr",
            }
        )

        with patch(
            "skryb.core.torch_prewarm.start_torch_prewarm",
            return_value=_resolved_prewarm(),
        ) as start:
            _start_torch_prewarm_if_needed(
                config, build_engine_registry(), _NO_MODELS_DIR, None,
            )

        start.assert_called_once_with()

    def test_should_prewarm_when_the_configured_model_is_unknown(self) -> None:
        # A config that predates a catalogue migration must not be able to
        # talk startup out of an import its engine will need.
        config = FakeConfig({"transcription.model_size": "retired-model"})

        with patch(
            "skryb.core.torch_prewarm.start_torch_prewarm",
            return_value=_resolved_prewarm(),
        ) as start:
            _start_torch_prewarm_if_needed(
                config, build_engine_registry(), _NO_MODELS_DIR, None,
            )

        start.assert_called_once_with()


def test_what_the_start_says_reaches_the_session_log_although_the_app_runs_this_module_under_another_name(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(logging.getLogger("skryb"), "propagate", True)  # caplog listens at the root; the real log doesn't
    as_the_app_runs_it = runpy.run_path(sys.modules[main.__module__].__file__, run_name="not skryb.something")

    with caplog.at_level(logging.INFO, logger="skryb"):  # the logger the session log listens to
        as_the_app_runs_it["_start_torch_prewarm_if_needed"](
            FakeConfig({"transcription.model_size": DEFAULT_MODEL}), _torch_free_registry(), _NO_MODELS_DIR, None,
        )

    assert "Torch prewarm skipped" in caplog.text


@windows_startup_only
def test_the_first_start_on_a_pc_without_a_graphics_card_doesnt_wait_for_pytorch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("skryb.transcription.driver_hardware_detector.gpu_pytorch_installed", lambda: False)
    monkeypatch.setattr("skryb.core.torch_prewarm.start_torch_prewarm", lambda: pytest.fail("PyTorch was loaded"))

    startup = _prepare_startup(AppPaths(base=tmp_path))

    assert not startup.model_was_configured
    assert _hardware_without_pytorch(startup.config).kind == "cpu"


@pytest.mark.parametrize("model_is_still_here", [True, False])
def test_a_start_finds_the_pytorch_that_a_model_brought_along_unless_that_model_is_gone(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, model_is_still_here: bool,
) -> None:
    card = HardwareProfile("amd_rocm", "AMD Radeon RX 7800 XT", "gfx1101")
    monkeypatch.setattr("skryb.__main__._hardware_without_pytorch", lambda _config: card)
    monkeypatch.setattr("skryb.transcription.pytorch_files.FOR_THIS_PYTHON", True)
    monkeypatch.setattr("skryb.transcription.pytorch_files.pytorch_runs_on", lambda _hardware: False)  # the installed one
    monkeypatch.setattr(sys, "path", list(sys.path))
    brought = tmp_path / "models" / "pytorch" / "amd_rocm"
    (brought / "torch").mkdir(parents=True)
    (brought / "torch" / "__init__.py").touch()
    if model_is_still_here:
        (tmp_path / "models" / "models--nvidia--nemotron-speech-streaming-en-0.6b").mkdir()

    with patch("skryb.core.torch_prewarm.start_torch_prewarm", return_value=_resolved_prewarm()):
        _prepare_startup(SimpleNamespace(config_path=tmp_path / "config.json", models_dir=tmp_path / "models"))

    assert (str(brought) in sys.path) is model_is_still_here


@pytest.mark.parametrize(("picked", "after"), [("openvino_parakeet", "auto"), ("nemotron_streaming", "nemotron_streaming"), ("auto", "auto")])
def test_a_way_to_run_that_a_new_install_no_longer_has_goes_back_to_automatic_for_good(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, picked: str, after: str,
) -> None:
    monkeypatch.setattr("skryb.__main__._hardware_without_pytorch", lambda _config: None)
    paths = SimpleNamespace(config_path=tmp_path / "config.json", models_dir=tmp_path / "models")
    paths.config_path.write_text(json.dumps({"transcription": {"engine": picked, "model_size": DEFAULT_MODEL}}), encoding="utf-8")

    with without_openvino(), patch("skryb.core.torch_prewarm.start_torch_prewarm", return_value=_resolved_prewarm()):
        startup = _prepare_startup(paths)

    assert startup.config.get("transcription.engine") == after
    assert json.loads(paths.config_path.read_text(encoding="utf-8"))["transcription"]["engine"] == after


@windows_startup_only
def test_pytorch_is_kept_off_a_card_that_crashed_its_driver_for_the_whole_run(monkeypatch: pytest.MonkeyPatch) -> None:
    crashed = HardwareProfile("cpu", "CPU", None, problem="Skryb isn't using your AMD Radeon RX 6800 XT, because its driver crashed.")
    monkeypatch.setattr("skryb.transcription.driver_hardware_detector.checked_card", lambda: crashed)
    for variable in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES"):
        monkeypatch.setenv(variable, "0")

    assert replace(_hardware_without_pytorch(FakeConfig()), npu=None) == crashed
    assert (os.environ["CUDA_VISIBLE_DEVICES"], os.environ["HIP_VISIBLE_DEVICES"]) == ("-1,skryb", "-1,skryb")


@windows_startup_only
def test_a_card_that_takes_skryb_down_as_the_model_loads_is_left_alone_from_the_third_start(monkeypatch: pytest.MonkeyPatch) -> None:
    card = HardwareProfile("amd_rocm", "AMD Radeon RX 7800 XT", "gfx1101")
    driver = "AMD Radeon RX 7800 XT 32.0.1"
    monkeypatch.setattr("skryb.transcription.driver_hardware_detector.checked_card", lambda: card)
    monkeypatch.setattr("skryb.transcription.win32_display_adapters.display_adapter_fingerprint", lambda: driver)
    for variable in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES"):
        monkeypatch.setenv(variable, "0")  # and put back after the test
    config = FakeConfig()

    def start_that_crashes_while_loading(process_id: int) -> str:
        used = _hardware_without_pytorch(config).kind
        with load_mark._file().open("a") as starts:
            starts.write(f"{process_id}\n" * 2)  # Skryb.exe's early load and the app's own, in one process
        return used

    assert [start_that_crashes_while_loading(process_id) for process_id in (4100, 9204)] == ["amd_rocm", "amd_rocm"]
    left_alone = _hardware_without_pytorch(config)
    assert left_alone.kind == "cpu"
    assert left_alone.problem.startswith("Skryb isn't using your AMD Radeon RX 7800 XT, because its driver crashed")

    load_mark.clear()  # the processor loaded the model
    assert _hardware_without_pytorch(config) == left_alone
    driver = "AMD Radeon RX 7800 XT 32.0.2"
    assert _hardware_without_pytorch(config).kind == "amd_rocm"


_SETUP_CLOSED_WHILE_A_MODEL_DOWNLOADS = """
import sys, threading, time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from skryb.__main__ import _run
from skryb.downloads.download_manager import DownloadManager

class StuckDownload:
    job_id, total_bytes = "qwen3-asr-1.7b", 4_100_000_000
    started = threading.Event()
    def run(self, on_progress, cancel_event, pause_event):
        self.started.set()
        time.sleep(120)  # a read that never comes back

class Manager(DownloadManager):
    def __init__(self, **arguments):
        super().__init__(**arguments)
        Manager.made = self

def setup_closed(*_arguments, **_options):
    Manager.made.enqueue(StuckDownload())
    assert StuckDownload.started.wait(10)

folder = Path(sys.argv[1])
paths = SimpleNamespace(config_path=folder / "config.json", models_dir=folder, dictionary_path=folder / "dictionary.json",
                        diagnostics_dir=folder, is_first_run=lambda: True)
startup = SimpleNamespace(config=MagicMock(), registry=MagicMock(), model_was_configured=True, await_torch_prewarm=lambda: None)
model_manager = MagicMock()
model_manager.is_installed.return_value = False
with (
    patch("skryb.core.win32_event_loop.create_gui_loop", return_value=MagicMock()),
    patch("skryb.__main__._start_api_server"),
    patch("skryb.downloads.download_manager.DownloadManager", Manager),
    patch("skryb.transcription.engine_factory.create_model_manager", return_value=model_manager),
    patch("skryb.__main__._run_first_time_setup", setup_closed),
    patch("skryb.core.single_instance.LaunchSignal"),
):
    _run(paths, startup)
print("still here")
"""


@windows_startup_only
def test_closing_setup_while_a_model_downloads_ends_skryb_at_once(tmp_path: Path) -> None:
    """The next copy of Skryb would write to the same files, so this one can't stay behind, even for a stuck read."""
    ended = subprocess.run(
        [sys.executable, "-c", _SETUP_CLOSED_WHILE_A_MODEL_DOWNLOADS, str(tmp_path)],
        cwd=Path(__file__).parents[1], env={**os.environ, "LOCALAPPDATA": str(tmp_path), "APPDATA": str(tmp_path)},
        capture_output=True, text=True, timeout=60,
    )

    assert (ended.returncode, ended.stdout, ended.stderr) == (0, "", "")


@windows_startup_only
def test_an_engine_whose_libraries_a_download_has_just_brought_can_be_picked_without_a_restart(tmp_path: Path) -> None:
    paths = SimpleNamespace(
        config_path=tmp_path / "config.json", models_dir=tmp_path, dictionary_path=tmp_path / "dictionary.json",
        diagnostics_dir=tmp_path / "diagnostics", is_first_run=lambda: False,
    )
    with without("torch"):
        registry = build_engine_registry()
    _, _, build_app = _run_on_stand_ins(paths, _startup(registry))
    event_bus, on_the_page = build_app.call_args.kwargs["event_bus"], []
    # The Model page asks which engines there are as soon as it hears of the end of a download.
    event_bus.subscribe(DownloadCompletedEvent, lambda _event: on_the_page.append(registry.descriptor("nano_parakeet").available))
    assert not registry.descriptor("nano_parakeet").available

    with patch.object(importlib.util, "find_spec", return_value=MagicMock()):  # PyTorch is here now
        event_bus.publish(DownloadCompletedEvent(job_id="nemotron-speech-streaming-en-0.6b"))

    assert on_the_page == [True]


@windows_startup_only
def test_what_the_card_needs_comes_while_setup_is_open_and_setup_hears_of_it(tmp_path: Path) -> None:
    paths = SimpleNamespace(
        config_path=tmp_path / "config.json", models_dir=tmp_path, dictionary_path=tmp_path / "dictionary.json",
        diagnostics_dir=tmp_path / "diagnostics", is_first_run=lambda: True,
    )
    with patch("skryb.transcription.hardware_files.HardwareFiles") as files:
        _, setup, _ = _run_on_stand_ins(paths, _startup(build_engine_registry()))

    models_dir, _config, _detector, _registry, then = files.call_args.args
    assert models_dir == tmp_path
    files.return_value.bring.assert_called_once_with()
    then()
    setup.call_args.kwargs["api_server"].hub.publish.assert_called_once_with("hardware", {})


def _run_on_stand_ins(paths: AppPaths | SimpleNamespace, startup: _Startup) -> tuple[MagicMock, MagicMock, MagicMock]:
    """``_run`` with every model installed: how it built the model manager, setup and the app."""
    manager = MagicMock()
    manager.is_installed.return_value = True
    with (
        patch("skryb.core.win32_event_loop.create_gui_loop", return_value=MagicMock()),
        patch("skryb.__main__._start_api_server"),
        patch("skryb.__main__._start_engine_preload"),
        patch("skryb.downloads.download_manager.DownloadManager"),
        patch(
            "skryb.transcription.engine_factory.create_model_manager",
            return_value=manager,
        ) as create_model_manager,
        patch("skryb.__main__._run_first_time_setup") as first_run_setup,
        patch("skryb.bootstrap.build_app") as build_app,
        patch("skryb.core.single_instance.LaunchSignal"),
    ):
        _run(paths, startup)

    return create_model_manager, first_run_setup, build_app


@windows_startup_only
def test_after_settings_that_cant_be_read_skryb_opens_without_setup_and_can_say_where_the_old_file_is(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("skryb.__main__._hardware_without_pytorch", lambda _config: None)
    monkeypatch.setattr("skryb.__main__._start_torch_prewarm_if_needed", lambda *_: lambda: None)
    paths = AppPaths(base=tmp_path)
    paths.config_path.write_bytes(bytes(2048))

    _, first_run_setup, build_app = _run_on_stand_ins(paths, _prepare_startup(paths))

    first_run_setup.assert_not_called()
    assert (tmp_path / build_app.call_args.kwargs["old_settings"]).read_bytes() == bytes(2048)


@windows_startup_only
class TestOneLicensePolicyForTheProcess:
    """First-run setup and ``build_app`` each build their own model
    manager. Two policy instances would give them separate acceptance
    state, so a licence accepted during setup would be asked for again -
    or worse, silently missing - once the app proper starts.
    """

    def _run_with_first_time_setup(self, tmp_path: Path) -> tuple:
        paths = SimpleNamespace(
            config_path=Path("config.json"),
            models_dir=tmp_path,
            dictionary_path=tmp_path / "dictionary.json",
            diagnostics_dir=tmp_path / "diagnostics",
            is_first_run=lambda: True,
        )
        return _run_on_stand_ins(paths, _startup())

    def test_should_hand_the_same_policy_to_every_collaborator(
        self, tmp_path: Path,
    ) -> None:
        create_model_manager, first_run_setup, build_app = (
            self._run_with_first_time_setup(tmp_path)
        )

        policy = create_model_manager.call_args.args[2]
        assert isinstance(policy, LicensePolicy)
        assert first_run_setup.call_args.args[-1] is policy
        assert build_app.call_args.kwargs["license_policy"] is policy


class TestStderrIsConsole:
    def test_should_report_no_console_when_stderr_is_missing(self):
        with patch("sys.stderr", None):
            assert _stderr_is_console() is False

    def test_should_report_a_console_for_an_interactive_stderr(self):
        interactive = MagicMock()
        interactive.isatty.return_value = True

        with patch("sys.stderr", interactive):
            assert _stderr_is_console() is True


class TestShowError:
    def test_should_write_message_to_stderr(self):
        captured = io.StringIO()

        with (
            patch("sys.stderr", captured),
            patch("skryb.__main__._try_show_error_dialog"),
        ):
            _show_error("something broke")

        assert "something broke" in captured.getvalue()

    def test_should_still_show_dialog_when_stderr_is_missing(self):
        # A GUI launch (Skryb.exe from the Start Menu shortcut, pythonw) has no stdio.
        with (
            patch("sys.stderr", None),
            patch("skryb.__main__._try_show_error_dialog") as dialog,
        ):
            _show_error("something broke")

        dialog.assert_called_once_with("something broke")

    def test_dialog_should_swallow_errors_when_dialog_unavailable(self):
        # Best-effort: a failure showing the error dialog must not
        # propagate out of the crash-reporting path.
        with patch("ctypes.windll", side_effect=RuntimeError("no display"), create=True):
            _try_show_error_dialog("import failed")


class TestLaunchingWhileACopyIsRunning:
    """What a launch does when another copy already holds the lock."""

    def _launch(
        self,
        *,
        held: list[bool],
        answered: bool | list[bool] = False,
        ended: bool = False,
        restarting: bool = False,
        recorded: list[tuple[int, int]] | None = None,
    ):
        mutex = MagicMock()
        mutex.acquire.side_effect = [not still_held for still_held in held]
        paths = SimpleNamespace(config_path=Path("C:/Users/Zoë/AppData/Roaming/Skryb/config.json"))
        with (
            patch("skryb.core.single_instance.LaunchSignal") as signal,
            patch("skryb.core.single_instance.RunningCopy") as copy,
            patch("skryb.__main__._show_instance_conflict") as conflict,
        ):
            signal.return_value.ask.side_effect = answered if isinstance(answered, list) else itertools.repeat(answered)
            copy.return_value.end.return_value = ended
            copy.return_value.recorded.side_effect = recorded or itertools.repeat((4321, 1))
            took_lock = _take_instance_lock(mutex, paths, restarting=restarting)
        return took_lock, mutex, signal.return_value, copy, conflict

    def test_the_first_copy_takes_the_lock_and_records_itself(self) -> None:
        took_lock, _mutex, signal, copy, conflict = self._launch(held=[False])

        assert took_lock is True
        copy.assert_called_once_with(
            Path("C:/Users/Zoë/AppData/Roaming/Skryb/running.pid"),
        )
        copy.return_value.record.assert_called_once_with()
        signal.ask.assert_not_called()
        conflict.assert_not_called()

    def test_a_second_launch_is_handed_to_the_copy_running_when_it_answers(self) -> None:
        took_lock, _mutex, signal, copy, conflict = self._launch(held=[True], answered=True)

        assert took_lock is False
        signal.ask.assert_called_once()
        copy.return_value.end.assert_not_called()
        conflict.assert_not_called()

    def test_the_place_of_a_copy_that_closes_while_it_is_asked_is_taken_and_nobody_is_ended(self) -> None:
        took_lock, mutex, signal, copy, conflict = self._launch(held=[True, False, False])

        assert took_lock is True
        assert signal.ask.call_args.kwargs["give_up"] is mutex.acquire
        copy.return_value.end.assert_not_called()
        copy.return_value.record.assert_called_once_with()
        conflict.assert_not_called()

    def test_a_copy_that_never_answers_is_ended_and_replaced(self) -> None:
        took_lock, mutex, _signal, copy, conflict = self._launch(
            held=[True, True, False], answered=False, ended=True,
        )

        assert took_lock is True
        copy.return_value.end.assert_called_once_with((4321, 1))
        copy.return_value.record.assert_called_once_with()
        assert mutex.acquire.call_args.kwargs["wait_seconds"] > 0
        conflict.assert_not_called()

    def test_a_stuck_copy_that_cannot_be_ended_gets_the_conflict_message(self) -> None:
        took_lock, _mutex, _signal, copy, conflict = self._launch(
            held=[True, True, True], answered=False, ended=False,
        )

        assert took_lock is False
        copy.return_value.record.assert_not_called()
        conflict.assert_called_once_with()

    def test_a_copy_that_exits_on_its_own_while_unanswered_is_replaced(self) -> None:
        took_lock, mutex, _signal, copy, conflict = self._launch(
            held=[True, True, False], answered=False, ended=False,
        )

        assert took_lock is True
        assert mutex.acquire.call_args.kwargs["wait_seconds"] <= 1.0
        copy.return_value.record.assert_called_once_with()
        conflict.assert_not_called()

    def test_when_another_launch_has_replaced_the_stuck_copy_first_that_one_is_asked_and_never_ended(self) -> None:
        took_lock, _mutex, _signal, copy, conflict = self._launch(
            held=[True, True, True, True], answered=[False, True], ended=True, recorded=[(4321, 1), (8765, 2), (8765, 2)],
        )

        assert took_lock is False
        copy.return_value.end.assert_called_once_with((4321, 1))
        copy.return_value.record.assert_not_called()
        conflict.assert_not_called()

    def test_an_ended_copy_that_still_holds_the_lock_gets_the_conflict_message(self) -> None:
        took_lock, _mutex, _signal, _copy, conflict = self._launch(
            held=[True, True, True], answered=False, ended=True,
        )

        assert took_lock is False
        conflict.assert_called_once_with()

    def test_a_restarting_copy_waits_for_the_lock_instead_of_asking(self) -> None:
        took_lock, mutex, signal, _copy, _conflict = self._launch(
            held=[False], restarting=True,
        )

        assert took_lock is True
        assert mutex.acquire.call_args.kwargs["wait_seconds"] >= 10
        signal.ask.assert_not_called()

    def test_the_restart_flag_is_read_from_the_command_line(self) -> None:
        assert _parse_cli(["--restart"]).restart is True
        assert _parse_cli([]).restart is False
