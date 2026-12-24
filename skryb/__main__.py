from __future__ import annotations

import logging
import os
import sys
from types import ModuleType, SimpleNamespace
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import argparse
    import tkinter
    from collections.abc import Callable
    from concurrent.futures import Future
    from pathlib import Path

    from skryb.core.config import ConfigurationStore
    from skryb.core.event_bus import SimpleEventBus
    from skryb.core.json_config_adapter import JsonConfigAdapter
    from skryb.core.paths import AppPaths
    from skryb.core.single_instance import SingleInstanceMutex
    from skryb.diagnostics.dictation_trial import DictationTrial
    from skryb.transcription.engine_preload import EnginePreload
    from skryb.transcription.engine_registry import EngineRegistry
    from skryb.transcription.engine_types import HardwareProfile
    from skryb.transcription.hardware_detector import HardwareDetector
    from skryb.transcription.license_policy import LicensePolicy
    from skryb.transcription.model_manager import ModelManager
    from skryb.ui.api_server import ApiServer
    from skryb.ui.launcher import ShellLauncher

# Not __name__: the running app calls this module "__main__", and the session log hears only "skryb" and what is below it.
_logger = logging.getLogger("skryb.__main__")

_MB_ICONERROR = 0x10
_MB_SETFOREGROUND = 0x10000
_MB_TOPMOST = 0x40000
SETUP_NOT_FINISHED = (
    "Skryb needs a model before it can work, so it's closing. "
    "Open it again to finish setting up."
)


def _apply_torch_env_overrides() -> None:
    """Translate Skryb env vars into PyTorch env vars.

    Must run **before** any code imports ``torch``, because PyTorch
    reads its allocator configuration once at import time. We do not
    import torch anywhere above this point in the startup chain.

    ``SKRYB_DISABLE_CUDA_CACHE=1`` is the escape hatch for the
    model-hot-swap VRAM leak: it sets
    ``PYTORCH_NO_CUDA_MEMORY_CACHING=1`` which disables PyTorch's
    caching allocator entirely. Tensor deallocations then return memory
    to the driver immediately, at a notable perf cost. Use only if the
    normal teardown path fails to release VRAM between model swaps.

    ``TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1`` opts into the AOTriton
    flash / mem-efficient attention kernels on AMD ROCm. The flag is a
    no-op on NVIDIA / CPU, so it is set unconditionally; ``setdefault``
    lets a user explicitly opt out by exporting ``=0`` first.

    ``ROCM_SDK_TARGET_FAMILY`` is answered here so no torch import ever
    runs ROCm's own ``offload-arch`` probe, which flashes a console window
    under the windowless launcher.
    """
    if os.environ.get("SKRYB_DISABLE_CUDA_CACHE") == "1":
        os.environ["PYTORCH_NO_CUDA_MEMORY_CACHING"] = "1"
    os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")
    # AMD's runtime otherwise keeps up to an eighth of the card's memory after a model has let go of it. Skryb.exe
    # sets this too, as it starts loading the model before Python runs.
    os.environ.setdefault("GPU_RESOURCE_CACHE_SIZE", "0")
    # NumPy's OpenBLAS commits 32 MB per thread on import; the app only multiplies small matrices with it.
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    from skryb.core.rocm_env import prepare_rocm_environment

    prepare_rocm_environment()


def _apply_hf_cache_env_overrides(paths: AppPaths) -> None:
    """Point ``huggingface_hub``'s default cache at our models dir.

    Must run **before** any code imports ``huggingface_hub``, because
    its ``HF_HUB_CACHE`` constant is read once at module import. Our
    ``ChunkedFileDownloader`` writes to ``paths.models_dir``, but
    third-party libraries that use ``hf_hub_download()`` (notably
    ``nano_parakeet``) call it with no ``cache_dir`` argument and fall
    back to the global default - which would otherwise be
    ``~/.cache/huggingface/hub``. Pointing the global default at our
    models dir keeps a single source of truth for cached model files.

    Uses ``setdefault`` so a user-set ``HF_HUB_CACHE`` still wins.
    """
    os.environ.setdefault("HF_HUB_CACHE", str(paths.models_dir))


def _parse_cli(arguments: list[str] | None = None) -> SimpleNamespace:
    raw = sys.argv[1:] if arguments is None else list(arguments)
    if not raw:
        return SimpleNamespace(
            doctor=False,
            create_shortcut=False,
            enable_autostart=False,
            disable_autostart=False,
            restart=False,
        )
    if raw == ["--restart"]:
        return SimpleNamespace(
            doctor=False,
            create_shortcut=False,
            enable_autostart=False,
            disable_autostart=False,
            restart=True,
        )
    import argparse

    parser = argparse.ArgumentParser(prog="skryb")
    maintenance = parser.add_mutually_exclusive_group()
    maintenance.add_argument("--doctor", action="store_true")
    maintenance.add_argument("--create-shortcut", action="store_true")
    maintenance.add_argument("--enable-autostart", action="store_true")
    maintenance.add_argument("--disable-autostart", action="store_true")
    # Passed by a copy restarting onto newer code to the copy replacing it.
    parser.add_argument("--restart", action="store_true", help=argparse.SUPPRESS)
    return parser.parse_args(raw)


def main() -> None:
    # Terminal and agent commands, before anything of the app starts: they must start fast and leave its folders alone.
    if sys.argv[1:2] and sys.argv[1] in ("dictate", "meetings", "mcp", "transcribe"):
        from skryb.agents.cli import run

        raise SystemExit(run(sys.argv[1:]))
    from skryb.core.full_speed import stay_at_full_speed
    from skryb.core.screen_scaling import become_dpi_aware
    from skryb.core.startup_log import begin_startup_timing

    stay_at_full_speed()
    become_dpi_aware()
    begin_startup_timing()
    options = _parse_cli()
    _move_settings_from_voicetotext()

    from skryb.core.installed_versions import use_packages_of_035
    from skryb.core.paths import AppPaths

    paths = AppPaths()
    use_packages_of_035()
    _apply_torch_env_overrides()
    _apply_hf_cache_env_overrides(paths)
    maintenance_code = _run_maintenance(options)
    if maintenance_code is not None:
        raise SystemExit(maintenance_code)

    from skryb.core.host_bridge import host_owns_mutex, release_host_mutex

    native_holds_mutex = host_owns_mutex()
    mutex: SingleInstanceMutex | None = None
    if not native_holds_mutex:
        from skryb.core.single_instance import SingleInstanceMutex

        mutex = SingleInstanceMutex()
        if not _take_instance_lock(mutex, paths, restarting=options.restart):
            raise SystemExit(0)

    try:
        paths.load_configured_diagnostics_root()
        paths.ensure_dirs()
        from skryb.core.startup_log import initialize_session_log

        session_dir = initialize_session_log(
            paths.diagnostics_dir, console=_stderr_is_console(),
        )
        paths.activate_session(session_dir)
        startup = _prepare_startup(paths)
        _run(paths, startup, restarted=options.restart)
    except Exception:
        import traceback

        _logger.exception("Startup failed")
        _show_error(traceback.format_exc())
        from skryb.tray.app import _exit_now

        _exit_now(1)
    finally:
        if mutex is not None:
            mutex.release()
        if native_holds_mutex:
            release_host_mutex()


def _move_settings_from_voicetotext() -> None:
    from skryb.core.paths import move_voicetotext_folders

    try:
        move_voicetotext_folders()
    except OSError as error:
        _refuse_to_start_without_old_settings(error)


def _refuse_to_start_without_old_settings(error: OSError) -> None:
    _try_show_message(
        "Skryb",
        f"Skryb couldn't bring over your settings and models from VoiceToText. "
        f"Close VoiceToText if it's open, then open Skryb again. {error}",
    )
    raise SystemExit(1) from error


# Third-party libraries on the path to the tray, the one needed soonest
# first. Only libraries belong here: they never import skryb, so a
# second thread importing them cannot deadlock against the main thread's
# imports (Python 3.12 raises that as an error). sounddevice stays out
# because importing it starts PortAudio on the importing thread.
PREWARM_LIBRARIES = (
    "numpy",
    "tkinter",
    "PIL.Image",
    "PIL.ImageDraw",
    "PIL.ImageFont",
    "jellyfish",
    "text_to_num",
)


def _start_library_prewarm() -> None:
    """Import the tray path's libraries on a second thread.

    After a Defender definitions update or a reboot, every file the app
    opens is scanned first, which turns these imports into seconds. Started
    here, they load while the main thread parses arguments, takes the
    instance lock, opens the log and reads the config, and the main
    thread's own imports find them done.
    """
    import threading

    threading.Thread(
        target=import_libraries,
        args=(PREWARM_LIBRARIES,),
        daemon=True,
        name="library-prewarm",
    ).start()


def import_libraries(names: tuple[str, ...]) -> None:
    import contextlib
    import importlib

    for name in names:
        # The main thread's own import of it raises properly, once
        # logging exists to record it.
        with contextlib.suppress(ImportError, OSError):
            importlib.import_module(name)


# How long a restarting copy waits for the one it replaces to clean up and exit.
_REPLACE_WAIT_SECONDS = 30.0
# A copy still starting answers only once its tray is built, so this covers
# a slow cold start.
_ANSWER_WAIT_SECONDS = 20.0


def _take_instance_lock(
    mutex: SingleInstanceMutex, paths: AppPaths, *, restarting: bool,
) -> bool:
    """Hold the one-copy lock, or hand this launch to the copy already running.

    The copy running answers by checking for newer code. One that is closing
    doesn't, and this launch has its place as soon as it is gone. One that never
    answers is stuck, so it is ended and this launch takes its place, unless
    another launch was quicker: then that one is asked.
    """
    from skryb.core.single_instance import LaunchSignal, RunningCopy

    running_copy = RunningCopy(paths.config_path.with_name("running.pid"))
    if mutex.acquire(wait_seconds=_REPLACE_WAIT_SECONDS if restarting else 0.0):
        running_copy.record()
        return True
    asked = running_copy.recorded()
    if LaunchSignal().ask(_ANSWER_WAIT_SECONDS, give_up=mutex.acquire):
        return False

    def another_was_quicker() -> bool:
        return running_copy.recorded() != asked

    # A copy that can't be ended may still have exited on its own meanwhile, or another launch has its place and says so in a moment.
    ended = not mutex.acquire() and running_copy.end(asked)
    if mutex.acquire(wait_seconds=_REPLACE_WAIT_SECONDS if ended else 1.0, give_up=another_was_quicker):
        running_copy.record()
        return True
    if another_was_quicker():
        return _take_instance_lock(mutex, paths, restarting=False)
    _show_instance_conflict()
    return False


def _run_maintenance(options: argparse.Namespace) -> int | None:
    if options.doctor:
        from skryb.agents.cli import speak_utf8
        from skryb.diagnostics.doctor import run_doctor

        speak_utf8()
        print(run_doctor())
        return 0
    if not (
        options.create_shortcut
        or options.enable_autostart
        or options.disable_autostart
    ):
        return None
    from skryb.core.dev_install import (
        create_shortcut,
        disable_autostart,
        enable_autostart,
    )

    if options.create_shortcut:
        succeeded, message = create_shortcut()
    elif options.enable_autostart:
        succeeded, message = enable_autostart()
    else:
        succeeded, message = disable_autostart()
    output = sys.stdout if succeeded else sys.stderr
    if output is not None:
        output.write(message + "\n")
    return 0 if succeeded else 1


def _consume_torch_prewarm(prewarm: Future[ModuleType]) -> None:
    try:
        module = prewarm.result()
    except BaseException:
        _logger.exception("Torch prewarm failed")
        return
    _logger.info(
        "Torch prewarm complete (version=%s)",
        getattr(module, "__version__", "unknown"),
    )


class _Startup:
    """What ``main`` settles before the GUI thread has anything to build."""

    __slots__ = ("config", "model_was_configured", "registry", "await_torch_prewarm", "old_settings")

    def __init__(
        self,
        *,
        config: JsonConfigAdapter,
        model_was_configured: bool,
        registry: EngineRegistry,
        await_torch_prewarm: Callable[[], None],
        old_settings: str = "",
    ) -> None:
        self.config = config
        self.model_was_configured = model_was_configured
        self.registry = registry
        self.await_torch_prewarm = await_torch_prewarm
        self.old_settings = old_settings


def _prepare_startup(paths: AppPaths) -> _Startup:
    """Load the config and decide about torch before the GUI work starts.

    The prewarm wants to start as early as possible so the import
    overlaps everything after it, but only the config can say whether
    this launch needs torch at all. So the config and the engine
    registry come first: together they cost about 0.2s and both are
    needed moments later regardless.
    """
    from skryb.core.json_config_adapter import JsonConfigAdapter
    from skryb.core.startup_log import milestone
    from skryb.transcription.engine_factory import build_engine_registry, forget_missing_engine
    from skryb.transcription.model_info import (
        migrate_engine_field,
        migrate_removed_models,
    )
    from skryb.transcription.openvino_files import use_downloaded_openvino
    from skryb.transcription.pytorch_files import pytorch_is_needed, use_downloaded_pytorch

    config = JsonConfigAdapter(paths.config_path)
    old_settings = _load_settings(config, paths)
    model_was_configured = isinstance(config.get("transcription.model_size"), str)
    milestone("config-loaded")
    migrate_removed_models(config, lambda: _best_model_left(config, paths.models_dir))
    migrate_engine_field(config)
    hardware = _hardware_without_pytorch(config)
    # Before the registry, which leaves out what needs PyTorch where there is none. One that nothing needs goes later.
    use_downloaded_pytorch(paths.models_dir, hardware, lambda: pytorch_is_needed(config, paths.models_dir))
    use_downloaded_openvino(paths.models_dir)
    registry = build_engine_registry()
    forget_missing_engine(config, registry)
    return _Startup(
        config=config,
        model_was_configured=model_was_configured,
        registry=registry,
        await_torch_prewarm=_start_torch_prewarm_if_needed(
            config, registry, paths.models_dir, hardware,
        ),
        old_settings=old_settings,
    )


def _load_settings(config: JsonConfigAdapter, paths: AppPaths) -> str:
    """Load the settings, or the defaults when the file can't be read; returns the name that file is kept under then."""
    try:
        config.load()
        return ""
    except ValueError:
        _logger.exception("The settings can't be read, so Skryb starts with its defaults")
    from skryb.core.text_file import put_aside

    old_settings = put_aside(paths.config_path).name
    config.load()
    # With a model that is already here, or setup would open to download one.
    config.set("transcription.model_size", _best_model_left(config, paths.models_dir))
    config.save()
    return old_settings


def _model_to_start_with(hardware: HardwareProfile, registry: EngineRegistry) -> str:
    from skryb.core.win32_languages import windows_languages
    from skryb.transcription.engine_selector import rank_engines
    from skryb.transcription.model_info import default_model_for, get_model_info

    return default_model_for(
        hardware.kind, windows_languages(),
        engines_for=lambda name: rank_engines(get_model_info(name), hardware, registry.all_descriptors()),
    )


def _best_model_left(config: ConfigurationStore, models_dir: Path) -> str:
    """What a config that picked CrisperWhisper moves to, judged by this PC's graphics card."""
    from skryb.transcription.engine_factory import engines_with_model_on_disk
    from skryb.transcription.model_info import best_model_left, get_model_info
    from skryb.transcription.native_engine_dll import NATIVE_GPU_ARCHS

    hardware = _hardware_without_pytorch(config)
    return best_model_left(
        None if hardware is None else hardware.kind,
        hardware is not None and hardware.gfx_arch in NATIVE_GPU_ARCHS,
        lambda name: bool(engines_with_model_on_disk(get_model_info(name), models_dir)),
    )


def _start_torch_prewarm_if_needed(
    config: ConfigurationStore,
    registry: EngineRegistry,
    models_dir: Path,
    hardware: HardwareProfile | None,
) -> Callable[[], None]:
    """Warm torch on a background thread, unless nothing will use it.

    Returns the call that waits for that import to finish. A launch
    whose engine does not use torch waits for nothing and never loads
    torch at all - that is the whole saving. The engine descriptor
    declares the dependency, because importing the engine to ask it
    would cost the very second this is protecting.
    """
    from skryb.transcription.engine_factory import startup_requires_torch

    if not startup_requires_torch(config, registry, models_dir, hardware):
        _logger.info(
            "Torch prewarm skipped: no engine this launch can select needs it",
        )
        return _nothing_to_await

    from skryb.core.torch_prewarm import start_torch_prewarm

    prewarm = start_torch_prewarm()
    return lambda: _consume_torch_prewarm(prewarm)


def _nothing_to_await() -> None:
    return None


def _hardware_without_pytorch(config: ConfigurationStore) -> HardwareProfile | None:
    """The card a past launch saved or, on the first launch of each version, the one that passes its trial."""
    from skryb.transcription.cached_hardware_detector import CachedHardwareDetector
    from skryb.transcription.driver_hardware_detector import checked_card, use_card
    from skryb.transcription.intel_npu import has_intel_npu, tuned_intel_npu
    from skryb.transcription.load_mark import starts_ended_by_loading
    from skryb.transcription.torch_hardware_detector import TorchHardwareDetector
    from skryb.transcription.win32_display_adapters import display_adapter_fingerprint

    detector = CachedHardwareDetector(
        TorchHardwareDetector(), config, display_adapter_fingerprint, tuned_intel_npu, checked_card, has_intel_npu,
    )
    if starts_ended_by_loading() > 1:  # once can be a power cut, or someone ending Skryb
        detector.leave_card()
    hardware = detector.detect_without_pytorch()
    use_card(hardware)
    return hardware


def _run(paths: AppPaths, startup: _Startup, *, restarted: bool = False) -> None:
    from skryb.core.event_bus import SimpleEventBus
    from skryb.core.events import DownloadCompletedEvent
    from skryb.core.installed_versions import be_found_by_setups_up_to_035, it_works
    from skryb.core.startup_log import milestone
    from skryb.core.win32_event_loop import create_gui_loop
    from skryb.downloads.download_manager import DownloadManager
    from skryb.transcription.engine_factory import create_model_manager, descriptors_here
    from skryb.transcription.license_policy import LicensePolicy

    config = startup.config
    registry = startup.registry

    # The one licence policy for the whole process. First-run setup and
    # ``build_app`` each build their own model manager, so a second
    # instance here would give them separate acceptance state.
    license_policy = LicensePolicy(config)

    event_bus = SimpleEventBus()
    # Before anything else hears of a download, so that it finds the engines this one has made possible.
    event_bus.subscribe(DownloadCompletedEvent, lambda _event: registry.update(descriptors_here()))
    # Before setup, which is served through it: one socket bind and an idle
    # thread until the shell connects.
    api_server = _start_api_server(event_bus)
    download_manager = DownloadManager(event_bus=event_bus)

    startup.await_torch_prewarm()
    from skryb.transcription.cached_hardware_detector import (
        CachedHardwareDetector,
    )
    from skryb.transcription.driver_hardware_detector import checked_card
    from skryb.transcription.intel_npu import has_intel_npu, tuned_intel_npu
    from skryb.transcription.torch_hardware_detector import (
        TorchHardwareDetector,
    )
    from skryb.transcription.win32_display_adapters import (
        display_adapter_fingerprint,
    )

    # Held, not called: the GPU probe imports torch, so only the code
    # that actually needs an answer gets to pay for one.
    hardware_detector = CachedHardwareDetector(
        TorchHardwareDetector(), config, display_adapter_fingerprint, tuned_intel_npu, checked_card, has_intel_npu,
    )
    model_manager = create_model_manager(
        paths.models_dir, download_manager, license_policy, hardware_detector.peek,
    )
    if not startup.model_was_configured:
        config.set("transcription.model_size", _model_to_start_with(hardware_detector.detect(), registry))

    needs_setup = paths.is_first_run() or not _configured_model_installed(
        config, model_manager,
    )
    # Before the window and the tray: the model takes longer to load than
    # both take to build, so it starts first and they are built meanwhile.
    preload = None if needs_setup else _start_engine_preload(
        config, paths, registry, hardware_detector, license_policy,
    )

    root = create_gui_loop()
    root.withdraw()
    root.after(0, it_works)  # with the loop's first turn: the tray icon is there by then, or the setup window
    root.after(0, be_found_by_setups_up_to_035)
    milestone("loop-created")
    from skryb.core.single_instance import LaunchSignal, SecondLaunches

    second_launches = SecondLaunches(root, LaunchSignal())

    if needs_setup:
        from skryb.transcription.hardware_files import HardwareFiles
        from skryb.ui.launcher import ShellLauncher

        HardwareFiles(
            paths.models_dir, config, hardware_detector, registry, lambda: api_server.hub.publish("hardware", {}),
        ).bring()
        _run_first_time_setup(
            config, model_manager, event_bus, root, registry,
            hardware_detector, paths.dictionary_path, license_policy,
            api_server=api_server,
            launcher=ShellLauncher(api_server, notify=_show_setup_problem),
            diagnostics_dir=paths.diagnostics_dir,
            paths=paths,
        )

    if needs_setup and not _configured_model_installed(config, model_manager):
        from skryb.tray.app import _exit_now

        root.destroy()
        download_manager.shutdown()
        # Returning would let the next copy of Skryb start, and only then wait for a download still running into
        # the same files.
        _exit_now()
        return

    from skryb.bootstrap import build_app

    app = build_app(
        config,
        paths,
        root,
        event_bus=event_bus,
        download_manager=download_manager,
        registry=registry,
        hardware_detector=hardware_detector,
        license_policy=license_policy,
        api_server=api_server,
        preload=preload,
        second_launches=second_launches,
        # The copy it replaced has just checked.
        check_for_updates=not restarted,
        old_settings=startup.old_settings,
    )
    app.run()


def _start_engine_preload(
    config: ConfigurationStore,
    paths: AppPaths,
    registry: EngineRegistry,
    hardware_detector: HardwareDetector,
    license_policy: LicensePolicy,
) -> EnginePreload | None:
    """Start loading the batch engine, or return None to leave it to the tray.

    Only a torch-free engine is preloaded. A torch engine would import torch
    to pick its device, and its adapter imports more of the app, so it keeps
    loading after the tray as before.

    Also skipped where ``build_app`` would change what gets loaded first:
    streaming builds its engine elsewhere, and a language an older Skryb
    offered is rewritten by ``migrate_language`` before the load.
    """
    from skryb.transcription.engine_factory import (
        create_engine_for_active_model,
        startup_requires_torch,
    )
    from skryb.transcription.model_info import LANGUAGES

    if config.get("transcription.mode", "batch") == "streaming":
        return None
    if config.get("transcription.language") not in LANGUAGES:
        return None
    if startup_requires_torch(config, registry, paths.models_dir, hardware_detector.peek()):
        return None
    from skryb.transcription.engine_preload import EnginePreload

    return EnginePreload.start(
        lambda: create_engine_for_active_model(
            config, paths, registry, hardware_detector,
            license_policy=license_policy,
        ),
    )


def _start_api_server(event_bus: SimpleEventBus) -> ApiServer:
    from skryb.ui.api_server import ApiServer
    from skryb.ui.event_hub import EventHub

    server = ApiServer(EventHub(event_bus))
    server.start()
    return server


def _configured_model_installed(
    config: ConfigurationStore,
    model_manager: ModelManager,
) -> bool:
    from skryb.transcription.model_info import DEFAULT_MODEL

    model_name = config.get(
        "transcription.model_size",
        DEFAULT_MODEL,
    )
    return bool(model_manager.is_installed(model_name))


def _run_first_time_setup(
    config: JsonConfigAdapter,
    model_manager: ModelManager,
    event_bus: SimpleEventBus,
    root: tkinter.Misc,
    registry: EngineRegistry,
    hardware_detector: HardwareDetector,
    dictionary_path: Path,
    license_policy: LicensePolicy,
    *,
    api_server: ApiServer,
    launcher: ShellLauncher,
    diagnostics_dir: Path,
    paths: AppPaths | None = None,
) -> None:
    """Serve setup to the shell and wait, pumping Tk, until it is done or closed.

    A shell that cannot be opened has already told the user why, so this
    returns at once and the caller finds no model installed.
    """
    import contextlib
    import functools
    import threading

    from skryb.core.exceptions import HotkeyError
    from skryb.core.host_bridge import handoff_early_hotkey
    from skryb.bootstrap import build_first_run_settings_service

    handoff_early_hotkey()
    from skryb.recording.input_devices import Microphones
    from skryb.hotkeys.win32_copilot_key import copilot_key_acts_as_right_ctrl
    from skryb.hotkeys.win32_hook_adapter import Win32HookAdapter
    from skryb.settings.win32_capture_bridge import Win32CaptureBridge
    from skryb.ui.api_handlers import CoreApi, ShortcutCapture
    from skryb.ui.launcher import wait_for_setup

    service = build_first_run_settings_service(
        config=config,
        event_bus=event_bus,
        model_manager=model_manager,
        registry=registry,
        hardware_detector=hardware_detector,
        dictionary_path=dictionary_path,
        license_policy=license_policy,
    )
    setup_done = threading.Event()
    trial = _dictation_trial(config, paths, registry, hardware_detector, license_policy) if paths else None
    # There is no shortcut to listen for yet. This keeps the keys of a recorded one from Windows until they come up.
    listener = Win32HookAdapter([])

    def pause_listener() -> None:
        listener.pause()
        with contextlib.suppress(HotkeyError):  # a shortcut can be recorded without it
            listener.start()

    CoreApi(
        service,
        api_server.hub,
        microphones=Microphones(),
        capture=ShortcutCapture(
            Win32CaptureBridge(lambda is_key_down, vk: listener.heard_elsewhere(is_key_down, (vk,))),
            functools.partial(api_server.hub.publish, "capture"),
            pause=pause_listener,
            resume=listener.resume,
            copilot_acts_as_right_ctrl=copilot_key_acts_as_right_ctrl,
        ),
        diagnostics_dir=diagnostics_dir,
        first_run=True,
        on_setup_done=setup_done.set,
        models_dir=paths.models_dir if paths else None,
        trial=trial,
    ).serve_on(api_server)
    if launcher.open("setup"):
        wait_for_setup(root, lambda: setup_done.is_set() or not launcher.is_running())
        with contextlib.suppress(HotkeyError):  # its thread is held up, and ends by itself later
            listener.stop()
        if trial is not None:
            # The model a try-it take loaded must be gone before the app loads its own.
            trial.dispose()
        if not _configured_model_installed(config, model_manager):
            _show_setup_problem(SETUP_NOT_FINISHED)
    config.save()


def _dictation_trial(
    config: JsonConfigAdapter,
    paths: AppPaths,
    registry: EngineRegistry,
    hardware_detector: HardwareDetector,
    license_policy: LicensePolicy,
) -> DictationTrial:
    """Setup's try-it step on the real microphone and the model the user picked."""
    from skryb.diagnostics.dictation_trial import DictationTrial
    from skryb.recording.sounddevice_adapter import SoundDeviceAdapter
    from skryb.transcription.engine_factory import create_engine_for_active_model

    return DictationTrial(
        recorder_for=lambda device: SoundDeviceAdapter(
            sample_rate=config.get("audio.sample_rate", 16000), device_name=lambda: device,
        ),
        engine_for=lambda model: create_engine_for_active_model(
            config, paths, registry, hardware_detector,
            license_policy=license_policy, model_name=model,
        ),
    )


def _show_setup_problem(message: str) -> None:
    # No tray icon exists yet to show a balloon on.
    _try_show_message("Skryb", message)


def _show_instance_conflict() -> None:
    _try_show_message(
        "Skryb",
        "Skryb is already open but it's stuck, and it couldn't be closed. "
        "End it in Task Manager, then open Skryb again.",
    )


def _stderr_is_console() -> bool:
    # A GUI launch (Skryb.exe from the Start Menu shortcut, pythonw) runs with no stdio.
    return sys.stderr is not None and sys.stderr.isatty()


def _show_error(message: str) -> None:
    if sys.stderr is not None:
        sys.stderr.write(message)
    _try_show_error_dialog(message)


def _try_show_message(title: str, message: str) -> None:
    try:
        import ctypes

        # No window of ours is in front to own it, so it asks to be on top.
        ctypes.windll.user32.MessageBoxW(
            None, message, title, _MB_ICONERROR | _MB_SETFOREGROUND | _MB_TOPMOST,
        )
    except Exception:
        pass


def _try_show_error_dialog(message: str) -> None:
    _try_show_message("Skryb had a problem", message)


if __name__ == "__main__":
    main()
