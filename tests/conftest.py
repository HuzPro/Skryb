"""Project-wide pytest fixtures and marker registration.

Fixtures here are intentionally thin - each one returns a freshly
instantiated hand-rolled fake from :mod:`tests.fakes`.  Tests that
need a specific pre-programmed state should configure the fake inside
the test body so the setup is visible.
"""

from collections import Counter
import logging
import os
from pathlib import Path
import sys

# Mirror ``skryb.__main__._apply_torch_env_overrides``: the ROCm
# AOTriton attention path must be enabled before torch is imported, or
# loading a real model on an AMD GPU can hard-crash the interpreter
# during a streaming/warmup pass. Harmless on CPU/CUDA boxes.
os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")
# Registries built when a test module is imported (before any fixture runs) must not find a native
# engine this checkout happens to have built; _no_native_engines below keeps it so for each test.
for _variable in ("QASR_DLL", "NPK_DLL", "CW_DLL", "ND_DLL", "QASR_CUDA_DLL", "NPK_CUDA_DLL", "CW_CUDA_DLL", "ND_CUDA_DLL",
                  "NPK_CPU_DLL", "QASR_CPU_DLL", "ND_CPU_DLL", "CT_CPU_DLL"):
    os.environ[_variable] = os.path.join(os.path.dirname(__file__), "native engines are not used in tests", _variable)
if sys.platform == "win32":
    import ctypes

    # A start-up that fails in a test would otherwise open this window on the desktop and wait for someone to close it.
    ctypes.windll.user32.MessageBoxW = lambda *_arguments: 0

import pytest

from tests.fakes import (
    DeferredActionDispatcher,
    FakeAudioRecorder,
    FakeClipboardPreserver,
    FakeHotkeyListener,
    FakeTextOutputHandler,
    FakeTranscriptionEngine,
    InlineActionDispatcher,
    InstantSleeper,
    RecordingEventBus,
)
from skryb.core.event_bus import SimpleEventBus
from skryb.core.state_machine import AppStateMachine
from skryb.transcription import cached_hardware_detector, driver_hardware_detector, load_mark


# Test modules dropped from collection off-Windows because they fail to
# *import* there (collection runs before marker deselection, so a marker
# alone cannot save them). Modules that import cleanly and only fail when
# a Windows-only test *runs* belong under ``skipif`` instead, not here.
# Two import-time causes:
#   * ``ctypes.windll`` / ``ctypes.WINFUNCTYPE`` - the ``win32_*`` modules
#     and ``recording.overlay`` touch these Windows-only attributes at
#     module top, as does ``skryb.bootstrap`` by importing them.
#   * ``APPDATA`` - ``tests/performance/conftest.py`` constructs
#     ``AppPaths``, which reads this Windows-only environment variable,
#     at import time.
collect_ignore: list[str] = []
if sys.platform != "win32":
    collect_ignore = [
        "test_bootstrap.py",
        "test_mode_aware_loader.py",
        "test_shortcut_down_while_skryb_starts.py",
        "agents/test_dictate.py",
        "integration/test_config_persistence.py",
        "edit_capture/test_observer.py",
        "edit_capture/test_win32_foreground.py",
        "edit_capture/test_win32_input.py",
        "output/test_win32_clipboard_open.py",
        "output/test_win32_clipboard_preserver.py",
        "output/test_win32_clipboard_writer.py",
        "output/test_win32_delayed_clipboard.py",
        "output/test_win32_key_sender.py",
        "output/test_win32_modifier_key_state_reader.py",
        "hotkeys/test_win32_keyboard_hook.py",
        "hotkeys/test_win32_hook_adapter.py",
        "hotkeys/test_win32_mouse_hook.py",
        "hotkeys/test_win32_raw_keyboard.py",
        "recording/test_overlay.py",
        "settings/test_win32_capture_bridge.py",
        "tray/test_win32_tray_adapter.py",
        "ui/test_first_run.py",
        "ui/test_settings_apply_live.py",
        "performance",
    ]


@pytest.fixture(autouse=True)
def _no_native_engines(monkeypatch: pytest.MonkeyPatch, tmp_path_factory: pytest.TempPathFactory) -> None:
    """Engine choice in tests can't depend on what this checkout has built (npk.dll, cw.dll), on this PC's PyTorch or on
    its graphics card, which no test may run anything on; a test that wants one says so."""
    monkeypatch.setattr(driver_hardware_detector, "_run", lambda _command, _environment: (["started", "passed"], 0))
    monkeypatch.setattr(driver_hardware_detector, "gpu_pytorch_installed", lambda: True)
    monkeypatch.setattr(driver_hardware_detector, "radeon_here", lambda: None)
    monkeypatch.setattr(cached_hardware_detector, "hip_runtimes", dict)
    driver_hardware_detector.checked_card.cache_clear()
    monkeypatch.setattr(load_mark, "_file", lambda: tmp_path_factory.getbasetemp() / "model-loading")
    for variable in (
        "QASR_DLL", "NPK_DLL", "CW_DLL", "ND_DLL", "QASR_CUDA_DLL", "NPK_CUDA_DLL", "CW_CUDA_DLL", "ND_CUDA_DLL", "TDT_CPU_DLL",
        "NPK_CPU_DLL", "QASR_CPU_DLL", "ND_CPU_DLL",
    ):
        monkeypatch.setenv(variable, str(tmp_path_factory.getbasetemp() / f"{variable} not built"))


@pytest.fixture()
def event_bus() -> SimpleEventBus:
    return SimpleEventBus()


@pytest.fixture()
def recording_event_bus() -> RecordingEventBus:
    return RecordingEventBus()


@pytest.fixture()
def state_machine(recording_event_bus: RecordingEventBus) -> AppStateMachine:
    return AppStateMachine(recording_event_bus)


@pytest.fixture()
def instant_sleeper() -> InstantSleeper:
    return InstantSleeper()


@pytest.fixture()
def inline_dispatcher() -> InlineActionDispatcher:
    return InlineActionDispatcher()


@pytest.fixture()
def deferred_dispatcher() -> DeferredActionDispatcher:
    return DeferredActionDispatcher()


@pytest.fixture()
def fake_recorder() -> FakeAudioRecorder:
    return FakeAudioRecorder()


@pytest.fixture()
def fake_engine() -> FakeTranscriptionEngine:
    return FakeTranscriptionEngine()


@pytest.fixture()
def fake_output() -> FakeTextOutputHandler:
    return FakeTextOutputHandler()


@pytest.fixture()
def fake_preserver() -> FakeClipboardPreserver:
    return FakeClipboardPreserver()


@pytest.fixture()
def fake_hotkey_listener() -> FakeHotkeyListener:
    return FakeHotkeyListener()


@pytest.fixture(scope="session")
def tk_root():
    """One withdrawn Tk root shared by every Tk widget test in the session.

    A single session-scoped root avoids repeatedly creating and
    destroying ``tkinter.Tk()``, which keeps per-module setup cheap and
    sidesteps the Tcl library-path corruption that recreated roots can
    hit. Skips cleanly where Tk cannot initialise (headless CI with no
    display).
    """
    import tkinter

    try:
        root = tkinter.Tk()
    except tkinter.TclError as exc:  # pragma: no cover - headless guard
        pytest.skip(f"Tk unavailable: {exc}")
    root.withdraw()
    yield root
    root.destroy()


@pytest.fixture()
def app_caplog(caplog: pytest.LogCaptureFixture) -> pytest.LogCaptureFixture:
    """``caplog`` wired to see the non-propagating ``skryb`` logger tree.

    :mod:`skryb.core.debug_logger` sets ``propagate = False`` on the
    ``skryb`` logger at import, so its records never reach the root
    logger pytest captures from. Attaching caplog's handler to that logger and
    lifting its level lets tests assert on the app's own log output.
    """
    logger = logging.getLogger("skryb")
    logger.addHandler(caplog.handler)
    caplog.set_level(logging.INFO, logger="skryb")
    # Until that import, each record would reach caplog a second time through the root logger.
    propagated, logger.propagate = logger.propagate, False
    try:
        yield caplog
    finally:
        logger.propagate = propagated
        logger.removeHandler(caplog.handler)


def _relative_posix_path(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix() if path.is_relative_to(root) else path.as_posix()


def _files_for_shard(items: list[pytest.Item], root: Path, number: int, count: int) -> set[Path]:
    """Assign whole test files to shards by descending size so module fixtures run in one shard."""
    counts = Counter(item.path for item in items)
    ordered = sorted(
        counts.items(),
        key=lambda pair: (-pair[1], _relative_posix_path(pair[0], root)),
    )
    loads = [0] * count
    kept: set[Path] = set()
    for path, size in ordered:
        target = min(range(count), key=lambda index: (loads[index], index))
        loads[target] += size
        if target == number - 1:
            kept.add(path)
    return kept


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """With SKRYB_TEST_SHARD="K/N", keep whole test files assigned to shard K of N."""
    shard = os.environ.get("SKRYB_TEST_SHARD")
    if not shard:
        return
    number, count = (int(part) for part in shard.split("/"))
    if not (1 <= number <= count):
        raise ValueError(f"SKRYB_TEST_SHARD must be K/N with 1 <= K <= N, got {shard!r}")
    kept = _files_for_shard(items, config.rootpath, number, count)
    deselected = [item for item in items if item.path not in kept]
    if deselected:
        config.hook.pytest_deselected(items=deselected)
    items[:] = [item for item in items if item.path in kept]


_captured_exit_status = 0


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    global _captured_exit_status
    _captured_exit_status = int(exitstatus)


@pytest.hookimpl(trylast=True)
def pytest_unconfigure(config: pytest.Config) -> None:
    """Bypass a C-extension finalizer crash during interpreter shutdown.

    Some model tokenizers pull in ``sentencepiece`` (and torch loads its
    own native libraries) whose destructors segfault during
    ``Py_FinalizeEx`` - on Windows (``_sentencepiece.cp312-win_amd64.pyd``)
    and on Linux alike - turning an all-green run into a 139 exit. This
    hook fires after the terminal summary is printed and after pytest-cov
    has written its data, so we flush and exit with the real status
    immediately, before the broken finalizers run.
    """
    if sys.platform not in ("win32", "linux"):
        return
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(_captured_exit_status)
