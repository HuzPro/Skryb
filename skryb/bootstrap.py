from __future__ import annotations

import atexit
import functools
import importlib.util
import logging
import os
import sys
import threading
import time
from collections.abc import Callable
from datetime import timedelta
from pathlib import Path
from typing import TYPE_CHECKING

from skryb.agents.running_app import AppAddress, address_path
from skryb.core.action_dispatcher import (
    ActionDispatcher,
    ThreadedActionDispatcher,
)
from skryb.core.build_info import (
    RunningBuild,
    source_changed_since,
    source_checkout,
)
from skryb.core.checkout_update import pull_main
from skryb.core.dev_install import start_another_copy
from skryb.core.event_bus import EventBus, SimpleEventBus
from skryb.core.events import (
    DeliveryFailedEvent,
    DictationBroughtBackEvent,
    DownloadCompletedEvent,
    EngineLoadCompletedEvent,
    EngineLoadFailedEvent,
    EngineLoadStartedEvent,
    MicrophoneMissingEvent,
    RecordingStartedEvent,
    SessionChange,
    SessionChangedEvent,
    StateChangedEvent,
    TextPastedEvent,
)
from skryb.core.exceptions import (
    ConfigurationError,
    EngineDependencyMissingError,
    EngineWarmupError,
    GpuEngineError,
)
from skryb.core.installed_versions import have_skryb, packages_of_035, tidy_up
from skryb.core.json_config_adapter import JsonConfigAdapter
from skryb.core.paths import AppPaths, local_data_dir
from skryb.core.release_update import (
    ReleaseUpdater,
    UpdateStatus,
    fetch_latest_release,
    is_installed_copy,
)
from skryb.core.self_update import SelfUpdate
from skryb.core.single_instance import SecondLaunches
from skryb.core.startup_log import milestone, process_started_at, session_id
from skryb.core.state_machine import AppState, AppStateMachine
from skryb.core.stay_awake import SYSTEM, StayAwake, stay_awake_while_dictating
from skryb.core.timestamps import utc_now
from skryb.diagnostics.profiler import NULL_PROFILER, PROFILE_FILE_NAME, LatencyProfiler
from skryb.diagnostics.session import SessionDiagnostics, content_recording_enabled
from skryb.diagnostics.jsonl import JsonlWriter
from skryb.downloads.archives import ArchivesJob
from skryb.downloads.download_manager import DownloadManager
from skryb.downloads.failure import graphics_memory_is_full, in_words
from skryb.downloads.requests_http_client import chunked_downloader
from skryb.edit_capture.delivery_recording_decorator import (
    DeliveryRecordingDecorator,
)
from skryb.edit_capture.observer import Win32EditObserver
from skryb.edit_capture.recorder import EditRecorder
from skryb.edit_capture.win32_foreground import (
    foreground_hwnd,
    foreground_window,
)
from skryb.edit_capture.win32_input import caps_lock_enabled, click_count, key_character
from skryb.hotkeys.actions import HotkeyActions, strategies_for
from skryb.hotkeys.bindings import (
    BindingAction,
    parse_bindings,
)
from skryb.hotkeys.listener import HotkeyListener
from skryb.hotkeys.win32_copilot_key import copilot_key_acts_as_right_ctrl
from skryb.hotkeys.win32_hook_adapter import Win32HookAdapter
from skryb.hotkeys.win32_keyboard_hook import KeyObserver, ignore_key_event
from skryb.output.app_aware_delivery import (
    SKRYB_WINDOW,
    AppAwareDelivery,
    DeliveryFailure,
    DeliveryHooks,
)
from skryb.output.caps_lock_uppercase_decorator import (
    CapsLockUppercaseDecorator,
)
from skryb.output.caret_context import PASSWORD_BOX, log_caret_text_when
from skryb.output.clipboard_adapter import ClipboardAdapter
from skryb.output.clipboard_preserving_decorator import (
    ClipboardPreservingDecorator,
)
from skryb.output.dictionary_config import DictionaryConfig
from skryb.output.gui_thread_dispatcher import GuiThreadDispatcher
from skryb.output.gui_thread_output_decorator import (
    GuiThreadOutputDecorator,
)
from skryb.output.handler import TextOutputHandler
from skryb.output.last_dictation import LastDictation, LastDictationDecorator
from skryb.output.modifier_release_waiting_key_sender import (
    ModifierReleaseWaitingKeySender,
)
from skryb.output.output_mode import OutputMode
from skryb.output.paste_and_clipboard_adapter import PasteAndClipboardAdapter
from skryb.output.paste_memory import (
    CaretContextPrefetcher,
    PasteMemory,
    read_or_remember,
    read_twice,
)
from skryb.output.paste_method import (
    PasteMethod,
    paste_method_for,
    paste_rule_for,
    waits_for_slow_apps,
    with_rule_to_paste_in,
)
from skryb.output.text_filter_decorator import (
    TextFilterDecorator,
    load_dictionary,
)
from skryb.output.rule_counts import RuleCounts
from skryb.output.text_pipeline import PipelineMode, build_pipeline
from skryb.output.word_alternatives import RepickMemory
from skryb.output.win32_caret_context import (
    read_caret_context,
    text_field_focused,
)
from skryb.output.tk_gui_thread_dispatcher import TkGuiThreadDispatcher
from skryb.output.receipt_paste import ReceiptPaste
from skryb.output.win32_clipboard_preserver import Win32ClipboardPreserver
from skryb.output.win32_clipboard_writer import Win32ClipboardWriter
from skryb.output.win32_delayed_clipboard import Win32DelayedClipboard
from skryb.output.win32_key_sender import (
    SKRYB_INPUT_TAG,
    Win32KeySender,
    send_menu_mask,
    window_in_front_refuses_keys,
)
from skryb.output.win32_last_text_box import BackInTheTextBox, LastTextBox
from skryb.output.win32_modifier_key_state_reader import (
    Win32ModifierKeyStateReader,
)
from skryb.history.retention import HistoryPruner, history_retention_days
from skryb.meetings.model_files import MeetingModelFiles, diarizer_for
from skryb.meetings.models import DIARIZER, ROMAN_URDU, SMALL_DIARIZER, KeptUrduModel
from skryb.meetings.recorder import MeetingError, MeetingRecorder
from skryb.meetings.query import MeetingLibrary
from skryb.meetings.storage import meeting_settings_from
from skryb.meetings.transcript import English
from skryb.people.repick import Repick, suggest_correction, suggest_heard_as
from skryb.people.terms import import_vocabulary, load_terms
from skryb.history.service import HistoryService, play_audio
from skryb.recording.audio_ducking import AudioDucking, core_audio_sessions
from skryb.recording.audio_segment import AudioSegment
from skryb.recording.hot_plug import MicrophoneHotPlug, microphone_in_use
from skryb.recording.input_devices import SYSTEM_DEFAULT, Microphones, stop_playing, windows_endpoint
from skryb.recording.microphone_notices import MicrophoneNotices
from skryb.recording.microphone_trouble import is_muted_in_windows
from skryb.recording.notice import Notice
from skryb.recording.overlay import RecordingOverlay, warm_pill_cache
from skryb.recording.preferences import (
    RecordingPreferences,
    active_colourway,
    load_pill_position,
    load_pill_skin,
    save_pill_position,
)
from skryb.recording.silence_watchdog import SilenceWatchdog
from skryb.recording.recording_cue_player import CueBeeper, EngineReadyBeeper
from skryb.recording.recovery_notices import RecoveryNotices
from skryb.recording.pill import Mode as PillMode
from skryb.recording.sounddevice_adapter import SoundDeviceAdapter
from skryb.recording.sounddevice_cue_player import SoundDeviceCuePlayer
from skryb.recording.winmm_cue_player import WinmmCuePlayer
from skryb.recording.speech_level import (
    boost_quiet_speech,
    is_silent_or_accidental_tap,
)
from skryb.recording.unfinished import (
    UnfinishedRecording,
    bring_back,
    delete_unfinished,
    unfinished_file,
)
from skryb.settings.download_coordinator import DownloadCoordinator
from skryb.settings.engine_hot_swap import (
    EngineHotSwapCoordinator,
    NullEngineHotSwap,
)
from skryb.settings.migrations import bring_up_to_date
from skryb.settings.model_installation_cache import ModelInstallationCache
from skryb.settings.service import SettingsService
from skryb.settings.settings_draft import ChangeSet, SettingsDraft
from skryb.settings.speech_choices import languages_to_offer, models_to_offer, with_language, with_model
from skryb.settings.win32_capture_bridge import Win32CaptureBridge
from skryb.transcription.engine import TranscriptionEngine
from skryb.transcription.engine_preload import EnginePreload
from skryb.transcription.engine_factory import (
    build_composite_model_manager,
    build_hf_model_manager,
    create_engine_for_active_model,
    descriptors_here,
    engines_with_model_on_disk,
    resolve_device,
    resolve_engine_id,
    selectable_engine_ids,
)
from skryb.transcription.engine_install import (
    EngineInstaller,
    make_engine_installer,
)
from skryb.transcription.engine_registry import EngineRegistry
from skryb.transcription.engine_types import EngineId, HardwareProfile
from skryb.transcription.hardware_detector import HardwareDetector
from skryb.transcription.hardware_files import HardwareFiles, delete_unneeded_amds_runtime
from skryb.transcription.hf_model_manager import delete_inside_downloads
from skryb.transcription.license_policy import LicensePolicy
from skryb.transcription.load_mark import loading
from skryb.transcription.lost_card import LostCard
from skryb.transcription.model_info import (
    COHERE,
    CPU_DEFAULT_MODEL,
    DEFAULT_MODEL,
    LANGUAGES,
    ModelInfo,
    get_model_info,
    model_label,
    models_for_other_languages,
    offered_for_meetings,
)
from skryb.transcription.model_manager import ModelManager
from skryb.transcription.native_engine_dll import NATIVE_GPU_ARCHS
from skryb.transcription.placeholder_engine import PlaceholderEngine
from skryb.transcription.openvino_files import delete_unneeded_openvino, openvino_is_needed
from skryb.transcription.pytorch_files import (
    FOR_THE_CARD, PYTORCH, can_run_pytorch, delete_unneeded_pytorch, pytorch_is_needed, pytorch_job,
)
from skryb.transcription.streaming.live_streaming_controller import (
    LiveStreamingController,
)
from skryb.transcription.streaming.streaming_engine import (
    StreamingTranscriptionEngine,
)
from skryb.transcription.torch_hardware_detector import TorchHardwareDetector, pytorch_runs_on
from skryb.transcription_use_case import RecordAndTranscribeUseCase
from skryb.translation.service import TranslationService
from skryb.tray.app import SystemTrayApp
from skryb.tray.shown_in_tray import keep_tray_icon_shown_in_background
from skryb.tray.win32_tray_adapter import ChoiceMenu, build_win32_tray_adapter
from skryb.coach.coordinator import CoachCoordinator
from skryb.coach.models import coach_settings_from
from skryb.coach.secrets import SecretStore
from skryb.ui.api_handlers import CoreApi, ShortcutCapture, app_version, open_with_shell
from skryb.ui.api_server import ApiError, ApiServer
from skryb.ui.coach_handlers import CoachApi
from skryb.ui.event_hub import EventHub
from skryb.ui.intelligence_handlers import IntelligenceApi, live_meeting_folder
from skryb.ui.launcher import ShellLauncher
from skryb.ui.meeting_handlers import MeetingApi
from skryb.telemetry.events import FILE_NAME as TELEMETRY_FILE
from skryb.telemetry.events import TelemetryStore
from skryb.ui.pytorch_handlers import PytorchApi
from skryb.ui.translation_handlers import TranslationApi

if TYPE_CHECKING:
    import tkinter

_logger = logging.getLogger(__name__)


def show_english(config: JsonConfigAdapter) -> bool:
    return config.get("translation.show_english", False) is True


def catch_up_show_english(config: JsonConfigAdapter, translation: TranslationService) -> None:
    if show_english(config):
        translation.catch_up()


def delete_libraries_nothing_needs(
    config: JsonConfigAdapter, models_dir: Path, hardware: HardwareProfile | None, registry: EngineRegistry,
) -> None:
    """The last model on them can be deleted while it is loaded, so this waits for the next start."""
    delete_unneeded_pytorch(models_dir, hardware, pytorch_is_needed(config, models_dir))
    delete_unneeded_openvino(models_dir, openvino_is_needed(config, models_dir, hardware))
    delete_unneeded_amds_runtime(models_dir, hardware)
    delete_inside_downloads(_UNPACKED_PHONON, models_dir)
    registry.update(descriptors_here())


def libraries_of_035_in_use(config: JsonConfigAdapter, models_dir: Path, hardware: HardwareProfile | None) -> list[Path]:
    """What this PC still runs on of the libraries that a Skryb up to 0.35 was installed with."""
    packages = packages_of_035()
    only_pytorch_knows_the_card = hardware is None or (hardware.kind != "cpu" and hardware.gfx_arch not in NATIVE_GPU_ARCHS)
    if _comes_from(packages, "torch") and ("torch" in sys.modules or only_pytorch_knows_the_card or pytorch_is_needed(config, models_dir)):
        return [packages]
    in_use = list(packages.glob("_rocm_sdk_core/bin/am*.dll")) if hardware is None or hardware.hip_runtime == "installed" else []
    if _comes_from(packages, "openvino") and ("openvino" in sys.modules or openvino_is_needed(config, models_dir, hardware)):
        in_use += packages.glob("openvino*")
    return in_use


def _comes_from(packages: Path, library: str) -> bool:
    found = importlib.util.find_spec(library)
    return found is not None and found.origin is not None and Path(found.origin).is_relative_to(packages)


def _tidy_up_later(
    config: JsonConfigAdapter, models_dir: Path, hardware_detector: HardwareDetector, registry: EngineRegistry,
) -> None:
    """Delete the versions of Skryb before this one, once it has been ready for a while."""
    def tidy_up_now() -> None:
        try:
            needed = libraries_of_035_in_use(config, models_dir, hardware_detector.peek())
            if have_skryb(packages_of_035()):
                _logger.info("Still needed of an older Skryb's libraries: %s", ", ".join(path.name for path in needed) or "nothing")
            tidy_up(needed)
        except OSError:
            _logger.warning("Could not delete all of an older Skryb. The next start tries again.", exc_info=True)
        registry.update(descriptors_here())

    timer = threading.Timer(_TIDY_UP_AFTER_SECONDS, tidy_up_now)
    timer.daemon = True
    timer.start()


def english_for_meetings(config: JsonConfigAdapter, translation: TranslationService) -> English | None:
    """Where a meeting sends its Arabic lines for English: nowhere while Show English is off or still downloading."""
    return translation.submit if show_english(config) and translation.installed() else None


def _paint_app_icon(config: JsonConfigAdapter) -> None:
    from skryb.core.app_icon import paint_app_icon_in_background

    paint_app_icon_in_background(functools.partial(active_colourway, config))


def _app_icon_painter(config: JsonConfigAdapter) -> Callable[[], None]:
    """Repaint the installed app icon in the chosen colourway, off the calling thread."""
    return functools.partial(_paint_app_icon, config)


_DICTATION_WARM_LIBRARIES = (
    "sounddevice",
    "numpy",
    "PIL.Image",
    "PIL.ImageDraw",
    "PIL.ImageFont",
    "jellyfish",
    "text_to_num",
)


def _warm_dictation_libraries_in_background() -> None:
    """Import first-dictation libraries after the engine is ready so startup pays zero GIL cost."""
    threading.Thread(
        target=_import_libraries_quietly,
        args=(_DICTATION_WARM_LIBRARIES,),
        daemon=True,
        name="dictation-library-warm",
    ).start()


def _import_libraries_quietly(names: tuple[str, ...]) -> None:
    import contextlib
    import importlib

    for name in names:
        with contextlib.suppress(ImportError, OSError):
            importlib.import_module(name)
    _warm_ui_automation_quietly()


def _warm_ui_automation_quietly() -> None:
    import contextlib

    with contextlib.suppress(Exception):
        from skryb.output.win32_caret_context import _uia

        _uia()


def _warm_pill_quietly(config: JsonConfigAdapter) -> None:
    import contextlib

    from skryb.core.screen_scaling import primary_monitor_scale

    with contextlib.suppress(Exception):
        warm_pill_cache(load_pill_skin(config), primary_monitor_scale())


def _cue_player(preferences: Callable[[], RecordingPreferences]) -> SoundDeviceCuePlayer | WinmmCuePlayer:
    if sys.platform == "win32":
        return WinmmCuePlayer(
            enabled=lambda: preferences().cues_enabled,
            volume=lambda: preferences().cue_volume,
        )
    return SoundDeviceCuePlayer(
        enabled=lambda: preferences().cues_enabled,
        volume=lambda: preferences().cue_volume,
        async_playback=True,
    )


def _ignore_delivery(text: str) -> None:
    return None


def _typed_character(vk: int, shift: bool) -> str:
    return key_character(vk, shift, False, False, caps_lock=caps_lock_enabled())


# One per process, like the keyboard hook and the caret it stands in for.
_paste_memory = PasteMemory(foreground_hwnd, click_count, SKRYB_INPUT_TAG, _typed_character)
_wait_to_reread_caret = functools.partial(time.sleep, 0.1)
# A recording that starts after a minute without a decode wakes the engine.
_WAKE_AFTER_IDLE_SECONDS = 60.0
_REST_AFTER_IDLE_SECONDS = 600.0
# Everything a start has to do is over by then, so the disk is free for thousands of files to go.
_TIDY_UP_AFTER_SECONDS = 120.0
# Phonon's weights as a Skryb up to 0.38 unpacked them beside the download, 177 MB. Nothing reads them any more.
_UNPACKED_PHONON = ".phonon2"


# Folders that a sync client uploads. Edit capture records what the user
# typed, so a session log inside one leaves the machine.
_SYNCED_FOLDER_MARKERS = ("onedrive", "dropbox", "google drive", "googledrive")


def _warn_if_synced_folder(directory: Path) -> None:
    lowered = str(directory).casefold()
    if not any(marker in lowered for marker in _SYNCED_FOLDER_MARKERS):
        return
    _logger.warning(
        "Edit capture is saving keystrokes to '%s', which looks like a "
        "synced folder. Move diagnostics.directory somewhere local.",
        directory,
    )


def _edit_capture_enabled(config: JsonConfigAdapter) -> bool:
    return (
        content_recording_enabled(config)
        and config.get("diagnostics.capture_edits", False) is True
    )


def _build_edit_capture(config: JsonConfigAdapter, paths: AppPaths) -> Win32EditObserver | None:
    """The keystroke watcher, or nothing while edit capture is off.

    ``edits.jsonl`` records what the user types into the window a
    transcription was pasted into, so it stays off until History settings
    switches it on, and starts with the next launch.
    """
    if not _edit_capture_enabled(config):
        return None
    _warn_if_synced_folder(paths.diagnostics_dir)
    write_jsonl = JsonlWriter(paths.session_dir / "edits.jsonl").append
    _logger.info("Edit capture is on; saving to %s", paths.session_dir)

    def write(event: dict[str, object]) -> None:
        if _edit_capture_enabled(config):
            write_jsonl(event)

    return Win32EditObserver(EditRecorder(write, utc_now, lambda: _edit_capture_enabled(config)))


def _delivery_reporter(
    capture: Win32EditObserver | None,
    pipeline_mode: PipelineMode,
    output_mode: OutputMode,
) -> Callable[[str], None]:
    if capture is None:
        return _ignore_delivery
    return lambda text: capture.observe_delivery(
        text, pipeline_mode.value, output_mode.value,
    )


def _key_observer(capture: Win32EditObserver | None) -> KeyObserver:
    if capture is None:
        return _paste_memory.observe_key

    def observe(is_key_down: bool, vk: int, flags: int, extra: int) -> None:
        _paste_memory.observe_key(is_key_down, vk, flags, extra)
        capture.observe_key(is_key_down, vk, flags, extra)

    return observe


def _remember_then_report(on_delivered: Callable[[str], None], text: str) -> None:
    if not _paste_memory.in_password_box:
        _paste_memory.remember(text)
        on_delivered(text)


def _caret_is_in_password_box() -> bool:
    return read_twice(read_caret_context, _wait_to_reread_caret)() is PASSWORD_BOX


def _into_password_box() -> bool:
    """Whether the box with the caret hides its letters. What goes into it is recorded nowhere, by edit capture either."""
    _paste_memory.in_password_box = _caret_is_in_password_box()
    return _paste_memory.in_password_box


def _has_short_selection(caret_prefetcher: CaretContextPrefetcher) -> bool:
    context = caret_prefetcher.peek()
    return context is not None and context is not PASSWORD_BOX and len(context.selected.strip().split()) == 1


def _build_output(
    mode: OutputMode,
    gui_dispatcher: GuiThreadDispatcher,
    dictionary_path: Path | None = None,
    pipeline_mode: PipelineMode = PipelineMode.BATCH,
    models_dir: Path | None = None,
    on_delivered: Callable[[str], None] = _ignore_delivery,
    hooks: DeliveryHooks | None = None,
    people_path: Path | None = None,
    rule_counts: RuleCounts | None = None,
    caret_prefetcher: CaretContextPrefetcher | None = None,
    repick_memory: RepickMemory | None = None,
    last_text_box: LastTextBox | None = None,
) -> TextOutputHandler:
    # Everything below waits on the GUI thread, so it waits with that thread's
    # events going: a plain sleep there froze the pill mid-animation on every
    # dictation.
    writer = (
        Win32ClipboardWriter(
            sleeper=gui_dispatcher,
            keep_out_of_history=lambda: _paste_memory.in_password_box or hooks.keep_out_of_clipboard_history(),
        )
        if hooks is not None
        else Win32ClipboardWriter(sleeper=gui_dispatcher)
    )
    # Waiting for the hotkey's physical modifiers to come up keeps the
    # injected Ctrl+V from reaching the target as Ctrl+Shift+Alt+V,
    # which most apps silently drop.
    key_sender = ModifierReleaseWaitingKeySender(
        inner=Win32KeySender(),
        modifier_state=Win32ModifierKeyStateReader(),
        sleeper=gui_dispatcher,
    )
    # Reporting the delivery from directly above the adapter that injects
    # Ctrl+V is what keeps edit capture's pairing sound. The report and the
    # keystroke then happen on the same thread in the same order, and a mode
    # or a failure that never pastes reports nothing at all, so a later paste
    # can never claim an earlier dictation's text.
    def pasting_adapter() -> TextOutputHandler:
        return DeliveryRecordingDecorator(
            inner=PasteAndClipboardAdapter(
                sleeper=gui_dispatcher, writer=writer, key_sender=key_sender,
                paste_method=hooks.paste_method if hooks is not None else None,
                on_pasted=hooks.on_pasted if hooks is not None else _no_paste_report,
            ),
            record=functools.partial(_remember_then_report, on_delivered),
        )

    def direct_paste() -> TextOutputHandler:
        usual = ClipboardPreservingDecorator(
            inner=pasting_adapter(),
            preserver=Win32ClipboardPreserver(sleeper=gui_dispatcher),
            gui=gui_dispatcher,
        )
        if hooks is None:
            return usual
        # With the reliable paste setting off, every dictation goes straight to ``usual``.
        return ReceiptPaste(
            usual=usual,
            enabled=hooks.reliable_paste,
            clipboard=Win32DelayedClipboard(sleeper=gui_dispatcher),
            key_sender=key_sender,
            sleeper=gui_dispatcher,
            paste_method=hooks.paste_method,
            record=functools.partial(_remember_then_report, on_delivered),
            on_pasted=hooks.on_pasted,
        )

    builders: dict[OutputMode, Callable[[], TextOutputHandler]] = {
        OutputMode.CLIPBOARD_ONLY: lambda: ClipboardAdapter(writer=writer),
        OutputMode.PASTE_AND_CLIPBOARD: pasting_adapter,
        OutputMode.DIRECT_PASTE: direct_paste,
    }
    # ``GetKeyState`` answers from the calling thread's message queue, so the
    # Caps Lock check sits below the GUI hop where the queue is actually
    # pumped; on the daemon worker it could report a stale toggle.
    inner = CapsLockUppercaseDecorator(builders[mode](), caps_lock_enabled)
    # Always marshal output onto the GUI thread. Win32 clipboard and
    # ``SendInput`` calls require a UI thread, and the use case runs
    # on a daemon worker. Wrapping every concrete handler with this
    # decorator means the worker never touches Win32 directly.
    gui_output: TextOutputHandler = GuiThreadOutputDecorator(
        inner=inner, dispatcher=gui_dispatcher,
        on_clipboard_failed=hooks.on_clipboard_failed if hooks is not None else None,
    )
    # Streaming pastes fragments: none is a dictation to repeat, and each
    # would read as a paste that the next one pushed out of place.
    if hooks is not None and pipeline_mode is not PipelineMode.STREAMING:
        gui_output = _deliver_with_hooks(
            hooks, inner, writer, gui_dispatcher,
            app_aware=mode is not OutputMode.CLIPBOARD_ONLY,
            erase=(
                functools.partial(_erase_on_gui, gui_dispatcher, key_sender)
                if mode is not OutputMode.CLIPBOARD_ONLY
                else None
            ),
        )
    dictionary = (
        load_dictionary(dictionary_path)
        if dictionary_path is not None
        else DictionaryConfig()
    )
    typed_for_the_box = TextFilterDecorator(
        inner=gui_output,
        pipeline=build_pipeline(
            dictionary,
            pipeline_mode,
            models_dir=models_dir,
            caret_context=read_or_remember(
                read_caret_context,
                _paste_memory,
                _wait_to_reread_caret,
                prefetcher=caret_prefetcher,
            ),
            target_app=_foreground_process,
            terms=load_terms(people_path) if people_path is not None else (),
            on_repick=functools.partial(suggest_heard_as, people_path) if people_path is not None else _ignore_repick,
            # Counted on another thread: the text waits for this call, and a busy disk can take seconds to save the counts.
            on_fired=(
                (lambda rules: ThreadedActionDispatcher().dispatch(functools.partial(rule_counts.add, rules)))
                if rule_counts is not None
                else _ignore_fired
            ),
            on_correction=(
                functools.partial(suggest_correction, people_path)
                if people_path is not None
                else _ignore_correction
            ),
            repick_memory=repick_memory,
            window_hwnd=foreground_hwnd,
        ),
    )
    if last_text_box is None or hooks is None or mode is OutputMode.CLIPBOARD_ONLY or pipeline_mode is PipelineMode.STREAMING:
        return typed_for_the_box
    return BackInTheTextBox(
        typed_for_the_box, last_text_box,
        # An app with a paste rule may take text anywhere, and one above Skryb takes no keys.
        wanted=lambda: not hooks.has_paste_rule() and not window_in_front_refuses_keys(),
        on_moved=caret_prefetcher.forget if caret_prefetcher is not None else _nothing_was_read,
    )


def _clean_up_with_current_rules(paths: AppPaths, text: str, language: str | None = None) -> str:
    """*text* as the cleanup rules switched on now would type it, with no text box to fit it to.

    Read from the saved files each time, as each rebuilt output chain reads
    them, since nothing records the rules a past dictation was typed with.
    """
    pipeline = build_pipeline(
        load_dictionary(paths.dictionary_path), PipelineMode.BATCH,
        models_dir=paths.models_dir, terms=load_terms(paths.people_path),
    )
    return pipeline.process(text, language)


def _nothing_was_read() -> None:
    return None


def _ignore_repick(_picked: Repick) -> None:
    return None


def _ignore_correction(_heard: str, _written: str) -> None:
    return None


def _ignore_fired(_rules: object) -> None:
    return None


def _foreground_process() -> str:
    return foreground_window().process


def _hold_notices_while_locked(notice: Notice, event: SessionChangedEvent) -> None:
    # Waking up tells nothing: the PC can still be locked.
    if event.change in (SessionChange.LOCKED, SessionChange.UNLOCKED):
        notice.hold_back(event.change is SessionChange.LOCKED)


def _start_once_idle(
    event_bus: EventBus,
    *starters: Callable[[], None],
    stagger_seconds: float = 0.0,
) -> None:
    """Start background work the first time dictation is ready, never before."""
    def start(event: StateChangedEvent) -> None:
        if event.new_state != AppState.IDLE.value:
            return
        event_bus.unsubscribe(StateChangedEvent, start)
        if stagger_seconds <= 0.0 or len(starters) <= 1:
            for starter in starters:
                starter()
            return
        threading.Thread(
            target=_run_staggered_starters,
            args=(starters, stagger_seconds),
            daemon=True,
            name="idle-starters",
        ).start()

    event_bus.subscribe(StateChangedEvent, start)


def _run_staggered_starters(
    starters: tuple[Callable[[], None], ...],
    stagger_seconds: float,
) -> None:
    for index, starter in enumerate(starters):
        if index > 0:
            time.sleep(stagger_seconds)
        starter()


def _warm_engine_after_ready(engine: object) -> None:
    warm = getattr(engine, "warm_after_ready", None)
    if callable(warm):
        warm()


def _erase_on_gui(
    gui_dispatcher: GuiThreadDispatcher,
    key_sender: ModifierReleaseWaitingKeySender,
    count: int,
) -> None:
    gui_dispatcher.dispatch(functools.partial(key_sender.send_backspaces, count))


def _deliver_with_hooks(
    hooks: DeliveryHooks,
    inner: TextOutputHandler,
    writer: Win32ClipboardWriter,
    gui_dispatcher: GuiThreadDispatcher,
    *,
    app_aware: bool,
    erase: Callable[[int], None] | None = None,
) -> TextOutputHandler:
    """Remember each dictation for paste-last, paste only into text fields, and report what failed."""
    delivery = AppAwareDelivery(
        paste=inner,
        copy=ClipboardAdapter(writer=writer),
        gui=gui_dispatcher,
        on_failed=hooks.on_failed,
        keys_refused=window_in_front_refuses_keys if app_aware else lambda: False,
        text_field_focused=functools.partial(_text_can_go_in_front, hooks) if app_aware else lambda: True,
        forget_paste=_paste_memory.take_last_paste,
    )
    hooks.last_dictation.route(
        paste=delivery,
        copy=GuiThreadOutputDecorator(
            inner=ClipboardAdapter(writer=writer), dispatcher=gui_dispatcher,
            on_clipboard_failed=hooks.on_clipboard_failed,
        ),
        erase=erase,
        paste_memory=_paste_memory,
    )
    return LastDictationDecorator(delivery, hooks.last_dictation)


def _text_can_go_in_front(hooks: DeliveryHooks) -> bool:
    if _foreground_process() in SKRYB_WINDOW:
        return text_field_focused(in_skryb=True)
    return hooks.has_paste_rule() or text_field_focused()


def _foreground_paste_method(config: JsonConfigAdapter) -> PasteMethod:
    return paste_method_for(_foreground_process(), config.get("output.paste_method_overrides", {}))


def _foreground_has_paste_rule(config: JsonConfigAdapter) -> bool:
    return paste_rule_for(_foreground_process(), config.get("output.paste_method_overrides", {})) is not None


def _always_paste_in(config: JsonConfigAdapter, process: str) -> None:
    config.set(
        "output.paste_method_overrides",
        with_rule_to_paste_in(process, config.get("output.paste_method_overrides", {})),
    )
    config.save()


def _no_paste_report() -> None:
    return None


def _publish_delivery_failure(
    event_bus: EventBus, failure: DeliveryFailure, text: str,
) -> None:
    event_bus.publish(DeliveryFailedEvent(reason=failure.value, text=text, process=_foreground_process()))


def _resolve_output_mode(config: JsonConfigAdapter) -> OutputMode:
    return OutputMode.migrate(config.get("output.mode"))


def _resolve_pipeline_mode(config: JsonConfigAdapter) -> PipelineMode:
    if config.get("transcription.mode", "batch") == "streaming":
        return PipelineMode.STREAMING
    return PipelineMode.BATCH


def _hotkey_actions(
    use_case: RecordAndTranscribeUseCase, toggle_meeting: Callable[[], None] | None = None,
) -> HotkeyActions:
    return HotkeyActions(
        dictate_activate=use_case.on_hotkey_activated,
        dictate_deactivate=use_case.on_hotkey_deactivated,
        paste_last=use_case.paste_last,
        copy_last=use_case.copy_last,
        undo_last=use_case.undo_last,
        restore_raw=use_case.restore_raw,
        toggle_meeting=toggle_meeting,
    )


def _build_hotkey_listener(
    config: JsonConfigAdapter,
    use_case: RecordAndTranscribeUseCase,
    actions: HotkeyActions,
    observer: KeyObserver = ignore_key_event,
    profiler: LatencyProfiler = NULL_PROFILER,
) -> HotkeyListener:
    bindings = parse_bindings(config)
    _paste_memory.set_hotkeys(
        [key.vk for key in binding.keys] for binding in bindings
    )
    return Win32HookAdapter(
        strategies_for(
            bindings, actions,
            double_tap_locks_hold=(
                config.get("hotkey.double_tap_locks_hold", True) is not False
            ),
        ),
        observer,
        cancel=functools.partial(_cancel_with_escape, use_case),
        listen_to_mouse=any(binding.uses_mouse() for binding in bindings),
        mask_menus=send_menu_mask,
        copilot_acts_as_right_ctrl=copilot_key_acts_as_right_ctrl,
        profiler=profiler,
    )


def _profile_session_context(
    config: JsonConfigAdapter,
    hardware_detector: HardwareDetector,
    diagnostics: Callable[[], SessionDiagnostics | None],
) -> dict[str, object]:
    from skryb.core.screen_scaling import primary_monitor_scale
    from skryb.diagnostics.session import _os_label

    cpu_physical: int | None = None
    cpu_logical: int | None = os.cpu_count()
    memory_gb: float | None = None
    try:
        import psutil

        cpu_physical = psutil.cpu_count(logical=False)
        cpu_logical = psutil.cpu_count(logical=True)
        memory_gb = round(psutil.virtual_memory().total / (1024 ** 3), 1)
    except ImportError:
        pass

    hardware = hardware_detector.peek()
    diag = diagnostics()
    return {
        "session_id": session_id(),
        "app_version": app_version(),
        "os": _os_label(),
        "cpu_physical": cpu_physical,
        "cpu_logical": cpu_logical,
        "memory_gb": memory_gb,
        "hardware_kind": hardware.kind if hardware is not None else "unprobed",
        "hardware_name": hardware.device_name if hardware is not None else "",
        "npu": hardware.npu if hardware is not None else None,
        "has_npu": hardware.has_npu if hardware is not None else False,
        "screen_scale": primary_monitor_scale(),
        "model": diag.active_model if diag is not None else str(config.get("transcription.model_size", DEFAULT_MODEL)),
        "engine": diag.active_engine if diag is not None else str(config.get("transcription.engine", "auto")),
        "device": diag.active_device if diag is not None else str(config.get("transcription.device", "auto")),
        "copilot_as_right_ctrl": copilot_key_acts_as_right_ctrl(),
        "boost_quiet_speech": config.get("audio.boost_quiet_speech", True) is not False,
        "shortcuts": [
            {"keys": b.combo, "mode": b.mode.value, "action": b.action.value}
            for b in parse_bindings(config)
        ],
    }


def _describe_dictation_shortcuts(config: JsonConfigAdapter) -> str:
    return ", ".join(
        f"{binding.combo} ({binding.mode.value})"
        for binding in parse_bindings(config)
        if binding.action is BindingAction.DICTATE
    ) or "none"



def _chosen_microphone(config: JsonConfigAdapter) -> str:
    return str(config.get("audio.input_device", "") or "")


def _meeting_microphones(config: JsonConfigAdapter, microphones: Microphones) -> list[str]:
    """What a dictation begun now would record, by Windows' ids: the microphone in use, then Windows'
    default, for when that one refuses."""
    connected = microphones.connected_now()
    preferred = RecordingPreferences.from_config(config).preferred_devices
    in_use = microphone_in_use(preferred, _chosen_microphone(config), list(connected), connected)
    return list(dict.fromkeys(map(windows_endpoint, (in_use, SYSTEM_DEFAULT))))


def _wake_after_idle_seconds(
    config: JsonConfigAdapter, diagnostics: SessionDiagnostics,
) -> float:
    # PyTorch on a processor has no clocked-down GPU to wake, and its warmup decode
    # is slow enough to hold up the dictation behind it. Skryb's own engines for
    # processors are noted as "auto", and are woken.
    if diagnostics.active_device == "cpu":
        return 0.0
    return _seconds(config, "transcription.wake_after_idle_seconds", _WAKE_AFTER_IDLE_SECONDS)


def _seconds(config: JsonConfigAdapter, key: str, default: float) -> float:
    """A time from the settings file, 0 for never; *default* when somebody wrote something else there."""
    value = config.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int | float):
        return default
    return max(float(value), 0.0)


def _dictation_language(config: JsonConfigAdapter) -> str:
    language = config.get("transcription.language", "en")
    return language if language in LANGUAGES else "en"


def _prepare_audio(config: JsonConfigAdapter, audio: AudioSegment) -> AudioSegment:
    if config.get("audio.boost_quiet_speech", True) is False:
        return audio
    return boost_quiet_speech(audio)


def _microphone_menu(
    config: JsonConfigAdapter, microphones: Microphones,
) -> tuple[list[tuple[str, str]], str]:
    return list(microphones.connected_now().items()), _chosen_microphone(config)


def _language_menu(config: JsonConfigAdapter, settings: SettingsService) -> tuple[list[tuple[str, str]], str]:
    current = _dictation_language(config)
    return languages_to_offer(settings.installed_models(), current), current


def _model_menu(settings: SettingsService) -> tuple[list[tuple[str, str]], str]:
    return models_to_offer(settings.installed_models()), settings.selected_model()


def _save_choice(
    api: CoreApi, tell: Callable[[str], None], change: Callable[[SettingsDraft], SettingsDraft],
) -> None:
    """Save what was picked in the menu by the clock, or say why it can't be saved now."""
    try:
        api.change_settings(change)
    except ApiError as exc:
        tell(exc.error)


def _dictation_actions(use_case: RecordAndTranscribeUseCase) -> dict[str, Callable[[], None]]:
    """What `skryb dictate` can ask for. The shortcut's press starts a dictation, or ends the one going on."""
    def start() -> None:
        if not use_case.is_recording():
            use_case.on_hotkey_activated()

    return {
        "toggle": use_case.on_hotkey_activated,
        "start": start,
        "stop": use_case.on_hotkey_deactivated,
        "cancel": use_case.on_cancel,
    }


def _cancel_with_escape(use_case: RecordAndTranscribeUseCase) -> bool:
    """Esc cancels a recording in progress, and only then is it swallowed."""
    if not use_case.is_recording():
        return False
    use_case.on_cancel()
    return True


def _load_engine_with_fallback(
    config: JsonConfigAdapter,
    paths: AppPaths,
    registry: EngineRegistry,
    hardware_detector: HardwareDetector,
    license_policy: LicensePolicy,
    diagnostics: SessionDiagnostics,
    preload: EnginePreload | None = None,
) -> TranscriptionEngine:
    """Try the active engine on its preferred device, and what is left for the same model after that.

    Never switches silently: ``fell_back`` on the engine returned says where
    dictation ended up and why, for the window and the tray. Every step runs
    the model files already here, so none starts a download. A *preload* that
    startup already began stands in for the first attempt.
    """
    started_at = time.monotonic()
    device = resolve_device(
        config, registry, hardware_detector,
        selectable_engine_ids(config, registry, paths.models_dir, hardware_detector.peek()),
    )
    try:
        try:
            engine = (
                _take_preloaded(preload) if preload is not None
                else _load_engine(
                    config, paths, registry, hardware_detector, license_policy,
                )
            )
        except (RuntimeError, OSError, EngineWarmupError) as exc:
            _logger.warning("load_engine: primary device failed: %s", exc)
            engine, device = _load_next_engine_down(
                exc, config, paths, registry, hardware_detector, license_policy,
            )
            engine.pytorch_could_help = _pytorch_could_help(exc, config, registry, hardware_detector.peek())
            engine.fell_back = _fallback_note(exc, engine, config)
        _remember_whether_the_card_needs_pytorch(config, engine, device, hardware_detector.peek())
    except Exception as exc:
        diagnostics.engine_load_failed(
            time.monotonic() - started_at, exc, device,
        )
        raise
    diagnostics.engine_loaded(time.monotonic() - started_at, device)
    hardware = hardware_detector.peek()
    if hardware is not None and hardware.problem:
        engine.fell_back = f"{hardware.problem} Until then your processor does the work. {_best_on_the_processor(config)}"
    return engine


def _load_next_engine_down(
    failed: Exception,
    config: JsonConfigAdapter,
    paths: AppPaths,
    registry: EngineRegistry,
    hardware_detector: HardwareDetector,
    license_policy: LicensePolicy,
) -> tuple[TranscriptionEngine, str]:
    """PyTorch on the same card where a native engine failed and PyTorch has code for that card, else the processor."""
    if isinstance(failed, GpuEngineError):
        if not graphics_memory_is_full(failed):  # by a game, which says nothing about the card
            hardware_detector.forget_trial()
        if _pytorch_runs_the_model_on(hardware_detector.peek(), config, registry) and _pytorch_has_code_for_this_card():
            try:
                return _load_engine(config, paths, registry, hardware_detector, license_policy, "cuda"), "cuda"
            except Exception as exc:
                _logger.warning("load_engine: PyTorch failed on the card too: %s", exc)
    _logger.info("load_engine: retrying on CPU")
    return _load_engine(config, paths, registry, hardware_detector, license_policy, "cpu"), "cpu"


def _pytorch_runs_the_model_on(hardware: HardwareProfile | None, config: JsonConfigAdapter, registry: EngineRegistry) -> bool:
    model = get_model_info(config.get("transcription.model_size", DEFAULT_MODEL))
    return hardware is not None and any(
        engine.requires_torch and engine.engine_id in model.compatible_engines and hardware.kind in engine.supported_hardware
        for engine in registry.all_descriptors()
    )


def _pytorch_has_code_for_this_card() -> bool:
    with loading():  # its first look at a card can take Skryb down as well
        return TorchHardwareDetector().detect().kind != "cpu"


def _remember_whether_the_card_needs_pytorch(
    config: JsonConfigAdapter, engine: TranscriptionEngine, device: str, hardware: HardwareProfile | None,
) -> None:
    """So that PyTorch is there at the next start, and isn't deleted as something that nothing uses. Whatever kept Skryb's
    own engine from the card this time has passed once that engine runs on it again."""
    took_over = engine.fell_back is not None and device == "cuda"
    runs_on_the_card = engine.fell_back is None and hardware is not None and hardware.kind != "cpu"
    if (took_over or runs_on_the_card) and config.get(FOR_THE_CARD, False) is not took_over:
        config.set(FOR_THE_CARD, took_over)
        config.save()


def _pytorch_could_help(
    failed: Exception, config: JsonConfigAdapter, registry: EngineRegistry, hardware: HardwareProfile | None,
) -> bool:
    """Whether a download of PyTorch could use the card that Skryb's own engine failed on. A full card is only full for now."""
    if hardware is None or not isinstance(failed, GpuEngineError) or graphics_memory_is_full(failed):
        return False
    return _pytorch_runs_the_model_on(hardware, config, registry) and can_run_pytorch(hardware) and not pytorch_runs_on(hardware)


def _pytorch_for_the_card(engine: TranscriptionEngine, models_dir: Path, hardware: HardwareProfile | None) -> ArchivesJob | None:
    job = pytorch_job(models_dir, hardware, chunked_downloader()) if engine.pytorch_could_help else None
    return None if job is None or job.done else job


def _keep_pytorch_for_the_card(config: JsonConfigAdapter) -> None:
    config.set(FOR_THE_CARD, True)
    config.save()


def _fallback_note(failed: Exception, engine: TranscriptionEngine, config: JsonConfigAdapter) -> str:
    if getattr(engine, "encoder_device", None) == "GPU":
        return f"Skryb switched to a slower way of using your graphics card. {in_words(failed)}"
    if engine.pytorch_could_help:
        return f"Your processor took over. The Model page has a slower way to use your graphics card, as a download. {in_words(failed)}"
    return f"Your processor took over. {_best_on_the_processor(config)} {in_words(failed)}"


def _best_on_the_processor(config: JsonConfigAdapter) -> str:
    """A big model can take many times as long as the dictation there, so the small one is worth naming."""
    if config.get("transcription.model_size") in (COHERE, "qwen3-asr-1.7b") and _dictation_language(config) == "en":
        return f"{model_label(CPU_DEFAULT_MODEL)} is much faster there."
    return "Dictation is slower there."


def _load_engine(
    config: JsonConfigAdapter,
    paths: AppPaths,
    registry: EngineRegistry,
    hardware_detector: HardwareDetector,
    license_policy: LicensePolicy,
    device: str | None = None,
) -> TranscriptionEngine:
    engine = create_engine_for_active_model(
        config, paths, registry, hardware_detector,
        license_policy=license_policy, device_override=device,
    )
    with loading():
        engine.load_model()
        milestone("model-loaded")
        _warmup_safely(engine)
    return engine


def _take_preloaded(preload: EnginePreload) -> TranscriptionEngine:
    """The engine startup began loading before the tray existed."""
    engine = preload.wait()
    if not preload.warmed:
        _warmup_safely(engine)
    return engine


_STREAMING_DEVICE = "cuda"
_NO_CARD_FOR_STREAMING = (
    "Text while you talk needs an NVIDIA RTX or GTX 16 card, or an AMD RX 7000 card or newer. "
    "Choose \"When you stop\" on the Model page."
)
_CARD_CAME_LATER = (
    "Text while you talk can't run on this graphics card yet. "
    "Download Nemotron Streaming on the Model page, or choose \"When you stop\" there."
)


def _load_streaming_engine(
    config: JsonConfigAdapter,
    paths: AppPaths,
    hardware_detector: HardwareDetector,
    license_policy: LicensePolicy,
    diagnostics: SessionDiagnostics,
) -> StreamingTranscriptionEngine:
    """Build, load, and warm the GPU-only streaming engine for the active model.

    Streaming bypasses ``engine_factory`` entirely, so it asserts the
    licence itself rather than inheriting the factory's check.
    """
    started_at = time.monotonic()
    try:
        model_info = get_model_info(
            config.get("transcription.model_size", DEFAULT_MODEL)
        )
        license_policy.assert_accepted(model_info)
        hardware = hardware_detector.detect()
        if not can_run_pytorch(hardware):
            raise ConfigurationError(hardware.problem or _NO_CARD_FOR_STREAMING)
        if not pytorch_runs_on(hardware):  # Nemotron brings one that does
            raise ConfigurationError(_CARD_CAME_LATER)
        engine = _build_streaming_engine_for(model_info, paths)
        engine.load_model()
        milestone("model-loaded")
        _warmup_safely(engine)
    except Exception as exc:
        diagnostics.engine_load_failed(
            time.monotonic() - started_at, exc, _STREAMING_DEVICE,
        )
        raise
    diagnostics.engine_loaded(
        time.monotonic() - started_at, _STREAMING_DEVICE,
    )
    return engine


def _build_streaming_engine_for(
    model_info: ModelInfo, paths: AppPaths,
) -> StreamingTranscriptionEngine:
    """Route to the streaming engine class declared by the model.

    ``nemotron_streaming`` models use the clean-room cache-aware engine; all
    other streaming models use the windowed nano-parakeet engine.
    """
    if "nemotron_streaming" in model_info.compatible_engines:
        return _build_cache_aware_streaming_engine(model_info, paths)
    from skryb.transcription.streaming.parakeet_streaming_engine import (
        StreamingNanoParakeetEngine,
    )

    return StreamingNanoParakeetEngine(
        repo_id=model_info.repo_id,
        model_dir=paths.models_dir,
        device=_STREAMING_DEVICE,
    )


def _build_cache_aware_streaming_engine(
    model_info: ModelInfo, paths: AppPaths,
) -> StreamingTranscriptionEngine:
    from skryb.transcription.streaming.cache_aware.engine import (
        CacheAwareStreamingEngine,
    )

    return CacheAwareStreamingEngine(
        repo_id=model_info.repo_id,
        model_dir=paths.models_dir,
        device=_STREAMING_DEVICE,
    )


def _load_active_engine_installer(
    config: JsonConfigAdapter,
    paths: AppPaths,
    registry: EngineRegistry,
    hardware_detector: HardwareDetector,
    license_policy: LicensePolicy,
    diagnostics: SessionDiagnostics,
    preload: EnginePreload | None = None,
) -> EngineInstaller:
    """Load the engine for the active mode and return its installer.

    Streaming is GPU-only and never falls back to CPU; batch keeps the
    CPU fallback inside ``_load_engine_with_fallback``. Startup preloads
    batch engines only, so a *preload* never reaches the streaming path.
    """
    if config.get("transcription.mode", "batch") == "streaming":
        engine = _load_streaming_engine(
            config, paths, hardware_detector, license_policy, diagnostics,
        )
        return make_engine_installer(
            engine, lambda use_case, loaded: use_case.set_streaming_engine(loaded),
        )
    engine = _load_engine_with_fallback(
        config, paths, registry, hardware_detector, license_policy, diagnostics,
        preload,
    )
    return make_engine_installer(
        engine, lambda use_case, loaded: use_case.set_engine(loaded),
    )


def _load_engine_and_attach(
    config: JsonConfigAdapter,
    paths: AppPaths,
    registry: EngineRegistry,
    hardware_detector: HardwareDetector,
    license_policy: LicensePolicy,
    diagnostics: SessionDiagnostics,
    *,
    use_case: RecordAndTranscribeUseCase,
    state_machine: AppStateMachine,
    event_bus: EventBus,
    preload: EnginePreload | None = None,
) -> None:
    """Background-thread entry point for engine load + state attach.

    Loads the mode-appropriate engine and installs it into the use case,
    then flips ``LOADING → IDLE``. Failures publish
    :class:`EngineLoadFailedEvent` and recover to ``IDLE`` (via ``ERROR``)
    so the app stays swappable - see :func:`_recover_from_failed_load`.
    A recording that began meanwhile goes on either way.
    Exceptions never escape - daemon threads silently drop them.

    A settings swap that finishes first has already ended ``LOADING`` with
    the engine the user picked, so this one is discarded, and a failure
    is only logged.
    """
    milestone("engine-load-started")
    try:
        attached = _load_and_attach_startup_engine(
            config, paths, registry, hardware_detector, license_policy, diagnostics,
            use_case=use_case, state_machine=state_machine, preload=preload,
        )
    except Exception as exc:
        _recover_unless_replaced(exc, config, state_machine, event_bus)
        return
    if not attached:
        _logger.info("A settings change replaced the startup engine; discarded it.")
        return
    milestone("warm-ready")
    _logger.info("Engine ready.")


# Held while the startup load or a settings swap installs its engine and ends
# LOADING, so whichever finishes later can't undo the other.
_ENGINE_INSTALL = threading.Lock()


def _load_and_attach_startup_engine(
    config: JsonConfigAdapter,
    paths: AppPaths,
    registry: EngineRegistry,
    hardware_detector: HardwareDetector,
    license_policy: LicensePolicy,
    diagnostics: SessionDiagnostics,
    *,
    use_case: RecordAndTranscribeUseCase,
    state_machine: AppStateMachine,
    preload: EnginePreload | None,
) -> bool:
    """Load the startup engine and attach it, unless a swap ended LOADING first; whether it was attached."""
    installer = _load_active_engine_installer(
        config, paths, registry, hardware_detector, license_policy, diagnostics,
        preload,
    )
    with _ENGINE_INSTALL:
        if not state_machine.is_loading():
            installer.discard()
            return False
        installer(use_case)
        state_machine.end_loading()
    return True


def _recover_unless_replaced(
    exc: Exception,
    config: JsonConfigAdapter,
    state_machine: AppStateMachine,
    event_bus: EventBus,
) -> None:
    with _ENGINE_INSTALL:
        if state_machine.is_loading():
            _recover_from_failed_load(exc, config, state_machine, event_bus)
            return
    _logger.warning("The startup engine failed after a settings change replaced it: %s", exc)


def _ending_startup_load(
    installer: EngineInstaller, state_machine: AppStateMachine,
) -> EngineInstaller:
    """*installer*, which also ends LOADING when the startup load is still running.

    The NPU engine's first startup load takes minutes. An engine the user
    picks in settings meanwhile goes live at once, and a shortcut pressed
    while loading fires on it.
    """

    def install(use_case: object) -> None:
        with _ENGINE_INSTALL:
            installer(use_case)
            state_machine.end_loading()

    return install


def _recover_from_failed_load(
    exc: Exception,
    config: JsonConfigAdapter,
    state_machine: AppStateMachine,
    event_bus: EventBus,
) -> None:
    """Surface a failed initial load, then return to ``IDLE``.

    A machine left in ``ERROR`` would answer no shortcut until a restart. It
    only passes *through* ``ERROR`` - the tray paints its sticky error
    icon on :class:`EngineLoadFailedEvent` and holds it across the
    subsequent ``ERROR → IDLE`` change - then settles on ``IDLE`` so the
    user can pick or re-download a working model. Going via ``ERROR``
    (rather than straight ``LOADING → IDLE``) also avoids replaying a hotkey
    that was queued during the failed load into the still-placeholder
    engine, since that replay only fires on a direct ``LOADING → IDLE``
    transition.
    """
    _logger.exception("Engine load failed: %s", exc)
    event_bus.publish(
        EngineLoadFailedEvent(
            model_name=str(
                config.get("transcription.model_size", DEFAULT_MODEL)
            ),
            error=in_words(exc),
        )
    )
    state_machine.end_loading(failed=True)


def _spawn_engine_load_thread(
    config: JsonConfigAdapter,
    paths: AppPaths,
    registry: EngineRegistry,
    hardware_detector: HardwareDetector,
    license_policy: LicensePolicy,
    diagnostics: SessionDiagnostics,
    *,
    use_case: RecordAndTranscribeUseCase,
    state_machine: AppStateMachine,
    event_bus: EventBus,
    preload: EnginePreload | None = None,
) -> None:
    thread = threading.Thread(
        target=_load_engine_and_attach,
        args=(
            config, paths, registry, hardware_detector, license_policy, diagnostics,
        ),
        kwargs={
            "use_case": use_case,
            "state_machine": state_machine,
            "event_bus": event_bus,
            "preload": preload,
        },
        daemon=True,
        name="engine-load",
    )
    thread.start()


def _warmup_safely(engine: TranscriptionEngine) -> None:
    """Run warmup, classifying failures into transient vs. unrecoverable.

    Transient failures (e.g. ``RuntimeError`` from a backend's first
    kernel compile on silent audio) are swallowed so the first real
    transcription just pays the cold-start cost. Unrecoverable failures
    - missing backend, missing model file, dead device - are re-raised
    as :class:`EngineWarmupError` so the bootstrap layer can publish
    :class:`EngineLoadFailedEvent` and surface an actionable message
    to the tray instead of leaving a half-broken engine attached. A native
    GPU engine's own failure is passed on as it is: every dictation would
    end like this one, and the loader knows what to try instead.
    """
    started_at = time.monotonic()
    try:
        _run_warmup(engine)
    except GpuEngineError:
        engine.dispose()  # what is tried next needs its graphics memory
        raise
    except (
        EngineDependencyMissingError,
        ImportError,
        FileNotFoundError,
        OSError,
    ) as exc:
        raise EngineWarmupError(in_words(exc)) from exc
    except Exception as exc:
        _logger.warning("Engine warmup failed (non-fatal): %s", exc)
        return
    _logger.info(
        "Engine warmup complete in %.2fs", time.monotonic() - started_at,
    )


def _run_warmup(engine: TranscriptionEngine) -> None:
    if not getattr(engine, "needs_startup_warmup", True):
        return
    engine.warmup()


def _make_active_engine_provider(
    config: JsonConfigAdapter,
    hardware_detector: HardwareDetector,
    registry: EngineRegistry,
    models_dir: Path,
) -> Callable[[], EngineId]:
    """Return a callable the composite ModelManager polls on each op.

    Resolves the active engine the SAME way the loader does - biased
    toward whichever engine actually has loadable files on disk (see
    ``create_engine_for_active_model``). The composite routes
    ``is_installed`` to this active child, so without the on-disk bias a
    model present only under another engine's repo looked uninstalled in
    the UI even though the loader could open it. Tying both to the same
    resolution keeps the
    install state and the loader in agreement.
    """
    def provider() -> EngineId:
        model_name = config.get(
            "transcription.model_size", DEFAULT_MODEL,
        )
        model_info = get_model_info(model_name)
        return resolve_engine_id(
            config, model_info, hardware_detector, registry,
            installed_engines=engines_with_model_on_disk(
                model_info, models_dir,
            ),
        )
    return provider


def _urdu_model_between_files(event_bus: EventBus) -> KeptUrduModel:
    """The Urdu model a file leaves for the next one, out of the way as soon as dictation loads another model."""
    kept = KeptUrduModel()
    event_bus.subscribe(EngineLoadStartedEvent, lambda _event: kept.let_go())
    return kept


def _build_meetings(
    config: JsonConfigAdapter,
    paths: AppPaths,
    registry: EngineRegistry,
    hardware_detector: HardwareDetector,
    license_policy: LicensePolicy,
    download_manager: DownloadManager,
    settings_service: SettingsService,
    use_case: RecordAndTranscribeUseCase,
    *,
    microphones: Callable[[], list[str]],
    kept_urdu: KeptUrduModel,
    publish: Callable[[dict[str, object]], None],
    on_change: Callable[[bool], None],
    english: Callable[[], English | None],
    on_session_started: Callable[[str, Path, bool], None] = lambda _id, _folder, _is_file: None,
    on_session_stopping: Callable[[str], None] = lambda _id: None,
    on_session_saved: Callable[[str, str, Path, bool], None] = lambda _old, _new, _folder, _is_file: None,
) -> tuple[MeetingRecorder, MeetingModelFiles]:
    """Meeting recording, sharing dictation's model where that writes meetings, too."""
    meeting_only = build_hf_model_manager(
        paths.models_dir, download_manager, license_policy, {info.name: info for info in (DIARIZER, SMALL_DIARIZER, ROMAN_URDU)},
        hardware_detector.peek,
    )
    meeting_only_downloads = DownloadCoordinator(meeting_only)
    files = MeetingModelFiles(
        language=lambda: meeting_settings_from(config).language,
        dictation_model=lambda: use_case.current_engine().model_name or settings_service.selected_model(),
        offered=lambda language: offered_for_meetings(
            language, (here := hardware_detector.peek()) and here.kind, settings_service.engine_candidates_for,
        ),
        diarizer=lambda: diarizer_for(hardware_detector.peek()),
        meeting_only=meeting_only.list_models,
        meeting_only_installed=meeting_only.is_installed,
        download_meeting_only=meeting_only_downloads.start,
        is_installed=settings_service.is_installed,
        start_download=settings_service.start_download,
    )
    def make_models(settings: object) -> object:
        from skryb.meetings.asr import (
            MeetingModels,
            build_meeting_asr,
            diarizer_snapshot,
            native_diarizer_for,
            roman_urdu_snapshot,
        )

        return MeetingModels(
            language=settings.language,
            dictation_engine=use_case.current_engine,
            turn=use_case.meeting_turn,
            asr_model=functools.partial(files.asr_model, settings.language),
            build_asr=functools.partial(build_meeting_asr, paths, registry, hardware_detector, license_policy),
            diarizer_snapshot=functools.partial(diarizer_snapshot, paths.models_dir),
            roman_urdu_snapshot=functools.partial(roman_urdu_snapshot, paths.models_dir),
            native_diarizer=functools.partial(native_diarizer_for, hardware_detector),
            kept_urdu=kept_urdu,
        )

    def make_capture(record_microphone: bool) -> object:
        from skryb.meetings.capture import Capture

        return Capture(microphones if record_microphone else list)

    recorder = MeetingRecorder(
        settings=functools.partial(meeting_settings_from, config),
        missing_models=files.missing,
        make_models=make_models,
        make_capture=make_capture,
        publish=publish,
        people=paths.people_path,
        on_change=on_change,
        english=english,
        on_session_started=on_session_started,
        on_session_stopping=on_session_stopping,
        on_session_saved=on_session_saved,
    )
    return recorder, files


def _device_of(engine: TranscriptionEngine) -> tuple[str | None, str | None]:
    """The device an engine that can say runs dictation on, GPU, NPU or CPU, and why when it is not the one it should be."""
    return getattr(engine, "encoder_device", None), engine.fell_back or getattr(engine, "device_note", None)


def _publish_device_changes(
    device: Callable[[], tuple[str | None, str | None]],
    publish: Callable[[], None],
    stop: threading.Event,
    every: float = 1.0,
) -> None:
    """Tell the shell when dictation moves by itself, as when the NPU takes over from Phonon's CPU stand-in."""
    seen = device()
    while not stop.wait(every):
        now = device()
        if now != seen:
            seen = now
            publish()


def _rest_when_quiet(
    use_case: RecordAndTranscribeUseCase,
    config: JsonConfigAdapter,
    in_meeting: Callable[[], bool],
    rest_window: Callable[[], None],
    stop: threading.Event,
    every: float = 60.0,
) -> None:
    """Give back what nobody has needed for a while: the window's memory, and the model's, which a game or another program can use."""
    def rest_model() -> None:
        after = _seconds(config, "transcription.rest_after_idle_seconds", _REST_AFTER_IDLE_SECONDS)
        if after > 0:
            use_case.rest_engine_if_quiet(after, in_meeting())

    while not stop.wait(every):
        for what, rest in (("window", rest_window), ("model", rest_model)):
            try:
                rest()
            except Exception:  # noqa: BLE001 - the next look comes in a minute
                _logger.warning("The %s couldn't be sent to rest.", what, exc_info=True)


def _still_writing(use_case: RecordAndTranscribeUseCase, meetings: MeetingRecorder) -> bool:
    """Whether a dictation, a meeting or a file is under way or still gets its text. Skryb closes for no update before."""
    return use_case.is_dictating() or meetings.live() is not None


def _something_is_going_on(meetings: MeetingRecorder, hub: EventHub, updater: ReleaseUpdater | None) -> bool:
    """A meeting, a file, a download or an update, which the user may well want to look at again in a moment."""
    updating = updater is not None and (updater.is_installing() or updater.status().state == "downloading")
    return meetings.live() is not None or hub.is_downloading() or updating


def _toggle_meeting(meetings: MeetingRecorder, explain: Callable[[str], None]) -> None:
    """Start or stop from the tray or a shortcut; a meeting that cannot start says why and opens the Meetings page."""
    try:
        meetings.toggle()
    except MeetingError as exc:
        explain(str(exc))


def _bring_back_unfinished(
    config: JsonConfigAdapter, paths: AppPaths, diagnostics: SessionDiagnostics,
    use_case: RecordAndTranscribeUseCase, event_bus: EventBus,
) -> None:
    """What was said before Skryb closed without its text goes into history. The newest is offered once nobody dictates."""
    if not content_recording_enabled(config):
        delete_unfinished(paths.diagnostics_dir)
        return
    if days := history_retention_days(config):
        delete_unfinished(paths.diagnostics_dir, utc_now() - timedelta(days=days))
    never_written = RuntimeError("Skryb closed before it wrote this down.")
    newest = bring_back(
        paths.diagnostics_dir, paths.session_dir.name,
        lambda audio, at: diagnostics.transcription_finished(audio, never_written, at),
    )
    if newest is None:
        return
    while use_case.is_dictating():
        time.sleep(1.0)
    recording, seconds = newest
    event_bus.publish(DictationBroughtBackEvent(recording=recording, audio_seconds=seconds))


def _play_kept_recording(use_case: RecordAndTranscribeUseCase) -> None:
    audio = use_case.kept_recording()
    if audio is not None:
        play_audio(audio)


# An NPU engine's first load converts and compiles the model, which can take minutes.
_ENGINE_LOAD_TIMEOUT_SECONDS = 600.0


def _build_settings_service(
    config: JsonConfigAdapter,
    paths: AppPaths,
    event_bus: SimpleEventBus,
    model_manager: ModelManager,
    use_case: RecordAndTranscribeUseCase,
    action_dispatcher: ActionDispatcher,
    state_machine: AppStateMachine,
    registry: EngineRegistry,
    hardware_detector: HardwareDetector,
    license_policy: LicensePolicy,
    diagnostics: SessionDiagnostics,
) -> SettingsService:
    install_cache = ModelInstallationCache(model_manager, event_bus)
    downloads = DownloadCoordinator(model_manager)
    hot_swap = EngineHotSwapCoordinator(
        use_case=use_case,
        event_bus=event_bus,
        loader=lambda: _ending_startup_load(
            _load_active_engine_installer(
                config, paths, registry, hardware_detector, license_policy, diagnostics,
            ),
            state_machine,
        ),
        action_dispatcher=action_dispatcher,
        timeout_seconds=_ENGINE_LOAD_TIMEOUT_SECONDS,
        live_model=config.get("transcription.model_size", DEFAULT_MODEL),
    )
    service = SettingsService(
        config=config,
        model_manager=model_manager,
        event_bus=event_bus,
        install_cache=install_cache,
        downloads=downloads,
        hot_swap=hot_swap,
        state_machine=state_machine,
        dictionary_path=paths.dictionary_path,
        license_policy=license_policy,
        registry=registry,
        hardware_detector=hardware_detector,
        repaint_app_icon=_app_icon_painter(config),
        people_path=paths.people_path,
    )
    # Populate the cache on a background thread once IDLE so startup pays zero scan cost.
    _start_once_idle(
        event_bus,
        lambda: threading.Thread(
            target=install_cache.populate_all,
            daemon=True,
            name="install-cache-populate",
        ).start(),
    )
    return service


def build_first_run_settings_service(
    config: JsonConfigAdapter,
    event_bus: SimpleEventBus,
    model_manager: ModelManager,
    registry: EngineRegistry,
    hardware_detector: HardwareDetector,
    dictionary_path: Path,
    license_policy: LicensePolicy,
) -> SettingsService:
    """Build a SettingsService for the first-run setup window.

    No engine is loaded yet (the user hasn't picked a model), so the
    service uses a :class:`NullEngineHotSwap` - the first-run window
    never triggers a hot-swap because ``build_app`` will load the
    initial engine after setup completes.
    """
    install_cache = ModelInstallationCache(model_manager, event_bus)
    downloads = DownloadCoordinator(model_manager)
    hot_swap = NullEngineHotSwap()
    return SettingsService(
        config=config,
        model_manager=model_manager,
        event_bus=event_bus,
        install_cache=install_cache,
        downloads=downloads,
        hot_swap=hot_swap,
        state_machine=AppStateMachine(event_bus),
        dictionary_path=dictionary_path,
        license_policy=license_policy,
        registry=registry,
        hardware_detector=hardware_detector,
    )


def build_app(
    config: JsonConfigAdapter,
    paths: AppPaths,
    root: tkinter.Misc,
    event_bus: SimpleEventBus | None = None,
    download_manager: DownloadManager | None = None,
    *,
    registry: EngineRegistry,
    hardware_detector: HardwareDetector,
    license_policy: LicensePolicy,
    api_server: ApiServer,
    preload: EnginePreload | None = None,
    second_launches: SecondLaunches | None = None,
    check_for_updates: bool = False,
    old_settings: str = "",
) -> SystemTrayApp:
    milestone("build-app-started")
    bring_up_to_date(config)

    if event_bus is None:
        event_bus = SimpleEventBus()
    if download_manager is None:
        download_manager = DownloadManager(event_bus=event_bus)

    # Short audio cues: record start/stop (both batch and streaming) and a
    # distinct chime when the engine becomes ready to transcribe. The event
    # bus retains the subscriptions, so the beepers outlive this function
    # without an explicit reference.
    preferences = functools.partial(RecordingPreferences.from_config, config)
    cue_player = _cue_player(preferences)
    cue_player.warm_in_background()
    CueBeeper(event_bus, cue_player)
    EngineReadyBeeper(event_bus, cue_player)
    milestone("build-app-audio")

    state_machine = AppStateMachine(event_bus, initial_state=AppState.LOADING)
    diagnostics_box: list[SessionDiagnostics] = []
    profiler = LatencyProfiler(
        paths.session_dir / PROFILE_FILE_NAME,
        enabled=lambda: config.get("diagnostics.capture_profile", False) is True,
        session_context=lambda: _profile_session_context(
            config, hardware_detector, lambda: diagnostics_box[0] if diagnostics_box else None,
        ),
    )
    diagnostics = SessionDiagnostics(
        paths, config, registry, hardware_detector, defer_startup_io=True, profiler=profiler,
    )
    diagnostics_box.append(diagnostics)
    atexit.register(diagnostics.dispose)
    log_caret_text_when(functools.partial(content_recording_enabled, config))
    edit_capture = _build_edit_capture(config, paths)
    rule_counts = RuleCounts(paths.rule_counts_path)
    if edit_capture is not None:
        atexit.register(edit_capture.stop)

    recorder = SoundDeviceAdapter(
        sample_rate=config.get("audio.sample_rate", 16000),
        device_name=functools.partial(_chosen_microphone, config),
        on_device_missing=lambda name: event_bus.publish(
            MicrophoneMissingEvent(name=name),
        ),
        preferred_names=lambda: preferences().preferred_devices,
        tail_seconds=0.15,
    )
    # Re-scanning the hardware restarts PortAudio, which would cut off a
    # recording, so it waits until the app is idle.
    microphones = Microphones(
        is_busy=lambda: state_machine.state != AppState.IDLE or recorder.is_recording(),
    )
    SilenceWatchdog(
        event_bus,
        level=lambda: recorder.current_rms,
        blocks=lambda: recorder.blocks,
        device_name=lambda: microphones.label(recorder.device_name),
        enabled=lambda: preferences().warn_when_silent,
    )
    ducking = AudioDucking(
        event_bus,
        mode=lambda: preferences().duck_other_audio,
        level=lambda: preferences().duck_level,
        list_sessions=core_audio_sessions,
        notes=local_data_dir() / "lowered-volumes.json",
    )
    stay_awake_while_dictating(event_bus)

    # The GUI thread is the only thread that owns a window and a
    # message pump, so Win32 clipboard / SendInput calls have to run
    # there. The dispatcher's queue is drained by a poller on the Tk
    # ``root`` (the main thread), and it is injected everywhere output
    # handlers are constructed.
    gui_dispatcher = TkGuiThreadDispatcher(root)
    output_mode = _resolve_output_mode(config)
    pipeline_mode = _resolve_pipeline_mode(config)
    last_dictation = LastDictation()
    delivery_hooks = DeliveryHooks(
        last_dictation=last_dictation,
        paste_method=functools.partial(_foreground_paste_method, config),
        has_paste_rule=functools.partial(_foreground_has_paste_rule, config),
        on_failed=functools.partial(_publish_delivery_failure, event_bus),
        on_clipboard_failed=lambda error: notice.show(in_words(error), warning=True),
        on_pasted=lambda: event_bus.publish(TextPastedEvent()),
        reliable_paste=functools.partial(waits_for_slow_apps, config),
        keep_out_of_clipboard_history=(
            lambda: config.get("output.keep_out_of_clipboard_history", False) is True
        ),
    )
    caret_prefetcher = CaretContextPrefetcher(
        read_twice(read_caret_context, _wait_to_reread_caret), foreground_hwnd, _paste_memory.moves,
    )
    repick_memory = RepickMemory()
    last_text_box = LastTextBox(foreground_hwnd, Win32KeySender().send_escape)
    event_bus.subscribe(RecordingStartedEvent, lambda _event: last_text_box.look(patiently=True))

    def read_the_box_ahead() -> None:
        caret_prefetcher.start()
        last_text_box.look()

    output = _build_output(
        output_mode, gui_dispatcher, paths.dictionary_path,
        pipeline_mode, paths.models_dir,
        _delivery_reporter(edit_capture, pipeline_mode, output_mode),
        hooks=delivery_hooks,
        people_path=paths.people_path,
        rule_counts=rule_counts,
        caret_prefetcher=caret_prefetcher,
        repick_memory=repick_memory,
        last_text_box=last_text_box,
    )
    milestone("build-app-output")
    action_dispatcher: ActionDispatcher = ThreadedActionDispatcher()
    kept_urdu = _urdu_model_between_files(event_bus)

    # The real engine load happens on a background thread so the tray
    # appears immediately. The use case needs an engine reference for
    # construction - give it a placeholder that raises if anything
    # actually tries to transcribe through it. Background thread will
    # swap in the real engine and flip the state machine to IDLE.
    streaming_controller = LiveStreamingController(recorder, output)
    record_and_transcribe_use_case = RecordAndTranscribeUseCase(
        recorder=recorder,
        engine=PlaceholderEngine(),
        output=output,
        state_machine=state_machine,
        event_bus=event_bus,
        action_dispatcher=action_dispatcher,
        diagnostics=diagnostics,
        max_recording_seconds=lambda: preferences().max_duration_seconds,
        warn_before_cap_seconds=lambda: preferences().warn_before_cap_seconds,
        streaming_controller=streaming_controller,
        is_streaming_mode=lambda: (
            config.get("transcription.mode", "batch") == "streaming"
        ),
        prepare_audio=functools.partial(_prepare_audio, config),
        last_dictation=last_dictation,
        wake_after_idle_seconds=functools.partial(
            _wake_after_idle_seconds, config, diagnostics,
        ),
        terms=functools.partial(load_terms, paths.people_path),
        language=functools.partial(_dictation_language, config),
        clean_up=functools.partial(_clean_up_with_current_rules, paths),
        make_room=kept_urdu.let_go,
        on_transcription_starting=read_the_box_ahead,
        has_short_selection=functools.partial(_has_short_selection, caret_prefetcher),
        is_silent=is_silent_or_accidental_tap,
        into_password_box=_into_password_box,
        once_typed=gui_dispatcher.dispatch,
        unfinished_recording=lambda: UnfinishedRecording(
            unfinished_file(paths.diagnostics_dir, paths.session_dir.name),
            secret=_caret_is_in_password_box,
            wanted=functools.partial(content_recording_enabled, config),
        ),
        # Bound late as well: nearly all it uses is built further down.
        lost_card=LostCard(
            local_data_dir() / "restarted-for-the-card.txt",
            is_busy=lambda: (
                record_and_transcribe_use_case.is_dictating() or _something_is_going_on(meetings, api_server.hub, updater)
            ),
            restart=lambda: app.restart(close_windows=True),
            use_the_processor=lambda: settings_service.trigger_engine_swap(),
            tell=lambda message: gui_dispatcher.dispatch(lambda: notice.show(message, warning=True)),
            on_gui_thread=gui_dispatcher.dispatch,
        ),
        profiler=profiler,
    )

    def toggle_meeting_from_shortcut() -> None:
        # Bound late: the meeting recorder is built after the hotkey hook.
        action_dispatcher.dispatch(
            functools.partial(_toggle_meeting, meetings, explain_meeting_problem),
        )

    hotkey_actions = _hotkey_actions(record_and_transcribe_use_case, toggle_meeting_from_shortcut)
    listener = _build_hotkey_listener(
        config, record_and_transcribe_use_case, hotkey_actions,
        _key_observer(edit_capture),
        profiler=profiler,
    )
    overlay = RecordingOverlay(
        root=root,
        event_bus=event_bus,
        dispatcher=gui_dispatcher,
        level_provider=lambda: recorder.current_rms,
        on_cancel=record_and_transcribe_use_case.on_cancel,
        on_pause_toggle=record_and_transcribe_use_case.on_pause_toggled,
        on_finish=record_and_transcribe_use_case.on_hotkey_deactivated,
        on_press=_paste_memory.excuse_click,
        on_tick=_paste_memory.sync_clicks,
        load_position=functools.partial(load_pill_position, config),
        save_position=functools.partial(save_pill_position, config),
        skin=functools.partial(load_pill_skin, config),
        wanted=lambda: preferences().show_pill,
        model_loading=state_machine.is_loading,
        more_to_come=record_and_transcribe_use_case.has_more_to_write,
        on_shown=lambda scale, prepare_ms, cold: profiler.record_pill_show(
            scale=scale, prepare_ms=prepare_ms, cold=cold,
        ),
    )

    active_engine_provider = _make_active_engine_provider(
        config, hardware_detector, registry, paths.models_dir,
    )
    model_manager = build_composite_model_manager(
        paths.models_dir, download_manager, active_engine_provider,
        license_policy, hardware_detector.peek,
    )

    settings_service = _build_settings_service(
        config=config,
        paths=paths,
        event_bus=event_bus,
        model_manager=model_manager,
        use_case=record_and_transcribe_use_case,
        action_dispatcher=action_dispatcher,
        state_machine=state_machine,
        registry=registry,
        hardware_detector=hardware_detector,
        license_policy=license_policy,
        diagnostics=diagnostics,
    )

    # Show English: nothing is downloaded until it is switched on, and nothing loads until a line needs it.
    translation = TranslationService(
        models_dir=paths.models_dir,
        log_path=paths.session_dir / "translation-server.log",
        hardware=hardware_detector.detect,
        downloads=download_manager,
    )

    def apply_saved_settings(changes: ChangeSet) -> None:
        apply_settings(
            changes, config, record_and_transcribe_use_case, app,
            gui_dispatcher=gui_dispatcher,
            dictionary_path=paths.dictionary_path,
            models_dir=paths.models_dir,
            edit_capture=edit_capture,
            hotkey_actions=hotkey_actions,
            delivery_hooks=delivery_hooks,
            history_pruner=history_pruner,
            diagnostics_dir=paths.diagnostics_dir,
            people_path=paths.people_path,
            rule_counts=rule_counts,
            caret_prefetcher=caret_prefetcher,
            repick_memory=repick_memory,
            last_text_box=last_text_box,
            profiler=profiler,
        )
        if show_english(config):
            action_dispatcher.dispatch(translation.install)

    # Bound late: the app, the API and the notice all come after it.
    updater = _release_updater(
        config,
        is_busy=lambda: _still_writing(record_and_transcribe_use_case, meetings),
        close_window=lambda: launcher.hand_over(),
        quit=lambda: gui_dispatcher.dispatch(lambda: app.quit()),
        on_change=lambda _status: api.publish_app_info(),
        offer=lambda version: gui_dispatcher.dispatch(
            lambda: notice.show(
                f"Skryb {version} is ready to install.",
                [("Restart and update", install_update)],
            ),
        ),
    )

    def install_update() -> None:
        # The install's progress shows in Settings > Updates, opened if it's closed.
        if updater is not None:
            show_page("updates")
            updater.install()

    def meeting_changed(recording: bool) -> None:
        app.meeting_recording_changed(recording)
        api.publish_app_info()

    coach = CoachCoordinator(
        secrets=SecretStore(paths.secrets_path),
        draft_path=paths.coach_draft_path,
        settings=functools.partial(coach_settings_from, config),
        meetings_folder=lambda: meeting_settings_from(config).folder,
        publish=functools.partial(api_server.hub.publish, "coach"),
    )

    awake_for_meetings = StayAwake("Skryb is recording or transcribing a meeting.", SYSTEM)

    def publish_meeting_event(event: dict[str, object]) -> None:
        if event["type"] in ("started", "saved"):
            awake_for_meetings.hold(meetings.is_recording())
        api_server.hub.publish("meeting", event)
        coach.on_meeting_event(event)

    meetings, meeting_files = _build_meetings(
        config, paths, registry, hardware_detector, license_policy, download_manager,
        settings_service, record_and_transcribe_use_case,
        microphones=functools.partial(_meeting_microphones, config, microphones),
        kept_urdu=kept_urdu,
        publish=publish_meeting_event,
        on_change=meeting_changed,
        english=functools.partial(english_for_meetings, config, translation),
        on_session_started=coach.on_meeting_started,
        on_session_stopping=coach.on_meeting_stopping,
        on_session_saved=coach.on_meeting_saved,
    )

    def explain_meeting_problem(message: str) -> None:
        app.notify(message)
        show_page("meetings")

    history_service = HistoryService(
        paths.diagnostics_dir,
        record_and_transcribe_use_case.retranscribe,
        cache_path=local_data_dir() / "cache" / "history-index-v1.json",
    )

    meeting_api = MeetingApi(
        meetings,
        api_server.hub,
        folder=lambda: meeting_settings_from(config).folder,
        model_files=meeting_files,
        open_path=open_with_shell,
        english=functools.partial(english_for_meetings, config, translation),
        cache_path=local_data_dir() / "cache" / "meetings-index-v1.json",
    )

    # The shell's requests arrive on the API server's threads; applying
    # settings rebuilds the output chain and the hotkey hook, which the
    # settings window always did on the GUI thread.
    api = CoreApi(
        settings_service,
        api_server.hub,
        microphones=microphones,
        capture=ShortcutCapture(
            Win32CaptureBridge(lambda is_key_down, vk: app.heard_while_paused(is_key_down, vk)),
            functools.partial(api_server.hub.publish, "capture"),
            pause=lambda: app.pause_listener(),
            resume=lambda: app.resume_listener(),
            copilot_acts_as_right_ctrl=copilot_key_acts_as_right_ctrl,
        ),
        diagnostics_dir=paths.diagnostics_dir,
        state=lambda: state_machine.state,
        engine_device=lambda: _device_of(record_and_transcribe_use_case.current_engine()),
        on_save=lambda changes: gui_dispatcher.dispatch(
            lambda: apply_saved_settings(changes),
        ),
        people_path=paths.people_path,
        rule_counts=rule_counts,
        history=history_service,
        updates=updater,
        preview_sound=cue_player.preview,
        meetings=meeting_api,
        translation=TranslationApi(translation, api_server.hub, enabled=functools.partial(show_english, config)),
        pytorch=PytorchApi(
            lambda: _pytorch_for_the_card(
                record_and_transcribe_use_case.current_engine(), paths.models_dir, hardware_detector.peek(),
            ),
            download_manager, api_server.hub, wanted=functools.partial(_keep_pytorch_for_the_card, config),
        ),
        telemetry=TelemetryStore(
            paths.diagnostics_dir / TELEMETRY_FILE,
            enabled=lambda: config.get("telemetry.enabled", False) is True,
        ),
        intelligence=IntelligenceApi(
            MeetingLibrary(lambda: meeting_settings_from(config).folder),
            folder=lambda: meeting_settings_from(config).folder,
            live_folder=functools.partial(live_meeting_folder, meetings),
        ),
        coach=CoachApi(
            coach,
            folder=lambda: meeting_settings_from(config).folder,
            live_folder=functools.partial(live_meeting_folder, meetings),
            is_recording=meetings.is_recording_meeting,
        ),
        dictation=_dictation_actions(record_and_transcribe_use_case),
    )

    def use_what_the_hardware_needed() -> None:
        api_server.hub.publish("hardware", {})
        settings_service.trigger_engine_swap()

    hardware_files = HardwareFiles(paths.models_dir, config, hardware_detector, registry, use_what_the_hardware_needed)
    event_bus.subscribe(EngineLoadStartedEvent, hardware_files.model_loads)
    event_bus.subscribe(EngineLoadCompletedEvent, hardware_files.model_has_loaded)

    def put_dictation_on_pytorch(event: DownloadCompletedEvent) -> None:
        if event.job_id == PYTORCH:
            settings_service.trigger_engine_swap()

    event_bus.subscribe(DownloadCompletedEvent, put_dictation_on_pytorch)
    # For `skryb dictate` and `skryb transcribe`, which reach this copy; removed on quit.
    app_address = AppAddress(address_path())

    def present_running_shell(page: str) -> bool:
        if api_server.hub.client_count() <= 0:
            return False
        api_server.hub.publish("show", {"page": page})
        return True

    launcher = ShellLauncher(
        api_server,
        notify=lambda message: app.notify(message),
        updates_dir=updater.updates_dir if updater is not None else None,
        present_running=present_running_shell,
    )

    close_window = functools.partial(api_server.hub.publish, "quit", {})

    def rest_window() -> None:
        launcher.rest_if_quiet(_something_is_going_on(meetings, api_server.hub, updater), close_window)

    def show_page(page: str) -> None:
        # Looking for the exe and starting it stay off the GUI thread, which
        # the tray menu and the notice buttons call from.
        action_dispatcher.dispatch(functools.partial(launcher.open, page))

    def open_windows_settings(page: str) -> None:
        action_dispatcher.dispatch(functools.partial(open_with_shell, f"ms-settings:{page}"))

    hot_plug = MicrophoneHotPlug(
        root,
        microphones,
        preferred=lambda: preferences().preferred_devices,
        chosen=functools.partial(_chosen_microphone, config),
        event_bus=event_bus,
        run_in_background=action_dispatcher.dispatch,
    )

    def pill_showing() -> bool:
        return overlay.mode is not PillMode.CLOSED

    notice = Notice(
        root,
        load_position=functools.partial(load_pill_position, config),
        pill_showing=pill_showing,
        skin=functools.partial(load_pill_skin, config),
    )
    event_bus.subscribe(SessionChangedEvent, functools.partial(_hold_notices_while_locked, notice))
    if old_settings:
        gui_dispatcher.dispatch(functools.partial(
            notice.show,
            f"Skryb couldn't read your settings, so it started with its defaults. The old file is kept as {old_settings}.",
            [("Open settings", functools.partial(show_page, "updates"))],
            warning=True, extra_seconds=20.0,
        ))

    def always_paste_in(process: str, text: str) -> None:
        _always_paste_in(config, process)
        api.publish_settings()
        record_and_transcribe_use_case.paste_last(text)

    RecoveryNotices(
        event_bus,
        notice,
        gui_dispatcher.dispatch,
        retry=record_and_transcribe_use_case.retry_last_recording,
        transcribe=record_and_transcribe_use_case.transcribe_saved,
        paste_again=record_and_transcribe_use_case.paste_last,
        always_paste_in=always_paste_in,
        open_history=functools.partial(show_page, "history"),
        other_models=lambda: models_for_other_languages(settings_service.can_be_used),
        choose_model=functools.partial(show_page, "transcription"),
    )
    MicrophoneNotices(
        event_bus,
        notice,
        gui_dispatcher.dispatch,
        microphone=lambda: microphones.label(recorder.device_name),
        choose_microphone=functools.partial(show_page, "microphone"),
        retry=record_and_transcribe_use_case.retry_last_recording,
        # The notice's buttons run on the GUI thread, and opening the speakers can take a while.
        play=lambda: action_dispatcher.dispatch(
            functools.partial(_play_kept_recording, record_and_transcribe_use_case),
        ),
        stop_playing=lambda: action_dispatcher.dispatch(stop_playing),
        is_muted=lambda: is_muted_in_windows(recorder.device_name),
        open_windows_settings=open_windows_settings,
        pill_showing=pill_showing,
    )
    history_pruner = HistoryPruner(
        paths.diagnostics_dir, functools.partial(history_retention_days, config),
    )
    history_pruner.start_when_ready(event_bus)

    def save_choice(change: Callable[[SettingsDraft], SettingsDraft]) -> None:
        # Off the GUI thread, which must not wait behind a save in the window.
        action_dispatcher.dispatch(functools.partial(_save_choice, api, app.notify, change))

    app = SystemTrayApp(
        use_case=record_and_transcribe_use_case,
        state_machine=state_machine,
        event_bus=event_bus,
        hotkey_listener=listener,
        tray_factory=functools.partial(
            build_win32_tray_adapter, root=root, dispatcher=gui_dispatcher,
            on_history_clicked=functools.partial(show_page, "history"),
            on_paste_last_clicked=record_and_transcribe_use_case.paste_last,
            on_copy_last_clicked=record_and_transcribe_use_case.copy_last,
            list_microphones=functools.partial(_microphone_menu, config, microphones),
            on_microphone_chosen=lambda name: action_dispatcher.dispatch(functools.partial(api.choose_microphone, name)),
            choice_menus=(
                ChoiceMenu(
                    "Language",
                    functools.partial(_language_menu, config, settings_service),
                    lambda language: save_choice(
                        lambda draft: with_language(draft, language, settings_service.installed_models()),
                    ),
                ),
                ChoiceMenu(
                    "Model",
                    functools.partial(_model_menu, settings_service),
                    lambda name: save_choice(lambda draft: with_model(draft, name)),
                ),
            ),
            on_devices_changed=hot_plug.devices_changed,
            on_session_change=lambda change: event_bus.publish(SessionChangedEvent(change=change)),
            update_offer=updater.offered_version if updater is not None else None,
            on_update_clicked=install_update if updater is not None else None,
            meeting_recording=meetings.is_recording,
            on_meeting_clicked=lambda: action_dispatcher.dispatch(
                functools.partial(_toggle_meeting, meetings, explain_meeting_problem),
            ),
            on_meetings_clicked=functools.partial(show_page, "meetings"),
        ),
        on_open_settings=functools.partial(show_page, "settings"),
        build_status=RunningBuild(source_checkout()).status,
        start_replacement=functools.partial(start_another_copy, "--restart"),
        on_quit=functools.partial(
            launcher.close,
            notify_quit=close_window,
            has_clients=lambda: api_server.hub.client_count() > 0,
        ),
        download_manager=download_manager,
        owned_disposables=tuple(
            item for item in (recorder, meetings, coach, overlay, notice, ducking, history_pruner, updater, translation, app_address)
            if item is not None
        ),
    )

    # Only once the tray app exists: saving settings and recording a
    # shortcut both reach it.
    api.serve_on(api_server)
    app_address.publish(api_server.port, api_server.token)

    def tell_device_change() -> None:
        api.publish_app_info()
        if note := record_and_transcribe_use_case.current_engine().fell_back:
            app.notify(note)

    threading.Thread(
        target=_publish_device_changes,
        args=(lambda: _device_of(record_and_transcribe_use_case.current_engine()), tell_device_change, threading.Event()),
        daemon=True,
        name="engine-device-watch",
    ).start()
    threading.Thread(
        target=_rest_when_quiet,
        args=(record_and_transcribe_use_case, config, meetings.is_recording, rest_window, threading.Event()),
        daemon=True,
        name="quiet-rest",
    ).start()
    if hasattr(config, "save_if_changed"):
        config.save_if_changed()
    else:
        config.save()
    model_name = config.get("transcription.model_size")
    _logger.info(
        "Tray online. Loading '%s' in the background. "
        "Dictation shortcuts %s record already.",
        model_name, _describe_dictation_shortcuts(config),
    )

    # Keys observed before this only queue up; the observer catches up.
    if edit_capture is not None:
        _start_once_idle(event_bus, edit_capture.start)
    # Every start, as an update's Setup puts the emerald icon back. And once Windows has seen
    # this program's tray icon, it gets the place on the taskbar the user gave it as pythonw.exe.
    # Diagnostics pruning, timing-seed, vocabulary import and dictation library warming also wait
    # until IDLE so startup does zero spinning-HDD or GIL work before the engine is ready.
    _start_once_idle(
        event_bus,
        lambda: _warm_engine_after_ready(record_and_transcribe_use_case.current_engine()),
        diagnostics.start_background_housekeeping,
        history_service.warm_cache_in_background,
        lambda: action_dispatcher.dispatch(functools.partial(
            _bring_back_unfinished, config, paths, diagnostics, record_and_transcribe_use_case, event_bus,
        )),
        meeting_api.warm_cache_in_background,
        lambda: action_dispatcher.dispatch(
            functools.partial(
                import_vocabulary,
                paths.people_path,
                meeting_settings_from(config).folder / "vocabulary.txt",
            ),
        ),
        lambda: action_dispatcher.dispatch(functools.partial(catch_up_show_english, config, translation)),
        lambda: action_dispatcher.dispatch(
            functools.partial(delete_libraries_nothing_needs, config, paths.models_dir, hardware_detector.peek(), registry),
        ),
        functools.partial(_tidy_up_later, config, paths.models_dir, hardware_detector, registry),
        hardware_files.model_has_loaded,
        _warm_dictation_libraries_in_background,
        recorder.warm_in_background,
        lambda: action_dispatcher.dispatch(functools.partial(_warm_pill_quietly, config)),
        _app_icon_painter(config),
        keep_tray_icon_shown_in_background,
        microphones.names_and_labels,  # the tray menu shows the full names last read
        stagger_seconds=0.06,
    )
    milestone("build-app-done")
    hardware_files.model_loads()
    _spawn_engine_load_thread(
        config, paths, registry, hardware_detector, license_policy, diagnostics,
        use_case=record_and_transcribe_use_case,
        state_machine=state_machine,
        event_bus=event_bus,
        preload=preload,
    )
    if updater is not None:
        check_now = updater.check_now

        # Launching an installed copy again shows its updates, checked afresh.
        def show_updates() -> None:
            check_now()
            show_page("updates")

        if second_launches is not None:
            second_launches.on_launch = show_updates
        updater.start()
        # After start(), which clears setup's progress file the reopened window would otherwise read.
        if updater.window_to_restore():
            action_dispatcher.dispatch(functools.partial(launcher.open, "settings", restore=True))
        return app

    self_update = SelfUpdate(
        pull=functools.partial(pull_main, source_checkout()),
        source_changed=functools.partial(
            source_changed_since, process_started_at().timestamp(),
        ),
        is_busy=lambda: _still_writing(record_and_transcribe_use_case, meetings),
        restart=app.restart,
        tell=lambda message: gui_dispatcher.dispatch(lambda: notice.show(message)),
        on_gui_thread=gui_dispatcher.dispatch,
        in_background=action_dispatcher.dispatch,
    )
    if second_launches is not None:
        second_launches.on_launch = functools.partial(self_update.check, asked=True)
    if check_for_updates:
        self_update.check(asked=False)

    return app


def _release_updater(
    config: JsonConfigAdapter,
    *,
    is_busy: Callable[[], bool],
    close_window: Callable[[], None],
    quit: Callable[[], None],
    on_change: Callable[[UpdateStatus], None],
    offer: Callable[[str], None],
) -> ReleaseUpdater | None:
    """The GitHub release updater for a copy Skryb-Setup installed; None for a git checkout."""
    if not is_installed_copy():
        return None
    running = app_version()
    return ReleaseUpdater(
        running_version=running,
        updates_dir=local_data_dir() / "updates",
        enabled=lambda: config.get("updates.check_automatically", True) is not False,
        fetch_latest=functools.partial(fetch_latest_release, running),
        downloader=chunked_downloader(),
        is_busy=is_busy,
        close_window=close_window,
        quit=quit,
        on_change=on_change,
        offer=offer,
    )


def apply_settings(
    changes: ChangeSet,
    config: JsonConfigAdapter,
    use_case: RecordAndTranscribeUseCase,
    app: SystemTrayApp,
    gui_dispatcher: GuiThreadDispatcher,
    dictionary_path: Path | None = None,
    models_dir: Path | None = None,
    edit_capture: Win32EditObserver | None = None,
    hotkey_actions: HotkeyActions | None = None,
    delivery_hooks: DeliveryHooks | None = None,
    history_pruner: HistoryPruner | None = None,
    diagnostics_dir: Path | None = None,
    people_path: Path | None = None,
    rule_counts: RuleCounts | None = None,
    caret_prefetcher: CaretContextPrefetcher | None = None,
    repick_memory: RepickMemory | None = None,
    last_text_box: LastTextBox | None = None,
    profiler: LatencyProfiler = NULL_PROFILER,
) -> None:
    """Apply settings changes that don't require a model hot-swap.

    Model swaps are started asynchronously by the settings window via
    :meth:`SettingsService.trigger_engine_swap` so they don't block the
    UI; this callback only handles the lightweight dispatches.
    """
    if changes.output_changed:
        output_mode = _resolve_output_mode(config)
        pipeline_mode = _resolve_pipeline_mode(config)
        extra_kwargs: dict[str, object] = {}
        if caret_prefetcher is not None:
            extra_kwargs["caret_prefetcher"] = caret_prefetcher
        if repick_memory is not None:
            extra_kwargs["repick_memory"] = repick_memory
        if last_text_box is not None:
            extra_kwargs["last_text_box"] = last_text_box
        use_case.set_output(
            _build_output(
                output_mode, gui_dispatcher, dictionary_path,
                pipeline_mode, models_dir,
                _delivery_reporter(edit_capture, pipeline_mode, output_mode),
                hooks=delivery_hooks,
                people_path=people_path,
                rule_counts=rule_counts,
                **extra_kwargs,
            )
        )

    if changes.history_retention_changed and history_pruner is not None:
        history_pruner.prune_now()

    if changes.diagnostics_changed and diagnostics_dir is not None and not content_recording_enabled(config):
        threading.Thread(target=delete_unfinished, args=(diagnostics_dir,), daemon=True, name="unfinished-delete").start()

    if changes.hotkey_changed:
        new_listener = _build_hotkey_listener(
            config, use_case, hotkey_actions or _hotkey_actions(use_case),
            _key_observer(edit_capture),
            profiler=profiler,
        )
        app.set_hotkey_listener(new_listener)
