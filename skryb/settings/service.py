import json
import threading
from abc import ABC, abstractmethod
from collections.abc import Callable
from pathlib import Path
from typing import cast

from skryb.core.config import ConfigurationStore, ConfigValue
from skryb.core.event_bus import EventBus
from skryb.core.events import (
    DownloadCompletedEvent,
    DownloadFailedEvent,
    DownloadProgressEvent,
    DownloadStateChangedEvent,
    EngineLoadCompletedEvent,
    EngineLoadFailedEvent,
    EngineLoadStartedEvent,
    ModelDeletedEvent,
    ModelDeletionStartedEvent,
    StateChangedEvent,
)
from skryb.core.json_config_adapter import (
    DEFAULT_CONFIG,
    deep_merge_config,
    load_json_object,
)
from skryb.core.state_machine import AppState, AppStateMachine
from skryb.coach.models import coach_settings_from
from skryb.meetings.storage import meeting_settings_from
from skryb.hotkeys.bindings import (
    bindings_to_config,
    parse_bindings,
)
from skryb.history.retention import history_retention_days
from skryb.output.dictionary_config import (
    DictionaryConfig,
    dictionary_from_json,
    dictionary_to_edit,
    dictionary_to_json,
    save_dictionary,
    update_dictionary,
    with_missing_rules,
)
from skryb.output.output_mode import OutputMode
from skryb.output.paste_method import paste_method_overrides, waits_for_slow_apps
from skryb.people.terms import joined, people_to_edit, term_json, terms_from_json, update_people, with_terms
from skryb.recording.pill import DEFAULT_PILL_POSITION
from skryb.recording.preferences import (
    RecordingPreferences,
    active_colourway,
    load_appearance,
    load_colourways,
    save_pill_position,
)
from skryb.settings.download_coordinator import DownloadCoordinator
from skryb.settings.engine_hot_swap import EngineHotSwap
from skryb.settings.migrations import bring_up_to_date
from skryb.settings.model_installation_cache import ModelInstallationCache
from skryb.settings.model_view import ModelView
from skryb.settings.settings_draft import UI_THEMES, ChangeSet, SettingsDraft
from skryb.settings.transcription_mode import TranscriptionMode
from skryb.transcription.engine_factory import (
    engine_candidates_ignoring_hardware,
    forget_missing_engine,
)
from skryb.transcription.engine_registry import EngineRegistry
from skryb.transcription.engine_selector import (
    model_supports_batch as _model_supports_batch,
    model_supports_streaming as _model_supports_streaming,
    rank_engines,
)
from skryb.transcription.engine_types import EngineCandidate, HardwareProfile
from skryb.transcription.hardware_detector import HardwareDetector
from skryb.transcription.license_policy import LicensePolicy, LicenseTerms
from skryb.transcription.model_info import (
    ALL_MODELS,
    DEFAULT_MODEL,
    ModelInfo,
    get_model_info,
)

from skryb.transcription.model_manager import ModelManager
from skryb.transcription.pytorch_files import can_run_pytorch
from skryb.transcription.torch_hardware_detector import pytorch_runs_on


class DownloadEventListener(ABC):
    """Callback interface for download lifecycle updates."""

    @abstractmethod
    def on_download_progress(self, event: DownloadProgressEvent) -> None: ...

    @abstractmethod
    def on_download_state(self, event: DownloadStateChangedEvent) -> None: ...

    @abstractmethod
    def on_download_completed(self, event: DownloadCompletedEvent) -> None: ...

    @abstractmethod
    def on_download_failed(self, event: DownloadFailedEvent) -> None: ...


class EngineEventListener(ABC):
    """Callback interface for engine load lifecycle updates."""

    @abstractmethod
    def on_engine_load_started(self, event: EngineLoadStartedEvent) -> None: ...

    @abstractmethod
    def on_engine_load_completed(self, event: EngineLoadCompletedEvent) -> None: ...

    @abstractmethod
    def on_engine_load_failed(self, event: EngineLoadFailedEvent) -> None: ...


class StateChangeListener(ABC):
    """Callback interface for app state transitions (IDLE/RECORDING/...)."""

    @abstractmethod
    def on_state_changed(self, event: StateChangedEvent) -> None: ...


class SettingsService:
    """Facade (GoF) the settings UI talks to instead of domain objects.

    Coordinates :class:`ModelInstallationCache`,
    :class:`DownloadCoordinator`, and :class:`EngineHotSwapCoordinator`
    on behalf of the UI. Owns config read/write, draft assembly, and
    event fan-out to :class:`DownloadEventListener` and
    :class:`EngineEventListener` subscribers.

    The UI depends on this class alone - no imports from
    :mod:`skryb.core`, :mod:`skryb.transcription`, or
    :mod:`skryb.downloads` are needed in ``skryb/settings/``
    beyond this file and its collaborators.
    """

    def __init__(
        self,
        config: ConfigurationStore,
        model_manager: ModelManager,
        event_bus: EventBus,
        install_cache: ModelInstallationCache,
        downloads: DownloadCoordinator,
        hot_swap: EngineHotSwap,
        state_machine: AppStateMachine,
        dictionary_path: Path,
        license_policy: LicensePolicy,
        registry: EngineRegistry | None = None,
        hardware_detector: HardwareDetector | None = None,
        repaint_app_icon: Callable[[], None] = lambda: None,
        people_path: Path | None = None,
    ) -> None:
        self._config = config
        self._repaint_app_icon = repaint_app_icon
        self._dictionary_path = dictionary_path
        self._people_path = people_path
        self._model_manager = model_manager
        self._event_bus = event_bus
        self._install_cache = install_cache
        self._downloads = downloads
        self._hot_swap = hot_swap
        self._state_machine = state_machine
        self._license_policy = license_policy
        self._registry = registry
        self._hardware_detector = hardware_detector
        self._download_listeners: list[DownloadEventListener] = []
        self._engine_listeners: list[EngineEventListener] = []
        self._state_listeners: list[StateChangeListener] = []
        self._probe_lock = threading.Lock()
        self._probe_waiters: list[Callable[[], None]] = []

        self._event_bus.subscribe(DownloadProgressEvent, self._fanout_progress)
        self._event_bus.subscribe(DownloadStateChangedEvent, self._fanout_state)
        self._event_bus.subscribe(DownloadCompletedEvent, self._fanout_completed)
        self._event_bus.subscribe(DownloadFailedEvent, self._fanout_failed)
        self._event_bus.subscribe(EngineLoadStartedEvent, self._fanout_load_started)
        self._event_bus.subscribe(EngineLoadCompletedEvent, self._fanout_load_completed)
        self._event_bus.subscribe(EngineLoadFailedEvent, self._fanout_load_failed)
        self._event_bus.subscribe(StateChangedEvent, self._fanout_state_change)

    # ------------------------------------------------------------------
    # Model queries
    # ------------------------------------------------------------------

    def list_models(
        self, mode: TranscriptionMode | None = None,
    ) -> list[ModelView]:
        """List models, filtered to streaming-capable ones in streaming mode.

        *mode* lets the UI preview a not-yet-saved toggle; when omitted the
        persisted ``transcription.mode`` is used.
        """
        effective_mode = mode if mode is not None else self.transcription_mode()
        known = {info.name: info for info in self._model_manager.list_models()}
        infos = [known[name] for name in ALL_MODELS if name in known]
        if effective_mode is TranscriptionMode.STREAMING:
            infos = [info for info in infos if self._is_streaming_model(info)]
        else:
            infos = [info for info in infos if self._is_batch_model(info)]
        infos = [info for info in infos if self._can_run_here(info)]
        return [
            ModelView.from_info(info, installed=self._install_cache.is_installed(info.name))
            for info in infos
        ]

    def list_all_models(self) -> list[ModelView]:
        """List every batch- or streaming-capable model runnable here in a single catalogue scan.

        Batch models come first, followed by streaming-only models, preserving the catalogue order.
        """
        known = {info.name: info for info in self._model_manager.list_models()}
        ordered = [known[name] for name in ALL_MODELS if name in known and self._can_run_here(known[name])]
        batch = [info for info in ordered if self._is_batch_model(info)]
        batch_names = {info.name for info in batch}
        streaming_only = [
            info for info in ordered
            if info.name not in batch_names and self._is_streaming_model(info)
        ]
        return [
            ModelView.from_info(info, installed=self._install_cache.is_installed(info.name))
            for info in (*batch, *streaming_only)
        ]

    def transcription_mode(self) -> TranscriptionMode:
        return TranscriptionMode.migrate(self._config.get("transcription.mode"))

    def model_supports_streaming(self, model_name: str) -> bool:
        """Whether *model_name* can be driven by a streaming engine."""
        info = ALL_MODELS.get(model_name)
        return info is not None and self._is_streaming_model(info)

    def model_supports_batch(self, model_name: str) -> bool:
        """Whether *model_name* can be driven by a batch engine."""
        info = ALL_MODELS.get(model_name)
        return info is not None and self._is_batch_model(info)

    def _is_streaming_model(self, info: ModelInfo) -> bool:
        if self._registry is None:
            return False
        return _model_supports_streaming(info, self._registry.all_descriptors()) and (info.needs_pytorch or self._can_stream_as_it_is())

    def _can_stream_as_it_is(self) -> bool:
        """Whether a model that brings no PyTorch along can write while you talk.

        On a card that came after Skryb was installed, that takes the PyTorch another model brings along.
        """
        hardware = self.detected_hardware()
        return hardware is None or pytorch_runs_on(hardware) or not can_run_pytorch(hardware)

    def _can_run_here(self, info: ModelInfo) -> bool:
        """False only once the hardware is known and no engine for *info* can run on it."""
        hardware = None if self._hardware_detector is None else self._hardware_detector.peek()
        if self._registry is None or hardware is None:
            return True
        return bool(rank_engines(info, hardware, self._registry.all_descriptors()))

    def _is_batch_model(self, info: ModelInfo) -> bool:
        if self._registry is None:
            return True
        return _model_supports_batch(info, self._registry.all_descriptors())

    def any_model_installed(self) -> bool:
        return any(
            self._install_cache.is_installed(info.name)
            for info in self._model_manager.list_models()
        )

    def is_installed(self, name: str) -> bool:
        return self._install_cache.is_installed(name)

    def installed_models(self) -> list[str]:
        """The downloaded models that can be picked as things are: in the mode in use, on this PC."""
        return [view.name for view in self.list_models() if view.installed]

    def selected_model(self) -> str:
        return self._config.get(
            "transcription.model_size",
            DEFAULT_MODEL,
        )

    # ------------------------------------------------------------------
    # Download commands
    # ------------------------------------------------------------------

    def start_download(self, name: str) -> None:
        self._downloads.start(name)

    def pause_download(self, name: str) -> None:
        self._downloads.pause(name)

    def resume_download(self, name: str) -> None:
        self._downloads.resume(name)

    def cancel_download(self, name: str) -> None:
        self._downloads.cancel(name)

    def delete_model(self, name: str) -> None:
        self._reject_if_active(name)
        self._event_bus.publish(ModelDeletionStartedEvent(name=name))
        self._model_manager.delete(name)
        self._install_cache.invalidate(name)
        self._event_bus.publish(ModelDeletedEvent(name=name))

    def _reject_if_active(self, name: str) -> None:
        if name in (self.selected_model(), self._hot_swap.live_model()):
            raise ValueError(f"Skryb is using {name}. Pick another model before you delete it.")

    # ------------------------------------------------------------------
    # Draft lifecycle
    # ------------------------------------------------------------------

    def current_draft(self) -> SettingsDraft:
        return SettingsDraft(
            model_size=self._config.get(
                "transcription.model_size",
                DEFAULT_MODEL,
            ),
            language=self._config.get("transcription.language", "en"),
            device=self._config.get("transcription.device", "auto"),
            engine=self._config.get("transcription.engine", "auto"),
            output_mode=OutputMode.migrate(self._config.get("output.mode")),
            transcription_mode=TranscriptionMode.migrate(
                self._config.get("transcription.mode")
            ),
            question_marks=self._config.get("transcription.question_marks", True) is not False,
            capture_content=(
                self._config.get("diagnostics.enabled", True) is True
                and self._config.get("diagnostics.capture_content", False) is True
            ),
            input_device=str(self._config.get("audio.input_device", "") or ""),
            boost_quiet_speech=(
                self._config.get("audio.boost_quiet_speech", True) is not False
            ),
            hotkey_bindings=parse_bindings(self._config),
            double_tap_locks_hold=(
                self._config.get("hotkey.double_tap_locks_hold", True) is not False
            ),
            recording=RecordingPreferences.from_config(self._config),
            history_retention_days=history_retention_days(self._config),
            check_for_updates=(
                self._config.get("updates.check_automatically", True) is not False
            ),
            paste_method_overrides=tuple(
                (process, method.value) for process, method in sorted(
                    paste_method_overrides(
                        self._config.get("output.paste_method_overrides", {}),
                    ).items(),
                )
            ),
            reliable_paste=waits_for_slow_apps(self._config),
            keep_out_of_clipboard_history=(
                self._config.get("output.keep_out_of_clipboard_history", False) is True
            ),
            theme=self._theme(),
            appearance=load_appearance(self._config),
            colourways=load_colourways(self._config),
            show_english=self._config.get("translation.show_english", False) is True,
            capture_edits=self._config.get("diagnostics.capture_edits", False) is True,
            capture_profile=self._config.get("diagnostics.capture_profile", False) is True,
            telemetry=self._config.get("telemetry.enabled", False) is True,
            agents_enabled=self._config.get("agents.enabled", False) is True,
            agents_dictation_history=self._config.get("agents.dictation_history", False) is True,
            **self._meeting_fields(),
            **self._coach_fields(),
        )

    def _theme(self) -> str:
        configured = self._config.get("ui.theme", "default")
        return configured if configured in UI_THEMES else "default"

    def _meeting_fields(self) -> dict[str, str | bool]:
        meetings = meeting_settings_from(self._config)
        return {
            "meetings_folder": str(meetings.folder),
            "meetings_record_microphone": meetings.record_microphone,
            "meetings_language": meetings.language,
        }

    def _coach_fields(self) -> dict[str, str | bool | int | float]:
        coach = coach_settings_from(self._config)
        return {
            "coach_enabled": coach.enabled,
            "coach_model": coach.model,
            "coach_interval_seconds": coach.interval_seconds,
            "coach_max_cost_usd": coach.max_cost_usd,
            "coach_auto_summarize": coach.auto_summarize,
        }

    def apply_draft(self, draft: SettingsDraft) -> ChangeSet:
        original = self.current_draft()
        colourway = active_colourway(self._config)
        self._config.set("diagnostics.capture_content", draft.capture_content)
        self._config.set("diagnostics.capture_edits", draft.capture_edits)
        self._config.set("diagnostics.capture_profile", draft.capture_profile)
        if draft.capture_content:
            self._config.set("diagnostics.enabled", True)
        self._config.set("transcription.model_size", draft.model_size)
        self._config.set("transcription.language", draft.language)
        self._config.set("transcription.device", draft.device)
        self._config.set("transcription.engine", draft.engine)
        self._config.set("hotkey.bindings", bindings_to_config(draft.hotkey_bindings))
        self._config.set("hotkey.double_tap_locks_hold", draft.double_tap_locks_hold)
        self._config.set("output.mode", draft.output_mode.value)
        self._config.set("output.wait_for_slow_apps", draft.reliable_paste)
        self._config.set("output.keep_out_of_clipboard_history", draft.keep_out_of_clipboard_history)
        self._config.set("audio.input_device", draft.input_device)
        self._config.set("audio.boost_quiet_speech", draft.boost_quiet_speech)
        draft.recording.save_to(self._config)
        self._config.set("transcription.mode", draft.transcription_mode.value)
        self._config.set("transcription.question_marks", draft.question_marks)
        self._config.set("history.retention_days", draft.history_retention_days)
        self._config.set("updates.check_automatically", draft.check_for_updates)
        self._config.set("meetings.folder", draft.meetings_folder.strip())
        self._config.set("meetings.record_microphone", draft.meetings_record_microphone)
        self._config.set("meetings.language", draft.meetings_language)
        self._config.set("agents.enabled", draft.agents_enabled)
        self._config.set("agents.dictation_history", draft.agents_dictation_history)
        self._config.set("coach.enabled", draft.coach_enabled)
        self._config.set("coach.model", draft.coach_model)
        self._config.set("coach.interval_seconds", draft.coach_interval_seconds)
        self._config.set("coach.max_cost_usd", draft.coach_max_cost_usd)
        self._config.set("coach.auto_summarize", draft.coach_auto_summarize)
        self._config.set("translation.show_english", draft.show_english)
        self._config.set("telemetry.enabled", draft.telemetry)
        self._config.set("ui.theme", draft.theme)
        self._config.set("ui.appearance", draft.appearance)
        self._config.set("ui.colourways", cast(ConfigValue, dict(draft.colourways)))
        # A process name holds a dot, so the map is stored whole rather
        # than key by dotted key.
        self._config.set(
            "output.paste_method_overrides",
            cast(ConfigValue, dict(draft.paste_method_overrides)),
        )
        self._config.save()
        self._repaint_app_icon_if_changed(colourway)
        self._invalidate_cache_on_engine_change(original, draft)
        return ChangeSet.between(original, draft)

    def _repaint_app_icon_if_changed(self, before: str) -> None:
        if active_colourway(self._config) != before:
            self._repaint_app_icon()

    def _invalidate_cache_on_engine_change(
        self, original: SettingsDraft, updated: SettingsDraft,
    ) -> None:
        """Drop cached ``is_installed`` results when the engine changed.

        Cache keys are model names - engine-agnostic - but the truth
        they cache (``CompositeModelManager.is_installed``) now routes
        to the active engine's repo. A stale ``True`` from before the
        swap would tell the loader a model is ready when its files live
        in a sibling engine's cache, surfacing as the original
        ``LocalEntryNotFoundError``.
        """
        if original.engine != updated.engine:
            self._install_cache.clear()

    def export_settings(self, path: Path) -> None:
        """Every setting, with the dictionary and the names, which are saved in files of their own."""
        document = self._config.get_all()
        document["dictionary"] = dictionary_to_json(self.dictionary_rules())
        if self._people_path is not None:
            document["people"] = [term_json(term) for term in people_to_edit(self._people_path).terms]
        path.write_text(json.dumps(document, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    def choose_microphone(self, name: str) -> None:
        self._config.set("audio.input_device", name)
        self._config.save()

    def reset_pill_position(self) -> None:
        save_pill_position(self._config, DEFAULT_PILL_POSITION)

    def diagnostics_directory(self) -> str:
        configured = self._config.get("diagnostics.directory", "")
        return configured if isinstance(configured, str) else ""

    def set_diagnostics_directory(self, directory: str) -> None:
        self._config.set("diagnostics.directory", directory)
        self._config.save()

    def import_settings(self, path: Path) -> None:
        """The file's settings, dictionary and names. Words that are only on this PC stay.

        Raises ``ValueError`` before anything is saved when a part of the file can't be used.
        """
        try:
            imported = load_json_object(path)
        except ValueError as exc:
            raise ValueError("That isn't a file with Skryb's settings, or it's damaged.") from exc
        raw_words, raw_people = imported.pop("dictionary", None), imported.pop("people", None)
        if not isinstance(raw_words, dict | None) or not isinstance(raw_people, list | None):
            raise ValueError("The words or names in it can't be read.")
        words = None if raw_words is None else dictionary_from_json(cast(dict[object, object], raw_words))
        people = None if raw_people is None else terms_from_json(cast(list[object], raw_people))
        if words is not None:
            update_dictionary(self._dictionary_path, lambda saved: with_missing_rules(words, saved))
        if people is not None and self._people_path is not None:
            update_people(self._people_path, lambda saved: with_terms(saved, joined(people, saved.terms)))
        colourway, in_use = active_colourway(self._config), self.selected_model()
        self._config.replace_all(deep_merge_config(DEFAULT_CONFIG, imported))
        bring_up_to_date(self._config, lambda: in_use)
        if self._registry is not None:
            forget_missing_engine(self._config, self._registry)
        self._config.save()
        self._repaint_app_icon_if_changed(colourway)

    # ------------------------------------------------------------------
    # Personal dictionary
    # ------------------------------------------------------------------

    def dictionary_rules(self) -> DictionaryConfig:
        return dictionary_to_edit(self._dictionary_path)

    def save_dictionary_rules(self, dictionary: DictionaryConfig) -> None:
        save_dictionary(self._dictionary_path, dictionary)

    # ------------------------------------------------------------------
    # Engine + device queries (hardware-aware)
    # ------------------------------------------------------------------

    def engine_candidates_for(
        self, model_name: str,
    ) -> tuple[EngineCandidate, ...]:
        """Return engines that can drive *model_name* on this hardware.

        Empty when registry/hardware aren't wired (first-run path).
        Otherwise a ranked tuple - the first entry has
        ``is_recommended=True`` and the reason string says why.
        """
        if self._registry is None or self._hardware_detector is None:
            return ()
        info = ALL_MODELS.get(model_name)
        if info is None:
            return ()
        hardware = self._hardware_detector.peek()
        if hardware is None:
            return engine_candidates_ignoring_hardware(info, self._registry)
        return rank_engines(
            info,
            hardware,
            self._registry.all_descriptors(),
        )

    def runs_well(self, name: str) -> bool:
        """False where *name* takes far more memory than it says it needs. True until the hardware is known."""
        return not any(engine.last_resort for engine in self.engine_candidates_for(name)[:1])

    def only_if_here(self, name: str) -> bool:
        """Whether nobody is offered *name* any more, except whoever has it."""
        return ALL_MODELS[name].only_if_here or not self.runs_well(name)

    def can_be_used(self, name: str) -> bool:
        """Whether this PC runs *name*, and it is here or can be downloaded."""
        return bool(self.engine_candidates_for(name)) and (self.is_installed(name) or not self.only_if_here(name))

    def supports_streaming_hardware(self) -> bool:
        """Whether the detected hardware can run the GPU-only streaming engine.

        Streaming requires a PyTorch with code for the CUDA or ROCm GPU, or a
        card that the PyTorch a model brings along has code for; a CPU-only box
        (or one whose hardware hasn't been probed yet) cannot load a streaming
        model, so the UI uses this to keep the Streaming mode from being
        selected there.
        """
        return can_run_pytorch(self.detected_hardware())

    def detected_hardware(self) -> HardwareProfile | None:
        """The probed hardware, or ``None`` until a probe has run."""
        return None if self._hardware_detector is None else self._hardware_detector.peek()

    def hardware_probe_pending(self) -> bool:
        """Whether the hardware answers above wait on a probe not yet run."""
        return (
            self._hardware_detector is not None
            and self._hardware_detector.peek() is None
        )

    def request_hardware_probe(self, on_done: Callable[[], None]) -> None:
        """Probe the hardware on a daemon thread, then call *on_done* there.

        The probe imports torch, so it never runs on the caller's thread.
        Requests made while one is running share it. *on_done* runs on the
        probe thread, so a GUI caller passes one already marshalled onto
        its own thread.
        """
        with self._probe_lock:
            self._probe_waiters.append(on_done)
            if len(self._probe_waiters) > 1:
                return
        threading.Thread(
            target=self._probe_hardware_then_notify,
            daemon=True,
            name="hardware-probe",
        ).start()

    def _probe_hardware_then_notify(self) -> None:
        try:
            self._probe_hardware()
        finally:
            self._notify_probe_waiters()

    def _probe_hardware(self) -> None:
        if self._hardware_detector is not None:
            self._hardware_detector.detect()

    def _notify_probe_waiters(self) -> None:
        with self._probe_lock:
            waiters, self._probe_waiters = self._probe_waiters, []
        for notify in waiters:
            notify()

    # ------------------------------------------------------------------
    # Engine hot-swap
    # ------------------------------------------------------------------

    def trigger_engine_swap(self) -> None:
        if self._hot_swap.is_busy():
            return
        selected = self.selected_model()
        self._assert_license_accepted(selected)
        self._hot_swap.start_swap(selected)

    def _assert_license_accepted(self, model_name: str) -> None:
        info = ALL_MODELS.get(model_name)
        if info is not None:
            self._license_policy.assert_accepted(info)

    def is_engine_swapping(self) -> bool:
        return self._hot_swap.is_busy()

    # ------------------------------------------------------------------
    # Licence consent
    # ------------------------------------------------------------------

    def license_acceptance_required(self, model_name: str) -> bool:
        """Whether *model_name* is gated and its terms are not yet accepted.

        The UI calls this before committing a model choice, so consent is
        collected while a window is still open to collect it on.
        """
        info = ALL_MODELS.get(model_name)
        return info is not None and self._license_policy.requires_acceptance(info)

    def license_terms(self, model_name: str) -> LicenseTerms:
        return self._license_policy.terms(get_model_info(model_name))

    def accept_license(self, model_name: str) -> None:
        self._license_policy.accept(get_model_info(model_name))

    # ------------------------------------------------------------------
    # App-state guard
    # ------------------------------------------------------------------

    def can_apply_now(self) -> bool:
        """Return ``True`` iff it is safe to apply settings right now.

        Applying settings during :attr:`AppState.RECORDING` or
        :attr:`AppState.TRANSCRIBING` would either steal audio from an
        in-flight capture or be rejected by the engine hot-swap (which
        requires :attr:`AppState.IDLE`). Save-button UX consults this
        before issuing commands.
        """
        state = self._state_machine.state
        return state not in (AppState.RECORDING, AppState.TRANSCRIBING)

    # ------------------------------------------------------------------
    # Listener fan-out
    # ------------------------------------------------------------------

    def subscribe_downloads(self, listener: DownloadEventListener) -> None:
        self._download_listeners.append(listener)

    def unsubscribe_downloads(self, listener: DownloadEventListener) -> None:
        if listener in self._download_listeners:
            self._download_listeners.remove(listener)

    def subscribe_engine(self, listener: EngineEventListener) -> None:
        self._engine_listeners.append(listener)

    def unsubscribe_engine(self, listener: EngineEventListener) -> None:
        if listener in self._engine_listeners:
            self._engine_listeners.remove(listener)

    def subscribe_state_changes(self, listener: StateChangeListener) -> None:
        self._state_listeners.append(listener)

    def unsubscribe_state_changes(self, listener: StateChangeListener) -> None:
        if listener in self._state_listeners:
            self._state_listeners.remove(listener)

    def subscribe_model_deleted(
        self, handler: Callable[[ModelDeletedEvent], None],
    ) -> None:
        """Register *handler* to be invoked on every :class:`ModelDeletedEvent`.

        The settings window uses this to refresh the affected row when a
        model is removed. Subscriptions are reference-counted by the
        underlying :class:`EventBus`, so the window must call
        :meth:`unsubscribe_model_deleted` on close.
        """
        self._event_bus.subscribe(ModelDeletedEvent, handler)

    def unsubscribe_model_deleted(
        self, handler: Callable[[ModelDeletedEvent], None],
    ) -> None:
        self._event_bus.unsubscribe(ModelDeletedEvent, handler)

    def _fanout_progress(self, event: DownloadProgressEvent) -> None:
        for listener in list(self._download_listeners):
            listener.on_download_progress(event)

    def _fanout_state(self, event: DownloadStateChangedEvent) -> None:
        for listener in list(self._download_listeners):
            listener.on_download_state(event)

    def _fanout_completed(self, event: DownloadCompletedEvent) -> None:
        for listener in list(self._download_listeners):
            listener.on_download_completed(event)

    def _fanout_failed(self, event: DownloadFailedEvent) -> None:
        for listener in list(self._download_listeners):
            listener.on_download_failed(event)

    def _fanout_load_started(self, event: EngineLoadStartedEvent) -> None:
        for listener in list(self._engine_listeners):
            listener.on_engine_load_started(event)

    def _fanout_load_completed(self, event: EngineLoadCompletedEvent) -> None:
        for listener in list(self._engine_listeners):
            listener.on_engine_load_completed(event)

    def _fanout_load_failed(self, event: EngineLoadFailedEvent) -> None:
        for listener in list(self._engine_listeners):
            listener.on_engine_load_failed(event)

    def _fanout_state_change(self, event: StateChangedEvent) -> None:
        for listener in list(self._state_listeners):
            listener.on_state_changed(event)
