"""The UI contract's endpoints, each a thin adapter over an existing service.

One :class:`CoreApi` serves first-run setup and another the running app;
the server swaps from the first to the second without the shell noticing.
Requests that change something run one at a time.
"""

import functools
import logging
import os
import threading
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, replace
from pathlib import Path
from types import MappingProxyType
from typing import Protocol, TypeVar

from skryb.core.action_dispatcher import ThreadedActionDispatcher
from skryb.core.build_info import app_version
from skryb.core.events import (
    EngineLoadCompletedEvent,
    EngineLoadFailedEvent,
    EngineLoadStartedEvent,
)
from skryb.core.release_update import ReleaseUpdater
from skryb.core.state_machine import AppState
from skryb.core.win32_languages import windows_languages
from skryb.diagnostics.dictation_trial import DictationTrial, trial_problem
from skryb.diagnostics.doctor import free_bytes_at, total_memory_bytes
from skryb.diagnostics.system_check import (
    disk_check,
    graphics_check,
    memory_check,
    microphone_check,
    model_fit,
    npu_check,
    shortcut_check,
)
from skryb.downloads.failure import in_words
from skryb.history.entries import HistoryEntry
from skryb.history.service import HistoryService, RetryOutcome
from skryb.hotkeys.bindings import Binding, BindingAction, BindingError, validate_bindings
from skryb.hotkeys.key_parser import parse_hotkey_combo, shown_combination
from skryb.hotkeys.keys import MODIFIER_VKS
from skryb.output.dictionary_config import DictionaryRule
from skryb.output.rule_counts import RuleCounts
from skryb.people.terms import (
    PeopleList,
    accept_suggestion,
    dismiss_suggestion,
    people_to_edit,
    update_people,
    with_terms,
)
from skryb.recording.input_devices import SYSTEM_DEFAULT, Microphones, default_microphone, is_bluetooth
from skryb.recording.microphone_trouble import (
    PRIVACY_PAGE,
    SOUND_PAGE,
    is_blocked_by_windows,
    microphone_error,
)
from skryb.recording.pill import DEFAULT_PILL_POSITION
from skryb.settings.model_view import ModelView
from skryb.settings.service import EngineEventListener, SettingsService
from skryb.settings.settings_draft import ChangeSet, SettingsDraft
from skryb.settings.signal import Signal
from skryb.settings.transcription_mode import TranscriptionMode
from skryb.telemetry.events import TelemetryStore
from skryb.transcription.model_info import ALL_MODELS, default_model_for, model_label
from skryb.transcription.pytorch_files import is_downloaded
from skryb.ui.api_server import ApiError, ApiRequest, ApiResponse, ApiServer, Route, download_refusal
from skryb.ui.coach_handlers import CoachApi
from skryb.ui.event_hub import EventHub, Json
from skryb.ui.intelligence_handlers import IntelligenceApi
from skryb.ui.meeting_handlers import MeetingApi
from skryb.ui.telemetry_handlers import TelemetryApi
from skryb.ui.pytorch_handlers import PytorchApi
from skryb.ui.translation_handlers import TranslationApi
from skryb.ui.shapes import (
    Fields,
    bindings_from_json,
    dictionary_from_contract,
    dictionary_json,
    draft_from_json,
    entry_id,
    history_entry_json,
    settings_json,
    telemetry_settings_json,
    usage_report_json,
)

_logger = logging.getLogger(__name__)

_ESCAPE = "esc"
# About twenty level readings a second, the contract's meter rate.
_METER_SECONDS = 0.05
_NO_CONTENT = ApiResponse(204)
_ACCEPTED = ApiResponse(202)
_OUTPUT_ONLY = ChangeSet(engine_reload_required=False, hotkey_changed=False, output_changed=True)
_T = TypeVar("_T")
_IN_BACKGROUND = ThreadedActionDispatcher()


class CaptureBridge(Protocol):
    """The native key source a shortcut is recorded from."""

    key_pressed: Signal
    key_released: Signal

    def start(self) -> None: ...
    def stop(self) -> None: ...


def open_with_shell(path: Path | str) -> None:
    os.startfile(path)  # type: ignore[attr-defined]  # Windows only, like the app


def _nothing() -> None:
    return None


def _ignore_changes(_changes: ChangeSet) -> None:
    return None


def _idle() -> AppState:
    return AppState.IDLE


def _silent(_cue: str, _volume: float) -> None:
    return None


def _no_device() -> tuple[str | None, str | None]:
    return None, None


def _never() -> bool:
    return False


_COPILOT_KEY = ["cmd", "shift", "f23"]


class ShortcutCapture:
    """Records a shortcut from the keys pressed while the app's own shortcuts are paused.

    The bridge swallows every key system-wide while it runs, so it only runs
    between the shell's on and off, or until Esc. Keys arrive on the hook's
    thread, which has to answer Windows at once and cannot stop its own hook,
    so the release after Esc happens on a worker.

    The shell ends the recording at the first key that isn't Ctrl, Alt, Shift
    or Win. Nothing else says a shortcut made of only those is complete, so
    letting go of one ends it here, with all that were down together; one let
    go on its own was a slip, and is forgotten.

    Swallowing the Copilot key also stops Windows swapping it for Right Ctrl,
    so when ``copilot_acts_as_right_ctrl`` says that swap is on, its
    Win+Shift+F23 is recorded as the Right Ctrl the shortcut will see.
    """

    def __init__(
        self,
        bridge: CaptureBridge,
        publish: Callable[[Json], None],
        *,
        pause: Callable[[], None] = _nothing,
        resume: Callable[[], None] = _nothing,
        run_in_background: Callable[[Callable[[], None]], None] = _IN_BACKGROUND.dispatch,
        copilot_acts_as_right_ctrl: Callable[[], bool] = _never,
    ) -> None:
        self._bridge = bridge
        self._publish = publish
        self._pause = pause
        self._resume = resume
        self._run_in_background = run_in_background
        self._copilot_acts_as_right_ctrl = copilot_acts_as_right_ctrl
        self._lock = threading.Lock()
        self._active = False
        self._parts: list[str] = []
        self._last_key = ""
        self._copilot_is_right_ctrl = False
        bridge.key_pressed.connect(self._on_key)
        bridge.key_released.connect(self._on_key_let_go)

    def start(self) -> None:
        # Read for each recording: the Windows setting can change while the app runs.
        copilot_is_right_ctrl = self._copilot_acts_as_right_ctrl()
        with self._lock:
            if self._active:
                return
            self._active = True
            self._parts = []
            self._last_key = ""
            self._copilot_is_right_ctrl = copilot_is_right_ctrl
        self._pause()
        try:
            self._bridge.start()
        except Exception:
            self._deactivate()
            self._resume()
            raise

    def stop(self) -> None:
        if self._deactivate():
            self._release()

    def _deactivate(self) -> bool:
        with self._lock:
            was_active, self._active = self._active, False
        return was_active

    def _release(self) -> None:
        try:
            self._bridge.stop()
        finally:
            self._resume()

    def _on_key(self, name: str) -> None:
        if name == _ESCAPE:
            if self._deactivate():
                self._publish({"error": "Recording the shortcut was cancelled.", "cancelled": True})
                self._run_in_background(self._release)
            return
        with self._lock:
            # A held key repeats; checking the raw key also drops F23 repeating under Right Ctrl.
            if not self._active or name == self._last_key:
                return
            self._last_key = name
            self._parts.append(name)
            if self._copilot_is_right_ctrl and self._parts[-3:] == _COPILOT_KEY:
                self._parts[-3:] = ["ctrl_r"]
            combo = "+".join(self._parts)
        self._publish({"keys": combo, "display": shown_combination(combo)})

    def _on_key_let_go(self, name: str) -> None:
        with self._lock:
            combo = "+".join(self._parts)
            if not self._active or name not in self._parts or not _only_modifiers(combo):
                return
            if len(self._parts) == 1:
                self._parts, self._last_key = [], ""
                return
            self._active = False
        self._publish({"keys": combo, "display": shown_combination(combo), "done": True})
        self._run_in_background(self._release)


def _only_modifiers(combo: str) -> bool:
    return all(key.vk in MODIFIER_VKS for key in parse_hotkey_combo(combo))


class _LevelThrottle:
    """The loudest level heard, passed on at most every ``_METER_SECONDS``."""

    def __init__(
        self, publish: Callable[[float], None], clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._publish = publish
        self._clock = clock
        self._peak = 0.0
        self._sent_at = 0.0

    def __call__(self, level: float) -> None:
        self._peak = max(self._peak, level)
        now = self._clock()
        if now - self._sent_at >= _METER_SECONDS:
            peak, self._peak, self._sent_at = self._peak, 0.0, now
            self._publish(peak)


class _ApplyOnceLoaded(EngineEventListener):
    """Settings Save & Apply held back until the new model is live, as the window did."""

    def __init__(
        self, service: SettingsService, changes: ChangeSet, apply: Callable[[ChangeSet], None],
    ) -> None:
        self._service = service
        self._changes = changes
        self._apply = apply

    def on_engine_load_started(self, event: EngineLoadStartedEvent) -> None:
        return None

    def on_engine_load_completed(self, event: EngineLoadCompletedEvent) -> None:
        if event.model_name:
            self._service.unsubscribe_engine(self)
            self._apply(self._changes)

    def on_engine_load_failed(self, event: EngineLoadFailedEvent) -> None:
        if event.model_name:
            self._service.unsubscribe_engine(self)


class CoreApi:
    def __init__(
        self,
        service: SettingsService,
        hub: EventHub,
        *,
        microphones: Microphones,
        capture: ShortcutCapture,
        diagnostics_dir: Path,
        state: Callable[[], AppState] = _idle,
        on_save: Callable[[ChangeSet], None] = _ignore_changes,
        people_path: Path | None = None,
        rule_counts: RuleCounts | None = None,
        history: HistoryService | None = None,
        first_run: bool = False,
        on_setup_done: Callable[[], None] = _nothing,
        open_path: Callable[[Path | str], None] = open_with_shell,
        updates: ReleaseUpdater | None = None,
        preview_sound: Callable[[str, float], None] = _silent,
        meetings: MeetingApi | None = None,
        engine_device: Callable[[], tuple[str | None, str | None]] = _no_device,
        translation: TranslationApi | None = None,
        pytorch: PytorchApi | None = None,
        telemetry: TelemetryStore | None = None,
        intelligence: IntelligenceApi | None = None,
        coach: CoachApi | None = None,
        models_dir: Path | None = None,
        trial: DictationTrial | None = None,
        memory_bytes: Callable[[], int | None] = total_memory_bytes,
        free_bytes: Callable[[Path], int] = free_bytes_at,
        dictation: Mapping[str, Callable[[], None]] = MappingProxyType({}),
    ) -> None:
        self._coach = coach
        self._dictation = dictation
        self._intelligence = intelligence
        self._models_dir = models_dir
        self._trial = trial
        self._memory_bytes = memory_bytes
        self._free_bytes = free_bytes
        self._translation = translation
        self._pytorch = pytorch
        self._telemetry = (
            TelemetryApi(telemetry, context=self._telemetry_context) if telemetry is not None else None
        )
        self._service = service
        self._hub = hub
        self._microphones = microphones
        self._capture = capture
        self._diagnostics_dir = diagnostics_dir
        self._state = state
        self._engine_device = engine_device
        self._on_save = on_save
        self._people_path = people_path
        self._rule_counts = rule_counts
        self._history = history
        self._first_run = first_run
        self._on_setup_done = on_setup_done
        self._open_path = open_path
        self._updates = updates
        self._preview_sound = preview_sound
        self._meetings = meetings
        self._lock = threading.Lock()

    def serve_on(self, server: ApiServer) -> None:
        """Answer every request on *server*, and its events, from this API."""
        server.bind(self.routes())
        server.hub.use(
            self,
            model=self._service.selected_model(),
            loading=self._state() is AppState.LOADING,
        )

    def routes(self) -> list[Route]:
        table: list[Route] = [
            ("GET", "/api/app", lambda _request: ApiResponse(200, self.app_info())),
            ("GET", "/api/settings", self._get_settings),
            ("PUT", "/api/settings", self._put_settings),
            ("POST", "/api/license/accept", self._accept_license),
            ("GET", "/api/models", self._list_models),
            ("POST", "/api/models/{name}/pause", self._pause_download),
            ("POST", "/api/models/{name}/resume", self._resume_download),
            ("POST", "/api/models/{name}/cancel", self._cancel_download),
            ("POST", "/api/models/{name}/delete", self._delete_model),
            ("GET", "/api/engines", self._engines),
            ("POST", "/api/hardware/probe", self._probe_hardware),
            ("GET", "/api/microphones", self._list_microphones),
            ("POST", "/api/microphones/meter", self._meter),
            ("POST", "/api/windows-settings", self._open_windows_settings),
            ("POST", "/api/sounds/preview", self._preview_cue),
            ("POST", "/api/shortcuts/capture", self._capture_shortcut),
            ("POST", "/api/shortcuts/validate", self._validate_shortcuts),
            ("GET", "/api/dictionary", self._get_dictionary),
            ("PUT", "/api/dictionary", self._put_dictionary),
            ("POST", "/api/people/suggestions/{heard}/accept", self._accept_suggestion),
            ("DELETE", "/api/people/suggestions/{heard}", self._dismiss_suggestion),
            ("GET", "/api/history", self._list_history),
            ("GET", "/api/history/usage", self._history_usage),
            ("GET", "/api/history/{id}", self._get_history_entry),
            ("DELETE", "/api/history", self._delete_all_history),
            ("POST", "/api/history/export", self._export_history_csv),
            ("DELETE", "/api/history/{id}", self._delete_history_entry),
            ("POST", "/api/history/{id}/play", self._play_recording),
            ("POST", "/api/history/{id}/stop", self._stop_playback),
            ("POST", "/api/history/{id}/retry", self._retry_transcription),
            ("POST", "/api/history/{id}/export", self._export_audio),
            ("POST", "/api/settings/export", self._export_settings),
            ("POST", "/api/settings/import", self._import_settings),
            ("POST", "/api/logs/open", self._open_logs),
            ("PUT", "/api/logs/directory", self._set_logs_directory),
            ("POST", "/api/pill/reset-position", self._reset_pill_position),
            ("POST", "/api/setup/done", self._setup_done),
            ("POST", "/api/setup/check", self._system_check),
            ("POST", "/api/updates/check", self._check_for_updates),
            ("POST", "/api/updates/install", self._install_update),
        ]
        # Meetings and translation keep their own order: stopping a meeting waits for its last lines, and a
        # translation for the model, neither of which may hold up settings. Telemetry arrives all the time
        # and must never wait behind a save. Setup's try-it take waits for its model in the same way, a
        # download for the internet, and someone who starts to dictate is already talking.
        trying: list[Route] = [("POST", "/api/setup/try", self._try_dictation)] if self._trial is not None else []
        trying.append(("POST", "/api/models/{name}/download", self._download_model))
        trying.append(("POST", "/api/dictation/{action}", self._dictate))
        return [
            (method, path, handler if method == "GET" else self._one_at_a_time(handler))
            for method, path, handler in table
        ] + trying + (self._meetings.routes() if self._meetings is not None else []) + (
            self._translation.routes() if self._translation is not None else []
        ) + (self._pytorch.routes() if self._pytorch is not None else []) + (self._telemetry.routes() if self._telemetry is not None else []) + (
            self._intelligence.routes() if self._intelligence is not None else []
        ) + (self._coach.routes() if self._coach is not None else [])

    def _one_at_a_time(
        self, handler: Callable[[ApiRequest], ApiResponse],
    ) -> Callable[[ApiRequest], ApiResponse]:
        def serialised(request: ApiRequest) -> ApiResponse:
            with self._lock:
                return handler(request)

        return serialised

    # -- snapshots the event hub asks for ------------------------------------

    def app_info(self) -> Json:
        return {
            "version": app_version(),
            "state": self._state().value,
            "engine": {**self._hub.engine_status(), **_device_json(*self._engine_device())},
            "first_run": self._first_run,
            "diagnostics_directory": str(self._diagnostics_dir),
            "history_directory": str(self._diagnostics_dir),
            "pill_default_position": list(DEFAULT_PILL_POSITION),
            # None: this copy runs from a git checkout and updates through git.
            "update": asdict(self._updates.status()) if self._updates is not None else None,
            "meeting_recording": self._meetings is not None and self._meetings.recording(),
        }

    def _telemetry_context(self) -> Json:
        """What a telemetry export says about this install: nothing typed, said or named by its owner."""
        hardware = self._hardware()
        return {
            "app": {"version": app_version()},
            "hardware": {"kind": hardware["kind"], "device_name": hardware["device_name"]},
            "engine": {
                "model": self._hub.engine_status().get("model"),
                **_device_json(*self._engine_device()),
            },
            "settings": telemetry_settings_json(self._service.current_draft()),
            "dictation": (
                usage_report_json(self._history.usage()) if self._history is not None else None
            ),
        }

    def publish_app_info(self) -> None:
        self._hub.publish("app", self.app_info())

    def release_devices(self) -> None:
        self._microphones.stop_meter()
        if self._trial is not None:
            self._trial.abandon()
        self._capture.stop()

    # -- settings --------------------------------------------------------------

    def _get_dictionary(self, _request: ApiRequest) -> ApiResponse:
        people = people_to_edit(self._people_path) if self._people_path is not None else PeopleList()
        return ApiResponse(200, dictionary_json(self._service.dictionary_rules(), people, self._fired))

    def _fired(self, rule: DictionaryRule) -> int:
        return self._rule_counts.count(rule) if self._rule_counts is not None else 0

    def _get_settings(self, _request: ApiRequest) -> ApiResponse:
        return ApiResponse(200, settings_json(self._service.current_draft()))

    def _put_settings(self, request: ApiRequest) -> ApiResponse:
        saved = self._service.current_draft()
        draft = _read(
            lambda body: draft_from_json(body, saved), request.body,
            "Skryb couldn't read those settings.",
        )
        if self._first_run and not self._service.any_model_installed():
            raise ApiError(400, "Download a model first.")
        changes, reload = self._save(draft)
        return ApiResponse(200, {"changes": asdict(changes), "engine_reload_started": reload})

    def change_settings(self, change: Callable[[SettingsDraft], SettingsDraft]) -> None:
        """Save what was picked outside the window, with everything a save in the window does.

        Raises ``ApiError``, whose sentence is for the user, when it can't be saved now.
        """
        with self._lock:
            self._save(change(self._service.current_draft()))

    def choose_microphone(self, name: str) -> None:
        """Save a microphone picked outside the window. The next recording opens it, so it can be picked during one."""
        with self._lock:
            self._service.choose_microphone(name)
            self.publish_settings()
        _logger.info("Microphone set to %r.", name or "the Windows default")

    def _save(self, draft: SettingsDraft) -> tuple[ChangeSet, bool]:
        """Save *draft* and put it into effect; the changes, and whether a model is loading for them."""
        _check_shortcuts(draft.hotkey_bindings)
        if not self._service.is_installed(draft.model_size):
            raise ApiError(400, f"{model_label(draft.model_size)} isn't downloaded yet. Download it first.")
        self._refuse_until_licensed(draft.model_size)
        self._refuse_while_busy()
        changes = self._service.apply_draft(draft)
        reload = self._put_into_effect(changes)
        self.publish_settings()
        return changes, reload

    def _refuse_while_busy(self) -> None:
        if not self._service.can_apply_now():
            raise ApiError(
                409,
                "Skryb is busy recording or writing. Try again when it's done.",
            )
        if self._service.is_engine_swapping():
            raise ApiError(409, "A model is still loading. Try again when it's done.")

    def _put_into_effect(self, changes: ChangeSet) -> bool:
        """Apply saved settings live, as Save & Apply did; True when a model reload started."""
        reload = changes.engine_reload_required and not self._first_run
        if reload:
            self._apply_once_loaded(changes)
        else:
            self._on_save(changes)
        return reload

    def _refuse_until_licensed(self, model_name: str) -> None:
        if not self._service.license_acceptance_required(model_name):
            return
        terms = self._service.license_terms(model_name)
        raise ApiError(
            409,
            f"You need to accept the licence for {model_label(model_name)} before you can use it. "
            "Nothing was changed.",
            extra={"license": {
                "id": terms.license_id,
                "title": f"Licence - {terms.license_id}",
                "text": terms.text,
                "url": terms.url,
            }},
        )

    def _apply_once_loaded(self, changes: ChangeSet) -> None:
        waiter = _ApplyOnceLoaded(self._service, changes, self._on_save)
        self._service.subscribe_engine(waiter)
        try:
            self._service.trigger_engine_swap()
        except Exception:
            self._service.unsubscribe_engine(waiter)
            raise

    def publish_settings(self) -> None:
        """Tell an open window, whose next save would otherwise put back what it last saw."""
        self._hub.publish("settings", settings_json(self._service.current_draft()))
        if self._coach is not None:
            self._coach.publish_status()

    def _accept_license(self, request: ApiRequest) -> ApiResponse:
        license_id = _read(_text_field("id"), request.body, "Say which licence to accept.")
        model = next((info for info in ALL_MODELS.values() if info.license_id == license_id), None)
        if model is None:
            raise ApiError(404, "No model uses that licence.")
        self._service.accept_license(model.name)
        return _NO_CONTENT

    def _export_settings(self, request: ApiRequest) -> ApiResponse:
        path = _path_from(request)
        try:
            self._service.export_settings(path)
        except OSError as exc:
            raise ApiError(400, f"Couldn't export your settings. {in_words(exc)}") from exc
        return _NO_CONTENT

    def _import_settings(self, request: ApiRequest) -> ApiResponse:
        path = _path_from(request)
        self._refuse_while_busy()
        before = self._service.current_draft()
        try:
            self._service.import_settings(path)
        except (OSError, ValueError) as exc:
            raise ApiError(400, f"Couldn't import those settings. {in_words(exc)}") from exc
        changes = ChangeSet.between(before, self._service.current_draft())
        # The file's words and names are not part of the draft, and they work from the next dictation on.
        self._put_into_effect(replace(changes, output_changed=True))
        self.publish_settings()
        return _NO_CONTENT

    def _reset_pill_position(self, _request: ApiRequest) -> ApiResponse:
        self._service.reset_pill_position()
        return _NO_CONTENT

    def _open_logs(self, _request: ApiRequest) -> ApiResponse:
        self._open_path(self._diagnostics_dir)
        return _NO_CONTENT

    def _set_logs_directory(self, request: ApiRequest) -> ApiResponse:
        folder = _path_from(request)
        if not folder.is_absolute() or not folder.is_dir():
            raise ApiError(400, f"{folder} isn't a folder on this PC.")
        try:
            self._service.set_diagnostics_directory(str(folder))
        except OSError as exc:
            raise ApiError(400, f"Couldn't change the folder. {in_words(exc)}") from exc
        return _NO_CONTENT

    def _dictate(self, request: ApiRequest) -> ApiResponse:
        """`skryb dictate`: what the dictation shortcut, the pill and Esc do, for other programs."""
        act = self._dictation.get(request.params["action"])
        if act is None:
            raise ApiError(404, "Skryb can't do that with a dictation.")
        act()
        return _NO_CONTENT

    def _setup_done(self, _request: ApiRequest) -> ApiResponse:
        self._on_setup_done()
        return _NO_CONTENT

    def _system_check(self, request: ApiRequest) -> ApiResponse:
        """One row per thing setup depends on, for the shortcuts and microphone chosen so far."""
        bindings, chosen = _read(_check_request, request.body, "Skryb couldn't read those choices.")
        hardware = self._service.detected_hardware()
        if hardware is None:
            self._service.request_hardware_probe(
                lambda: self._hub.publish("hardware", self._hardware()),
            )
        names, labels = self._microphones.names_and_labels()
        dictate = next((b.combo for b in bindings if b.action is BindingAction.DICTATE), "")
        checks = [
            graphics_check(hardware),
            npu_check(hardware),
            memory_check(self._memory_bytes()),
            disk_check(self._models_dir, self._free_models_bytes(), _smallest_download_bytes()),
            microphone_check(
                names, labels.get(chosen, chosen) if chosen else "Windows default", is_blocked_by_windows(),
            ),
            shortcut_check(shown_combination(dictate), _shortcut_problem(bindings)),
        ]
        return ApiResponse(200, {"checks": [asdict(check) for check in checks]})

    def _free_models_bytes(self) -> int | None:
        if self._models_dir is None:
            return None
        try:
            return self._free_bytes(self._models_dir)
        except OSError:
            _logger.warning("Could not read the free space at %s.", self._models_dir, exc_info=True)
            return None

    def _try_dictation(self, request: ApiRequest) -> ApiResponse:
        """Setup's try-it step: listen while ``on``, then say what the chosen model made of the take."""
        device, on, model = _read(
            _try_request, request.body, "Say which microphone, whether to listen, and which model.",
        )
        trial = self._trial
        assert trial is not None  # the route exists only with one
        if on:
            # One stream per microphone: the picker's level meter gives way to the take.
            self._microphones.stop_meter()
            level = _LevelThrottle(lambda peak: self._hub.publish("meter", {"level": peak}))
            try:
                trial.start(device, level)
            except Exception as exc:
                raise _microphone_refusal(exc) from exc
            return _NO_CONTENT
        try:
            take = trial.stop(model if model in ALL_MODELS and self._service.is_installed(model) else "")
        except Exception as exc:  # whatever a model that cannot run here raises
            _logger.exception("Setup's try-it take failed with %s.", model)
            raise ApiError(
                500, f"{model_label(model)} didn't run on this PC. Pick another model on step 2 and try again.", str(exc),
            ) from exc
        return ApiResponse(200, {
            "text": take.text,
            "audio_seconds": round(take.audio_seconds, 2),
            "transcribe_seconds": None if take.transcribe_seconds is None else round(take.transcribe_seconds, 2),
            "peak_level": round(take.peak_level, 3),
            "problem": trial_problem(take),
        })

    # -- models, engines, hardware --------------------------------------------------

    def _list_models(self, _request: ApiRequest) -> ApiResponse:
        if isinstance(self._service, SettingsService):
            raw_views = self._service.list_all_models()
        else:
            raw_views = [
                view
                for mode in TranscriptionMode
                for view in self._service.list_models(mode)
            ]
        only_if_here = {view.name: self._service.only_if_here(view.name) for view in raw_views}
        views = {
            view.name: view
            for view in raw_views
            if self._is_offered(view, only_if_here[view.name])
        }
        if self._first_run:
            # Setup lists this computer's default first (Phonon-2 without a GPU).
            selected = self._service.selected_model()
            views = {
                view.name: view
                for view in sorted(views.values(), key=lambda view: view.name != selected)
            }
        fits = self._model_fits(views) if self._first_run else {}
        return ApiResponse(200, [
            {
                **fits.get(view.name, {}),
                "name": view.name,
                "label": model_label(view.name),
                "display_size": view.display_size,
                "description": view.description,
                "installed": view.installed,
                "supports_batch": self._service.model_supports_batch(view.name),
                "supports_streaming": self._service.model_supports_streaming(view.name),
                "license_id": ALL_MODELS[view.name].license_id or None,
                "tier": ALL_MODELS[view.name].tier or None,
                "needs": (ALL_MODELS[view.name].needs or None) if self._service.runs_well(view.name) else None,
                "languages": ALL_MODELS[view.name].languages,
                "only_if_here": only_if_here[view.name],
                "needed_for_meetings": self._meetings is not None and self._meetings.needs(view.name),
                "download": self._hub.download_of(view.name),
            }
            for view in views.values()
        ])

    def _is_offered(self, view: ModelView, only_if_here: bool | None = None) -> bool:
        """A model that only who has it still sees is listed while it downloads, too, as Arabic meetings can ask for it, and where a
        part of it is here or what it runs on is gone."""
        hidden_unless_here = self._service.only_if_here(view.name) if only_if_here is None else only_if_here
        return (
            view.installed or not hidden_unless_here or self._hub.download_of(view.name) is not None
            or (self._models_dir is not None and is_downloaded(ALL_MODELS[view.name], self._models_dir))
        )

    def _model_fits(self, names: Iterable[str]) -> dict[str, Json]:
        """Setup's model rows: this PC's pick, and for a model it cannot use, why and what to do."""
        def runs_here(name: str) -> bool:
            return bool(self._service.engine_candidates_for(name))

        hardware = self._service.detected_hardware()
        pick = None if hardware is None else default_model_for(hardware.kind, windows_languages(), self._service.engine_candidates_for)
        free = self._free_models_bytes()
        fits = {
            name: model_fit(ALL_MODELS[name], pick, runs_here=runs_here(name), models_dir=self._models_dir, free_bytes=free)
            for name in names
        }
        return {
            name: {
                "recommended": fit.recommended,
                "blocked": {"reason": fit.reason, "fix": fit.fix} if fit.reason else None,
            }
            for name, fit in fits.items()
        }

    def _download_model(self, request: ApiRequest) -> ApiResponse:
        name = _model_named(request)
        # Consent comes before the download: the manager refuses a gated model.
        self._refuse_until_licensed(name)
        try:
            self._service.start_download(name)
        except Exception as exc:
            _logger.exception("Download of '%s' did not start", name)
            raise download_refusal(f"'{name}'", exc) from exc
        return _ACCEPTED

    def _pause_download(self, request: ApiRequest) -> ApiResponse:
        self._service.pause_download(_model_named(request))
        return _ACCEPTED

    def _resume_download(self, request: ApiRequest) -> ApiResponse:
        self._service.resume_download(_model_named(request))
        return _ACCEPTED

    def _cancel_download(self, request: ApiRequest) -> ApiResponse:
        self._service.cancel_download(_model_named(request))
        return _ACCEPTED

    def _delete_model(self, request: ApiRequest) -> ApiResponse:
        name = _model_named(request)
        try:
            self._service.delete_model(name)
        except ValueError as exc:
            raise ApiError(
                409, f"You're using {model_label(name)}. Switch to another model before you delete it."
                if name == self._service.selected_model() else
                f"Skryb still uses {model_label(name)} until the model you picked has loaded. Delete it after that.",
            ) from exc
        except PermissionError as exc:
            raise ApiError(
                409, f"{model_label(name)} is helping with what's running now, so nothing was deleted. "
                     "Switch to another model or end the meeting, then delete it.",
            ) from exc
        return _ACCEPTED

    def _engines(self, request: ApiRequest) -> ApiResponse:
        model = request.query.get("model", "")
        if not model:
            raise ApiError(400, "Say which model to list engines for.")
        return ApiResponse(200, {
            "candidates": [
                {
                    "id": candidate.engine_id,
                    "label": candidate.display_name,
                    "recommended": candidate.is_recommended,
                    "reason": candidate.reason,
                }
                for candidate in self._service.engine_candidates_for(model)
            ],
            "hardware": self._hardware(),
            "pytorch": self._pytorch.offer() if self._pytorch is not None else None,
        })

    def _hardware(self) -> Json:
        profile = self._service.detected_hardware()
        return {
            "probe_pending": self._service.hardware_probe_pending(),
            "streaming_supported": self._service.supports_streaming_hardware(),
            "kind": "" if profile is None else profile.kind,
            "device_name": "" if profile is None else profile.device_name,
        }

    def _probe_hardware(self, _request: ApiRequest) -> ApiResponse:
        self._service.request_hardware_probe(
            lambda: self._hub.publish("hardware", self._hardware()),
        )
        return _ACCEPTED

    # -- microphones and shortcuts -------------------------------------------------

    def _list_microphones(self, request: ApiRequest) -> ApiResponse:
        names, labels = self._microphones.names_and_labels(rescan=request.query.get("rescan") == "1")
        chosen = self._service.current_draft().input_device
        # The shell offers "Windows default" itself; the devices come from here.
        default = default_microphone()
        microphones: list[Json] = [
            {
                "name": name, "label": labels.get(name, name), "connected": True, "is_default": name == default,
                "bluetooth": is_bluetooth(name),
            }
            for name in names
        ]
        # A chosen microphone that is unplugged stays listed, so saving
        # without touching the picker does not quietly forget it.
        if chosen != SYSTEM_DEFAULT and chosen not in names:
            microphones.append(
                {"name": chosen, "label": chosen, "connected": False, "is_default": False, "bluetooth": False},
            )
        return ApiResponse(200, microphones)

    def _meter(self, request: ApiRequest) -> ApiResponse:
        device, on = _read(
            _meter_request, request.body, "Say which microphone and whether to listen.",
        )
        if not on:
            self._microphones.stop_meter()
            return _NO_CONTENT
        level = _LevelThrottle(lambda peak: self._hub.publish("meter", {"level": peak}))
        try:
            self._microphones.start_meter(device, level)
        except Exception as exc:
            raise _microphone_refusal(exc) from exc
        return _NO_CONTENT

    def _open_windows_settings(self, request: ApiRequest) -> ApiResponse:
        page = _read(
            lambda body: Fields(body, "body").one_of("page", (PRIVACY_PAGE, SOUND_PAGE)),
            request.body, "Say which page of Windows' settings to open.",
        )
        self._open_path(f"ms-settings:{page}")
        return _NO_CONTENT

    def _preview_cue(self, request: ApiRequest) -> ApiResponse:
        cue, volume = _read(_cue_request, request.body, "Say which sound to play, start or stop, and how loud.")
        self._preview_sound(cue, volume)
        return _NO_CONTENT

    def _capture_shortcut(self, request: ApiRequest) -> ApiResponse:
        on = _read(_flag_field("on"), request.body, "Say whether to record a shortcut.")
        if not on:
            self._capture.stop()
            return _NO_CONTENT
        try:
            self._capture.start()
        except Exception as exc:
            _logger.exception("Could not start recording a shortcut")
            raise ApiError(500, "Couldn't record a shortcut. Try again.", str(exc)) from exc
        return _NO_CONTENT

    def _validate_shortcuts(self, request: ApiRequest) -> ApiResponse:
        bindings = _read(
            lambda body: bindings_from_json(Fields(body, "body").items("bindings")),
            request.body, "Skryb couldn't read those shortcuts.",
        )
        _check_shortcuts(bindings)
        return ApiResponse(200, {"ok": True})

    # -- dictionary -----------------------------------------------------------------

    def _put_dictionary(self, request: ApiRequest) -> ApiResponse:
        dictionary, terms = _read(
            dictionary_from_contract, request.body, "Skryb couldn't read that dictionary.",
        )
        self._service.save_dictionary_rules(dictionary)
        if self._people_path is not None:
            update_people(self._people_path, lambda people: with_terms(people, terms))
        self._on_save(_OUTPUT_ONLY)
        return _NO_CONTENT

    def _accept_suggestion(self, request: ApiRequest) -> ApiResponse:
        """The suggested spelling joins its entry's heard-as spellings, so it is swapped from the next dictation on."""
        return self._settle_suggestion(lambda people: accept_suggestion(people, request.params["heard"]))

    def _dismiss_suggestion(self, request: ApiRequest) -> ApiResponse:
        return self._settle_suggestion(lambda people: dismiss_suggestion(people, request.params["heard"]))

    def _settle_suggestion(self, change: Callable[[PeopleList], PeopleList]) -> ApiResponse:
        if self._people_path is None:
            raise ApiError(404, "There is no people and terms list here.")
        try:
            update_people(self._people_path, change)
        except KeyError as exc:
            raise ApiError(404, "That suggestion is gone.") from exc
        self._on_save(_OUTPUT_ONLY)
        return _NO_CONTENT

    # -- updates ------------------------------------------------------------------------

    def _require_updates(self) -> ReleaseUpdater:
        if self._updates is None:
            raise ApiError(404, "This copy runs from its source code, so update it with git.")
        return self._updates

    def _check_for_updates(self, _request: ApiRequest) -> ApiResponse:
        self._require_updates().check_now()
        return _ACCEPTED

    def _install_update(self, _request: ApiRequest) -> ApiResponse:
        updates = self._require_updates()
        if not updates.offered_version():
            raise ApiError(409, "There's no update to install yet.")
        updates.install()
        return _ACCEPTED

    # -- history ------------------------------------------------------------------------

    def _require_history(self) -> HistoryService:
        if self._history is None:
            raise ApiError(404, "You can open History once setup is done.")
        return self._history

    def _find_entry(self, request: ApiRequest) -> HistoryEntry:
        entry = self._require_history().find(request.params["id"])
        if entry is None:
            raise ApiError(404, "That dictation isn't in your history any more.")
        return entry

    def _list_history(self, request: ApiRequest) -> ApiResponse:
        offset = _history_offset(request)
        check_audio = "offset" not in request.query
        entries = self._require_history().entries(
            request.query.get("query", ""), _history_limit(request), offset=offset,
        )
        return ApiResponse(200, [history_entry_json(entry, check_audio=check_audio) for entry in entries])

    def _get_history_entry(self, request: ApiRequest) -> ApiResponse:
        return ApiResponse(200, history_entry_json(self._find_entry(request), check_audio=True))

    def _history_usage(self, _request: ApiRequest) -> ApiResponse:
        return ApiResponse(200, usage_report_json(self._require_history().usage()))

    def _delete_history_entry(self, request: ApiRequest) -> ApiResponse:
        self._require_history().delete(self._find_entry(request))
        self._hub.publish("history", {"event": "changed"})
        return _NO_CONTENT

    def _delete_all_history(self, _request: ApiRequest) -> ApiResponse:
        self._require_history().delete_all(self._report_all_deleted)
        return _ACCEPTED

    def _report_all_deleted(self, deleted: bool) -> None:
        if deleted:
            self._hub.publish("history", {"event": "deleted_all"})
        else:
            self._hub.publish(
                "history", {"event": "changed", "error": "Something may be using the files. Try again in a moment."},
            )

    def _play_recording(self, request: ApiRequest) -> ApiResponse:
        entry = self._find_entry(request)
        try:
            self._require_history().play(entry)
        except FileNotFoundError as exc:
            raise ApiError(404, str(exc)) from exc
        except OSError as exc:
            raise ApiError(
                500,
                "Couldn't play the recording. Check that your speakers or headphones are connected.",
                str(exc),
            ) from exc
        return _NO_CONTENT

    def _stop_playback(self, _request: ApiRequest) -> ApiResponse:
        self._require_history().stop()
        return _NO_CONTENT

    def _retry_transcription(self, request: ApiRequest) -> ApiResponse:
        entry = self._find_entry(request)
        try:
            self._require_history().retry(
                entry, functools.partial(self._report_retry, entry_id(entry)),
            )
        except FileNotFoundError as exc:
            raise ApiError(404, str(exc)) from exc
        return _ACCEPTED

    def _export_audio(self, request: ApiRequest) -> ApiResponse:
        entry = self._find_entry(request)
        destination = _path_from(request)
        try:
            self._require_history().export(entry, destination)
        except (OSError, RuntimeError, ValueError) as exc:  # soundfile's errors are RuntimeErrors
            raise ApiError(400, f"Couldn't save the recording. {in_words(exc)}") from exc
        return _NO_CONTENT

    def _export_history_csv(self, request: ApiRequest) -> ApiResponse:
        destination = _path_from(request)
        try:
            rows = self._require_history().export_csv(request.query.get("query", ""), destination)
        except OSError as exc:
            raise ApiError(400, f"Couldn't export your history. {in_words(exc)}") from exc
        return ApiResponse(200, {"rows": rows})

    def _report_retry(self, entry: str, outcome: RetryOutcome) -> None:
        if isinstance(outcome, Exception):
            self._hub.publish(
                "history", {"event": "retry_failed", "id": entry, "error": in_words(outcome)},
            )
        else:
            self._hub.publish("history", {"event": "retry_done", "id": entry, "text": outcome})


def _read(parse: Callable[[object], _T], body: object, problem: str) -> _T:
    try:
        return parse(body)
    except ValueError as exc:
        raise ApiError(400, problem, str(exc)) from exc


def _microphone_refusal(exc: Exception) -> ApiError:
    """Why a microphone won't open, with the page of Windows' settings that helps when one does."""
    told = microphone_error(exc)
    return ApiError(400, str(told), extra={"settings": told.settings} if told.settings else None)


def _check_shortcuts(bindings: Sequence[Binding]) -> None:
    try:
        validate_bindings(bindings)
    except BindingError as exc:
        raise ApiError(400, str(exc)) from exc


def _shortcut_problem(bindings: Sequence[Binding]) -> str:
    try:
        validate_bindings(bindings)
    except BindingError as exc:
        return str(exc)
    return ""


def _smallest_download_bytes() -> int:
    return min(info.size_mb for info in ALL_MODELS.values() if info.tier) * 1_000_000


def _check_request(body: object) -> tuple[tuple[Binding, ...], str]:
    fields = Fields(body, "body")
    return bindings_from_json(fields.items("bindings")), fields.text("input_device")


def _path_from(request: ApiRequest) -> Path:
    text = _read(_text_field("path"), request.body, "Say which file to use.")
    if not text.strip():
        raise ApiError(400, "Say which file to use.")
    return Path(text)


def _history_limit(request: ApiRequest) -> int | None:
    text = request.query.get("limit")
    if text is None:
        return None
    if not (text.isascii() and text.isdigit()):
        raise ApiError(400, "limit must be a whole number.")
    return int(text)


def _history_offset(request: ApiRequest) -> int:
    text = request.query.get("offset")
    if text is None:
        return 0
    if not (text.isascii() and text.isdigit()):
        raise ApiError(400, "offset must be a whole number.")
    return int(text)


def _model_named(request: ApiRequest) -> str:
    name = request.params["name"]
    if name not in ALL_MODELS:
        raise ApiError(404, f"There is no model called '{name}'.")
    return name


def _text_field(key: str) -> Callable[[object], str]:
    return lambda body: Fields(body, "body").text(key)


def _flag_field(key: str) -> Callable[[object], bool]:
    return lambda body: Fields(body, "body").flag(key)


def _cue_request(body: object) -> tuple[str, float]:
    fields = Fields(body, "body")
    cue = fields.one_of("cue", ("start", "stop"))
    volume = fields.number("volume")
    if not 0.0 <= volume <= 1.0:
        raise ValueError("body.volume must be between 0 and 1.")
    return cue, volume


def _try_request(body: object) -> tuple[str, bool, str]:
    fields = Fields(body, "body")
    return fields.text("device"), fields.flag("on"), fields.text("model")


def _meter_request(body: object) -> tuple[str, bool]:
    fields = Fields(body, "body")
    return fields.text("device"), fields.flag("on")


def _device_json(device: str | None, note: str | None) -> Json:
    """Where dictation runs (an engine that can say, such as "NPU") and why, when it is not where it should be."""
    return {"device": device, "device_note": note}
