"""The UI contract's JSON shapes, to and from the app's own types.

Anything read from the shell is checked whole: a missing field, a wrong
type or an unknown choice raises ``ValueError`` with a sentence naming it,
which the server answers with a 400.
"""

import math
from collections.abc import Iterable
from collections.abc import Callable
from dataclasses import asdict, replace
from typing import TypeVar, cast

from skryb.coach.models import (
    COACH_MODELS,
    MAX_INTERVAL_SECONDS,
    MIN_INTERVAL_SECONDS,
)
from skryb.history.entries import HistoryEntry
from skryb.history.usage import Usage, UsageReport
from skryb.hotkeys.bindings import Binding, BindingAction, BindingMode, binding_for
from skryb.output.dictionary_config import (
    DictionaryConfig,
    DictionaryRule,
    LiteralRule,
    dictionary_from_json,
)
from skryb.people.terms import PeopleList, Term, suggestion_json, term_json, terms_from_json
from skryb.output.output_mode import OutputMode
from skryb.meetings.storage import LANGUAGES as MEETING_LANGUAGES
from skryb.output.paste_method import PasteMethod, normalized_process_name
from skryb.recording.pill import COLOURWAYS
from skryb.recording.preferences import APPEARANCES, DUCK_MODES
from skryb.settings.settings_draft import UI_THEMES, SettingsDraft
from skryb.settings.transcription_mode import TranscriptionMode

Json = dict[str, object]
_T = TypeVar("_T")


def entry_id(entry: HistoryEntry) -> str:
    """Session folder and log line, which stay put when other entries are deleted."""
    return f"{entry.key[0]}.{entry.key[1]}"


def has_audio(entry: HistoryEntry) -> bool:
    return entry.audio_path is not None and entry.audio_path.is_file()


def history_entry_json(entry: HistoryEntry, *, check_audio: bool = True) -> Json:
    return {
        "id": entry_id(entry),
        "at": entry.at.astimezone().isoformat(timespec="seconds"),
        "text": entry.text,
        "audio_seconds": entry.audio_seconds,
        "status": entry.status,
        "error": entry.error,
        "has_audio": has_audio(entry) if check_audio else entry.audio_path is not None,
        "typed": entry.typed,
    }


def usage_json(usage: Usage) -> Json:
    return {
        "words": usage.words,
        "seconds": round(usage.seconds, 1),
        "dictations": usage.dictations,
        "lost_seconds": round(usage.lost_seconds, 1),
        "not_saved": usage.not_saved,
    }


def usage_report_json(report: UsageReport) -> Json:
    reliability = report.reliability
    return {
        "all": usage_json(report.all),
        "week": usage_json(report.week),
        "today": usage_json(report.today),
        "month": usage_json(report.month),
        "streak": report.streak,
        "longest_streak": report.longest_streak,
        "days": list(report.days),
        "days_seconds": list(report.days_seconds),
        "weeks_words": list(report.weeks_words),
        "weeks_seconds": list(report.weeks_seconds),
        "months_words": list(report.months_words),
        "months_seconds": list(report.months_seconds),
        "month_labels": list(report.month_labels),
        "heatmap": [list(row) for row in report.heatmap],
        "today_date": report.today_date,
        "usual_day": report.usual_day,
        "usual_week": report.usual_week,
        "typical_words": report.typical_words,
        "typical_seconds": report.typical_seconds,
        "reliability": {"typed": reliability.typed, "empty": reliability.empty, "failed": reliability.failed},
    }


def binding_json(binding: Binding) -> Json:
    return {"keys": binding.combo, "mode": binding.mode.value, "action": binding.action.value}


def settings_json(draft: SettingsDraft) -> Json:
    return {
        "model_size": draft.model_size,
        "language": draft.language,
        "device": draft.device,
        "engine": draft.engine,
        "output_mode": draft.output_mode.value,
        "transcription_mode": draft.transcription_mode.value,
        "question_marks": draft.question_marks,
        "capture_content": draft.capture_content,
        "capture_edits": draft.capture_edits,
        "capture_profile": draft.capture_profile,
        "input_device": draft.input_device,
        "boost_quiet_speech": draft.boost_quiet_speech,
        "hotkey_bindings": [binding_json(binding) for binding in draft.hotkey_bindings],
        "double_tap_locks_hold": draft.double_tap_locks_hold,
        "recording": {
            **asdict(draft.recording),
            "preferred_devices": list(draft.recording.preferred_devices),
        },
        "history_retention_days": draft.history_retention_days,
        "paste_method_overrides": [list(pair) for pair in draft.paste_method_overrides],
        "reliable_paste": draft.reliable_paste,
        "keep_out_of_clipboard_history": draft.keep_out_of_clipboard_history,
        "check_for_updates": draft.check_for_updates,
        "meetings": {
            "folder": draft.meetings_folder,
            "record_microphone": draft.meetings_record_microphone,
            "language": draft.meetings_language,
        },
        "agents": {"enabled": draft.agents_enabled, "dictation_history": draft.agents_dictation_history},
        "coach": {
            "enabled": draft.coach_enabled,
            "model": draft.coach_model,
            "interval_seconds": draft.coach_interval_seconds,
            "max_cost_usd": draft.coach_max_cost_usd,
            "auto_summarize": draft.coach_auto_summarize,
        },
        "show_english": draft.show_english,
        "telemetry": draft.telemetry,
        "theme": draft.theme,
        "appearance": draft.appearance,
        "colourways": dict(draft.colourways),
    }


def telemetry_settings_json(draft: SettingsDraft) -> Json:
    """The settings a telemetry export may carry: switches, numbers and fixed choices.

    Listed one by one, so a setting that holds a folder, a device's name or anything typed is
    never included by default.
    """
    recording = draft.recording
    return {
        "model_size": draft.model_size,
        "language": draft.language,
        "device": draft.device,
        "engine": draft.engine,
        "output_mode": draft.output_mode.value,
        "transcription_mode": draft.transcription_mode.value,
        "question_marks": draft.question_marks,
        "capture_content": draft.capture_content,
        "capture_edits": draft.capture_edits,
        "capture_profile": draft.capture_profile,
        "boost_quiet_speech": draft.boost_quiet_speech,
        "shortcuts": [binding_json(binding) for binding in draft.hotkey_bindings],
        "double_tap_locks_hold": draft.double_tap_locks_hold,
        "recording": {
            "warn_when_silent": recording.warn_when_silent,
            "preferred_devices": len(recording.preferred_devices),
            "cues_enabled": recording.cues_enabled,
            "cue_volume": recording.cue_volume,
            "duck_other_audio": recording.duck_other_audio,
            "duck_level": recording.duck_level,
            "max_duration_seconds": recording.max_duration_seconds,
            "warn_before_cap_seconds": recording.warn_before_cap_seconds,
            "show_pill": recording.show_pill,
        },
        "history_retention_days": draft.history_retention_days,
        "paste_method_overrides": len(draft.paste_method_overrides),
        "reliable_paste": draft.reliable_paste,
        "keep_out_of_clipboard_history": draft.keep_out_of_clipboard_history,
        "check_for_updates": draft.check_for_updates,
        "meetings": {
            "record_microphone": draft.meetings_record_microphone,
            "language": draft.meetings_language,
        },
        "agents": {"enabled": draft.agents_enabled, "dictation_history": draft.agents_dictation_history},
        "coach": {
            "enabled": draft.coach_enabled,
            "model": draft.coach_model,
            "auto_summarize": draft.coach_auto_summarize,
        },
        "show_english": draft.show_english,
        "theme": draft.theme,
        "appearance": draft.appearance,
        "colourway": draft.colourways.get(draft.theme),
    }


def draft_from_json(document: object, saved: SettingsDraft) -> SettingsDraft:
    """The settings the shell sent, over *saved*.

    Starting from what is saved keeps a setting this contract does not
    carry yet as it is, rather than resetting it to its default.
    """
    settings = Fields(document, "settings")
    recording = settings.section("recording")
    meetings = settings.section("meetings")
    agents = settings.section("agents")
    coach_present = isinstance(document, dict) and "coach" in document
    coach = settings.section("coach") if coach_present else None
    colourways = settings.section("colourways")
    meetings_folder = meetings.text("folder").strip()
    if not meetings_folder:
        raise ValueError("settings.meetings.folder cannot be blank.")
    retention = settings.whole("history_retention_days")
    if retention < 0:
        raise ValueError("settings.history_retention_days cannot be negative.")
    return replace(
        saved,
        model_size=settings.text("model_size"),
        language=settings.text("language"),
        device=settings.text("device"),
        engine=settings.text("engine"),
        output_mode=OutputMode(settings.one_of("output_mode", (m.value for m in OutputMode))),
        transcription_mode=TranscriptionMode(
            settings.one_of("transcription_mode", (m.value for m in TranscriptionMode)),
        ),
        question_marks=settings.flag("question_marks"),
        capture_content=settings.flag("capture_content"),
        capture_edits=settings.flag("capture_edits"),
        capture_profile=(
            settings.flag("capture_profile")
            if isinstance(document, dict) and "capture_profile" in document
            else saved.capture_profile
        ),
        input_device=settings.text("input_device"),
        boost_quiet_speech=settings.flag("boost_quiet_speech"),
        hotkey_bindings=bindings_from_json(settings.items("hotkey_bindings")),
        double_tap_locks_hold=settings.flag("double_tap_locks_hold"),
        recording=replace(
            saved.recording,
            warn_when_silent=recording.flag("warn_when_silent"),
            preferred_devices=tuple(dict.fromkeys(
                name.strip() for name in recording.texts("preferred_devices") if name.strip()
            )),
            cues_enabled=recording.flag("cues_enabled"),
            cue_volume=_clamped(recording.number("cue_volume"), 0.0, 1.0),
            duck_other_audio=recording.one_of("duck_other_audio", DUCK_MODES),
            duck_level=_clamped(recording.number("duck_level"), 0.0, 1.0),
            max_duration_seconds=max(recording.number("max_duration_seconds"), 1.0),
            warn_before_cap_seconds=max(recording.number("warn_before_cap_seconds"), 0.0),
            show_pill=recording.flag("show_pill"),
        ),
        history_retention_days=retention,
        paste_method_overrides=_overrides_from_json(settings.items("paste_method_overrides")),
        reliable_paste=settings.flag("reliable_paste"),
        keep_out_of_clipboard_history=settings.flag("keep_out_of_clipboard_history"),
        check_for_updates=settings.flag("check_for_updates"),
        meetings_folder=meetings_folder,
        meetings_record_microphone=meetings.flag("record_microphone"),
        meetings_language=meetings.one_of("language", MEETING_LANGUAGES),
        agents_enabled=agents.flag("enabled"),
        agents_dictation_history=agents.flag("dictation_history"),
        coach_enabled=coach.flag("enabled") if coach is not None else saved.coach_enabled,
        coach_model=coach.one_of("model", COACH_MODELS) if coach is not None else saved.coach_model,
        coach_interval_seconds=(
            max(MIN_INTERVAL_SECONDS, min(MAX_INTERVAL_SECONDS, coach.whole("interval_seconds")))
            if coach is not None
            else saved.coach_interval_seconds
        ),
        coach_max_cost_usd=(
            round(max(0.0, coach.number("max_cost_usd")), 4)
            if coach is not None
            else saved.coach_max_cost_usd
        ),
        coach_auto_summarize=(
            coach.flag("auto_summarize") if coach is not None else saved.coach_auto_summarize
        ),
        show_english=settings.flag("show_english"),
        telemetry=settings.flag("telemetry"),
        theme=settings.one_of("theme", UI_THEMES),
        appearance=settings.one_of("appearance", APPEARANCES),
        colourways={theme: colourways.one_of(theme, COLOURWAYS) for theme in UI_THEMES},
    )


def bindings_from_json(rows: list[object]) -> tuple[Binding, ...]:
    """The shortcuts sent, leaving out any with no keys: that turns it off."""
    bindings: list[Binding] = []
    for index, row in enumerate(rows):
        fields = Fields(row, f"hotkey_bindings[{index}]")
        keys = _typed_combination(fields.text("keys"))
        action = BindingAction(fields.one_of("action", (a.value for a in BindingAction)))
        mode = fields.one_of("mode", (m.value for m in BindingMode))
        if keys:
            bindings.append(binding_for(keys, mode, action))
    return tuple(bindings)


def dictionary_json(
    dictionary: DictionaryConfig, people: PeopleList, fired: Callable[[DictionaryRule], int],
) -> Json:
    """The Dictionary page: its rules with how often each has fired, and the people and terms list."""
    return {
        "options": asdict(dictionary.options),
        "rules": [{**_rule_json(rule), "fired": fired(rule)} for rule in dictionary.rules],
        "people": [term_json(term) for term in people.terms],
        "suggestions": [suggestion_json(suggestion) for suggestion in people.suggestions],
    }


def dictionary_from_contract(document: object) -> tuple[DictionaryConfig, tuple[Term, ...]]:
    """The rules and the people and terms list. The contract names a rule's type ``kind``; the saved file calls it ``type``."""
    fields = Fields(document, "dictionary")
    rules: list[object] = []
    for index, rule in enumerate(fields.items("rules")):
        raw = Fields(rule, f"rules[{index}]").raw()
        rules.append({**raw, "type": raw.get("kind")})
    dictionary = dictionary_from_json({"options": fields.section("options").raw(), "rules": rules})
    return dictionary, terms_from_json(fields.items("people"))


class Fields:
    """One JSON object from the shell, read field by field with its type checked."""

    def __init__(self, document: object, name: str) -> None:
        if not isinstance(document, dict):
            raise ValueError(f"{name} must be an object.")
        self._document = cast(dict[str, object], document)
        self._name = name

    def raw(self) -> dict[str, object]:
        return dict(self._document)

    def section(self, key: str) -> "Fields":
        return Fields(self._get(key), f"{self._name}.{key}")

    def text(self, key: str) -> str:
        return self._typed(key, str, "text")

    def flag(self, key: str) -> bool:
        return self._typed(key, bool, "true or false")

    def items(self, key: str) -> list[object]:
        return cast(list[object], self._typed(key, list, "a list"))

    def texts(self, key: str) -> list[str]:
        values = self.items(key)
        if not all(isinstance(value, str) for value in values):
            raise ValueError(f"{self._name}.{key} must be a list of text.")
        return cast(list[str], values)

    def number(self, key: str) -> float:
        value = self._get(key)
        number = None if isinstance(value, bool) else value
        if not isinstance(number, int | float) or not math.isfinite(number):
            raise ValueError(f"{self._name}.{key} must be a number.")
        return float(number)

    def whole(self, key: str) -> int:
        value = self._get(key)
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{self._name}.{key} must be a whole number.")
        return value

    def one_of(self, key: str, choices: Iterable[str]) -> str:
        allowed = tuple(choices)
        value = self.text(key)
        if value not in allowed:
            raise ValueError(f"{self._name}.{key} must be one of {', '.join(allowed)}.")
        return value

    def _typed(self, key: str, kind: type[_T], described: str) -> _T:
        value = self._get(key)
        if not isinstance(value, kind) or (kind is not bool and isinstance(value, bool)):
            raise ValueError(f"{self._name}.{key} must be {described}.")
        return value

    def _get(self, key: str) -> object:
        if key not in self._document:
            raise ValueError(f"{self._name}.{key} is missing.")
        return self._document[key]


def _rule_json(rule: DictionaryRule) -> Json:
    if isinstance(rule, LiteralRule):
        return {
            "kind": "literal",
            "spoken": list(rule.spoken),
            "replacement": rule.replacement,
            "case_sensitive": rule.case_sensitive,
            "whole_words": rule.whole_words,
            "phonetic": rule.phonetic,
            "enabled": rule.enabled,
        }
    return {
        "kind": "regex",
        "pattern": rule.pattern,
        "replacement": rule.replacement,
        "enabled": rule.enabled,
    }


def _typed_combination(text: str) -> str:
    """What the user typed, in the form the config stores: ``"ctrl+m"``."""
    if not text.strip():
        return ""
    return "+".join(part.strip().lower() for part in text.strip().split("+"))


def _overrides_from_json(rows: list[object]) -> tuple[tuple[str, str], ...]:
    methods = {method.value for method in PasteMethod}
    overrides: dict[str, str] = {}
    for index, row in enumerate(rows):
        if not (
            isinstance(row, list) and len(row) == 2
            and all(isinstance(part, str) for part in row)
            and row[1] in methods
        ):
            raise ValueError(
                f"paste_method_overrides[{index}] must be [process, method] with a known method.",
            )
        process = normalized_process_name(row[0])
        if process:
            overrides[process] = row[1]
    return tuple(sorted(overrides.items()))


def _clamped(value: float, low: float, high: float) -> float:
    return min(max(value, low), high)
