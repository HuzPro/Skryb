from collections.abc import Callable
from pathlib import Path

import pytest

from skryb.core.exceptions import ConfigurationError
from skryb.core.json_config_adapter import JsonConfigAdapter
from skryb.transcription.engine_types import EngineCandidate
from skryb.transcription.model_info import (
    ALL_MODELS,
    DEFAULT_MODEL,
    best_model_left,
    default_model_for,
    get_model_info,
    migrate_engine_field,
    migrate_removed_models,
    offered_for_meetings,
)


def _saved_config(path: Path, key: str, value: str) -> JsonConfigAdapter:
    config = JsonConfigAdapter(path)
    config.load()
    config.set(key, value)
    config.save()
    reloaded = JsonConfigAdapter(path)
    reloaded.load()
    return reloaded


def test_unknown_model_raises_configuration_error() -> None:
    with pytest.raises(ConfigurationError, match="unknown-model"):
        get_model_info("unknown-model")


class TestMigrations:
    @pytest.mark.parametrize(
        ("removed_model", "replacement"),
        [
            ("large-v3-turbo", DEFAULT_MODEL),
            ("parakeet-tdt-0.6b-v3", DEFAULT_MODEL),
            ("nemotron-streaming-compare", "nemotron-speech-streaming-en-0.6b"),
            ("underdog-bark-3.0-plus", "phonon-2.5-english"),
            ("phonon-2", "phonon-2.5-english"),
        ],
    )
    def test_removed_models_migrate_to_surviving_replacement_with_auto_engine(
        self, tmp_path: Path, removed_model: str, replacement: str,
    ) -> None:
        path = tmp_path / f"{removed_model}.json"
        config = _saved_config(path, "transcription.model_size", removed_model)
        config.set("transcription.engine", "openvino_parakeet")
        config.save()

        migrate_removed_models(config)

        persisted = JsonConfigAdapter(path)
        persisted.load()
        assert persisted.get("transcription.model_size") == replacement
        assert persisted.get("transcription.engine") == "auto"
        assert replacement in ALL_MODELS

    def test_bark_in_streaming_mode_migrates_to_streaming_capable_model(self, tmp_path: Path) -> None:
        path = tmp_path / "config.json"
        config = _saved_config(path, "transcription.model_size", "underdog-bark-3.0")
        config.set("transcription.mode", "streaming")

        migrate_removed_models(config)

        assert config.get("transcription.model_size") == DEFAULT_MODEL

    def test_crisperwhisper_uses_custom_replacement_callback(self, tmp_path: Path) -> None:
        config = _saved_config(tmp_path / "config.json", "transcription.model_size", "crisperwhisper-2.0-turbo")
        config.set("transcription.engine", "native_crisperwhisper")

        migrate_removed_models(config, lambda: "qwen3-asr-1.7b")

        assert config.get("transcription.model_size") == "qwen3-asr-1.7b"
        assert config.get("transcription.engine") == "auto"

    def test_current_model_and_engine_are_preserved(self, tmp_path: Path) -> None:
        config = _saved_config(tmp_path / "config.json", "transcription.model_size", DEFAULT_MODEL)
        config.set("transcription.engine", "openvino_parakeet")

        migrate_removed_models(config)
        migrate_engine_field(config)

        assert config.get("transcription.model_size") == DEFAULT_MODEL
        assert config.get("transcription.engine") == "openvino_parakeet"

    @pytest.mark.parametrize("removed_engine", ["faster_whisper", "native_crisperwhisper", None])
    def test_removed_or_missing_engine_migrates_to_auto(
        self, tmp_path: Path, removed_engine: str | None,
    ) -> None:
        config = JsonConfigAdapter(tmp_path / "config.json")
        config.load()
        if removed_engine is not None:
            config.set("transcription.engine", removed_engine)
            config.save()

        migrate_engine_field(config)

        assert config.get("transcription.engine") == "auto"


def _runs(_name: str) -> list[EngineCandidate]:
    return [EngineCandidate("native_cohere", "Graphics card", 100, True, "")]


class TestDefaultModelSelection:
    def test_default_model_for_hardware_and_language(self) -> None:
        assert default_model_for("cpu", {"en"}, _runs) == "phonon-2.5-english"
        assert ALL_MODELS[default_model_for("amd_rocm", {"en"}, _runs)].tier == "Medium"
        assert default_model_for("amd_rocm", {"cs"}, _runs) == "parakeet-ultra"
        assert default_model_for("nvidia_cuda", {"en"}, _runs) == "parakeet-ultra"
        assert default_model_for("amd_rocm", {"en"}, lambda _n: []) == "parakeet-ultra"
        assert default_model_for("cpu", {"en"}, lambda _n: []) == "phonon-2.5-english"

    @pytest.mark.parametrize(
        ("hardware", "engines_for", "language", "expected"),
        [
            ("amd_rocm", _runs, "en", "cohere-transcribe-2.0-nano"),
            ("cpu", _runs, "ar", "cohere-transcribe-2.0-nano"),
            ("nvidia_cuda", _runs, "en", "qwen3-asr-1.7b"),
            ("nvidia_cuda", _runs, "ar", "jais-asr"),
            ("cpu", lambda _n: [], "en", "qwen3-asr-1.7b"),
        ],
    )
    def test_offered_for_meetings(
        self, hardware: str | None, engines_for: Callable[[str], list[EngineCandidate]],
        language: str, expected: str,
    ) -> None:
        assert offered_for_meetings(language, hardware, engines_for) == expected

    @pytest.mark.parametrize(
        ("kind", "native", "installed", "expected"),
        [
            ("amd_rocm", True, set(), "cohere-transcribe-2.0"),
            ("nvidia_cuda", True, set(), "qwen3-asr-1.7b"),
            ("nvidia_cuda", True, {"cohere-transcribe-2.0-nano", "qwen3-asr-1.7b"}, "cohere-transcribe-2.0-nano"),
            ("amd_rocm", False, set(), "parakeet-ultra"),
            ("cpu", False, {"parakeet-ultra", "qwen3-asr-1.7b"}, "phonon-2.5-english"),
            ("cpu", False, {"cohere-transcribe-2.0-nano"}, "cohere-transcribe-2.0-nano"),
            (None, False, set(), "phonon-2.5-english"),
        ],
    )
    def test_best_model_left(
        self, kind: str | None, native: bool, installed: set[str], expected: str,
    ) -> None:
        assert best_model_left(kind, native, installed.__contains__) == expected
