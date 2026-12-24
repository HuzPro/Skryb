from collections.abc import Callable
from pathlib import Path
from typing import ClassVar

import pytest

from skryb.core.exceptions import ConfigurationError
from skryb.core.json_config_adapter import JsonConfigAdapter
from skryb.transcription.cohere_writer import LANGUAGES as WHAT_COHERE_KNOWS
from skryb.transcription.engine_types import EngineCandidate
from skryb.transcription.model_info import (
    ALL_MODELS,
    COHERE_MODELS,
    DEFAULT_MODEL,
    JAIS_ASR_MODELS,
    LANGUAGES,
    NEMOTRON_STREAMING_MODELS,
    OFFERED_LANGUAGES,
    ONLY_ULTRA_KNOWS,
    PARAKEET_MODELS,
    PHONON2_MODELS,
    QWEN3_ASR_MODELS,
    ModelInfo,
    best_model_left,
    default_model_for,
    get_model_info,
    is_catalog_model,
    migrate_engine_field,
    migrate_removed_models,
    model_label,
    models_for_other_languages,
    offered_for_meetings,
)

_REMOVED_MODEL_EXPECTATIONS = (
    ("tiny", DEFAULT_MODEL),
    ("base", DEFAULT_MODEL),
    ("small", DEFAULT_MODEL),
    ("medium", DEFAULT_MODEL),
    ("large-v3", DEFAULT_MODEL),
    ("large-v3-turbo", DEFAULT_MODEL),
    ("granite-speech-4.1-2b", DEFAULT_MODEL),
    ("granite-speech-5.0-470m-turboctc", DEFAULT_MODEL),
    ("ark-asr-3b", DEFAULT_MODEL),
    ("parakeet-tdt-0.6b-v2", DEFAULT_MODEL),
    ("nemotron-streaming-compare", "nemotron-speech-streaming-en-0.6b"),
    ("underdog-bark-3.0", "phonon-2.5-english"),
    ("underdog-bark-3.0-plus", "phonon-2.5-english"),
    ("underdog-bark-3.0-clean", "phonon-2.5-english"),
    ("underdog-bark-3.0-pro", "phonon-2.5-english"),
    ("phonon-2", "phonon-2.5-english"),
)

_REMOVED_ENGINES = (
    "ark_asr",
    "faster_whisper",
    "transformers",
    "granite_speech",
    "granite_turboctc",
    "crisperwhisper",
    "crisperwhisper_ct2",
    "native_crisperwhisper",
    "openvino_crisperwhisper",
)


class TestModelInfo:
    def test_should_store_and_format_model_attributes(self) -> None:
        info = ModelInfo(
            name="example", size_mb=1500, description="Example model",
            repo_id="example/model", compatible_engines=("nano_parakeet",),
        )

        assert info.name == "example"
        assert info.repo_id == "example/model"
        assert info.compatible_engines == ("nano_parakeet",)
        assert info.display_size == "1.5 GB"

    def test_compatible_engines_should_default_to_empty(self) -> None:
        info = ModelInfo(name="example", size_mb=1, description="Example")

        assert info.compatible_engines == ()
        assert dict(info.engine_priorities) == {}

    def test_revision_should_default_to_tracking_main(self) -> None:
        info = ModelInfo(name="example", size_mb=1, description="Example")

        assert info.revision == ""

    def test_license_should_default_to_ungated(self) -> None:
        info = ModelInfo(name="example", size_mb=1, description="Example")

        assert info.license_id == ""
        assert info.license_url == ""


class TestPinnedRevisions:
    """Each pinned model resolves one audited commit instead of whatever ``main`` points at today."""

    _EXPECTED_PINS: ClassVar[dict[str, str]] = {
        "parakeet-ultra": "73175eb7aeb0d82f1e2a6b53b3aabc10a90bcd0b",
        "phonon-2.5-english": "da200358d638886bc96c758c672ad5568828b119",
        "qwen3-asr-1.7b": "bcd2b5b7f32b480ab5790554cfa8347f246a14f3",
        "jais-asr": "1323995fa189c479369a3929be0e95039eba5cba",
        "cohere-transcribe-2.0": "e7a14c47621a0b2f905fe22e42f601ac0e218201",
        "cohere-transcribe-2.0-nano": "d99838e261282b5198596c33d7a106ca66230ff0",
    }

    @pytest.mark.parametrize(
        ("model_name", "revision"), sorted(_EXPECTED_PINS.items()),
    )
    def test_each_pinned_model_should_carry_its_audited_commit(
        self, model_name: str, revision: str,
    ) -> None:
        assert get_model_info(model_name).revision == revision

    def test_every_other_model_should_track_main(self) -> None:
        unpinned = {
            name for name, info in ALL_MODELS.items() if not info.revision
        }

        assert unpinned == set(ALL_MODELS) - set(self._EXPECTED_PINS)


class TestModelCatalog:
    def test_should_contain_only_surviving_model_lineups(self) -> None:
        assert set(ALL_MODELS) == (
            set(PARAKEET_MODELS)
            | set(PHONON2_MODELS)
            | set(NEMOTRON_STREAMING_MODELS)
            | set(QWEN3_ASR_MODELS)
            | set(JAIS_ASR_MODELS)
            | set(COHERE_MODELS)
        )

    def test_default_is_parakeet_ultra(self) -> None:
        assert DEFAULT_MODEL == "parakeet-ultra"

    def test_should_return_known_model(self) -> None:
        assert get_model_info(DEFAULT_MODEL) is PARAKEET_MODELS[DEFAULT_MODEL]

    def test_should_raise_for_unknown_model(self) -> None:
        with pytest.raises(ConfigurationError, match="unknown-model"):
            get_model_info("unknown-model")

    def test_every_catalog_entry_should_be_visible(self) -> None:
        assert all(is_catalog_model(name) for name in ALL_MODELS)
        assert is_catalog_model("unknown-model") is False

    def test_no_model_in_the_catalogue_asks_for_a_licence(self) -> None:
        assert not [name for name, info in ALL_MODELS.items() if info.license_id]

    def test_the_dictation_lineup_is_small_medium_and_large_each_saying_what_it_needs(self) -> None:
        tiers = {info.tier: name for name, info in ALL_MODELS.items() if info.tier}
        assert tiers == {"Small": "phonon-2.5-english", "Medium": "cohere-transcribe-2.0-nano", "Large": "cohere-transcribe-2.0"}
        assert all(ALL_MODELS[name].needs for name in tiers.values())
        assert not NEMOTRON_STREAMING_MODELS["nemotron-speech-streaming-en-0.6b"].tier


class TestLanguages:
    def test_dictation_can_be_set_to_what_cohere_knows_and_every_model_says_what_it_hears_of_that(self) -> None:
        assert set(OFFERED_LANGUAGES) == set(WHAT_COHERE_KNOWS) and len(OFFERED_LANGUAGES) == 14
        assert all(info.languages and set(info.languages) <= set(LANGUAGES) for info in ALL_MODELS.values())
        assert [name for name, info in ALL_MODELS.items() if "ar" in info.languages] == [
            "qwen3-asr-1.7b", "jais-asr", "cohere-transcribe-2.0-nano", "cohere-transcribe-2.0",
        ]
        assert [name for name, info in ALL_MODELS.items() if "hi" in info.languages] == ["qwen3-asr-1.7b"]

    def test_parakeet_ultras_25_languages_are_the_nine_it_shares_with_cohere_and_sixteen_of_its_own(self) -> None:
        assert len(ONLY_ULTRA_KNOWS) + len(ALL_MODELS["parakeet-ultra"].languages) == 25
        assert not ONLY_ULTRA_KNOWS & set(LANGUAGES)

    @pytest.mark.parametrize(("runs_here", "said"), [
        ({"qwen3-asr-1.7b", "parakeet-ultra", "phonon-2.5-english"},
         "Qwen3-ASR knows Urdu and Hindi, and Parakeet Ultra 16 other languages."),
        ({"qwen3-asr-1.7b"}, "Qwen3-ASR knows Urdu and Hindi."),
        ({"parakeet-ultra"}, "Parakeet Ultra knows 16 other languages."),
        ({"phonon-2.5-english"}, ""),
    ])
    def test_only_a_model_this_pc_can_run_is_named_for_a_language_cohere_doesnt_know(self, runs_here: set[str], said: str) -> None:
        assert models_for_other_languages(runs_here.__contains__) == said


def _saved_config(path: Path, key: str, value: str) -> JsonConfigAdapter:
    config = JsonConfigAdapter(path)
    config.load()
    config.set(key, value)
    config.save()
    reloaded = JsonConfigAdapter(path)
    reloaded.load()
    return reloaded


def _loaded_config(path: Path) -> JsonConfigAdapter:
    config = JsonConfigAdapter(path)
    config.load()
    return config


class TestRemovedModelMigration:
    @pytest.mark.parametrize(
        "bark", ["underdog-bark-3.0", "underdog-bark-3.0-plus", "underdog-bark-3.0-clean", "underdog-bark-3.0-pro"],
    )
    def test_a_bark_user_in_live_mode_moves_to_a_model_that_streams(self, tmp_path: Path, bark: str) -> None:
        path = tmp_path / "config.json"
        config = _saved_config(path, "transcription.model_size", bark)
        config.set("transcription.mode", "streaming")

        migrate_removed_models(config)

        persisted = JsonConfigAdapter(path)
        persisted.load()
        assert persisted.get("transcription.model_size") == DEFAULT_MODEL
        assert persisted.get("transcription.mode") == "streaming"

    @pytest.mark.parametrize(
        ("removed_model", "replacement"), _REMOVED_MODEL_EXPECTATIONS,
    )
    def test_each_removed_model_should_migrate_to_a_surviving_model(
        self, tmp_path: Path, removed_model: str, replacement: str,
    ) -> None:
        path = tmp_path / f"{removed_model}.json"
        config = _saved_config(path, "transcription.model_size", removed_model)

        migrate_removed_models(config)

        persisted = JsonConfigAdapter(path)
        persisted.load()
        assert persisted.get("transcription.model_size") == replacement
        assert replacement in ALL_MODELS

    def test_current_model_should_remain_unchanged(self, tmp_path: Path) -> None:
        config = _saved_config(
            tmp_path / "config.json", "transcription.model_size", DEFAULT_MODEL,
        )

        migrate_removed_models(config)

        assert config.get("transcription.model_size") == DEFAULT_MODEL

    def test_a_config_naming_the_original_parakeet_v3_moves_to_parakeet_ultra(
        self, tmp_path: Path,
    ) -> None:
        path = tmp_path / "config.json"
        config = _saved_config(path, "transcription.model_size", "parakeet-tdt-0.6b-v3")

        migrate_removed_models(config)

        persisted = JsonConfigAdapter(path)
        persisted.load()
        assert persisted.get("transcription.model_size") == "parakeet-ultra"

    def test_a_current_model_keeps_the_engine_it_was_pinned_to(self, tmp_path: Path) -> None:
        config = _saved_config(tmp_path / "config.json", "transcription.model_size", "parakeet-ultra")
        config.set("transcription.engine", "openvino_parakeet")

        migrate_removed_models(config)

        assert config.get("transcription.engine") == "openvino_parakeet"


class TestABarkConfigMovesToPhonon:
    @staticmethod
    def _bark_config(path: Path, model: str) -> JsonConfigAdapter:
        config = JsonConfigAdapter(path)
        config.load()
        for key, value in {
            "transcription.model_size": model,
            "transcription.engine": "openvino_parakeet",
            "transcription.language": "en",
            "audio.input_device": "USB Microphone (Røde NT-USB Mini)",
            "hotkey.double_tap_locks_hold": False,
            "history.retention_days": 0,
            "dictionary.learn_words": True,
            "output.paste_method_overrides": {
                "WINWORD.EXE": "ctrl_shift_v", "Code - Insiders.exe": "type", "Zoë's Notes.exe": "type", "": "type",
            },
        }.items():
            config.set(key, value)
        config.save()
        return _loaded_config(path)

    @pytest.mark.parametrize(
        "bark", ["underdog-bark-3.0", "underdog-bark-3.0-plus", "underdog-bark-3.0-clean", "underdog-bark-3.0-pro"],
    )
    def test_every_bark_model_lands_on_phonon_2_with_the_engine_back_on_auto(
        self, tmp_path: Path, bark: str,
    ) -> None:
        path = tmp_path / "config.json"
        expected = self._bark_config(path, bark)
        expected.set("transcription.model_size", "phonon-2.5-english")
        expected.set("transcription.engine", "auto")

        migrate_removed_models(_loaded_config(path))

        assert _loaded_config(path).get_all() == expected.get_all()

    def test_the_migrated_config_resolves_to_the_processors_engine(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        from skryb.transcription.engine_factory import build_engine_registry, resolve_engine_id
        from skryb.transcription.engine_types import HardwareProfile
        from tests.fakes.hardware import FakeHardwareDetector

        monkeypatch.setattr("skryb.transcription.engine_factory.native_cpu_dll", lambda engine: tmp_path / f"{engine}_cpu_avx2.dll")
        config = self._bark_config(tmp_path / "config.json", "underdog-bark-3.0-plus")

        migrate_removed_models(config)
        migrate_engine_field(config)

        laptop = FakeHardwareDetector(HardwareProfile(kind="cpu", device_name="Intel Core 5 320", gfx_arch=None))
        model = get_model_info(config.get("transcription.model_size"))
        assert resolve_engine_id(config, model, laptop, build_engine_registry()) == "cpu_parakeet"

    def test_a_second_launch_leaves_the_migrated_config_alone(self, tmp_path: Path) -> None:
        path = tmp_path / "config.json"
        migrate_removed_models(self._bark_config(path, "underdog-bark-3.0-pro"))
        config = _loaded_config(path)
        config.set("transcription.engine", "openvino_parakeet")
        config.save()

        migrate_removed_models(_loaded_config(path))

        assert _loaded_config(path).get("transcription.engine") == "openvino_parakeet"

    def test_names_that_only_look_like_bark_are_left_alone(self, tmp_path: Path) -> None:
        for name in ("UNDERDOG-BARK-3.0", "underdog-bark-3.0 ", "underdog-bark-4.0", "bark"):
            config = _saved_config(tmp_path / "config.json", "transcription.model_size", name)

            migrate_removed_models(config)

            assert config.get("transcription.model_size") == name


class TestRemovedEngineMigration:
    @pytest.mark.parametrize("removed_engine", _REMOVED_ENGINES)
    def test_each_removed_engine_should_migrate_to_auto(
        self, tmp_path: Path, removed_engine: str,
    ) -> None:
        path = tmp_path / f"{removed_engine}.json"
        config = _saved_config(path, "transcription.engine", removed_engine)

        migrate_engine_field(config)

        persisted = JsonConfigAdapter(path)
        persisted.load()
        assert persisted.get("transcription.engine") == "auto"

    def test_missing_engine_should_migrate_to_auto(self, tmp_path: Path) -> None:
        config = JsonConfigAdapter(tmp_path / "config.json")
        config.load()

        migrate_engine_field(config)

        assert config.get("transcription.engine") == "auto"

    def test_current_engine_should_remain_unchanged(self, tmp_path: Path) -> None:
        config = _saved_config(
            tmp_path / "config.json", "transcription.engine", "nano_parakeet",
        )

        migrate_engine_field(config)

        assert config.get("transcription.engine") == "nano_parakeet"


def _runs(_name: str) -> list[EngineCandidate]:
    return [EngineCandidate("native_cohere", "Graphics card", 100, True, "")]


class TestDefaultModelForHardware:
    def test_a_machine_without_a_gpu_starts_on_phonon_2_5_english(self) -> None:
        assert default_model_for("cpu", {"en"}, _runs) == "phonon-2.5-english"

    @pytest.mark.parametrize("speaks", [{"en"}, {"ja"}, {"de", "en"}, {"tr"}, {""}, set()])
    def test_a_machine_with_an_amd_card_starts_on_the_medium_model(self, speaks: set[str]) -> None:
        assert ALL_MODELS[default_model_for("amd_rocm", speaks, _runs)].tier == "Medium"

    @pytest.mark.parametrize("speaks", [{"cs"}, {"en", "sv"}, {"uk", "ru"}])
    def test_a_machine_with_an_amd_card_starts_on_parakeet_ultra_where_only_that_knows_windows_language(self, speaks: set[str]) -> None:
        assert default_model_for("amd_rocm", speaks, _runs) == "parakeet-ultra"

    @pytest.mark.parametrize("speaks", [{"en"}, {"ja"}, {"cs"}])
    def test_a_machine_with_an_nvidia_card_starts_on_parakeet_ultra_until_one_has_run_a_cohere_model(self, speaks: set[str]) -> None:
        assert default_model_for("nvidia_cuda", speaks, _runs) == "parakeet-ultra"

    @pytest.mark.parametrize("engines", [[], [EngineCandidate("cpu_cohere", "Processor", 95, True, "")]])
    @pytest.mark.parametrize(("hardware", "then"), [("amd_rocm", "parakeet-ultra"), ("cpu", "phonon-2.5-english")])
    def test_nothing_starts_on_a_cohere_model_where_no_card_runs_it(self, hardware: str, then: str, engines: list[EngineCandidate]) -> None:
        assert default_model_for(hardware, {"en"}, lambda _name: engines) == then

    @pytest.mark.parametrize("engine", ["native_cohere", "cpu_cohere", "openvino_cohere"])
    @pytest.mark.parametrize("hardware", ["amd_rocm", "cpu", None])
    def test_meetings_ask_for_the_small_cohere_model_whatever_runs_it(self, hardware: str | None, engine: str) -> None:
        runs = lambda name: [EngineCandidate(engine, "", 1, True, "")] if name == "cohere-transcribe-2.0-nano" else []

        assert {offered_for_meetings(language, hardware, runs) for language in ("en", "ur", "auto", "ar")} == {"cohere-transcribe-2.0-nano"}

    @pytest.mark.parametrize(("hardware", "engines_for", "in_arabic"), [
        ("nvidia_cuda", _runs, "jais-asr"), ("cpu", lambda _name: [], "qwen3-asr-1.7b"), (None, lambda _name: [], "qwen3-asr-1.7b"),
    ])
    def test_meetings_ask_for_what_was_best_before_until_an_nvidia_card_has_run_a_cohere_model_and_for_qwen_where_nothing_can(
        self, hardware: str | None, engines_for: Callable[[str], list[EngineCandidate]], in_arabic: str,
    ) -> None:
        assert {offered_for_meetings(language, hardware, engines_for) for language in ("en", "ur", "auto")} == {"qwen3-asr-1.7b"}
        assert offered_for_meetings("ar", hardware, engines_for) == in_arabic

    def test_phonon_2_5_english_is_ungated_english_only_and_runs_on_the_cpu_the_gpu_or_the_npu(self) -> None:
        info = get_model_info("phonon-2.5-english")

        assert info.license_id == ""
        assert "English only" in info.description
        assert info.compatible_engines == ("native_parakeet", "openvino_parakeet", "cpu_parakeet")
        assert info.display_size == "164 MB"


class TestModelNames:
    def test_every_model_people_can_pick_has_a_readable_name(self) -> None:
        labels = {name: model_label(name) for name in ALL_MODELS}

        assert labels["parakeet-ultra"] == "Parakeet Ultra"
        assert all(label != name and "_" not in label for name, label in labels.items())
        assert len(set(labels.values())) == len(ALL_MODELS)

    def test_a_model_skryb_no_longer_knows_keeps_its_own_name(self) -> None:
        assert model_label("large-v3-turbo") == "large-v3-turbo"


class TestModelSizes:
    def test_sizes_round_to_gigabytes_from_a_thousand_megabytes(self) -> None:
        from skryb.transcription.model_info import format_size_mb

        assert [format_size_mb(size) for size in (0, 164, 999, 1000, 1254, 4100)] == [
            "0 MB", "164 MB", "999 MB", "1.0 GB", "1.3 GB", "4.1 GB",
        ]


class TestACrisperWhisperConfigMovesToTheBestModelLeft:
    @pytest.mark.parametrize("model", ["crisperwhisper-2.0-turbo", "crisperwhisper-2.0-large"])
    def test_it_moves_to_the_replacement_with_the_engine_back_on_auto(self, tmp_path: Path, model: str) -> None:
        path = tmp_path / "config.json"
        config = _saved_config(path, "transcription.model_size", model)
        config.set("transcription.engine", "native_crisperwhisper")

        migrate_removed_models(config, lambda: "qwen3-asr-1.7b")

        persisted = _loaded_config(path)
        assert persisted.get("transcription.model_size") == "qwen3-asr-1.7b"
        assert persisted.get("transcription.engine") == "auto"

    def test_a_config_on_another_model_never_asks_for_a_replacement(self, tmp_path: Path) -> None:
        config = _saved_config(tmp_path / "config.json", "transcription.model_size", "qwen3-asr-1.7b")

        migrate_removed_models(config, lambda: pytest.fail("asked for a replacement"))

        assert config.get("transcription.model_size") == "qwen3-asr-1.7b"

    @pytest.mark.parametrize(("kind", "native", "installed", "expected"), [
        ("amd_rocm", True, set(), "cohere-transcribe-2.0"),
        ("nvidia_cuda", True, set(), "qwen3-asr-1.7b"),  # no Cohere model has run on one yet
        ("nvidia_cuda", True, {"cohere-transcribe-2.0-nano", "qwen3-asr-1.7b"}, "cohere-transcribe-2.0-nano"),
        ("nvidia_cuda", True, {"parakeet-ultra"}, "parakeet-ultra"),
        ("nvidia_cuda", True, {"phonon-2.5-english", "qwen3-asr-1.7b"}, "qwen3-asr-1.7b"),
        ("amd_rocm", True, {"qwen3-asr-1.7b", "cohere-transcribe-2.0-nano"}, "cohere-transcribe-2.0-nano"),
        ("amd_rocm", False, set(), "parakeet-ultra"),
        ("amd_rocm", False, {"qwen3-asr-1.7b"}, "parakeet-ultra"),
        ("nvidia_cuda", False, {"phonon-2.5-english"}, "phonon-2.5-english"),
        ("cpu", False, {"parakeet-ultra", "qwen3-asr-1.7b"}, "phonon-2.5-english"),
        ("cpu", False, {"cohere-transcribe-2.0-nano", "phonon-2.5-english"}, "cohere-transcribe-2.0-nano"),
        (None, False, set(), "phonon-2.5-english"),
    ])
    def test_the_replacement_is_the_largest_model_the_gpu_runs_well_preferring_one_already_downloaded(
        self, kind: str | None, native: bool, installed: set[str], expected: str,
    ) -> None:
        assert best_model_left(kind, native, installed.__contains__) == expected
