import pytest

from skryb.output.output_mode import OutputMode
from skryb.settings.settings_draft import SettingsDraft
from skryb.settings.speech_choices import languages_to_offer, models_to_offer, with_language, with_model

_PHONON = "phonon-2.5-english"
_PARAKEET = "parakeet-ultra"
_QWEN = "qwen3-asr-1.7b"
_JAIS = "jais-asr"


def _draft(model: str, language: str, engine: str = "auto") -> SettingsDraft:
    return SettingsDraft(
        model_size=model, language=language, device="auto", engine=engine, output_mode=OutputMode.DIRECT_PASTE,
    )


def test_models_are_offered_smallest_first_under_the_names_people_read() -> None:
    assert models_to_offer([_JAIS, _PARAKEET, _QWEN, _PHONON]) == [
        (_PHONON, "Phonon 2.5 English"),
        (_PARAKEET, "Parakeet Ultra"),
        (_QWEN, "Qwen3-ASR 1.7B"),
        (_JAIS, "Jais-ASR"),
    ]
    assert models_to_offer([]) == []


@pytest.mark.parametrize(("installed", "current", "offered"), [
    ([_PARAKEET, _PHONON], "en", ["English"]),
    ([_PARAKEET, _QWEN], "en", ["English", "Arabic"]),
    ([_QWEN], "ar", ["English", "Arabic"]),
    ([_JAIS], "ar", ["Arabic"]),
    ([_JAIS, _PHONON], "en", ["English", "Arabic"]),
    # Set by hand in the config file; it stays on offer while it's in use.
    ([_QWEN], "hi", ["English", "Arabic", "Hindi"]),
    # The model that heard Arabic was deleted.
    ([_PARAKEET], "ar", ["English", "Arabic"]),
    ([], "en", ["English"]),
])
def test_a_language_is_offered_when_a_downloaded_model_hears_it_or_when_it_is_in_use(
    installed: list[str], current: str, offered: list[str],
) -> None:
    assert [label for _language, label in languages_to_offer(installed, current)] == offered


@pytest.mark.parametrize(("model", "language", "picked", "then"), [
    (_PARAKEET, "en", _JAIS, "ar"),
    (_QWEN, "hi", _JAIS, "ar"),
    (_JAIS, "ar", _QWEN, "ar"),
    (_JAIS, "ar", _PARAKEET, "en"),
    (_QWEN, "ar", _PHONON, "en"),
    (_PARAKEET, "en", _QWEN, "en"),
    (_PARAKEET, "hi", _QWEN, "hi"),
])
def test_a_picked_model_dictates_in_a_language_it_hears_and_skryb_picks_what_it_runs_on(
    model: str, language: str, picked: str, then: str,
) -> None:
    draft = with_model(_draft(model, language, engine="native_parakeet"), picked)

    assert (draft.model_size, draft.language, draft.engine) == (picked, then, "auto")


def test_picking_the_model_in_use_changes_nothing() -> None:
    draft = _draft(_QWEN, "ar", engine="native_qwen3_asr")

    assert with_model(draft, _QWEN) == draft


@pytest.mark.parametrize(("model", "language", "installed", "model_then"), [
    (_QWEN, "ar", [_QWEN, _JAIS], _QWEN),
    (_PARAKEET, "ar", [_PARAKEET, _QWEN], _QWEN),
    (_PARAKEET, "ar", [_QWEN, _JAIS, _PARAKEET], _JAIS),
    (_JAIS, "en", [_PHONON, _PARAKEET, _JAIS], _PARAKEET),
    (_JAIS, "en", [_JAIS, _QWEN, _PARAKEET], _QWEN),
])
def test_a_picked_language_moves_to_the_biggest_model_that_hears_it_only_when_the_one_in_use_does_not(
    model: str, language: str, installed: list[str], model_then: str,
) -> None:
    before = _draft(model, "ar" if language == "en" else "en", engine="native_parakeet")

    draft = with_language(before, language, installed)

    assert (draft.language, draft.model_size) == (language, model_then)
    assert draft.engine == ("native_parakeet" if model_then == model else "auto")


def test_a_language_no_downloaded_model_hears_changes_nothing() -> None:
    draft = _draft(_PARAKEET, "en")

    assert with_language(draft, "ar", [_PARAKEET, _PHONON]) == draft
    assert with_language(draft, "ar", []) == draft
