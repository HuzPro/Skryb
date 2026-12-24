import pytest

from skryb.output.output_mode import OutputMode
from skryb.settings.settings_draft import SettingsDraft
from skryb.settings.speech_choices import languages_to_offer, models_to_offer, with_language, with_model

_PHONON = "phonon-2.5-english"
_PARAKEET = "parakeet-ultra"
_QWEN = "qwen3-asr-1.7b"
_JAIS = "jais-asr"
_NANO = "cohere-transcribe-2.0-nano"
_COHERE = "cohere-transcribe-2.0"


def _draft(model: str, language: str, engine: str = "auto") -> SettingsDraft:
    return SettingsDraft(
        model_size=model, language=language, device="auto", engine=engine, output_mode=OutputMode.DIRECT_PASTE,
    )


def test_models_are_offered_in_the_order_of_the_model_page_under_the_names_people_read() -> None:
    assert models_to_offer([_JAIS, _PARAKEET, _COHERE, _QWEN, _PHONON, _NANO]) == [
        (_PHONON, "Phonon 2.5 English"),
        (_NANO, "Cohere Transcribe 2.0 Nano"),
        (_COHERE, "Cohere Transcribe 2.0"),
        (_PARAKEET, "Parakeet Ultra"),
        (_QWEN, "Qwen3-ASR 1.7B"),
        (_JAIS, "Jais-ASR"),
    ]
    assert models_to_offer([]) == []


@pytest.mark.parametrize(("installed", "current", "offered"), [
    ([_PHONON], "en", ["English"]),
    ([_PHONON, _QWEN], "en", ["English", "Arabic"]),
    ([_QWEN], "ar", ["English", "Arabic"]),
    ([_PARAKEET], "it", ["English", "Dutch", "French", "German", "Greek", "Italian", "Polish", "Portuguese", "Spanish"]),
    ([_NANO], "en", [
        "English", "Arabic", "Chinese", "Dutch", "French", "German", "Greek", "Italian", "Japanese", "Korean", "Polish",
        "Portuguese", "Spanish", "Vietnamese",
    ]),
    ([_JAIS], "ar", ["Arabic"]),
    ([_JAIS, _PHONON], "en", ["English", "Arabic"]),
    # Set by hand in the config file; it stays on offer while it's in use.
    ([_QWEN], "hi", ["English", "Arabic", "Hindi"]),
    # The model that heard Arabic was deleted.
    ([_PHONON], "ar", ["English", "Arabic"]),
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
    (_QWEN, "hi", _COHERE, "en"),
    (_PARAKEET, "fr", _NANO, "fr"),
    (_NANO, "ja", _PARAKEET, "en"),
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
    (_PHONON, "ar", [_NANO, _QWEN, _JAIS, _PHONON], _NANO),
    (_PHONON, "vi", [_COHERE, _NANO, _PARAKEET, _PHONON], _COHERE),
    (_PARAKEET, "fr", [_PARAKEET, _NANO], _PARAKEET),
])
def test_a_picked_language_moves_to_the_model_that_makes_the_fewest_mistakes_in_it_only_when_the_one_in_use_does_not_hear_it(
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
