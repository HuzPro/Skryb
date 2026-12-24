"""The language and the model, as the menu of the icon by the clock offers and picks them.

The rules are those of the window's Model page (``withLanguage`` and ``fitLanguageToModel`` in
``ui/src/pages/transcription.tsx``), so a choice does the same in both places.
"""

from collections.abc import Sequence
from dataclasses import replace

from skryb.settings.settings_draft import SettingsDraft
from skryb.transcription.model_info import ALL_MODELS, LANGUAGES, OFFERED_LANGUAGES, model_label

_LINEUP = ("Small", "Medium", "Large", "")


def models_to_offer(installed: Sequence[str]) -> list[tuple[str, str]]:
    """The downloaded models with the names people read, in the order of the Model page."""
    known = [name for name in ALL_MODELS if name in installed]
    return [(name, model_label(name)) for name in sorted(known, key=lambda name: _LINEUP.index(ALL_MODELS[name].tier))]


def languages_to_offer(installed: Sequence[str], current: str) -> list[tuple[str, str]]:
    """The languages the downloaded models hear, and always the one in use."""
    heard = {current, *(language for language in OFFERED_LANGUAGES if any(_hears(name, language) for name in installed))}
    return [(language, name) for language, name in LANGUAGES.items() if language in heard]


def with_model(draft: SettingsDraft, name: str) -> SettingsDraft:
    """*draft* on the model *name*, and in a language that model hears."""
    if name == draft.model_size:
        return draft
    language = draft.language if _hears(name, draft.language) else ALL_MODELS[name].languages[0]
    return replace(draft, model_size=name, language=language, engine="auto")


def with_language(draft: SettingsDraft, language: str, installed: Sequence[str]) -> SettingsDraft:
    """*draft* in *language*, on the model in use if it hears that, else on the downloaded one that makes the fewest mistakes in it."""
    if _hears(draft.model_size, language):
        return replace(draft, language=language)
    hearing = [name for name in ALL_MODELS if name in installed and _hears(name, language)]
    if not hearing:
        return draft
    return replace(draft, language=language, model_size=hearing[-1], engine="auto")


def _hears(name: str, language: str) -> bool:
    return name in ALL_MODELS and language in ALL_MODELS[name].languages
