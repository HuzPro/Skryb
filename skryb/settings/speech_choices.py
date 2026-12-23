"""The language and the model, as the menu of the icon by the clock offers and picks them.

The rules are those of the window's Model page (``withLanguage`` and ``fitLanguageToModel`` in
``ui/src/pages/transcription.tsx``), so a choice does the same in both places.
"""

from collections.abc import Sequence
from dataclasses import replace

from skryb.settings.settings_draft import SettingsDraft
from skryb.transcription.model_info import ALL_MODELS, ARABIC_MODELS, model_label
from skryb.transcription.qwen3_asr_prompt import LANGUAGE_NAMES

_ARABIC_ONLY = "jais-asr"


def models_to_offer(installed: Sequence[str]) -> list[tuple[str, str]]:
    """The downloaded models with the names people read, smallest first as on the Model page."""
    return [(name, model_label(name)) for name in sorted(installed, key=_size)]


def languages_to_offer(installed: Sequence[str], current: str) -> list[tuple[str, str]]:
    """The languages the downloaded models hear, and always the one in use."""
    heard = [language for language in ("en", "ar") if any(_hears(name, language) for name in installed)]
    return [(language, LANGUAGE_NAMES[language]) for language in dict.fromkeys([*heard, current])]


def with_model(draft: SettingsDraft, name: str) -> SettingsDraft:
    """*draft* on the model *name*, and in a language that model hears."""
    if name == draft.model_size:
        return draft
    fallback = "ar" if name == _ARABIC_ONLY else "en"
    language = draft.language if _hears(name, draft.language) else fallback
    return replace(draft, model_size=name, language=language, engine="auto")


def with_language(draft: SettingsDraft, language: str, installed: Sequence[str]) -> SettingsDraft:
    """*draft* in *language*, on the model in use if it hears that, else on the biggest downloaded one that does."""
    if _hears(draft.model_size, language):
        return replace(draft, language=language)
    hearing = [name for name in installed if _hears(name, language)]
    if not hearing:
        return draft
    return replace(draft, language=language, model_size=max(hearing, key=_size), engine="auto")


def _hears(name: str, language: str) -> bool:
    return name in ARABIC_MODELS if language == "ar" else name != _ARABIC_ONLY


def _size(name: str) -> int:
    return ALL_MODELS[name].size_mb
