"""What the settings window writes down a second time has to be what the core has."""

import re
from pathlib import Path

from skryb.transcription.model_info import ALL_MODELS, LANGUAGES, OFFERED_LANGUAGES

_UI = Path(__file__).resolve().parents[2] / "ui" / "src"


def _read(page: str) -> str:
    return (_UI / page).read_text(encoding="utf-8")


def test_the_model_page_offers_the_languages_dictation_can_be_set_to() -> None:
    offered = _read("pages/transcription.tsx").split("export const LANGUAGES = [")[1].split("];")[0]

    assert re.findall(r'\{ value: "(\w+)", label: "(\w+)" \}', offered) == [(language, LANGUAGES[language]) for language in OFFERED_LANGUAGES]


def test_every_model_a_text_in_the_window_is_about_is_one_the_core_has() -> None:
    named = re.findall(r'export const [A-Z_]+ = "([\w.-]+)";', _read("components/models.tsx"))
    compared = re.findall(r'yours === "([\w.-]+)"', _read("pages/transcription.tsx"))

    assert len(named) == 4 and len(compared) == 2
    assert {*named, *compared} <= set(ALL_MODELS)
