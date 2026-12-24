"""What the settings window writes down a second time has to be what the core has."""

import re
from pathlib import Path

from skryb.transcription.model_info import LANGUAGES, OFFERED_LANGUAGES

_UI = Path(__file__).resolve().parents[2] / "ui" / "src"


def _read(page: str) -> str:
    return (_UI / page).read_text(encoding="utf-8")


def test_the_model_page_offers_the_languages_dictation_can_be_set_to() -> None:
    offered = _read("pages/transcription.tsx").split("export const LANGUAGES = [")[1].split("];")[0]

    assert re.findall(r'\{ value: "(\w+)", label: "(\w+)" \}', offered) == [(language, LANGUAGES[language]) for language in OFFERED_LANGUAGES]
