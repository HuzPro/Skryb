import json
from pathlib import Path

import pytest

from skryb.output.dictionary_config import (
    DictionaryConfig,
    DictionaryOptions,
    LiteralRule,
    load_dictionary,
    save_dictionary,
)

_SAVED_BEFORE = {"remove_fillers": True, "spoken_commands": False, "numbers": True, "punctuation_model": False}


def _rule(spoken: str, replacement: str, enabled: bool = True) -> dict[str, object]:
    return {"type": "literal", "spoken": [spoken], "replacement": replacement, "enabled": enabled}


def _load(tmp_path: Path, options: dict[str, object], rules: list[dict[str, object]]) -> DictionaryConfig:
    path = tmp_path / "dictionary.json"
    path.write_text(json.dumps({"version": 2, "options": options, "rules": rules}), encoding="utf-8")
    return load_dictionary(path)


def test_a_new_user_starts_with_cleanup_and_texting_shortcuts_on_and_trailing_off_off(tmp_path: Path) -> None:
    options = load_dictionary(tmp_path / "missing.json").options

    assert (options.cleanup, options.texting_shortcuts, options.trailing_off) == (True, True, False)


@pytest.mark.parametrize(
    ("rules", "trailing_off"),
    [
        ([_rule("i don't know", "idk")], True),
        ([_rule("i don't know", "idk"), _rule("i don't know", "idk")], True),
        ([_rule("i don't know", "idk", enabled=False)], False),
        ([_rule("josé", "José"), _rule("application programming interface", "API")], False),
        ([], False),
    ],
)
def test_a_dictionary_saved_before_the_switches_keeps_its_choices_and_trails_off_only_for_someone_who_texts(
    tmp_path: Path, rules: list[dict[str, object]], trailing_off: bool,
) -> None:
    options = _load(tmp_path, dict(_SAVED_BEFORE), rules).options

    assert options == DictionaryOptions(remove_fillers=True, numbers=True, trailing_off=trailing_off)


def test_trailing_off_switched_off_stays_off_for_someone_who_texts(tmp_path: Path) -> None:
    path = tmp_path / "dictionary.json"
    saved = DictionaryConfig(
        options=DictionaryOptions(cleanup=False, texting_shortcuts=False, trailing_off=False),
        rules=(LiteralRule(("i don't know",), "idk"),),
    )

    save_dictionary(path, saved)

    assert load_dictionary(path) == saved


def test_turning_cleanup_off_and_on_again_brings_back_the_same_switches() -> None:
    chosen = DictionaryOptions(cleanup=False, remove_fillers=True, trailing_off=True)

    off = chosen.in_effect()

    assert not (off.remove_fillers or off.texting_shortcuts or off.trailing_off)
    assert chosen.remove_fillers and chosen.trailing_off
