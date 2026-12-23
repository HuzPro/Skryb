import json
import logging
import re
import threading
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from typing import cast

_logger = logging.getLogger(__name__)
# The settings window rewrites dictionary.json from the API's threads; each rewrite holds this for its
# whole read and write.
_WRITE_LOCK = threading.Lock()
_SHORTEST_TEXTING_WORD = 3


@dataclass(frozen=True)
class DictionaryOptions:
    """The cleanup switches. ``cleanup`` is the master: with it off the others keep their values but do nothing."""

    cleanup: bool = True
    remove_fillers: bool = False
    spoken_commands: bool = False
    numbers: bool = False
    punctuation_model: bool = False
    texting_shortcuts: bool = True
    trailing_off: bool = False

    def in_effect(self) -> "DictionaryOptions":
        return self if self.cleanup else DictionaryOptions(cleanup=False, texting_shortcuts=False)


@dataclass(frozen=True)
class LiteralRule:
    spoken: tuple[str, ...]
    replacement: str
    case_sensitive: bool = False
    whole_words: bool = True
    phonetic: bool = False
    enabled: bool = True


@dataclass(frozen=True)
class RegexRule:
    pattern: str
    replacement: str
    enabled: bool = True


DictionaryRule = LiteralRule | RegexRule


@dataclass(frozen=True)
class DictionaryConfig:
    options: DictionaryOptions = DictionaryOptions()
    rules: tuple[DictionaryRule, ...] = ()
    version: int = 2


def texting_words(rules: Sequence[DictionaryRule]) -> frozenset[str]:
    """Lowercase replacements spelled from their phrase's initials: "i don't know" typed as "idk"."""
    return frozenset(
        rule.replacement.strip()
        for rule in rules
        if isinstance(rule, LiteralRule) and rule.enabled
        and len(rule.replacement.strip()) >= _SHORTEST_TEXTING_WORD and rule.replacement.islower()
        and any(
            "".join(word[0] for word in alias.casefold().split()) == rule.replacement.strip()
            for alias in rule.spoken
        )
    )


def load_dictionary(path: Path) -> DictionaryConfig:
    if not path.exists():
        return DictionaryConfig()
    try:
        document: object = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        _logger.warning("Dictionary ignored: %s", exc)
        return DictionaryConfig()
    if not isinstance(document, dict):
        _logger.warning("Dictionary ignored: root must be a JSON object")
        return DictionaryConfig()
    raw = cast(dict[object, object], document)
    if "version" not in raw:
        return _migrate_v1(raw)
    return _load_v2(raw)


def save_dictionary(path: Path, config: DictionaryConfig) -> None:
    with _WRITE_LOCK:
        _write_dictionary(path, config)


def update_dictionary(
    path: Path, change: Callable[[DictionaryConfig], DictionaryConfig],
) -> bool:
    """Apply ``change`` to the saved dictionary; ``True`` if it was rewritten.

    A file that cannot be read as a dictionary is left alone rather than
    replaced by one holding only the change.
    """
    with _WRITE_LOCK:
        if path.exists() and not _is_readable_dictionary(path):
            _logger.warning("Dictionary not updated: '%s' is not a readable dictionary", path)
            return False
        current = load_dictionary(path)
        updated = change(current)
        if updated == current:
            return False
        _write_dictionary(path, updated)
        return True


def _is_readable_dictionary(path: Path) -> bool:
    try:
        document: object = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return False
    if not isinstance(document, dict):
        return False
    raw = cast(dict[object, object], document)
    return "version" not in raw or _is_version_two(raw.get("version"))


def _write_dictionary(path: Path, config: DictionaryConfig) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    staged = path.with_suffix(".tmp")
    staged.write_text(
        json.dumps(dictionary_to_json(config), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    staged.replace(path)


def dictionary_to_json(config: DictionaryConfig) -> dict[str, object]:
    return {
        "version": 2,
        "options": asdict(config.options),
        "rules": [_rule_to_json(rule) for rule in config.rules],
    }


def _migrate_v1(document: dict[object, object]) -> DictionaryConfig:
    rules: list[DictionaryRule] = []
    for key, value in document.items():
        if not isinstance(key, str) or not key.strip():
            _logger.warning("Dictionary entry ignored: key must be a non-empty string")
            continue
        if not isinstance(value, str) or not value:
            _logger.warning(
                "Dictionary entry '%s' ignored: value must be a non-empty string",
                key,
            )
            continue
        rules.append(
            LiteralRule(
                spoken=(key,),
                replacement=value,
                case_sensitive=True,
                whole_words=True,
            )
        )
    return DictionaryConfig(rules=tuple(rules))


def _load_v2(document: dict[object, object]) -> DictionaryConfig:
    if not _is_version_two(document.get("version")):
        _logger.warning("Dictionary ignored: version must be 2")
        return DictionaryConfig()
    raw_options = document.get("options")
    raw_rules = document.get("rules")
    if not isinstance(raw_options, dict) or not isinstance(raw_rules, list):
        _logger.warning("Dictionary ignored: options and rules have invalid types")
        return DictionaryConfig()
    options = _load_options(cast(dict[object, object], raw_options))
    if options is None:
        return DictionaryConfig()
    rules: list[DictionaryRule] = []
    for index, raw_rule in enumerate(cast(list[object], raw_rules)):
        rule = _load_rule(raw_rule, index)
        if rule is not None:
            rules.append(rule)
    if "trailing_off" not in raw_options:
        # Saved before the switch existed: on for someone who already types "idk", off for everyone else.
        options = replace(options, trailing_off=bool(texting_words(rules)))
    return DictionaryConfig(options=options, rules=tuple(rules))


def dictionary_from_json(document: dict[object, object]) -> DictionaryConfig:
    """``dictionary_to_json``'s options and rules, for input that has to be whole.

    Raises ``ValueError`` naming the first part that is not valid, where
    reading the saved file skips it.
    """
    raw_options, raw_rules = document.get("options"), document.get("rules")
    options = (
        _load_options(cast(dict[object, object], raw_options))
        if isinstance(raw_options, dict) else None
    )
    if options is None or not isinstance(raw_rules, list):
        raise ValueError("The dictionary needs true or false options and a list of rules.")
    rules: list[DictionaryRule] = []
    for index, raw_rule in enumerate(cast(list[object], raw_rules)):
        rule = _load_rule(raw_rule, index)
        if rule is None:
            raise ValueError(f"Replacement {index + 1} doesn't work. Check its pattern.")
        rules.append(rule)
    return DictionaryConfig(options=options, rules=tuple(rules))


def with_missing_rules(config: DictionaryConfig, other: DictionaryConfig) -> DictionaryConfig:
    """*config* plus the rules only *other* has. A phrase or pattern in both keeps *config*'s replacement."""
    taken = {key for rule in config.rules for key in _phrases(rule)}
    added: list[DictionaryRule] = []
    for rule in other.rules:
        missing = {key: phrase for key, phrase in _phrases(rule).items() if key not in taken}
        if missing:
            added.append(replace(rule, spoken=tuple(missing.values())) if isinstance(rule, LiteralRule) else rule)
    return replace(config, rules=config.rules + tuple(added))


def _phrases(rule: DictionaryRule) -> dict[tuple[str, bool], str]:
    """What *rule* matches, keyed so that two rules for the same words share a key."""
    if isinstance(rule, RegexRule):
        return {(f"pattern {rule.pattern}", True): rule.pattern}
    exact = rule.case_sensitive
    return {(phrase.strip() if exact else phrase.strip().casefold(), exact): phrase for phrase in rule.spoken}


def _is_version_two(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value == 2


def _load_options(document: dict[object, object]) -> DictionaryOptions | None:
    values: dict[str, bool] = {}
    for field in fields(DictionaryOptions):
        value = document.get(field.name, field.default)
        if not isinstance(value, bool):
            _logger.warning("Dictionary ignored: option '%s' must be boolean", field.name)
            return None
        values[field.name] = value
    return DictionaryOptions(**values)


def _load_rule(raw_rule: object, index: int) -> DictionaryRule | None:
    if not isinstance(raw_rule, dict):
        _warn_bad_rule(index, "rule must be an object")
        return None
    document = cast(dict[object, object], raw_rule)
    rule_type = document.get("type")
    if rule_type == "literal":
        return _load_literal_rule(document, index)
    if rule_type == "regex":
        return _load_regex_rule(document, index)
    _warn_bad_rule(index, "type must be 'literal' or 'regex'")
    return None


def _load_literal_rule(
    document: dict[object, object], index: int,
) -> LiteralRule | None:
    raw_spoken = document.get("spoken")
    replacement = document.get("replacement")
    if not isinstance(raw_spoken, list):
        _warn_bad_rule(index, "spoken must be a list")
        return None
    spoken_values = cast(list[object], raw_spoken)
    if not spoken_values or not all(
        isinstance(alias, str) and bool(alias.strip()) for alias in spoken_values
    ):
        _warn_bad_rule(index, "spoken aliases must be non-empty strings")
        return None
    if not isinstance(replacement, str):
        _warn_bad_rule(index, "replacement must be a string")
        return None
    booleans = _literal_booleans(document, index)
    if booleans is None:
        return None
    case_sensitive, whole_words, phonetic, enabled = booleans
    return LiteralRule(
        spoken=tuple(cast(list[str], raw_spoken)),
        replacement=replacement,
        case_sensitive=case_sensitive,
        whole_words=whole_words,
        phonetic=phonetic,
        enabled=enabled,
    )


def _literal_booleans(
    document: dict[object, object], index: int,
) -> tuple[bool, bool, bool, bool] | None:
    defaults = {
        "case_sensitive": False,
        "whole_words": True,
        "phonetic": False,
        "enabled": True,
    }
    values: list[bool] = []
    for name, default in defaults.items():
        value = document.get(name, default)
        if not isinstance(value, bool):
            _warn_bad_rule(index, f"{name} must be boolean")
            return None
        values.append(value)
    return values[0], values[1], values[2], values[3]


def _load_regex_rule(
    document: dict[object, object], index: int,
) -> RegexRule | None:
    pattern = document.get("pattern")
    replacement = document.get("replacement")
    enabled = document.get("enabled", True)
    if not isinstance(pattern, str) or not pattern:
        _warn_bad_rule(index, "pattern must be a non-empty string")
        return None
    if not isinstance(replacement, str):
        _warn_bad_rule(index, "replacement must be a string")
        return None
    if not isinstance(enabled, bool):
        _warn_bad_rule(index, "enabled must be boolean")
        return None
    try:
        compiled = re.compile(pattern)
        compiled.sub(replacement, "")
    except re.error as exc:
        _warn_bad_rule(index, f"invalid regex or replacement: {exc}")
        return None
    return RegexRule(pattern=pattern, replacement=replacement, enabled=enabled)


def _warn_bad_rule(index: int, reason: str) -> None:
    _logger.warning("Dictionary rule %d ignored: %s", index + 1, reason)


def _rule_to_json(rule: DictionaryRule) -> dict[str, object]:
    if isinstance(rule, LiteralRule):
        return {
            "type": "literal",
            "spoken": list(rule.spoken),
            "replacement": rule.replacement,
            "case_sensitive": rule.case_sensitive,
            "whole_words": rule.whole_words,
            "phonetic": rule.phonetic,
            "enabled": rule.enabled,
        }
    return {
        "type": "regex",
        "pattern": rule.pattern,
        "replacement": rule.replacement,
        "enabled": rule.enabled,
    }
