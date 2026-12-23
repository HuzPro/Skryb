"""What a power cut, an editor or another program can do to the settings, the words and the names, on a real disk."""

import contextlib
import json
import os
import stat
import sys
import threading
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import pytest

from skryb.__main__ import _prepare_startup, _Startup
from skryb.core import text_file
from skryb.core.json_config_adapter import JsonConfigAdapter
from skryb.core.paths import AppPaths
from skryb.core.text_file import write_whole
from skryb.output.dictionary_config import (
    DictionaryConfig,
    LiteralRule,
    dictionary_to_edit,
    load_dictionary,
    save_dictionary,
    update_dictionary,
)
from skryb.people.terms import PeopleList, Term, import_vocabulary, load_people, people_to_edit, suggest, update_people
from skryb.transcription.engine_types import HardwareProfile
from tests.fakes.locked_files import lock

Damage = Callable[[bytes], bytes]
Save = Callable[[Path], object]

_DAMAGE: dict[str, Damage] = {
    "zeros": lambda whole: bytes(len(whole)),
    "zeros at the end": lambda whole: whole[:-512] + bytes(512),
    "empty": lambda whole: b"",
    "cut in half": lambda whole: whole[: len(whole) // 2],
    "a list": lambda whole: b"[" + whole + b"]",
}
_NAMES = tuple(Term(f"Ngozi Adébáyọ̀ {n}", heard_as=(f"in gozi {n}",)) for n in range(1500))
_WORDS = tuple(LiteralRule((f"product {n}", f"produkt {n}"), f"PRD-{n} 東京") for n in range(1500))
_NEW_WORD = LiteralRule(("btw",), "by the way")

_SAVES: dict[str, tuple[str, Save]] = {
    "a name is saved": (
        "people.json", lambda path: update_people(path, lambda people: replace(people, terms=(*people.terms, Term("Zoë")))),
    ),
    "a name is dictated again": ("people.json", lambda path: suggest(path, "Skribe", "Skryb")),
    "Skryb starts": ("people.json", lambda path: import_vocabulary(path, path.with_name("vocabulary.txt"))),
    "a word is saved": ("dictionary.json", lambda path: save_dictionary(path, DictionaryConfig(rules=(_NEW_WORD,)))),
    "words are imported": (
        "dictionary.json", lambda path: update_dictionary(path, lambda saved: replace(saved, rules=(*saved.rules, _NEW_WORD))),
    ),
}
_SHOWN: dict[str, tuple[str, Save]] = {
    "the window shows the names": ("people.json", people_to_edit),
    "the window shows the words": ("dictionary.json", dictionary_to_edit),
}


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    """Skryb's folder on a PC where somebody has saved settings, 1,500 names and 1,500 words."""
    config = JsonConfigAdapter(tmp_path / "config.json")
    config.load()
    config.set("audio.input_device", "Mikrofon für Zoë 🎤")
    config.set("transcription.model_size", "parakeet-ultra")
    config.save()
    update_people(tmp_path / "people.json", lambda people: replace(people, terms=_NAMES))
    save_dictionary(tmp_path / "dictionary.json", DictionaryConfig(rules=_WORDS))
    return tmp_path


@pytest.fixture
def start(folder: Path, monkeypatch: pytest.MonkeyPatch) -> Callable[[], _Startup]:
    """Skryb's first steps with a graphics card, and Qwen3-ASR as the only model on the disk."""
    monkeypatch.setattr(
        "skryb.__main__._hardware_without_pytorch",
        lambda _config: HardwareProfile("amd_rocm", "AMD Radeon RX 7800 XT", "gfx1101"),
    )
    monkeypatch.setattr("skryb.__main__._start_torch_prewarm_if_needed", lambda *_: lambda: None)
    monkeypatch.setattr(
        "skryb.transcription.engine_factory.engines_with_model_on_disk",
        lambda model, _models_dir: frozenset(model.compatible_engines if model.name == "qwen3-asr-1.7b" else ()),
    )

    def first_steps() -> _Startup:
        paths = AppPaths(base=folder)
        paths.load_configured_diagnostics_root()
        return _prepare_startup(paths)

    return first_steps


def _everything_in(folder: Path) -> dict[str, bytes]:
    return {path.name: path.read_bytes() for path in folder.iterdir()}


@pytest.mark.parametrize("damage", _DAMAGE.values(), ids=_DAMAGE)
def test_skryb_starts_with_its_defaults_when_the_settings_cant_be_read_and_keeps_that_file(
    folder: Path, start: Callable[[], _Startup], damage: Damage,
) -> None:
    settings = folder / "config.json"
    settings.write_bytes(damaged := damage(settings.read_bytes()))
    words_and_names = {name: (folder / name).read_bytes() for name in ("dictionary.json", "people.json")}

    startup = start()

    assert (folder / startup.old_settings).read_bytes() == damaged
    assert startup.config.get("audio.input_device") is None
    assert words_and_names.items() <= _everything_in(folder).items()
    # Neither of the two things that open setup.
    assert not AppPaths(base=folder).is_first_run()
    assert startup.model_was_configured and startup.config.get("transcription.model_size") == "qwen3-asr-1.7b"

    again = start()
    assert again.old_settings == ""
    assert again.config.get_all() == startup.config.get_all()


def test_settings_that_cant_be_opened_just_now_are_not_swapped_for_the_defaults(
    folder: Path, start: Callable[[], _Startup], monkeypatch: pytest.MonkeyPatch,
) -> None:
    before = _everything_in(folder)

    with monkeypatch.context() as patch:
        lock(patch, "config.json")
        with pytest.raises(PermissionError):
            start()

    assert _everything_in(folder) == before


@pytest.mark.parametrize("encoding", ["utf-8-sig", "utf-16"])
def test_settings_words_and_names_an_editor_saved_in_its_own_encoding_are_read_as_before(
    folder: Path, start: Callable[[], _Startup], encoding: str,
) -> None:
    for name in ("config.json", "dictionary.json", "people.json"):
        path = folder / name
        path.write_text(path.read_text(encoding="utf-8"), encoding=encoding)

    startup = start()

    assert (startup.old_settings, startup.config.get("audio.input_device")) == ("", "Mikrofon für Zoë 🎤")
    assert load_people(folder / "people.json").terms == people_to_edit(folder / "people.json").terms == _NAMES
    assert load_dictionary(folder / "dictionary.json").rules == dictionary_to_edit(folder / "dictionary.json").rules == _WORDS


@pytest.mark.parametrize("damage", _DAMAGE.values(), ids=_DAMAGE)
@pytest.mark.parametrize(("name", "save"), _SAVES.values(), ids=_SAVES)
def test_words_or_names_that_cant_be_read_are_kept_beside_the_new_ones_when(
    folder: Path, name: str, save: Save, damage: Damage,
) -> None:
    path = folder / name
    path.write_bytes(damaged := damage(path.read_bytes()))
    before = _everything_in(folder)

    save(path)

    after = _everything_in(folder)
    assert [after[new] for new in after.keys() - before.keys()] == [damaged]
    assert [other for other in before if after[other] != before[other]] == [name]
    assert isinstance(json.loads(after[name]), dict)


@pytest.mark.parametrize(("name", "use"), (_SAVES | _SHOWN).values(), ids=_SAVES | _SHOWN)
def test_words_or_names_that_cant_be_opened_just_now_are_an_error_and_not_an_empty_list_when(
    folder: Path, monkeypatch: pytest.MonkeyPatch, name: str, use: Save,
) -> None:
    before = _everything_in(folder)

    with monkeypatch.context() as patch:
        lock(patch, name)
        with pytest.raises(PermissionError):
            use(folder / name)

    assert _everything_in(folder) == before


@pytest.mark.parametrize(("name", "use"), (_SAVES | _SHOWN).values(), ids=_SAVES | _SHOWN)
def test_a_program_that_keeps_the_words_or_names_to_itself_for_a_moment_changes_nothing_when(
    folder: Path, monkeypatch: pytest.MonkeyPatch, tmp_path_factory: pytest.TempPathFactory, name: str, use: Save,
) -> None:
    undisturbed = tmp_path_factory.mktemp("undisturbed") / name
    undisturbed.write_bytes((folder / name).read_bytes())
    expected = use(undisturbed)

    lock(monkeypatch, name, times=5)

    assert use(folder / name) == expected
    assert (folder / name).read_bytes() == undisturbed.read_bytes()


def test_a_program_that_keeps_the_settings_to_itself_for_a_moment_doesnt_stop_the_start(
    folder: Path, start: Callable[[], _Startup], monkeypatch: pytest.MonkeyPatch,
) -> None:
    lock(monkeypatch, "config.json", times=5)

    assert start().config.get("audio.input_device") == "Mikrofon für Zoë 🎤"


def test_dictation_goes_on_without_words_and_names_that_cant_be_opened_just_now(
    folder: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    lock(monkeypatch, "dictionary.json", "people.json")

    assert load_dictionary(folder / "dictionary.json") == DictionaryConfig()
    assert load_people(folder / "people.json") == PeopleList()


@pytest.mark.parametrize("words", [3, 5000])
def test_a_file_is_whole_on_the_disk_before_it_takes_the_place_of_the_old_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, words: int,
) -> None:
    path, steps, swap = tmp_path / "Skryb" / "config.json", [], os.replace
    text = "Größe 東京 " * words

    def swap_and_tell(source: Path, target: Path) -> None:
        steps.append(("swapped", Path(source).stat().st_size))
        swap(source, target)

    monkeypatch.setattr(os, "fsync", lambda file: steps.append(("on the disk", os.fstat(file).st_size)))
    monkeypatch.setattr(os, "replace", swap_and_tell)

    write_whole(path, text)

    size = len(text.encode())
    assert steps == [("on the disk", size), ("swapped", size)]
    assert path.read_text(encoding="utf-8") == text
    assert [other.name for other in path.parent.iterdir()] == ["config.json"]


def test_a_drive_that_cant_say_when_a_file_is_on_the_disk_still_gets_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    def refuse(_file: int) -> None:
        raise OSError(22, "Invalid argument")

    monkeypatch.setattr(os, "fsync", refuse)

    write_whole(tmp_path / "config.json", "new")

    assert _everything_in(tmp_path) == {"config.json": b"new"}


def test_text_that_cant_be_written_leaves_the_file_as_it_was(tmp_path: Path) -> None:
    path = tmp_path / "config.json"
    write_whole(path, "old")

    with pytest.raises(UnicodeEncodeError):
        write_whole(path, "a microphone's name cut inside its emoji \ud83c")

    assert _everything_in(tmp_path) == {"config.json": b"old"}


def test_a_save_waits_for_a_program_that_has_the_file_open_for_a_moment(tmp_path: Path) -> None:
    path = tmp_path / "config.json"
    write_whole(path, "old")
    reader = path.open("rb")
    done_reading = threading.Timer(0.15, reader.close)
    done_reading.start()

    write_whole(path, "new")
    done_reading.join()

    assert _everything_in(tmp_path) == {"config.json": b"new"}


@pytest.mark.skipif(sys.platform != "win32", reason="only Windows refuses to replace such a file")
@pytest.mark.parametrize("read_only", [True, False], ids=["read-only", "open in another program"])
def test_a_save_gives_up_on_a_file_that_can_never_be_replaced_and_leaves_it_as_it_was(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, read_only: bool,
) -> None:
    monkeypatch.setattr(text_file, "_RETRY_SECONDS", 0.001)
    path = tmp_path / "config.json"
    write_whole(path, "old")
    if read_only:
        path.chmod(stat.S_IREAD)

    with contextlib.nullcontext() if read_only else path.open("rb"), pytest.raises(PermissionError):
        write_whole(path, "new")

    assert _everything_in(tmp_path) == {"config.json": b"old"}
