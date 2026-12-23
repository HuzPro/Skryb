"""The NVIDIA check runs once, on a borrowed computer, for somebody who only sends back what it prints. So what it says
about an engine has to be right the first time: here with invented findings, from flawless to nothing but failures."""

import copy
import ctypes
import io
import json
import re
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from native.cuda.fetch_toolkit import unpack
from scripts import check_nvidia
from scripts.nvidia.report import BLOCK_LINES, Report, _labels, alike, run_lengths
from skryb.transcription.second_reader import SecondReader

ROOT = Path(check_nvidia.__file__).parents[1]
_T4 = {"name": "Tesla T4", "chip": "sm_75", "driver": "580.196.11", "total": 15360, "free": 14913, "cuda": "13.0"}
_ABOUT = {"sources": "0123456789ab", "run": "Skryb 0.33.0, commit 0123456789ab, took 18 minutes"}
_SENTENCES = [f"The {word} boat left the harbour at {at} o'clock, and nobody on the quay waved." for at, word in enumerate(
    ("red", "old", "tall", "wide", "last", "first", "loud", "slow", "grey", "tiny") * 4)]
_LONG = " ".join(_SENTENCES[:8])
_LABELS = "-1x120 0x340 -1x80 1x655 0x90 2x1400"


def _reads(run: str, prefix: str = "book", tokens: bool = True) -> list[dict]:
    return [{"run": run, "clip": f"{prefix}-{at}", **({"tokens": " ".join(str(1000 + len(word)) for word in text.split())} if tokens else {}),
             "text": text, "seconds": 0.4} for at, text in enumerate(_SENTENCES)]


def _makers() -> list[dict]:
    """Clips whose text the model's maker published."""
    return [{**fact, "makers": fact["text"]} for fact in _reads("alone", "maker")[:28]]


def _labelled() -> list[dict]:
    return [{"meeting": meeting, "labels": _LABELS, "seconds": 9.1, "slowest": 0.03, "sound_seconds": 283, "memory": 700}
            for meeting in ("live", "finished")]


@pytest.fixture()
def amd() -> dict:
    parts = {"cohere": _reads("alone") + _makers() + _reads("names"), "nano": _reads("alone") + _makers() + _reads("names"),
             "qwen": _reads("alone") + _reads("names"), "ultra": _reads("alone", tokens=False) + _reads("names", tokens=False),
             "phonon": _reads("alone", tokens=False) + _reads("names", tokens=False), "speakers": _labelled(),
             "jais": _reads("alone", "arabic")}
    names = ["long-0", "meeting", *(fact["clip"] for facts in parts.values() for fact in facts if "clip" in fact)]
    return {"card": "RX 9060 XT", "sources": _ABOUT["sources"], "clips": dict.fromkeys(names, "5ound"),
            "packs": {"cohere": "ee", "nano": "ff", "qwen": "aa", "ultra": "bb", "phonon": "cc", "jais": "dd"},
            "shipped": parts, "plain": {part: [] for part in parts}}


@pytest.fixture()
def results(amd: dict) -> dict[str, list[dict]]:
    """A flawless run."""
    habits = [{"along": "book-4", "text": _LONG, "at_once": _LONG, "seconds": 0.2, "fresh_seconds": 0.9}, {"cancelled": 0.03, "same": True},
              {"several": 3.1, "one_by_one": 9.8, "memory": 727},
              *({"line": f"book-{at}", "text": text, "alone": text} for at, text in enumerate(_SENTENCES)),
              {"rested": 0.45, "usual": 0.4}, {"left_behind": 0, "load_seconds": 1.4}]
    size = [{"loaded": 1.4, "memory": 3160}, {"guesses": True, "memory_most": 3402}]
    second = [{"second": f"book-{at}", "text": text, "seconds": 0.4 + (not at), "memory": 3120} for at, text in enumerate(_SENTENCES[:4])]
    no_room = [{"second": f"book-{at}", "text": None, "seconds": 0.02, "memory": 0} for at in range(4)]
    read = copy.deepcopy(amd["shipped"])
    return {
        "engines": [{"built": f"{name}_cuda.so", "seconds": 95} for name in ("qasr", "npk", "nd")],
        "clips": [{"clip": clip, "seconds": 10.0, "sound": sound} for clip, sound in amd["clips"].items()],
        **{f"model {name}": [{"model": name, "pack": pack}] for name, pack in amd["packs"].items()},
        "card": [{"checked": name, "passed": True, "said": "cannot open no model"} for name in ("qasr", "npk", "nd")],
        "cohere": read["cohere"] + size, "nano": read["nano"] + size,
        "cohere-habits": copy.deepcopy([fact for fact in habits if not fact.keys() & {"several", "line"}]),
        "second-reader": [*second, {"left_by_second": 3, "same": True}],
        "cohere-small": copy.deepcopy(amd["shipped"]["cohere"]) + size + [*no_room, {"left_by_second": 0, "same": True}],
        "qwen": read["qwen"] + size, "qwen-habits": habits, "qwen-no-copy": _reads("alone"),
        "ultra": read["ultra"] + size, "phonon": read["phonon"] + size, "speakers": read["speakers"], "qwen-small": copy.deepcopy(read["qwen"]) + size,
        "qwen-small-habits": copy.deepcopy(habits), "qwen-4gb": _reads("alone")[:4] + size,
        "together": _reads("alone") + _labelled(), "jais": read["jais"] + size,
    }


def _block(results: dict, amd: dict, card: dict | None = _T4) -> list[str]:
    said = {f"book-{at}": text for at, text in enumerate(_SENTENCES)}
    return Report(card, results, amd, said, _ABOUT).lines()


def test_the_first_line_says_that_all_four_engines_work(results, amd):
    block = _block(results, amd)

    assert block[0] == "Skryb's engines on a Tesla T4: Cohere works, Qwen3-ASR works, Parakeet works, the speaker engine works."
    assert len(block) <= BLOCK_LINES
    assert not any("WRONG" in line or "NOT" in line for line in block)


def test_one_word_that_differs_is_shown_without_counting_against_the_engine(results, amd):
    results["qwen"][7]["text"] = results["qwen"][7]["text"].replace("harbour", "harbor")
    results["qwen"][7]["tokens"] += " 77"

    block = _block(results, amd)

    assert "Qwen3-ASR works, " in block[0]
    assert any('book-7, token 16: "the harbor at 7" here, "the harbour at 7" on AMD' in line for line in block)
    assert any("the same text as on AMD in 39 of 40 clips" in line for line in block)


def test_cohere_is_compared_with_the_texts_its_maker_published_too(results, amd):
    amd["shipped"]["nano"][41]["text"] += " somewhere"
    fine = _block(results, amd)
    for fact in results["nano"]:
        if "makers" in fact:
            fact["text"] = fact["text"].replace("harbour", "arbor")
    broken = _block(results, amd)

    line = "  The maker's 28 clips in 14 languages: {} of the words aren't the ones the maker's own program writes, 0.2% on AMD"
    assert fine[0].startswith("Skryb's engines on a Tesla T4: Cohere works, Qwen3-ASR works, ") and line.format("0.0%") in fine
    assert line.format("6.7%") in broken
    assert "Cohere: nano, 6.7% of the words aren't the ones the maker's own program writes" in broken


def test_qwen_beside_cohere_is_told_with_its_time_and_memory_and_where_there_is_no_room_that_it_stayed_away(results, amd):
    block = _block(results, amd)

    assert ("  Qwen3-ASR read 4 of 4 clips again beside it, the first after 1.4 s with its load, the next after 0.4, 3120 MB more for that. "
            "3 MB left behind, and it writes as before after that") in block
    assert ("  no room for Qwen3-ASR beside it, so its own text stays, after 0.02 s. "
            "0 MB left behind, and it writes as before after that") in block


@pytest.mark.parametrize("after", [{"left_by_second": 2900, "same": True}, {"left_by_second": 0, "same": False}])
def test_a_second_model_that_keeps_its_memory_or_spoils_the_first_is_trouble_with_cohere(results, amd, after):
    results["second-reader"][-1] = after

    block = _block(results, amd)

    assert "Cohere works, with trouble (see below), Qwen3-ASR works, " in block[0]
    assert "Cohere: second-reader, a second model beside it leaves memory behind or changes what it writes" in block


def test_an_engine_that_writes_nonsense_does_not_work(results, amd):
    for fact in results["ultra"]:
        if "text" in fact:
            fact["text"] = "the the the the"

    block = _block(results, amd)

    assert "Qwen3-ASR works, Parakeet does NOT work, the speaker engine works." in block[0]
    assert any(line.startswith("Parakeet: ultra, ") and "of the words differ from AMD's" in line for line in block)


@pytest.mark.parametrize(("word", "engine", "share"), [
    ("red", "Qwen3-ASR works, ", "0.8%"), ("harbour", "Qwen3-ASR works, with trouble (see below), ", "6.7%"),
])
def test_reading_along_may_change_a_rare_word_but_not_many(results, amd, word, engine, share):
    results["qwen-habits"][0]["text"] = _LONG.replace(word, "other")

    block = _block(results, amd)

    assert engine in block[0]
    assert any(f"ends as if read at once in 0 of 1 ({share} of the words differ)" in line for line in block)


@pytest.mark.parametrize(("lines", "engine", "same"), [(1, "Qwen3-ASR works, ", 39), (20, "Qwen3-ASR works, with trouble (see below), ", 20)])
def test_lines_written_together_may_differ_in_a_rare_word_but_not_in_many(results, amd, lines, engine, same):
    for fact in [fact for fact in results["qwen-habits"] if "line" in fact][:lines]:
        fact["text"] = fact["text"].replace("harbour", "arbor")

    block = _block(results, amd)

    assert engine in block[0]
    assert any(f"the same text as one by one in {same} of 40, all of them after 3.1 s instead of 9.8, 727 MB more" in line for line in block)


def test_speakers_who_got_each_others_numbers_are_the_same_speakers(results, amd):
    results["speakers"][0]["labels"] = "-1x120 1x340 -1x80 0x655 1x90 2x1400"

    block = _block(results, amd)

    assert "the speaker engine works." in block[0]
    assert any(line.startswith("SPEAKERS: live: 100.0% of the labels as on AMD") for line in block)


def test_live_labels_may_differ_from_amds_a_little_more_than_its_two_builds_do(results, amd):
    amd["plain"]["speakers"] = [{**amd["shipped"]["speakers"][0], "labels": "-1x120 0x340 -1x80 1x655 0x190 2x1300"}]
    results["speakers"][0]["labels"] = "-1x120 0x340 -1x80 1x655 0x290 2x1200"

    block = _block(results, amd)

    assert "the speaker engine works." in block[0]
    assert any("live: 96.3% of the labels as on AMD, whose two builds agree on 96.3%" in line for line in block)


@pytest.mark.parametrize("labels", ["-1x2685", "0x2685", "0x500 1x500 2x500 3x500 4x685"])
def test_a_speaker_engine_that_hears_nobody_or_guesses_does_not_work(results, amd, labels):
    results["speakers"][1]["labels"] = labels

    block = _block(results, amd)

    assert "the speaker engine does NOT work." in block[0]
    assert any("speakers, finished, " in line and "of the labels differ from AMD's" in line for line in block)


def test_labels_of_nothing_are_alike_only_with_nothing():
    assert alike([], [0, 1]) == 0
    assert alike([-1, 3, 3], [-1, 5, 5]) == 1


def test_an_engine_that_refuses_the_card_does_not_work_and_says_why(results, amd):
    results["card"][2] = {"checked": "nd", "passed": False, "said": "GPU self-check failed: attention 64 off by 0.4"}
    results["speakers"] = [{"failed": meeting, "why": "GpuEngineError: The native diarizer failed to load"} for meeting in ("live", "finished")]
    results["together"] = []

    block = _block(results, amd)

    assert "the speaker engine does NOT work." in block[0]
    assert "the speaker engine: refuses this card. GPU self-check failed: attention 64 off by 0.4" in block
    assert "the speaker engine: speakers, live and 1 more: GpuEngineError: The native diarizer failed to load" in block


def test_trouble_beside_the_clips_is_told_apart_from_an_engine_that_does_not_work(results, amd):
    results["qwen-small"] = [{"failed": "alone, long-0", "why": "GpuEngineError: hipMalloc: out of memory"}]
    results["qwen-habits"][-1]["left_behind"] = 900

    block = _block(results, amd)

    assert "Qwen3-ASR works, with trouble (see below), " in block[0]
    assert "Qwen3-ASR: qwen-small, alone, long-0: GpuEngineError: hipMalloc: out of memory" in block
    assert "Qwen3-ASR: qwen-habits, ten loads leave 900 MB behind" in block


def test_without_a_text_of_amds_the_words_that_were_said_decide(results, amd):
    amd["shipped"]["jais"], results["jais"][0]["text"] = [], "somebody else spoke here entirely"
    said = {fact["clip"]: fact["text"] for fact in _reads("alone", "arabic")}

    fine = Report(_T4, results, amd, said, _ABOUT).lines()
    for fact in results["jais"]:
        fact["text"] = "ال" * 9
    broken = Report(_T4, results, amd, said, _ABOUT).lines()

    assert "Qwen3-ASR works, " in fine[0]
    assert any(line.startswith("JAIS-ASR: read 40 clips. There is no text of AMD's for it, but 2.5% of the words") for line in fine)
    assert "Qwen3-ASR does NOT work, " in broken[0]


def test_a_failed_download_leaves_an_engine_untried_and_not_broken(results, amd):
    for name in ("ultra", "phonon"):
        results[f"model {name}"] = [{"failed": f"model {name}", "why": "ConnectionError: huggingface.co said no"}]
        results[name] = [{"left_out": name, "why": "because its model isn't there"}]

    block = _block(results, amd)

    assert "Parakeet was NOT TRIED" in block[0]
    assert "ultra, because its model isn't there" in block[block.index("NOT CHECKED"):]


def test_a_compiler_that_cannot_be_fetched_leaves_every_engine_untried(results, amd, tmp_path, monkeypatch):
    fetched = {part: results[part] for part in results if part.startswith("model") or part == "clips"}
    prepared = {**fetched, "engines": [{"failed": "engines", "why": "it ended with code 1. HTTPError: HTTP Error 503"}]}
    run = check_nvidia.Run(tmp_path, tmp_path, tmp_path / "engines")
    monkeypatch.setattr(run, "part", lambda part, *_, **__: [])

    tried = check_nvidia.try_card(run, _T4 | {"total": 4096}, prepared)
    block = _block(prepared | tried, amd)

    assert block[0].endswith("Cohere was NOT TRIED, Qwen3-ASR was NOT TRIED, Parakeet was NOT TRIED, the speaker engine was NOT TRIED.")
    assert "engines, engines: it ended with code 1. HTTPError: HTTP Error 503" in block
    assert "phonon, because its engine wasn't built" in block
    assert "WHAT WENT WRONG" not in block


def test_an_engine_that_cannot_be_compiled_does_not_work_and_the_others_are_tried(results, amd, tmp_path, monkeypatch):
    results["engines"][1] = {"failed": "building npk_cuda.so", "why": "pk_kernels.hip(12): error: identifier \"HANDLE\" is undefined"}
    run = check_nvidia.Run(tmp_path, tmp_path, tmp_path / "engines")
    monkeypatch.setattr(run, "part", lambda part, *_, **__: results[part])

    prepared = {part: results[part] for part in results if part.startswith("model") or part in ("clips", "engines")}
    block = _block(prepared | check_nvidia.try_card(run, _T4 | {"total": 4096}, prepared), amd)

    assert "Qwen3-ASR works, Parakeet does NOT work, the speaker engine works." in block[0]
    assert 'Parakeet: engines, building npk_cuda.so: pk_kernels.hip(12): error: identifier "HANDLE" is undefined' in block


def test_a_meeting_that_cannot_be_fetched_leaves_the_speaker_engine_untried(results, amd, tmp_path, monkeypatch):
    results["clips"] = [fact for fact in results["clips"] if fact["clip"] != "meeting"]
    results["clips"].append({"failed": "_ami", "why": "HfHubHTTPError: 429 Client Error: Too Many Requests"})
    run = check_nvidia.Run(tmp_path, tmp_path, tmp_path / "engines")
    monkeypatch.setattr(run, "part", lambda part, *_, **__: results[part])

    prepared = {part: results[part] for part in results if part.startswith("model") or part in ("clips", "engines")}
    block = _block(prepared | check_nvidia.try_card(run, _T4 | {"total": 4096}, prepared), amd)

    assert "Qwen3-ASR works, Parakeet works, the speaker engine was NOT TRIED." in block[0]
    assert "clips, _ami: HfHubHTTPError: 429 Client Error: Too Many Requests" in block
    assert "speakers, because its recordings aren't there" in block


def test_nothing_runs_past_the_time_for_everything(results, tmp_path, monkeypatch):
    run, given = check_nvidia.Run(tmp_path, tmp_path, tmp_path / "engines"), {}
    monkeypatch.setattr(run, "seconds", lambda: check_nvidia.MINUTES * 60 - 100)
    monkeypatch.setattr(run, "part", lambda part, limit, **_: given.update({part: limit}) or [])

    tried = check_nvidia.try_card(run, _T4 | {"total": 4096}, {part: results[part] for part in ("engines", "clips")})

    assert given == {"card": 90, "cohere": 100, "nano": 100, "second-reader": 100, "qwen-no-copy": 100, "ultra": 100, "phonon": 100,
                     "speakers": 100, "cohere-small": 100, "qwen-4gb": 90, "together": 100}
    assert tried["qwen"] == [{"left_out": "qwen", "why": "because the time was nearly up"}]


def test_a_clip_that_came_out_different_from_the_one_on_amd_is_not_compared(results, amd):
    results["clips"][5]["sound"] = "0ther"
    results["qwen"][3]["tokens"] = "1 2 3"

    block = _block(results, amd)

    assert any("the same text as on AMD in 39 of 39 clips" in line for line in block)
    assert any(line.startswith("Clips that came out different") and "book-3" in line for line in block)


def test_the_block_stays_within_80_lines_when_thousands_of_things_fail_in_their_own_way(results, amd):
    results["ultra"] += [{"failed": f"alone, book-{at}", "why": f"GpuEngineError: error {at}\n  in line {at}"} for at in range(3000)]

    block = _block(results, amd)

    assert len(block) == BLOCK_LINES
    assert re.fullmatch(r"and \d+ more, in report\.txt", block[-1])
    assert all("\n" not in line for line in block)


def test_the_block_can_be_made_when_nothing_at_all_was_found(amd):
    block = _block({}, amd)

    assert block[0] == ("Skryb's engines on a Tesla T4: Cohere was NOT TRIED, Qwen3-ASR was NOT TRIED, Parakeet was NOT TRIED, "
                        "the speaker engine was NOT TRIED.")


@pytest.mark.parametrize("path", ["/home/zofia.k/skryb-check/models/", "C:\\Users\\Zofia\\AppData\\Local\\", f"{Path.home()}/x/"])
def test_no_folder_name_reaches_the_block(results, amd, path):
    results["ultra"].append({"failed": "ultra", "why": f"OSError: cannot open {path}parakeet.bin, and/or 3/4 of it"})

    [line] = [line for line in _block(results, amd) if "OSError" in line]

    assert line == "Parakeet: ultra, ultra: OSError: cannot open parakeet.bin, and/or 3/4 of it"


def test_a_computer_without_a_card_is_told_so_and_how_to_get_one(monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(sys, "argv", ["check_nvidia.py", "--work", str(tmp_path)])
    monkeypatch.setattr(check_nvidia, "find_card", lambda: None)

    assert check_nvidia.main() == 1

    said = capsys.readouterr().out
    assert said.startswith("There is no NVIDIA card in this computer")
    assert "Change runtime type" in said


def test_a_run_without_a_card_says_that_no_engine_was_tried_on_one(results, amd):
    for name in ("qasr", "npk", "nd"):
        results["card"] = [{"checked": name, "passed": False, "said": "hipSetDevice(0): no CUDA-capable device is detected"}]

    assert _block(results, amd, card=None)[0] == (
        "There is no NVIDIA card in this computer, so no engine was tried on one. "
        "Building the engines, starting them, fetching and packing all worked.")


def test_in_a_meeting_clips_are_read_until_every_speaker_has_a_label(tmp_path, monkeypatch):
    class Listener:
        def __init__(self, *_, finished: bool) -> None:
            self.speaker = int(finished)

        def push(self, sound: np.ndarray, last: bool) -> list[int]:
            return [self.speaker] * (len(sound) // 160)

        def dispose(self) -> None: ...

    bench, sound = check_nvidia.Bench(tmp_path, tmp_path, tmp_path, "together"), np.zeros(48000, np.float32)
    monkeypatch.setattr(bench, "clips", lambda language: [check_nvidia.Clip("book-3" if language == "en" else "meeting", sound, None, language)])
    monkeypatch.setattr(bench, "engine", lambda _: SimpleNamespace(load_model=lambda: None, dispose=lambda: None))
    monkeypatch.setattr(bench, "snapshot", lambda _: tmp_path)
    monkeypatch.setattr(check_nvidia, "NativeDiarizer", Listener)
    monkeypatch.setattr(check_nvidia, "used_memory", lambda: 0)
    monkeypatch.setattr(check_nvidia, "read", lambda *_: (["a", "word"], "a word", 0.1))

    check_nvidia.together(bench)

    facts = [json.loads(line) for line in (tmp_path / "together.jsonl").read_text(encoding="utf-8").splitlines()]
    assert {fact["meeting"]: fact["labels"] for fact in facts if "meeting" in fact} == {"live": "0x300", "finished": "1x300"}
    assert not any("failed" in fact for fact in facts)


def test_why_qwen_gave_up_beside_cohere_is_told_because_skryb_itself_only_keeps_coheres_text(tmp_path, monkeypatch):
    def broken() -> None:
        raise RuntimeError("cudaMalloc: out of memory")

    cohere = SimpleNamespace(second_reader=SecondReader(broken, lambda: True, patience=10), load_model=lambda: None, dispose=lambda: None)
    monkeypatch.setattr(check_nvidia, "_build_native_cohere_engine", lambda _: cohere)
    monkeypatch.setattr(check_nvidia, "read", lambda *_: (["a", "word"], "a word", 0.1))
    monkeypatch.setattr(check_nvidia, "used_memory", lambda: 0)
    monkeypatch.setattr(check_nvidia.time, "sleep", lambda _: None)
    monkeypatch.setenv("QASR_CUDA_DLL", "gone again after this test")
    bench = check_nvidia.Bench(tmp_path, tmp_path, tmp_path, "second-reader")
    monkeypatch.setattr(bench, "clips", lambda _: [check_nvidia.Clip("book-3", np.zeros(16000, np.float32), None, "en")])

    check_nvidia.second_reader(bench)

    failed, read, after = map(json.loads, (tmp_path / "second-reader.jsonl").read_text(encoding="utf-8").splitlines())
    assert failed == {"failed": "reading again", "why": "cudaMalloc: out of memory"}
    assert (read["second"], read["text"], after) == ("book-3", None, {"left_by_second": 0, "same": True})


@pytest.mark.parametrize(("chip", "code"), [
    ("sm_61", "sm_61"), ("sm_75", "sm_75"), ("sm_86", "sm_86"), ("sm_87", "sm_86"), ("sm_89", "sm_89"), ("sm_120", "sm_120"),
    ("sm_121", "sm_120"), ("sm_52", None), ("sm_70", None), ("sm_80", None), ("sm_90", None),
])
def test_a_card_gets_the_code_the_shipped_engines_have_for_it(chip, code):
    assert check_nvidia.code_for(chip) == code


def test_a_part_that_was_killed_in_the_middle_of_a_line_keeps_what_it_had_found(tmp_path):
    run = check_nvidia.Run(tmp_path, tmp_path, tmp_path / "engines")
    (tmp_path / "engines" / "qwen.jsonl").write_text('{"loaded": 1.4}\n{"run": "alone", "clip": "bo', encoding="utf-8")

    assert run.findings("qwen") == [{"loaded": 1.4}]


def test_labels_come_back_from_their_short_form():
    assert run_lengths(_labels(_LABELS)) == _LABELS
    assert len(_labels(_LABELS)) == 2685
    assert run_lengths([]) == ""


def test_the_linux_compiler_is_unpacked_without_its_outermost_folder_and_can_be_run(tmp_path):
    packed = io.BytesIO()
    with tarfile.open(fileobj=packed, mode="w:xz") as archive:
        for name, mode, link in (("bin/nvcc", 0o755, ""), ("lib/libx.so.1", 0o644, ""), ("lib/libx.so", 0o777, "libx.so.1")):
            member = tarfile.TarInfo(f"cuda_nvcc-linux-x86_64-12.9.86-archive/{name}")
            member.mode, member.size = mode, 0 if link else 4
            if link:
                member.type, member.linkname = tarfile.SYMTYPE, link
            archive.addfile(member, None if link else io.BytesIO(b"\x7fELF"))

    unpack(packed.getvalue(), tmp_path)

    assert (tmp_path / "lib" / "libx.so").read_bytes() == b"\x7fELF"
    assert sys.platform == "win32" or (tmp_path / "bin" / "nvcc").stat().st_mode & 0o100


def test_the_notebook_starts_the_script_of_one_fixed_commit():
    notebook = json.loads((ROOT / "scripts" / "check_nvidia.ipynb").read_text(encoding="utf-8"))
    code = "".join("".join(cell["source"]) + "\n" for cell in notebook["cells"] if cell["cell_type"] == "code")

    assert re.search(r"^git fetch .* https://github\.com/HuzPro/Skryb\.git [0-9a-f]{40}$", code, re.M)
    assert re.search(r"^!python3 -u /tmp/skryb/scripts/check_nvidia\.py$", code, re.M)
    assert notebook["metadata"]["accelerator"] == "GPU"
    assert not any(cell.get("outputs") for cell in notebook["cells"])


def test_the_stand_in_has_every_windows_call_the_card_engines_make():
    files = [path for folder in ("engine", "parakeet", "diar") for path in (ROOT / "native" / folder).glob("*.h*")]
    code = "\n".join(line.partition("//")[0] for path in files for line in path.read_text(encoding="utf-8").splitlines())
    called = set(re.findall(r"\b(?:[A-Z][a-z]+[A-Z]\w*(?=\()|CP_\w+)", code)) - set(re.findall(r"\b(?:struct|class) (\w+)", code))

    assert {"CreateFileW", "ReadFile", "VirtualAlloc", "QueryVideoMemoryInfo"} <= called
    assert called <= {word for path in check_nvidia.STAND_IN.glob("*.h") for word in re.findall(r"\w+", path.read_text(encoding="utf-8"))}


_PROBE = """
extern "C" __declspec(dllexport) int read_at(const char* path, long long at, char* to, int size) {
    wchar_t wide[MAX_PATH] = {};
    MultiByteToWideChar(CP_UTF8, 0, path, -1, wide, MAX_PATH);
    HANDLE file = CreateFileW(wide, GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
    if (file == INVALID_HANDLE_VALUE) return -1;
    OVERLAPPED where{};
    where.Offset = (DWORD)at;
    where.OffsetHigh = (DWORD)(at >> 32);
    DWORD got = 0;
    const BOOL ok = ReadFile(file, to, (DWORD)size, &got, &where);
    CloseHandle(file);
    return ok ? (int)got : -2;
}
extern "C" __declspec(dllexport) int knows_its_own_file() {
    HMODULE module = nullptr;
    wchar_t path[MAX_PATH] = {};
    WIN32_FILE_ATTRIBUTE_DATA about{};
    return GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, (LPCWSTR)&knows_its_own_file, &module) &&
           GetModuleFileNameW(module, path, MAX_PATH) && GetFileAttributesExW(path, GetFileExInfoStandard, &about) ? (int)about.nFileSizeLow : 0;
}
"""


@pytest.mark.skipif(sys.platform != "linux" or shutil.which("g++") is None, reason="the stand-in for windows.h is for Linux")
def test_the_stand_in_reads_past_4_gb_and_says_where_a_file_ends(tmp_path):
    (tmp_path / "probe.cpp").write_text(_PROBE)
    library = tmp_path / "probe.so"
    subprocess.run(["g++", "-std=c++20", "-shared", "-fPIC", "-include", "windows.h", f"-I{check_nvidia.STAND_IN}",
                    tmp_path / "probe.cpp", "-o", library], check=True)
    probe, got = ctypes.CDLL(str(library)), ctypes.create_string_buffer(8)
    with (tmp_path / "Zoë's pack.bin").open("wb") as file:
        file.seek(5 << 30)  # sparse, so it takes no room
        file.write(b"weights")

    def read(at: int) -> int:
        return probe.read_at(str(tmp_path / "Zoë's pack.bin").encode(), ctypes.c_longlong(at), got, 8)

    assert (read(5 << 30), got.raw[:7]) == (7, b"weights")
    assert read(6 << 30) == 0
    assert probe.read_at(b"/nowhere/pack.bin", ctypes.c_longlong(0), got, 8) == -1
    assert probe.knows_its_own_file() == library.stat().st_size
