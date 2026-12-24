"""Run Skryb's NVIDIA engines on a borrowed Linux computer's card and compare what they write with the AMD engines.

    python scripts/check_nvidia.py                         # on Google Colab or Kaggle, about half an hour
    python scripts/check_nvidia.py --without-card          # everything that needs no card: build, fetch, pack, start
    python scripts/check_nvidia.py --amd MODELS --work DIR # Windows with an AMD card and the ROCm SDK: writes
                                                           # scripts/nvidia/amd.json. What DIR already has isn't made
                                                           # again, so take a new one after a change to the engines

The engines are built here from the sources Skryb ships, with the same nvcc and options (native/cuda/build.py), for the card
that is there. scripts/nvidia/windows.h stands in for the few Windows calls they make. Each part runs in a process of its own,
so one that crashes or hangs costs only itself. At the end comes one block of text to copy, without anything private in it.

- card:         every engine's own comparison with the processor
- cohere, nano: Cohere Transcribe 2.0 in both sizes on every clip, alone and with a list of names, and on its maker's 28 clips
- cohere-habits: reading along, a cancelled run, the first clip after a rest, loading ten times
- second-reader: what Cohere is unsure of, read again by Qwen3-ASR beside it, and its memory given back
- qwen:         Qwen3-ASR on every clip, alone and with a list of names
- qwen-habits:  reading along, a cancelled run, several lines at once, the first clip after a rest, loading ten times
- qwen-no-copy: every clip without the 4-bit copy that guesses ahead
- ultra, phonon: Parakeet Ultra and Phonon, alone and with the decoder that listens for names
- speakers:     who is talking, live and for a finished recording
- qwen-small, qwen-small-habits: the first two again with as much memory as a 4 GB card has left
- qwen-4gb:     the longest clips with exactly 4 GB free
- cohere-small: the larger Cohere with that little memory, where Qwen3-ASR has no room beside it
- together:     Qwen3-ASR and the speaker engine at the same time, as in a meeting
- jais:         Jais-ASR on the Arabic clips, if the memory, the disk and the time allow it

The clips are public: LibriSpeech, FLEURS and part of the AMI meeting EN2002a, all CC BY 4.0. Cohere's maker has two clips of
FLEURS in each of its 14 languages beside the model, and what their own program writes for them.
"""

import argparse
import contextlib
import ctypes
import datetime
import hashlib
import importlib.util
import io
import itertools
import json
import logging
import os
import re
import shutil
import statistics
import subprocess
import sys
import tarfile
import threading
import time
import tomllib
import urllib.request
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from typing import NamedTuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.nvidia.report import Report, run_lengths  # noqa: E402
from skryb.meetings.diarization import NativeDiarizer  # noqa: E402
from skryb.meetings.models import DIARIZER  # noqa: E402
from skryb.people.hints import transcribe_with_terms  # noqa: E402
from skryb.people.terms import Term  # noqa: E402
from skryb.recording.audio_segment import AudioSegment  # noqa: E402
from skryb.transcription import cohere_pack  # noqa: E402
from skryb.transcription.cpu_pack_file import PACK_DIRECTORY_NAME, packed_once  # noqa: E402
from skryb.transcription.driver_hardware_detector import native_card  # noqa: E402
from skryb.transcription.engine_factory import _build_native_cohere_engine  # noqa: E402
from skryb.transcription.engine_registry import EngineSpec  # noqa: E402
from skryb.transcription.hf_model_manager import loadable_snapshot_dir  # noqa: E402
from skryb.transcription.model_info import ModelInfo, get_model_info  # noqa: E402
from skryb.transcription.native_cohere_adapter import NativeCohereAdapter  # noqa: E402
from skryb.transcription.native_engine_dll import NATIVE_GPU_ARCHS, open_native_engine  # noqa: E402
from skryb.transcription.native_jais_asr_adapter import NativeJaisAsrAdapter  # noqa: E402
from skryb.transcription.native_parakeet_adapter import NativeParakeetAdapter  # noqa: E402
from skryb.transcription.native_qwen3_asr_adapter import NativeQwen3AsrAdapter  # noqa: E402
from skryb.transcription.second_reader import SecondReader  # noqa: E402
from skryb.transcription.work_ahead import TextSoFar  # noqa: E402

STAND_IN = Path(__file__).with_name("nvidia")
AMD_RESULTS = STAND_IN / "amd.json"
RATE = 16000
GIB = 1 << 30
MINUTES = 36  # for everything; a part that no longer fits is left out, and the block says so
MODELS = {
    "cohere": ModelInfo("cohere-transcribe-2.0", 4300, "", "CohereLabs/cohere-transcribe-2.0", "e7a14c47621a0b2f905fe22e42f601ac0e218201"),
    "nano": ModelInfo("cohere-transcribe-2.0-nano", 900, "", "CohereLabs/cohere-transcribe-2.0-nano", "d99838e261282b5198596c33d7a106ca66230ff0"),
    "qwen": get_model_info("qwen3-asr-1.7b"), "ultra": get_model_info("parakeet-ultra"),
    "phonon": get_model_info("phonon-2.5-english"), "jais": get_model_info("jais-asr"), "speakers": DIARIZER,
}
LANGUAGES = {"cohere": ("en",), "nano": ("en",), "qwen": ("en", "ar"), "ultra": ("en",), "phonon": ("en",), "jais": ("ar",)}
LIBRARIES = {"cohere": "qasr", "nano": "qasr", "qwen": "qasr", "jais": "qasr", "ultra": "npk", "phonon": "npk", "speakers": "nd"}
# What a 4 GB card has left once Windows and the desktop have had theirs. With this little, Qwen3-ASR's engine leaves out
# the copy that guesses ahead. It still makes it with 4 GB free, where the longest clips then have little to spare.
SMALL_CARD = 3.2

_DATASETS = "https://huggingface.co/datasets/"
_LIBRISPEECH = (_DATASETS + "hf-internal-testing/librispeech_asr_dummy/resolve/5be91486e11a2d616f4ec5db8d3fd248585ac07a"
                "/clean/validation-00000-of-00001.parquet")
_FLEURS = _DATASETS + "google/fleurs/resolve/70bb2e84b976b7e960aa89f1c648e09c59f894dd/data/"
_AMI = "datasets/edinburghcstr/ami@46f28f2503e2ec48f8867a84eef356c70476beab/ihm/test-00000-of-00004.parquet"
# LibriSpeech clips of 2 to 29 seconds, most with a name in them, and the names.
_BOOK = (0, 1, 2, 3, 4, 5, 6, 7, 9, 11, 14, 15, 24, 29, 41, 50, 53, 71)
NAMES = ("Quilter", "Linnell", "Ruskin", "Kaliko", "Brion", "Irolg")
_LONG = (range(40, 51), (2, 3, 4, 7, 9, 11))  # joined to 74 and 94 seconds
_MEETING_PARTS = ((60, 75), (150, 180), (235, 280))  # in seconds; the engine never gets a longer piece than 45
TEN_SECONDS = "book-3"  # 9.9 of them
# The models a part can't do without, where it isn't the one it is named after, and the clips, where they aren't LibriSpeech's.
_MODELS_FOR = {"together": ("qwen", "speakers"), "second-reader": ("cohere", "qwen"), "cohere-small": ("cohere", "qwen")}
_CLIPS_FOR = {"card": set(), "speakers": {"meeting"}, "together": {"book", "meeting"}, "model jais": {"arabic"}, "jais": {"arabic"}}

_PACKAGES = {
    "nano_parakeet": "nano-parakeet==0.2.1", "fermion": "fermion-research==0.2.15", "huggingface_hub": "huggingface-hub",
    "pyarrow": "pyarrow", "sentencepiece": "sentencepiece", "soundfile": "soundfile", "tokenizers": "tokenizers>=0.23.1,<0.24",
    "zstandard": "zstandard",
}
_WITHOUT_WHAT_THEY_NEED = ("nano_parakeet", "fermion")  # that would be PyTorch, which Skryb's own engines never use

NO_CARD = """There is no NVIDIA card in this computer, so none of the engines could be tried.
On Google Colab: open the menu Runtime, then Change runtime type, choose T4 GPU and press Save. Then press Run all again.
If Colab has no card free right now, try again in a few hours or use Kaggle."""


class Clip(NamedTuple):
    name: str
    sound: np.ndarray
    said: str | None  # None where nobody wrote it down
    language: str


class Bench:
    """What one part works with: the clips, the models, the engines, and the file its findings go into line by line,
    so a crash loses none that came before it."""

    def __init__(self, work: Path, models: Path, engines: Path, part: str) -> None:
        self.work, self.models, self.engines, self.part = work, models, engines, part
        self.cuda = sys.platform != "win32"
        self._writing = threading.Lock()

    def library(self, name: str) -> Path:
        return self.engines / (f"{name}_cuda.so" if self.cuda else f"{name}.dll")

    def note(self, **facts: object) -> None:
        with self._writing, _findings_file(self.engines, self.part).open("a", encoding="utf-8") as file:
            file.write(json.dumps(facts, ensure_ascii=False) + "\n")

    def attempt(self, what: str, step: Callable, *given: object) -> object | None:
        """*step*, with its error noted instead of raised: the steps after it still run."""
        try:
            return step(*given)
        except Exception as error:
            self.note(failed=what, why=f"{type(error).__name__}: {error}")
            return None

    def clips(self, *languages: str) -> list[Clip]:
        about = json.loads((self.work / "clips.json").read_text(encoding="utf-8"))
        with np.load(self.work / "clips.npz") as sounds:
            return [Clip(name, sounds[name], *rest) for name, rest in about.items() if rest[1] in languages]

    def snapshot(self, name: str) -> Path:
        return loadable_snapshot_dir(self.models, MODELS[name].repo_id, MODELS[name].revision)

    def engine(self, name: str) -> NativeCohereAdapter | NativeQwen3AsrAdapter | NativeParakeetAdapter:
        library = self.library(LIBRARIES[name])
        if name in ("ultra", "phonon"):
            return NativeParakeetAdapter(self.models, MODELS[name].repo_id, library, cuda=self.cuda)
        adapter = {"cohere": NativeCohereAdapter, "nano": NativeCohereAdapter, "jais": NativeJaisAsrAdapter}.get(name, NativeQwen3AsrAdapter)
        return adapter(self.snapshot(name), dll_path=library, cuda=self.cuda)


def _findings_file(engines: Path, part: str) -> Path:
    return engines / f"{part}.jsonl"


# What happens before the card is needed


def install_packages(bench: Bench) -> None:
    """The ones that aren't here yet, into a folder of their own, so the computer's own stay as they are."""
    missing = [name for name in _PACKAGES if importlib.util.find_spec(name) is None]
    for more, names in (
        (["--no-deps"], [name for name in missing if name in _WITHOUT_WHAT_THEY_NEED]),
        ([], [name for name in missing if name not in _WITHOUT_WHAT_THEY_NEED]),
    ):
        if names:
            command = [sys.executable, "-m", "pip", "install", "-q", "--target", bench.work / "site", *more]
            subprocess.run([*command, *(_PACKAGES[name] for name in names)], check=True)


def build_engines(bench: Bench, chips: list[str]) -> None:
    """The shipped sources with the shipped options, for *chips* only."""
    from native.cuda.build import ENGINES

    subprocess.run([sys.executable, ROOT / "native" / "tdt" / "build.py"], check=True)
    compiler = _nvcc(bench.work / "toolkit", chips) if bench.cuda else _hipcc(chips, plain=bench.engines.name == "plain")
    started, builds = time.monotonic(), {}
    for folder, (dll, sources) in ENGINES.items():
        library = bench.library(dll.partition("_")[0])
        builds[library.name] = subprocess.Popen(
            [*compiler, "-o", library, *sources], cwd=ROOT / "native" / folder, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True)
    for library, build in builds.items():
        said = build.communicate()[0]
        if build.returncode:
            bench.note(failed=f"building {library}", why=said[-1500:])
        else:
            bench.note(built=library, seconds=round(time.monotonic() - started))


def _nvcc(toolkit: Path, chips: list[str]) -> list:
    from native.cuda.build import ARCHS, OPTIONS

    subprocess.run([sys.executable, ROOT / "native" / "cuda" / "fetch_toolkit.py", toolkit], check=True)
    codes = [arch for arch in ARCHS if arch.rpartition("=")[2] in chips]
    # NVIDIA's archives have their libraries in lib, and nvcc looks in lib64.
    linux = ["-include", "windows.h", f"-I{STAND_IN}", "-Xcompiler", "-fPIC", f"-L{toolkit / 'lib'}"]
    return [toolkit / "bin" / "nvcc", *OPTIONS, *codes, *linux]


def _hipcc(chips: list[str], plain: bool) -> list:
    """As in native/engine/build.sh. *plain* is the arithmetic of GTX and RTX 20 cards."""
    sdk = Path(importlib.util.find_spec("_rocm_sdk_core").origin).parent
    options = ["-O3", "-std=c++20", "-Wno-unused-result", "-shared", *(["-DMMA_SOFT_LAYOUT"] if plain else [])]
    return [sdk / "bin" / "hipcc.exe", f"--offload-arch={','.join(chips)}", *options]


def fetch_clips(bench: Bench) -> None:
    """The clips as the same samples on every computer (clips.npz), and what was said in them (clips.json)."""
    with ThreadPoolExecutor() as pool:  # all at once, so a source that keeps timing out holds up only itself
        fetched = pool.map(
            lambda source: bench.attempt(source.__name__, _patiently, source) or [], (_librispeech, _fleurs, _ami))
    clips = [clip for some in fetched for clip in some]
    np.savez(bench.work / "clips.npz", **{clip.name: clip.sound for clip in clips})
    about = {clip.name: (clip.said, clip.language) for clip in clips}
    (bench.work / "clips.json").write_text(json.dumps(about, ensure_ascii=False), encoding="utf-8")
    for clip in clips:
        bench.note(clip=clip.name, seconds=round(len(clip.sound) / RATE, 1), sound=_fingerprint(clip.sound))


def _patiently(fetch: Callable) -> object:
    """Colab's computers share their addresses, and now and then Hugging Face makes one of those wait."""
    for _ in range(2):
        try:
            return fetch()
        except Exception as error:
            print(error)
            time.sleep(20)
    return fetch()


def _fingerprint(sound: np.ndarray) -> str:
    return hashlib.sha256(sound.tobytes()).hexdigest()[:12]


def _librispeech() -> list[Clip]:
    """One speaker reading three stories: short clips, two long ones, two with noise added, and the noise alone."""
    from pyarrow import parquet

    rows = parquet.read_table(io.BytesIO(_download(_LIBRISPEECH))).to_pylist()
    book = [(_decode(row["audio"]["bytes"]), row["text"].replace("MISTER", "MR")) for row in rows]
    noise = np.random.RandomState(0).standard_normal(12 * RATE).astype(np.float32)
    clips = [Clip(f"book-{at}", *book[at], "en") for at in _BOOK]
    for at, joined in enumerate(_LONG):
        clips.append(Clip(f"long-{at}", np.concatenate([book[i][0] for i in joined]), " ".join(book[i][1] for i in joined), "en"))
    for at in (5, 17):
        clips.append(Clip(f"noisy-{at}", book[at][0] + 0.02 * noise[:len(book[at][0])], book[at][1], "en"))
    return [*clips, Clip("noise-0", 0.01 * noise[:5 * RATE], "", "en"), Clip("noise-1", 0.0005 * noise, "", "en")]


def _fleurs() -> list[Clip]:
    """Sentences read by many people. Half of the English ones are very quiet."""
    clips = []
    for name, folder, language, count in (("web", "en_us", "en", 8), ("arabic", "ar_eg", "ar", 5)):
        lines = _download(f"{_FLEURS}{folder}/dev.tsv").decode("utf-8").splitlines()
        said = {file: text for _, file, text, *_ in (line.split("\t") for line in lines)}
        # The archive holds hundreds, so it is read only as far as needed.
        with urllib.request.urlopen(f"{_FLEURS}{folder}/audio/dev.tar.gz", timeout=60) as source, \
                tarfile.open(fileobj=source, mode="r|gz") as archive:
            for at, member in enumerate(itertools.islice((member for member in archive if member.isfile()), count)):
                sound = _decode(archive.extractfile(member).read())
                clips.append(Clip(f"{name}-{at}", sound, said[Path(member.name).name], language))
    return clips


def _ami() -> list[Clip]:
    """A hundred things four people said in one meeting, in their order, with at most a second of silence in between."""
    from huggingface_hub import HfFileSystem
    from pyarrow import parquet

    with HfFileSystem(token=False).open(_AMI) as file:
        rows = sorted(parquet.ParquetFile(file).read_row_group(0).to_pylist(), key=lambda row: row["begin_time"])
    parts, before = [], rows[0]["begin_time"]
    for row in rows:
        silence = min(max(row["begin_time"] - before, 0), 1)
        parts += [np.zeros(int(silence * RATE), np.float32), _decode(row["audio"]["bytes"])]
        before = row["end_time"]
    sound = np.concatenate(parts)
    return [Clip("meeting", sound, None, "meeting"), *(
        Clip(f"meeting-{at}", sound[start * RATE:end * RATE], None, "en") for at, (start, end) in enumerate(_MEETING_PARTS))]


def _decode(file: bytes) -> np.ndarray:
    import soundfile

    return soundfile.read(io.BytesIO(file), dtype="float32")[0]


def _download(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=60) as response:
        return response.read()


def makers_clips(snapshot: Path) -> list[Clip]:
    """Cohere's, which come with the model: two in each of its languages, and what the maker's own program writes for them."""
    tests = snapshot / "tests"
    samples = json.loads((tests / "samples.json").read_text(encoding="utf-8"))["samples"]
    return [Clip(f"maker-{at}-{sample['language']}", _decode((tests / sample["audio"]).read_bytes()),
                 sample["outputs"]["verbatim"]["transcript"].strip(), sample["language"]) for at, sample in enumerate(samples)]


def fetch_model(bench: Bench, name: str) -> None:
    """The model from its maker's page at the commit Skryb pins, in the folders Skryb looks in, and packed for the engine."""
    from huggingface_hub import snapshot_download

    model, started = MODELS[name], time.monotonic()
    snapshot = Path(_patiently(
        lambda: snapshot_download(model.repo_id, revision=model.revision, cache_dir=bench.models, token=False)))
    pinned = snapshot.parents[1] / "refs" / "main"
    pinned.parent.mkdir(exist_ok=True)
    pinned.write_text(model.revision)
    fetched = time.monotonic()
    pack = _pack(bench, name)
    bench.note(model=name, fetch_seconds=round(fetched - started), pack_seconds=round(time.monotonic() - fetched),
               pack=pack and _file_fingerprint(pack))


def _pack(bench: Bench, name: str) -> Path | None:
    """The engine's file for the model, made if it isn't there. The speaker engine reads the download as it is."""
    if name == "speakers":
        return None
    if name in ("cohere", "nano"):
        snapshot = bench.snapshot(name)
        return packed_once(snapshot / PACK_DIRECTORY_NAME / "cohere.bin", partial(cohere_pack.pack, snapshot, bits=8))
    engine = bench.engine(name)
    if isinstance(engine, NativeParakeetAdapter):
        return engine._packed_model()
    packed = engine._packed_path()
    if engine._needs_pack(packed):
        engine._pack_snapshot(packed)
    return packed


def _file_fingerprint(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()[:16]


# What runs on the card


def self_check(bench: Bench) -> None:
    """What Skryb does before it trusts a card: each engine compares its answers with the processor's, and only then says
    that this model isn't there."""
    one_tensor = (ctypes.c_char_p * 1)(b"none"), (ctypes.c_uint64 * 1)(0), 1, 1
    for name, load, model in (("qasr", "qasr_load", ()), ("npk", "npk_load", ()), ("nd", "nd_load", one_tensor)):
        if bench.library(name).exists():
            bench.attempt(name, _check_one, bench, name, load, model)


def _check_one(bench: Bench, name: str, load: str, model: tuple) -> None:
    started, why = time.monotonic(), ctypes.create_string_buffer(1024)
    open_native_engine(bench.library(name))[load](b"no model", *model, why, len(why))
    said = why.value.decode(errors="replace")
    bench.note(checked=name, passed=said.startswith("cannot open"), said=said, seconds=round(time.monotonic() - started, 1))


def read(engine: object, clip: Clip, names: Iterable[str] = (), so_far: TextSoFar | None = None) -> tuple[list, str, float]:
    """What *engine* wrote, as tokens (words for Parakeet, which gives no tokens) and as text, and the seconds it took.
    It goes the way of a dictation in Skryb."""
    so_far = None if isinstance(engine, NativeParakeetAdapter) else so_far or TextSoFar()
    started = time.perf_counter()
    text = transcribe_with_terms(
        engine, AudioSegment(clip.sound, RATE), [Term(name) for name in names], clip.language, so_far).text
    seconds = time.perf_counter() - started
    tokens = text.split() if so_far is None else [token for at in sorted(so_far.guesses) for token in so_far.guesses[at]]
    return tokens, text, round(seconds, 3)


def read_clips(bench: Bench, engine: object, clips: list[Clip], run: str, names: Iterable[str] = ()) -> None:
    for clip in clips:
        got = bench.attempt(f"{run}, {clip.name}", read, engine, clip, names)
        if got is not None:
            tokens = {} if isinstance(engine, NativeParakeetAdapter) else {"tokens": " ".join(map(str, got[0]))}
            makers = {"makers": clip.said} if clip.name.startswith("maker") else {}
            bench.note(run=run, clip=clip.name, **tokens, text=got[1], **makers, seconds=got[2])


def speech(
    bench: Bench, name: str, free: float | None = None, names: Iterable[str] = NAMES, longest: int | None = None,
) -> None:
    """One model on every clip in its languages, or on so many of the *longest*, and once more with the *names* where they
    may be in it. *free* leaves only so many GB of the card."""
    if free is not None:
        leave_free(int(free * GIB))
    engine, before, clips = bench.engine(name), used_memory(), bench.clips(*LANGUAGES[name])
    if name in ("cohere", "nano"):
        clips += makers_clips(bench.snapshot(name))
    if longest:
        clips = sorted(clips, key=lambda clip: len(clip.sound))[-longest:]
    engine.load_model()
    bench.note(loaded=round(engine.load_seconds, 2), memory=used_memory() - before)
    bench.attempt("the first clip", read, engine, clips[0])  # it also records the steps that the later ones repeat
    read_clips(bench, engine, clips, "alone")
    if names:
        read_clips(bench, engine, [clip for clip in clips if clip.name.startswith(("book", "noisy"))], "names", names)
    stats = {} if isinstance(engine, NativeCohereAdapter) else engine._stats()
    bench.note(guesses=stats.get("accepted", 0) > 0, memory_most=used_memory() - before)
    engine.dispose()


def habits(bench: Bench, name: str, free: float | None = None) -> None:
    """What else happens to a model in a day of dictation."""
    if free is not None:
        leave_free(int(free * GIB))
    engine, clips = bench.engine(name), {clip.name: clip for clip in bench.clips("en")}
    engine.load_model()
    bench.attempt("reading along", read_along, bench, engine, clips["book-4"], int(1.5 * RATE))
    bench.attempt("reading along", read_along, bench, engine, clips["long-0"], 5 * RATE)
    bench.attempt("a cancelled run", cancel, bench, engine, clips["book-4"])
    if name == "qwen":
        bench.attempt("several lines at once", several, bench, engine, [clips[f"book-{at}"] for at in _BOOK])
    bench.attempt("a rest", rest, bench, engine, clips[TEN_SECONDS])
    bench.attempt("loading ten times", load_again, bench, engine, clips[TEN_SECONDS])
    engine.dispose()


def read_along(bench: Bench, engine: object, clip: Clip, step: int) -> None:
    """The clip's beginning, longer each time, as while somebody talks. The end must read as if it had come at once."""
    so_far = TextSoFar()
    for end in range(step, len(clip.sound), step):
        read(engine, clip._replace(sound=clip.sound[:end]), so_far=so_far)
    # The texts, because a piece that was read to its end keeps its text but not its tokens.
    _, along, last = read(engine, clip, so_far=so_far)
    _, fresh, seconds = read(engine, clip)
    bench.note(along=clip.name, text=along, at_once=fresh, seconds=last, fresh_seconds=seconds)


def cancel(bench: Bench, engine: object, clip: Clip) -> None:
    usual, _, seconds = read(engine, clip)
    so_far, pressed = TextSoFar(), []

    def press() -> None:
        so_far.drop.value = 1
        pressed.append(time.perf_counter())

    key = threading.Timer(seconds / 2, press)
    key.start()
    read(engine, clip, so_far=so_far)
    ended = time.perf_counter()
    key.join()
    bench.note(cancelled=round(ended - pressed[0], 3), same=read(engine, clip)[0] == usual)


def several(bench: Bench, engine: NativeQwen3AsrAdapter, clips: list[Clip]) -> None:
    """The clips as the lines of a file, whose next ones the engine knows. Each must read as it does alone."""
    lines = [(AudioSegment(clip.sound, RATE), None, clip.language) for clip in clips]

    def written(ahead: int) -> tuple[list[str], float]:
        texts, started = [], time.perf_counter()
        for at, line in enumerate(lines):
            engine.expect(lines[at:at + 1 + ahead])
            texts.append(engine.transcribe_prompted(*line).text)
        return texts, round(time.perf_counter() - started, 2)

    alone, usual = written(0)
    before = used_memory()
    together, seconds = written(engine.lines_ahead)
    bench.note(several=seconds, one_by_one=usual, memory=used_memory() - before)
    engine.expect(())
    for clip, text, same in zip(clips, together, alone, strict=True):
        bench.note(line=clip.name, text=text, alone=same)


def rest(bench: Bench, engine: object, clip: Clip) -> None:
    usual = statistics.median(read(engine, clip)[2] for _ in range(5))
    time.sleep(90 if bench.cuda else 1)
    bench.note(rested=read(engine, clip)[2], usual=usual)


def load_again(bench: Bench, engine: object, clip: Clip) -> None:
    left, seconds = [], []
    for _ in range(10):
        engine.dispose()
        left.append(used_memory())
        engine.load_model()
        seconds.append(engine.load_seconds)
        read(engine, clip)
    bench.note(left_behind=left[-1] - left[0], load_seconds=round(statistics.median(seconds), 2))


def second_reader(bench: Bench) -> None:
    """Clips read again by Qwen3-ASR beside Cohere on the same card, as Skryb does where Cohere is unsure of what it wrote."""
    os.environ["QASR_CUDA_DLL"] = str(bench.library("qasr"))
    cohere, clips = MODELS["cohere"], bench.clips("en")[:4]
    engine = _build_native_cohere_engine(EngineSpec(
        cohere.name, cohere.repo_id, "auto", "en", 1, bench.models, cohere.revision, hardware_kind="nvidia_cuda"))
    engine.load_model()
    engine.second_reader._patience = 60  # to see how long it takes, not whether that is soon enough
    gave_up = logging.Handler()  # there Skryb keeps Cohere's text, and only its log says why
    gave_up.emit = lambda record: bench.note(failed="reading again", why=str(record.exc_info[1]) if record.exc_info else record.getMessage())
    logging.getLogger(SecondReader.__module__).addHandler(gave_up)
    usual, before = [read(engine, clip)[0] for clip in clips], used_memory()
    for clip in clips:
        started = time.perf_counter()
        found = engine.second_reader.read(
            partial(transcribe_with_terms, audio=AudioSegment(clip.sound, RATE), terms=[], language=clip.language))
        bench.note(second=clip.name, text=found and found.text, seconds=round(time.perf_counter() - started, 2), memory=used_memory() - before)
    time.sleep(engine.second_reader._kept + 3)
    bench.note(left_by_second=used_memory() - before, same=[read(engine, clip)[0] for clip in clips] == usual)
    engine.dispose()


def speakers(bench: Bench) -> None:
    [clip] = bench.clips("meeting")
    for meeting in ("live", "finished"):
        bench.attempt(meeting, label, bench, meeting, clip.sound)


def label(bench: Bench, meeting: str, sound: np.ndarray) -> None:
    """Who talks when, handed over 0.7 seconds at a time as a meeting is; a finished one is read in steps of 27 seconds."""
    before = used_memory()
    engine = NativeDiarizer(bench.snapshot("speakers"), bench.library("nd"), finished=meeting == "finished")
    labels, steps, size = [], [], int(0.7 * RATE)
    for start in range(0, len(sound), size):
        started = time.perf_counter()
        labels += engine.push(sound[start:start + size], last=start + size >= len(sound))
        steps.append(time.perf_counter() - started)
    bench.note(meeting=meeting, labels=run_lengths(labels), seconds=round(sum(steps), 2), slowest=round(max(steps), 3),
               sound_seconds=round(len(sound) / RATE), memory=used_memory() - before)
    engine.dispose()


def together(bench: Bench) -> None:
    """A meeting: the speaker engine follows one while Qwen3-ASR reads clips on the same card."""
    engine, clips = bench.engine("qwen"), itertools.cycle(bench.clips("en"))
    engine.load_model()
    follower = threading.Thread(target=speakers, args=(bench,))
    follower.start()
    while follower.is_alive():
        read_clips(bench, engine, [next(clips)], "alone")
    engine.dispose()


def cohere_on_a_small_card(bench: Bench) -> None:
    speech(bench, "cohere", free=SMALL_CARD, names=())
    second_reader(bench)


def leave_free(room: int) -> None:
    """Take the card's memory until *room* bytes are left. It comes back when this process ends."""
    cuda, context, block = ctypes.CDLL("libcuda.so.1"), ctypes.c_void_p(), ctypes.c_uint64()
    free, total = ctypes.c_size_t(), ctypes.c_size_t()

    def ok(status: int) -> None:
        if status:
            raise RuntimeError(f"the driver wouldn't hand out memory to hold back (error {status})")

    ok(cuda.cuInit(0))
    ok(cuda.cuDevicePrimaryCtxRetain(ctypes.byref(context), 0))
    ok(cuda.cuCtxSetCurrent(context))
    ok(cuda.cuMemGetInfo_v2(ctypes.byref(free), ctypes.byref(total)))
    while free.value > room:
        ok(cuda.cuMemAlloc_v2(ctypes.byref(block), ctypes.c_size_t(min(free.value - room, GIB))))
        ok(cuda.cuMemGetInfo_v2(ctypes.byref(free), ctypes.byref(total)))


def used_memory() -> int:
    """MB of the first card's memory in use, by every program on it; 0 where nvidia-smi isn't."""
    said = _ask_card("memory.used")
    return int(said[0]) if said else 0


def _ask_card(what: str) -> list[str] | None:
    command = ["nvidia-smi", "-i", "0", f"--query-gpu={what}", "--format=csv,noheader,nounits"]
    try:
        said = subprocess.run(command, capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return None if said.returncode or not said.stdout.strip() else [field.strip() for field in said.stdout.split(",")]


def find_card() -> dict | None:
    said = _ask_card("name,compute_cap,driver_version,memory.total,memory.free")
    if said is None:
        return None
    name, chip, driver, total, free = said
    version = ctypes.c_int()
    try:
        ctypes.CDLL("libcuda.so.1").cuDriverGetVersion(ctypes.byref(version))
    except OSError:
        return None
    return {"name": name, "chip": f"sm_{chip.replace('.', '')}", "driver": driver, "total": int(total), "free": int(free),
            "cuda": f"{version.value // 1000}.{version.value % 1000 // 10}"}


def code_for(chip: str) -> str | None:
    """The part of the shipped DLLs that a card with *chip* runs; None where Skryb leaves the card alone."""
    from native.cuda.build import ARCHS

    built = [arch.rpartition("=")[2] for arch in ARCHS]
    return max((code for code in built if code[:-1] == chip[:-1] and code <= chip and chip in NATIVE_GPU_ARCHS), default=None)


# The run as a whole

PARTS: dict[str, Callable[[Bench], None]] = {
    "packages": install_packages,
    "clips": fetch_clips,
    **{f"model {name}": (lambda bench, name=name: fetch_model(bench, name)) for name in MODELS},
    "card": self_check,
    "cohere": lambda bench: speech(bench, "cohere"),
    "nano": lambda bench: speech(bench, "nano"),
    "cohere-habits": lambda bench: habits(bench, "cohere"),
    "second-reader": second_reader,
    "qwen": lambda bench: speech(bench, "qwen"),
    "qwen-habits": lambda bench: habits(bench, "qwen"),
    "qwen-no-copy": lambda bench: speech(bench, "qwen", names=()),
    "ultra": lambda bench: speech(bench, "ultra"),
    "phonon": lambda bench: speech(bench, "phonon"),
    "speakers": speakers,
    "qwen-small": lambda bench: speech(bench, "qwen", free=SMALL_CARD),
    "qwen-small-habits": lambda bench: habits(bench, "qwen", free=SMALL_CARD),
    "qwen-4gb": lambda bench: speech(bench, "qwen", free=4, names=(), longest=4),
    "cohere-small": cohere_on_a_small_card,
    "together": together,
    "jais": lambda bench: speech(bench, "jais", names=()),
}
# In this order, each for so many seconds at most or for what is left, and only while half of them are left.
ON_THE_CARD = {
    "card": 90, "cohere": 180, "nano": 120, "cohere-habits": 240, "second-reader": 120, "qwen": 240, "qwen-habits": 240,
    "qwen-no-copy": 180, "ultra": 120, "phonon": 120, "speakers": 120, "cohere-small": 180, "qwen-small": 240, "qwen-small-habits": 240,
    "qwen-4gb": 90, "together": 120, "model jais": 420, "jais": 90,
}


class Run:
    """The parent of every part: it starts them, keeps to the time and says what is going on."""

    def __init__(self, work: Path, models: Path, engines: Path) -> None:
        self.work, self.models, self.engines = work, models, engines
        self._started = time.monotonic()
        engines.mkdir(parents=True, exist_ok=True)
        (work / "local").mkdir(exist_ok=True)

    def seconds(self) -> float:
        return time.monotonic() - self._started

    def say(self, what: str) -> None:
        print(f"{int(self.seconds()) // 60:2}:{int(self.seconds()) % 60:02}  {what}", flush=True)

    def part(self, name: str, limit: float = 900, *more: str, **environment: str) -> list[dict]:
        """*name* in a process of its own, and what it found; a crash or a hang is one of the findings."""
        _findings_file(self.engines, name).unlink(missing_ok=True)
        command = [sys.executable, "-u", __file__, "--work", self.work, "--models", self.models, "--engines", self.engines,
                   "--part", name, *more]
        # The engines note a passed comparison with the processor under LOCALAPPDATA, as on Windows. The next two are what
        # Skryb starts itself with (skryb/__main__.py).
        environment = {
            **os.environ, "LOCALAPPDATA": str(self.work / "local"), "PYTHONPATH": str(self.work / "site"),
            "OPENBLAS_NUM_THREADS": "1", "GPU_RESOURCE_CACHE_SIZE": "0",
            "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": "0", "HF_HUB_DISABLE_PROGRESS_BARS": "1", **environment,
        }
        log = self.engines / f"{name}.log"
        with log.open("w", encoding="utf-8") as said:
            try:
                code = subprocess.run(command, env=environment, stdout=said, stderr=said, timeout=limit).returncode
                why = f"it ended with code {code}"
            except subprocess.TimeoutExpired:
                code, why = 1, f"it was still running after {limit:.0f} seconds"
        if code:
            last = log.read_text(encoding="utf-8", errors="replace").strip().splitlines()[-1:]
            Bench(self.work, self.models, self.engines, name).note(failed=name, why=". ".join([why, *last]))
        self.say(f"{name}: {'failed' if code else 'done'}")
        return self.findings(name)

    def findings(self, name: str) -> list[dict]:
        path, found = _findings_file(self.engines, name), []
        for line in path.read_text(encoding="utf-8").splitlines() if path.exists() else []:
            with contextlib.suppress(json.JSONDecodeError):  # a part that was killed can leave half a line
                found.append(json.loads(line))
        return found


def main() -> int:
    args = _arguments()
    args.work = args.work.resolve()  # the compilers start in other folders
    if args.part:
        bench = Bench(args.work, args.models, args.engines, args.part)
        build_engines(bench, args.chips) if args.part == "engines" else PARTS[args.part](bench)
        return 0
    args.work.mkdir(parents=True, exist_ok=True)
    if args.amd:
        return write_amd_results(args.work, args.amd)
    card = find_card()
    code = code_for(card["chip"]) if card else "sm_75"
    if card is None and not args.without_card:
        print(NO_CARD)
        return 1
    if code is None:
        print(f"This computer's card is a {card['name']} ({card['chip']}). Skryb has no code for it, so nothing was tried.")
        return 1
    if shutil.disk_usage(args.work).free < 22 * GIB:
        print(f"{args.work} needs 22 GB of free space and has {shutil.disk_usage(args.work).free / GIB:.0f}, so nothing was tried.")
        return 1
    run = Run(args.work, args.work / "models", args.work / "engines")
    results = prepare(run, args.chips or [code])
    results |= try_card(run, card, results) if card else {"card": run.part("card")}
    amd = json.loads(AMD_RESULTS.read_text(encoding="utf-8"))
    report = Report(card, results, amd, _said(args.work), _about(run))
    block = "\n".join(report.lines())
    (args.work / "report.txt").write_text(block + "\n", encoding="utf-8")
    print(f"\n{'=' * 100}\n{block}\n{'=' * 100}")
    return int(report.anything_wrong())


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--work", type=Path, default=Path("/tmp/skryb-check"), help="where everything goes, about 21 GB")
    parser.add_argument("--without-card", action="store_true", help="do what needs no card, then say that there is none")
    parser.add_argument("--chips", type=lambda text: text.split(","), help="build for these, such as sm_75,sm_86")
    parser.add_argument("--amd", type=Path, metavar="MODELS", help="write amd.json from the models in this folder")
    for inner in ("--models", "--engines"):
        parser.add_argument(inner, type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--part", help=argparse.SUPPRESS)
    return parser.parse_args()


def prepare(run: Run, chips: list[str]) -> dict[str, list[dict]]:
    """The packages, the engines, the clips and the models: all that doesn't need the card yet."""
    run.say(f"Fetching the compiler, the clips and six models, and building the engines for {', '.join(chips)}")
    packages = run.part("packages")
    with ThreadPoolExecutor() as pool:
        engines = pool.submit(run.part, "engines", 900, "--chips", ",".join(chips))
        clips = pool.submit(run.part, "clips")
        # One after the other, because packing one takes up to 5 GB of memory.
        names = [name for name in MODELS if name != "jais"]
        models = pool.submit(lambda: {f"model {name}": run.part(f"model {name}") for name in names})
        return {"packages": packages, "engines": engines.result(), "clips": clips.result(), **models.result()}


def try_card(run: Run, card: dict, results: dict[str, list[dict]]) -> dict[str, list[dict]]:
    tried: dict[str, list[dict]] = {}
    for part, limit in ON_THE_CARD.items():
        why = _why_not(run, card, part, limit, {**results, **tried})
        if why is None:
            limit = min(limit, MINUTES * 60 - run.seconds())
            tried[part] = run.part(part, limit, **({"QASR_DRAFT": "0"} if part == "qwen-no-copy" else {}))
        else:
            tried[part] = [{"left_out": part, "why": why}]
            run.say(f"{part}: left out, {why}")
    return tried


def _why_not(run: Run, card: dict, part: str, limit: float, results: dict[str, list[dict]]) -> str | None:
    if run.seconds() + limit / 2 > MINUTES * 60:
        return "because the time was nearly up"
    if "jais" in part and _too_small_for_jais(run.work, card):
        return "because this computer has too little room for it"
    models = _MODELS_FOR.get(part, (part.partition("-")[0],))
    if any({"failed", "left_out"} & fact.keys() for model in models for fact in results.get(f"model {model}", [])):
        return "because its model isn't there"
    built = {Path(fact["built"]).stem.partition("_")[0] for fact in results["engines"] if "built" in fact}
    if not {LIBRARIES[model] for model in models if model in LIBRARIES} <= built:
        return "because its engine wasn't built"
    clips = {fact["clip"].partition("-")[0] for fact in results["clips"] if "clip" in fact}
    if not _CLIPS_FOR.get(part, {"book", "long"}) <= clips:
        return "because its recordings aren't there"
    return None


def _too_small_for_jais(work: Path, card: dict) -> bool:
    """It is an 11.5 GB download, and its 4.2 GB file is put together in memory."""
    if card["total"] < 6000 or shutil.disk_usage(work).free < 18 * GIB:
        return True
    return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") < 10 * GIB


def write_amd_results(work: Path, models: Path) -> int:
    """What the NVIDIA engines are compared with: the same clips through the AMD engines, as they ship and with the plain
    arithmetic of GTX and RTX 20 cards. The second keeps only what it writes differently. The copy that guesses ahead is
    left out: it takes 1.3 GB, and changes no more than rounding does."""
    card, runs = native_card("driver"), {build: Run(work, models, work / build) for build in ("shipped", "plain")}
    if not (work / "clips.json").exists():
        runs["shipped"].part("packages")
        runs["shipped"].part("clips")
    builds = {}
    for build, run in runs.items():
        found = {part: run.findings(part) or run.part(part, 900, "--chips", card.gfx_arch, QASR_DRAFT="0")
                 for part in ("engines", *LANGUAGES, "speakers")}
        if failed := [fact for facts in found.values() for fact in facts if "failed" in fact]:
            print(f"The {build} engines failed, so nothing was written: {failed}")
            return 1
        del found["engines"]
        builds[build] = {part: [fact for fact in facts if fact.keys() & {"run", "meeting"}] for part, facts in found.items()}
    written = {_what_was_read(part, fact) for part, facts in builds["shipped"].items() for fact in facts}
    builds["plain"] = {part: [fact for fact in facts if _what_was_read(part, fact) not in written]
                       for part, facts in builds["plain"].items()}
    bench = Bench(work, models, work / "shipped", "packs")
    AMD_RESULTS.write_text(_one_fact_a_line({
        "card": card.device_name, "sources": _engine_sources(),
        "clips": {clip.name: _fingerprint(clip.sound) for clip in bench.clips("en", "ar", "meeting")},
        "packs": {name: _file_fingerprint(_pack(bench, name)) for name in LANGUAGES}, **builds,
    }), encoding="utf-8", newline="\n")
    print(f"wrote {AMD_RESULTS}")
    return 0


def _what_was_read(part: str, fact: dict) -> tuple:
    return part, *(fact.get(key) for key in ("run", "clip", "tokens", "text", "meeting", "labels"))


def _one_fact_a_line(results: dict) -> str:
    text = json.dumps(results, ensure_ascii=False, indent=1)
    return re.sub(r"\{\n\s+(\"(?:run|meeting)\".*?)\n\s+\}", lambda fact: "{" + re.sub(r"\n\s+", " ", fact[1]) + "}", text, flags=re.S) + "\n"


def _engine_sources() -> str:
    """One name for the engines' sources as they are committed: the same name means the same code."""
    folders = [f"HEAD:native/{name}" for name in ("engine", "parakeet", "diar", "tdt")]
    said = subprocess.run(["git", "rev-parse", *folders], cwd=ROOT, capture_output=True, text=True)
    return hashlib.sha256(said.stdout.encode()).hexdigest()[:12] if said.returncode == 0 else "unknown"


def _about(run: Run) -> dict[str, str]:
    """What was tried and on what, for the top of the block."""
    commit = subprocess.run(["git", "rev-parse", "--short=12", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    version = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
    return {
        "sources": _engine_sources(),
        "run": f"Skryb {version}, commit {commit or 'unknown'}, {datetime.date.today():%d %B %Y}, took {run.seconds() / 60:.0f} minutes, "
               f"Python {sys.version.split()[0]}, {os.cpu_count()} processor cores",
    }


def _said(work: Path) -> dict[str, str]:
    """What was said in each clip where somebody wrote it down."""
    path = work / "clips.json"
    about = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    return {name: said for name, (said, _) in about.items() if said}


if __name__ == "__main__":
    sys.exit(main())
