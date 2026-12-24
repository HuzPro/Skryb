"""Files of the processor engines with something wrong in them: found out and packed again, never the end of Skryb.

Each engine gets a model of zeros that is as small as it runs, with one byte of its file changed at a time. It opens them in
a process of its own, because what goes wrong there ends the process.
"""

import multiprocessing
import zlib
from collections.abc import Callable, Iterator
from functools import partial
from pathlib import Path

import numpy as np
import pytest

from skryb.core.exceptions import TranscriptionError
from skryb.meetings.cpu_diarizer import _Engine
from skryb.transcription import cpu_pack_file, native_engine_dll
from skryb.transcription.cohere_adapter import CohereEngine
from skryb.transcription.cpu_cohere_adapter import open_engine
from skryb.transcription.cpu_pack_file import PackWriter, load_packed, packed_once
from skryb.transcription.cpu_parakeet_adapter import CpuParakeetAdapter, _Encoder
from skryb.transcription.cpu_qwen3_asr_adapter import _NativeQwen
from skryb.transcription.parakeet_pack import _vocab

_HEADER = cpu_pack_file._HEADER
_FIRST_ENTRY, _ENTRY, _NAME = 16, 56, 40
_FILE_CORRUPT = 1392


def _two_tensors(out: PackWriter) -> None:
    out.tensor("first", np.arange(2000, dtype=np.int32))
    out.tensor("last", np.arange(10, dtype=np.float32))


def _change(file: Path, at: int, new: bytes) -> None:
    with file.open("r+b") as opened:
        opened.seek(at)
        opened.write(new)


def _is(file: Path, whole: bytes) -> bool:
    """Outside the assert: on GitHub pytest would look for every difference between them, for hours."""
    return file.read_bytes() == whole


def _change_with_the_checksum(file: Path, at: int, new: bytes) -> None:
    header = bytearray(file.read_bytes()[:_HEADER])
    header[at:at + len(new)] = new
    header[-4:] = zlib.crc32(header[:-4]).to_bytes(4, "little")
    _change(file, 0, header)


def test_no_byte_of_the_header_or_the_table_can_change_unnoticed(tmp_path: Path) -> None:
    file = packed_once(tmp_path / "pack.bin", _two_tensors)
    header = file.read_bytes()[:_HEADER]

    end_of_the_table = _FIRST_ENTRY + 2 * _ENTRY
    for at in [*range(end_of_the_table), *range(end_of_the_table, _HEADER, 997), *range(_HEADER - 4, _HEADER)]:
        _change(file, at, bytes([header[at] ^ 0xFF]))
        assert not cpu_pack_file._is_readable(file), at
        _change(file, at, header[at:at + 1])

    assert cpu_pack_file._is_readable(file)


@pytest.mark.parametrize("count", [2341, 3000, 0xFFFF_FFFF])
def test_a_table_that_claims_more_tensors_than_it_has_room_for_is_not_readable(tmp_path: Path, count: int) -> None:
    file = packed_once(tmp_path / "pack.bin", _two_tensors)
    _change_with_the_checksum(file, 8, count.to_bytes(4, "little"))

    assert not cpu_pack_file._is_readable(file)


class _Packing:
    """A model that is packed again and again, and an engine that finds the first *damaged* files damaged."""

    def __init__(self, damaged: int, error: Exception) -> None:
        self.packed, self._damaged, self._error = 0, damaged, error

    def write(self, out: PackWriter) -> None:
        self.packed += 1
        _two_tensors(out)

    def load(self, file: Path) -> str:
        if self._damaged > 0:
            self._damaged -= 1
            raise self._error
        return file.name


def _file_is_corrupt() -> OSError:
    error = OSError("The file or directory is corrupted and unreadable")
    error.winerror = _FILE_CORRUPT
    return error


@pytest.mark.parametrize("error", [_file_is_corrupt(), KeyError("vocab.bytes"), UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid start byte")])
def test_a_file_that_turns_out_damaged_is_packed_again_and_used(tmp_path: Path, error: Exception) -> None:
    packed_once(tmp_path / "pack.bin", _two_tensors)
    model = _Packing(1, error)

    assert load_packed(tmp_path / "pack.bin", model.write, model.load) == "pack.bin"
    assert model.packed == 1


@pytest.mark.parametrize("was_packed_before", [False, True])
def test_a_model_that_is_still_damaged_once_it_was_packed_anew_has_to_be_downloaded_again(tmp_path: Path, was_packed_before: bool) -> None:
    if was_packed_before:
        packed_once(tmp_path / "pack.bin", _two_tensors)
    model = _Packing(99, _file_is_corrupt())

    with pytest.raises(TranscriptionError, match="^The model is damaged. Download it again on the Model page.$"):
        load_packed(tmp_path / "pack.bin", model.write, model.load)

    assert model.packed == 1


def test_a_download_that_cannot_be_packed_has_to_be_downloaded_again(tmp_path: Path) -> None:
    def write(_out: PackWriter) -> None:
        raise ValueError("cannot reshape array of size 7 into shape (64,64)")

    with pytest.raises(TranscriptionError, match="Download it again"):
        load_packed(tmp_path / "pack.bin", write, lambda file: file)

    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("error", [OSError("qasr_cpu_avx2.dll can't run pack.bin"), MemoryError(), ImportError("no zstandard"), TranscriptionError("Skryb says why.")])
def test_what_says_nothing_about_the_file_goes_on_as_it_is_and_the_file_stays(tmp_path: Path, error: Exception) -> None:
    packed_once(tmp_path / "pack.bin", _two_tensors)
    model = _Packing(1, error)

    with pytest.raises(type(error)) as raised:
        load_packed(tmp_path / "pack.bin", model.write, model.load)

    assert raised.value is error
    assert model.packed == 0 and (tmp_path / "pack.bin").is_file()


# ---- the engines ----------------------------------------------------------------------------------------------------


def _in_groups(name: str, outputs: int, inputs: int, bias: bool = True) -> dict[str, int]:
    """The tensors of a product of the speaker and the Qwen engine, and their bytes."""
    sizes = {"q": outputs * inputs, "z": outputs * inputs // 32, "s": outputs * 4} | ({"b": outputs * 4} if bias else {})
    return {f"{name}.{part}": size for part, size in sizes.items()}


def _heard_by_both(width: int, middle: int) -> dict[str, int]:
    norms = {f"{norm}.{part}": width * 4 for norm in ("A0.n1", "A0.n2", "post") for part in "wb"}
    return (norms | _in_groups("A0.qkv", 3 * width, width) | _in_groups("A0.out", width, width)
            | _in_groups("A0.fc1", middle, width) | _in_groups("A0.fc2", width, middle))


def _speakers() -> tuple[dict[str, int], list[int]]:
    after = {"proj": (192, 512), "up": (1536, 576), "dense": (192, 192), "out": (64, 192)}
    fp32 = {f"{name}.w": outputs * inputs * 4 for name, (outputs, inputs) in after.items()}
    fp32 |= {f"{name}.b": outputs * 4 for name, (outputs, _) in after.items()} | {"in.w": 2048, "in.b": 2048}
    return _heard_by_both(512, 2048) | fp32, [1, 512, 8, 2048, 192, 8, 8]


def _qwen() -> tuple[dict[str, int], list[int]]:
    fp32 = {"T0.n1": 256, "T0.n2": 256, "T0.qn": 512, "T0.kn": 512, "norm": 256, "sin13": 13 * 256, "conv1.w": 9 * 1920, "conv1.b": 1920}
    layer = _in_groups("T0.qkv", 384, 64, False) | _in_groups("T0.out", 64, 128, False) | _in_groups("T0.gu", 128, 64, False)
    around = {"head": (64, 64), "conv2": (512, 4608), "conv3": (512, 4608), "conv_out": (64, 8192), "proj1": (64, 64), "proj2": (64, 64)}
    for name, (outputs, inputs) in around.items():
        layer |= _in_groups(name, outputs, inputs, bias=name not in ("head", "conv_out"))
    layer |= _in_groups("T0.down", 64, 64, False)
    return _heard_by_both(64, 64) | fp32 | layer, [1, 64, 1, 1, 64, 64, 1, 64, 1, 64, 10_000]


def _cohere() -> tuple[dict[str, int], list[int]]:
    norms = {"heard.n": 64, "text.n": 128} | {f"A0.{norm}": 64 for norm in ("ff1.n", "ff2.n", "att.n", "conv.n", "dw.b")}
    norms |= {"A0.att.qn": 32, "A0.att.kn": 32} | {f"T0.{norm}": 128 for norm in ("self.n", "cross.n", "ff.n")}
    norms |= {f"T0.{look}.{norm}": 128 for look in ("self", "cross") for norm in ("qn", "kn")}
    tables = {"cosines": 200 * 256, "sines": 200 * 256, "filters": 256 * 128, "turn.heard": 448 * 32, "turn.text": 512 * 128, "A0.dw.w": 9 * 64}
    fronts = {f"{name}.{part}": size for name in ("conv0", "dw1", "dw2") for part, size in (("w", 9 * 256), ("b", 256))}
    tensors = {name: 4 * floats for name, floats in (norms | tables | fronts).items()} | {"words": 64 * 128 * 2}
    with_bias = {"pw1": (256, 256), "pw2": (256, 256), "sub": (64, 4096), "A0.ff1.gu": (128, 64), "A0.ff1.down": (64, 64), "A0.ff2.gu": (128, 64),
                 "A0.ff2.down": (64, 64), "A0.att.out": (64, 64), "A0.pw1": (128, 64), "A0.pw2": (64, 64)}
    without = {"A0.att.in": (192, 64), "bridge": (128, 64), "T0.self.in": (384, 128), "T0.self.out": (128, 128), "T0.cross.in": (128, 128),
               "T0.cross.out": (128, 128), "T0.cross.kv": (256, 128), "T0.ff.gu": (128, 128), "T0.ff.down": (128, 64), "head": (64, 128)}
    for products, bias in ((with_bias, True), (without, False)):
        for name, (outputs, inputs) in products.items():
            tensors |= _in_groups(name, outputs, inputs, bias)
    return tensors, [1, 128, 1, 1, 64, 64, 1, 64, 2, 64, int(np.float32(2.44140625e-10).view(np.int32))]


def _parakeet() -> tuple[dict[str, int], list[int]]:
    def product(name: str, outputs: int, inputs: int, in_4_bits: bool = True) -> dict[str, int]:
        weights = {"q4": outputs * inputs // 2} if in_4_bits else {"q": outputs * inputs}
        rows = ("lut", "s", "z", "lut15", "s15", "z15", "b") if in_4_bits else ("s", "z", "b")
        return {f"{name}.{part}": size for part, size in (weights | dict.fromkeys(rows, outputs * 4)).items()}

    tensors = product("sub.pw1", 256, 256) | product("sub.pw2", 256, 256) | product("sub.out", 1024, 4096)
    tensors |= {f"sub.{conv}.{part}": size for conv in ("conv0", "dw1", "dw2") for part, size in (("w", 9 * 1024), ("b", 1024))}
    for layer in (f"L{i}." for i in range(24)):
        for half in ("ff1", "ff2"):
            tensors |= product(f"{layer}{half}.w1", 4096, 1024) | product(f"{layer}{half}.w2", 1024, 4096, in_4_bits=False)
        for name, outputs in (("qkv", 3072), ("pos", 1024), ("out", 1024), ("pw1", 2048), ("pw2", 1024)):
            tensors |= product(layer + name, outputs, 1024)
        tensors |= {f"{layer}{norm}.{part}": 4096 for norm in ("ff1.ln", "ln_att", "ln_conv", "ff2.ln", "ln_out") for part in "wb"}
        tensors |= {f"{layer}u": 4096, f"{layer}v": 4096, f"{layer}dw.w": 9 * 4096, f"{layer}dw.b": 4096}
    # What native/tdt picks the words with, all in 16 bits but for one.
    tensors |= {"dec.embed": 8193 * 1280, "joint.enc.w": 640 * 2048, "joint.pred.w": 640 * 1280, "joint.out.w": 8198 * 1280}
    tensors |= {"joint.enc.b": 1280, "joint.pred.b": 1280, "joint.out.b": 8198 * 2}
    tensors |= {f"lstm{i}.{part}": size for i in (0, 1) for part, size in (("ih", 2560 * 1280), ("hh", 2560 * 1280), ("b", 2560 * 4))}
    return tensors, []


def _hear_speakers(engine: _Engine) -> None:
    engine.forward(np.zeros((1, 512), np.float32))


def _hear_and_write(engine: _NativeQwen) -> None:
    engine.audio(np.zeros((128, 8), np.float32), 64)
    engine._run(np.zeros((1, 64), np.float32), 0, 1)


def _listen_and_read(engine: CohereEngine) -> None:
    engine.listen(np.zeros(3000, np.float32))
    engine.read([1, 2, 3], 0, 1)


def _hear_speech(engine: _Encoder) -> None:
    engine(np.zeros((128, 8), np.float32))


_ENGINES: dict[str, tuple[Callable, Callable, Callable, Callable]] = {
    "nd": (_speakers, lambda dll, file: _Engine(dll, file, 2), _hear_speakers, _Engine.free),
    "qasr": (_qwen, _NativeQwen, _hear_and_write, _NativeQwen.close),
    "ct": (_cohere, open_engine, _listen_and_read, CohereEngine.close),
    "npk": (_parakeet, _Encoder, _hear_speech, _Encoder.close),
}


def _write_model(name: str, out: PackWriter) -> None:
    """All of its tensors are the same zeros, or the file would take half a GB."""
    tensors, config = _ENGINES[name][0]()
    out.tensor("zeros", np.zeros(max(tensors.values()), np.uint8))
    zeros = out._entries.pop()[1]
    if config:
        out.tensor("config", np.array(config, np.int32))
    else:
        for part, array in zip(("vocab.offsets", "vocab.bytes"), _vocab()):
            out.tensor(part, array)
    out._entries += [[tensor.encode(), zeros, size] for tensor, size in tensors.items()]


def _opens(name: str, dll: Path, file: Path, run_it: bool = True) -> bool:
    _, open_engine, run, close = _ENGINES[name]
    try:
        engine = open_engine(dll, file)
    except OSError:
        return False
    if run_it:
        run(engine)
    close(engine)
    return True


def _places(name: str, header: bytes) -> Iterator[int]:
    """Every byte of the header, the table and the settings. Parakeet's table is 24 times the same, so there it's one in 181."""
    table = _ENTRY * int.from_bytes(header[8:12], "little")
    yield from range(_FIRST_ENTRY)
    yield from range(_FIRST_ENTRY, _FIRST_ENTRY + table, 181 if name == "npk" else 1)
    if name != "npk":
        at, size = np.frombuffer(header, "<u8", 2, _FIRST_ENTRY + _NAME).tolist()
        yield from range(at, at + size)


def _open_damaged_ones(name: str, dll: Path, file: Path, at: object) -> None:
    import psutil

    whole = file.read_bytes()
    assert _opens(name, dll, file)
    memory = psutil.Process().memory_info().peak_pagefile
    for place in _places(name, whole[:_HEADER]):
        at.value = place
        in_a_name = place < _HEADER and (place - _FIRST_ENTRY) % _ENTRY < _NAME
        for wrong in (0xFF,) if place < _HEADER else (0xFF, 0x80, 0x01):
            _change(file, place, bytes([whole[place] ^ wrong]))
            _opens(name, dll, file, run_it=not in_a_name)
        _change(file, place, whole[place:place + 1])
    assert _opens(name, dll, file)
    for length in (0, 5, 8, 100_000, _HEADER, _HEADER + 1, min(_HEADER + (1 << 21), len(whole) // 2)):
        at.value = length
        file.write_bytes(whole[:length])
        assert not _opens(name, dll, file)
    more_memory = psutil.Process().memory_info().peak_pagefile - memory
    assert more_memory < 100 << 20, f"{more_memory >> 20} MB more than the whole file"


@pytest.fixture(params=["avx2", "avxvnni", "avx512"])
def build(request, monkeypatch) -> Callable[[str], Path]:
    """An engine's build this processor runs; the best one runs every lesser one but AVX-VNNI's."""
    monkeypatch.delenv("TDT_CPU_DLL", raising=False)
    level = native_engine_dll._ask_cpu_level(dll) if (dll := native_engine_dll.native_tdt_dll()) else 0
    folder = native_engine_dll._CPU_BUILD_FOLDER
    if not (folder / f"nd_cpu_{request.param}.dll").is_file() or request.param not in native_engine_dll._CPU_BUILDS.get(level, ()):
        pytest.skip(f"native/cpu isn't built, or this processor doesn't run {request.param}")
    return lambda name: folder / f"{name}_cpu_{request.param}.dll"


@pytest.mark.parametrize("name", _ENGINES)
def test_whatever_is_wrong_in_its_file_an_engine_refuses_it_or_runs(build, tmp_path: Path, name: str) -> None:
    file = packed_once(tmp_path / "pack.bin", partial(_write_model, name))
    context = multiprocessing.get_context("spawn")
    at = context.Value("q", -1)
    process = context.Process(target=_open_damaged_ones, args=(name, build(name), file, at))

    process.start()
    process.join(300)
    exit_code = process.exitcode  # None if it still runs
    process.kill()

    assert exit_code == 0, f"byte {at.value}"


@pytest.mark.parametrize("name", _ENGINES)
def test_a_model_with_a_wrong_size_in_its_file_is_packed_again(build, tmp_path: Path, name: str) -> None:
    _, open_engine, run, close = _ENGINES[name]
    file = packed_once(tmp_path / "pack.bin", partial(_write_model, name))
    whole = file.read_bytes()
    size_of_the_third = _FIRST_ENTRY + 2 * _ENTRY + _NAME + 8
    _change_with_the_checksum(file, size_of_the_third, bytes([whole[size_of_the_third] ^ 0x40]))
    assert cpu_pack_file._is_readable(file)

    engine = load_packed(file, partial(_write_model, name), partial(open_engine, build(name)))
    run(engine)
    close(engine)

    assert _is(file, whole)


def _spoil_the_last_words(file: Path) -> None:
    _change(file, file.stat().st_size - 20, b"\xff" * 10)


def _halve_the_table_of_words(file: Path) -> None:
    entry = file.read_bytes()[:_HEADER].index(b"dec.embed\0")
    _change_with_the_checksum(file, entry + _NAME + 8, (8193 * 640).to_bytes(8, "little"))


@pytest.mark.parametrize("damage", [_spoil_the_last_words, _halve_the_table_of_words])
def test_parakeet_is_packed_again_when_what_picks_its_words_is_damaged(build, tmp_path: Path, monkeypatch, damage) -> None:
    monkeypatch.setattr("skryb.transcription.cpu_parakeet_adapter.processor_engine", build)
    parakeet = CpuParakeetAdapter(tmp_path)
    monkeypatch.setattr(parakeet, "_pack", partial(_write_model, "npk"))
    parakeet.load_model()
    parakeet.dispose()
    whole = parakeet._packed.read_bytes()
    damage(parakeet._packed)

    parakeet.load_model()
    parakeet.dispose()

    assert _is(parakeet._packed, whole)
