"""Parakeet's packed file and engine for the processor. The packing is checked by unpacking it again in NumPy, and the DLL by
giving random weights to every build this processor runs."""

import ctypes
import mmap
import sys
import threading
import time
from collections.abc import Callable
from contextlib import nullcontext
from functools import partial
from itertools import groupby
from pathlib import Path
from queue import SimpleQueue
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from skryb.people.hints import transcribe_with_terms
from skryb.people.terms import Term
from skryb.recording.audio_segment import AudioSegment
from skryb.transcription import cpu_pack_file, cpu_qwen3_asr_pack, native_engine_dll
from skryb.transcription.cpu_pack_file import PackWriter, fetch, in_order, packed_once, read_in_one_go, read_pack
from skryb.transcription.cpu_parakeet_adapter import CpuParakeetAdapter, _Encoder
from skryb.transcription.cpu_parakeet_pack import linear
from skryb.transcription.cpu_qwen3_asr_adapter import CpuQwen3AsrAdapter
from skryb.transcription.parakeet_pack import bf16
from skryb.transcription.qwen3_asr_pack import quantize_q8
from skryb.transcription.work_ahead import TextSoFar


def _weights(blocks: np.ndarray, outputs: int, inputs: int) -> np.ndarray:
    """[block of 64 outputs][4 inputs][output][input] back to [output][input]."""
    blocks = blocks.reshape(-1, blocks.shape[1], 64, 4)
    return blocks.transpose(0, 2, 1, 3).reshape(len(blocks) * 64, -1)[:outputs, :inputs]


@pytest.mark.parametrize(("outputs", "inputs"), [(64, 4), (256, 256), (100, 30), (1, 3)])
def test_ordinary_weights_come_back_within_half_a_step_of_their_rows_scale(outputs: int, inputs: int) -> None:
    w = np.random.default_rng(outputs).normal(0, 0.1, (outputs, inputs)).astype(np.float32)
    w[1:2] = 0  # a row of zeros has no scale of its own

    packed = dict(linear("p", w.copy(), np.arange(outputs, dtype=np.float32)))
    q, scale = _weights(packed["p.q"], outputs, inputs), packed["p.s"][:outputs, None]

    assert (np.abs(q * scale - w) <= scale / 2 + 1e-7).all()
    np.testing.assert_array_equal(packed["p.z"][:outputs], q.astype(int).sum(axis=1))
    np.testing.assert_array_equal(packed["p.b"][:outputs], np.arange(outputs))
    assert len(packed["p.s"]) % 64 == 0


@pytest.mark.parametrize("model", ["parakeet", "qwen"])
def test_the_loudest_sound_times_two_neighbouring_weights_fits_in_16_bits(tmp_path, model: str) -> None:
    """AVX2 adds the products of inputs 0 and 1, and of 2 and 3, in 16 bits and cuts off what is larger."""
    w = np.random.default_rng(8).standard_t(4, (200, 130)).astype(np.float32)
    w[0, 6:8] = -w.max() * 9  # the two largest of a row side by side
    w[1] = 0

    if model == "parakeet":
        q = dict(linear("p", w))["p.q"]
    else:
        q = read_pack(packed_once(tmp_path / "p.bin", partial(cpu_qwen3_asr_pack.linear, "p", [w], None)))["p.q"].view(np.int8)
    pairs = q.reshape(-1, 2).astype(int)

    assert 255 * pairs.clip(min=0).sum(axis=1).max() <= 32767
    assert 255 * pairs.clip(max=0).sum(axis=1).min() >= -32768
    assert pairs.max() > 100  # and little of the 8 bits is given away for it


@pytest.mark.parametrize(("form", "top"), [("", 127), ("15", 15)])
def test_rows_of_five_values_pack_into_4_bits(form: str, top: int) -> None:
    rng = np.random.default_rng(3)
    rows = np.empty(100, [("code", np.uint8, 60), ("low", np.float32), ("high", np.float32)])
    rows["code"] = rng.choice([0, 1, 2, 8 + 1, 8 + 2], (100, 60))
    rows["low"], rows["high"] = rng.uniform(0.01, 0.05, 100), rng.uniform(0.05, 0.2, 100)
    rows[1] = 0  # a row of zeros has no scale of its own
    sizes = np.stack([0 * rows["low"], rows["low"], rows["high"]], axis=1)
    w = np.take_along_axis(sizes, (rows["code"] & 7).astype(int), axis=1) * np.where(rows["code"] & 8, -1, 1)

    packed = dict(linear("p", rows))
    pairs = packed["p.q4"]  # [block][4 inputs][outputs 0-31, 32-63][64 bytes, two outputs each]
    codes = np.stack([pairs & 15, pairs >> 4], axis=3).transpose(0, 1, 2, 3, 4).reshape(len(pairs), -1, 64, 4)
    codes = _weights(codes, 100, 60)
    values = np.take_along_axis(packed["p.lut" + form][:100], (codes & 3).astype(int), axis=1) * np.where(codes & 8, -1, 1)

    assert "p.q" not in packed
    assert np.abs(values).max() <= top
    np.testing.assert_allclose(values * packed["p.s" + form][:100, None], w, atol=0.2 / top)
    np.testing.assert_array_equal(packed["p.z" + form][:100], values.sum(axis=1))
    # The largest value of a row is exact; only the smaller one moves to the nearest step.
    np.testing.assert_allclose(np.abs(values * packed["p.s" + form][:100, None]).max(axis=1), np.abs(w).max(axis=1), rtol=1e-6)


@pytest.mark.parametrize("at_once", [1, 5000])
def test_however_many_weights_are_worked_on_at_once_the_file_is_the_same(monkeypatch: pytest.MonkeyPatch, at_once: int) -> None:
    w = np.random.default_rng(9).standard_t(4, (130, 96)).astype(np.float32)

    def packed() -> bytes:
        bits = bf16(w)
        arrays = [array for _, array in linear("p", w.copy())]
        arrays += [*cpu_qwen3_asr_pack._in_8_bits(w.copy(), slice(None)), bits, quantize_q8(bits)]
        return b"".join(array.tobytes() for array in arrays)

    in_one_go = packed()
    monkeypatch.setattr(cpu_pack_file, "_WEIGHTS_AT_ONCE", at_once)

    in_pieces_it_is_the_same = packed() == in_one_go
    assert in_pieces_it_is_the_same


def test_a_model_is_packed_once_and_read_back_byte_for_byte(tmp_path) -> None:
    target, packs = tmp_path / "model" / "pack.bin", []

    def write(out: PackWriter) -> None:
        packs.append(1)
        out.tensor("small", np.arange(3, dtype=np.int32))
        out.begin("in pieces")
        for piece in np.arange(10_000, dtype=np.float32).reshape(4, -1):
            out.add(piece)

    packed_once(target, write)
    tensors = read_pack(packed_once(target, write))

    assert packs == [1]
    np.testing.assert_array_equal(tensors["small"].view(np.int32), [0, 1, 2])
    np.testing.assert_array_equal(tensors["in pieces"].view(np.float32), np.arange(10_000))
    assert [file.name for file in target.parent.iterdir()] == ["pack.bin"]


@pytest.mark.parametrize("length", [0, 5, 100_000, 131_072 + 4096, -1])
def test_a_pack_that_lost_its_end_is_made_again(tmp_path, length: int) -> None:
    target = packed_once(tmp_path / "pack.bin", _two_tensors)
    whole = target.read_bytes()
    target.write_bytes(whole[:length])

    made_again = packed_once(target, _two_tensors).read_bytes() == whole
    assert made_again


@pytest.mark.parametrize("at", [8, 11, 16, 60, 64, 131_071])
def test_a_pack_with_one_wrong_byte_in_its_table_of_contents_is_made_again(tmp_path, at: int) -> None:
    target = packed_once(tmp_path / "pack.bin", _two_tensors)
    whole = target.read_bytes()
    target.write_bytes(whole[:at] + bytes([whole[at] ^ 0xFF]) + whole[at + 1:])

    made_again = packed_once(target, _two_tensors).read_bytes() == whole
    assert made_again


def test_a_pack_another_version_wrote_is_made_again_and_its_room_is_free_by_then(tmp_path, monkeypatch) -> None:
    target, there = tmp_path / "pack.bin", []
    monkeypatch.setattr(cpu_pack_file, "_MAGIC", b"PKCPU000")
    packed_once(target, _two_tensors)
    monkeypatch.undo()

    packed_once(target, lambda out: (there.append(target.exists()), _two_tensors(out)))

    assert there == [False]
    assert target.read_bytes()[:8] == b"PKCPU002"


def _two_tensors(out: PackWriter) -> None:
    out.tensor("first", np.arange(2000, dtype=np.int32))
    out.tensor("last", np.arange(10, dtype=np.float32))


@pytest.mark.skipif(sys.platform != "win32", reason="these engines are for Windows")
@pytest.mark.parametrize("since", [None, "last"])
def test_a_pack_can_be_had_back_in_memory_and_is_not_held_open_afterwards(tmp_path, monkeypatch, since) -> None:
    target = packed_once(tmp_path / "pack.bin", _two_tensors)
    monkeypatch.setattr(cpu_pack_file, "_is_in_memory", lambda _start, _size: False)

    assert read_in_one_go(target, since)

    target.unlink()


@pytest.mark.skipif(sys.platform != "win32", reason="these engines are for Windows")
@pytest.mark.parametrize("since", [None, "last"])
def test_the_start_of_a_recording_asks_for_the_weights_that_its_run_reads(tmp_path, monkeypatch, since) -> None:
    target, looked_at = packed_once(tmp_path / "pack.bin", _two_tensors), SimpleQueue()
    first, last = np.arange(2000, dtype=np.int32).tobytes(), np.arange(10, dtype=np.float32).tobytes()
    monkeypatch.setattr(cpu_pack_file, "_is_in_memory", lambda *place: looked_at.put(ctypes.string_at(*place)) or True)

    fetch(target, since)

    assert looked_at.get(timeout=10) == (last if since else first.ljust(8192, b"\0") + last)


@pytest.fixture
def twelve_megabytes(tmp_path) -> Path:
    return packed_once(tmp_path / "pack.bin", lambda out: out.tensor("weights", np.arange(3_000_000, dtype=np.float32)))


@pytest.mark.skipif(sys.platform != "win32", reason="these engines are for Windows")
def test_a_pack_is_fetched_when_windows_has_dropped_it_and_left_alone_while_it_is_in_memory(twelve_megabytes, monkeypatch) -> None:
    kernel32, fetched = ctypes.windll.kernel32, []
    prefetch = kernel32.PrefetchVirtualMemory
    monkeypatch.setattr(kernel32, "PrefetchVirtualMemory", lambda *asked: fetched.append(asked) or prefetch(*asked))
    # It tells only an administrator where a page is. GitHub runs these tests as one, and nobody runs Skryb as one.
    monkeypatch.setattr(kernel32, "K32QueryWorkingSetEx", lambda *_: 1)

    def is_fetched() -> bool:
        fetched.clear()
        assert read_in_one_go(twelve_megabytes)
        return bool(fetched)

    assert _sooner_or_later(lambda: not is_fetched())
    assert _sooner_or_later(lambda: _have_windows_forget(twelve_megabytes) or is_fetched())
    assert _sooner_or_later(lambda: not is_fetched())


@pytest.mark.skipif(sys.platform != "win32", reason="these engines are for Windows")
def test_other_threads_go_on_while_a_page_of_a_pack_comes_from_the_disk(twelve_megabytes) -> None:
    def another_one_goes_on() -> bool:
        _have_windows_forget(twelve_megabytes)
        with cpu_pack_file._mapped(twelve_megabytes) as place:
            return _another_thread_goes_on_during(lambda: cpu_pack_file._is_in_memory(*place))

    assert _sooner_or_later(another_one_goes_on)


def _another_thread_goes_on_during(look: Callable[[], object]) -> bool:
    """Whether one that waits for Python's lock has it before *look* is over. For a minute nobody loses it who doesn't let go of it."""
    went_on, may_go_on, seconds = [], threading.Event(), sys.getswitchinterval()
    other = threading.Thread(target=lambda: went_on.append(may_go_on.wait()))
    sys.setswitchinterval(60)
    try:
        other.start()
        may_go_on.set()
        waits_from = time.perf_counter() + 0.05
        while time.perf_counter() < waits_from:
            pass
        too_early = bool(went_on)
        look()
        return bool(went_on) and not too_early
    finally:
        sys.setswitchinterval(seconds)
        other.join()


def _sooner_or_later(it_is_so: Callable[[], bool]) -> bool:
    """On a busy PC not every try comes out, and a virus scanner may have the file open for a while."""
    give_up_at = time.monotonic() + 10
    while time.monotonic() < give_up_at:
        if it_is_so():
            return True
    return False


def _have_windows_forget(file: Path) -> None:
    """It drops what it keeps of a file when somebody opens it to read from the disk alone."""
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateFileW.restype, kernel32.CloseHandle.argtypes = ctypes.c_void_p, [ctypes.c_void_p]
    read, share_all, open_existing, no_buffering = 0x80000000, 7, 3, 0x20000000
    handle = kernel32.CreateFileW(str(file), read, share_all, None, open_existing, no_buffering, None)
    assert handle != ctypes.c_void_p(-1).value, ctypes.get_last_error()
    kernel32.CloseHandle(handle)
    time.sleep(0.1)


@pytest.mark.skipif(sys.platform != "win32", reason="these engines are for Windows")
def test_a_pack_is_fetched_without_pythons_own_mmap_which_keeps_every_other_thread_waiting_for_the_disk(
    tmp_path, monkeypatch,
) -> None:
    target = packed_once(tmp_path / "pack.bin", _two_tensors)
    monkeypatch.setattr(mmap, "mmap", MagicMock(side_effect=AssertionError("every thread waits now")))

    assert read_in_one_go(target)


def test_a_pack_can_be_had_back_from_one_tensor_on(tmp_path, monkeypatch) -> None:
    target, looked_at = packed_once(tmp_path / "pack.bin", _two_tensors), []
    whole = target.read_bytes()
    monkeypatch.setattr(cpu_pack_file, "_mapped", lambda _path: nullcontext((7 << 40, len(whole))))
    monkeypatch.setattr(cpu_pack_file, "_is_in_memory", lambda start, size: looked_at.append(whole[start - (7 << 40):][:size]) or True)

    read_in_one_go(target, since="last")

    assert looked_at == [np.arange(10, dtype=np.float32).tobytes()]


@pytest.mark.parametrize(("gone", "lock_is_taken", "looked_at", "is_fetched"), [
    ((), (), 1500, False),
    (range(1500), (), 4, True),
    ((1499,), (), 1500, True),
    ((), (0, 2, 3, 5), 1504, False),
])
def test_a_pack_is_fetched_when_a_megabyte_takes_as_long_as_from_a_disk_and_not_because_another_thread_had_pythons_lock(
    tmp_path, monkeypatch, gone, lock_is_taken, looked_at, is_fetched,
) -> None:
    target, looks, fetched, clock = packed_once(tmp_path / "pack.bin", _two_tensors), [], [], [0.0]
    start, size = (7 << 40) + cpu_pack_file._HEADER, (1499 << 20) + 5000

    def look(_to, page, count) -> None:
        assert start <= page < start + size and count == 1
        clock[0] += 0.000_1 if page - start >> 20 in gone or len(looks) in lock_is_taken else 0.000_002
        looks.append(page)

    def prefetch(_process, _ranges, place, _flags) -> int:
        fetched.append(tuple(place))
        return 1

    monkeypatch.setattr(cpu_pack_file, "_mapped", lambda _path: nullcontext((7 << 40, cpu_pack_file._HEADER + size)))
    monkeypatch.setattr(ctypes, "memmove", look)
    monkeypatch.setattr(ctypes, "windll", SimpleNamespace(kernel32=SimpleNamespace(PrefetchVirtualMemory=prefetch)), raising=False)
    monkeypatch.setattr(cpu_pack_file.time, "perf_counter", lambda: clock[0])

    assert read_in_one_go(target)

    assert len(looks) == looked_at
    assert fetched == [(start, size)] * is_fetched


@pytest.mark.parametrize(("threads", "at_a_time"), [(2, 2), (16, 4)])
def test_no_more_parts_of_a_model_are_packed_at_a_time_than_the_processor_has_threads(monkeypatch, threads: int, at_a_time: int) -> None:
    monkeypatch.setattr(cpu_pack_file.os, "cpu_count", lambda: threads)
    all_at_work, in_memory, most, packed = threading.Barrier(at_a_time), set(), [], []

    def made(part: int) -> int:
        in_memory.add(part)
        most.append(len(in_memory))
        all_at_work.wait(10)
        return part

    for part in in_order(partial(made, part) for part in range(2 * at_a_time)):
        packed.append(part)
        in_memory.remove(part)

    assert packed == list(range(2 * at_a_time)) and max(most) == at_a_time


def test_two_packs_are_looked_at_one_after_the_other_as_their_threads_would_take_pythons_lock_from_each_other(tmp_path, monkeypatch) -> None:
    target, whose = packed_once(tmp_path / "pack.bin", _two_tensors), []

    def look(*_) -> None:
        whose.append(threading.current_thread())
        time.sleep(0.001)

    monkeypatch.setattr(cpu_pack_file, "_mapped", lambda _path: nullcontext((7 << 40, 5 << 20)))
    monkeypatch.setattr(ctypes, "memmove", look)
    monkeypatch.setattr(cpu_pack_file.time, "perf_counter", lambda: 0.0)

    both = [threading.Thread(target=read_in_one_go, args=(target,)) for _ in range(2)]
    for one in both:
        one.start()
    for one in both:
        one.join()

    assert [len(list(looks)) for _, looks in groupby(whose)] == [5, 5]


def test_a_pack_that_fails_half_way_leaves_nothing_behind(tmp_path) -> None:
    def fail(out: PackWriter) -> None:
        out.tensor("first", np.zeros(10))
        raise OSError("disk full")

    with pytest.raises(OSError, match="disk full"):
        packed_once(tmp_path / "pack.bin", fail)

    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(("level", "name"), [
    (0, "npk_cpu_sse41.dll"), (1, "npk_cpu_avx2.dll"), (2, "npk_cpu_avxvnni.dll"), (3, "npk_cpu_avx512.dll"),
])
def test_each_processor_gets_the_build_it_runs_best(tmp_path, monkeypatch, level: int, name: str) -> None:
    for build in ("sse41", "avx2", "avxvnni", "avx512"):
        (tmp_path / f"npk_cpu_{build}.dll").touch()
    monkeypatch.setattr(native_engine_dll, "cpu_level", lambda: level)
    monkeypatch.setattr(native_engine_dll, "_CPU_BUILD_FOLDER", tmp_path)
    monkeypatch.setattr(native_engine_dll, "_gets_sums_right", lambda _dll: True)

    found = native_engine_dll.native_cpu_dll("npk", environ={})

    assert found is not None and found.name == name


@pytest.mark.parametrize("level", [2, 3])
def test_a_processor_whose_best_build_is_missing_gets_the_one_every_processor_runs(tmp_path, monkeypatch, level: int) -> None:
    (tmp_path / "npk_cpu_avx2.dll").touch()
    monkeypatch.setattr(native_engine_dll, "cpu_level", lambda: level)
    monkeypatch.setattr(native_engine_dll, "_CPU_BUILD_FOLDER", tmp_path)

    assert native_engine_dll.native_cpu_dll("npk", environ={}) == tmp_path / "npk_cpu_avx2.dll"


@pytest.mark.parametrize("answer", ["wrong", "none, for the file is damaged"])
def test_a_build_no_processor_of_its_kind_has_run_yet_is_left_out_where_it_gets_its_sums_wrong(tmp_path, monkeypatch, answer) -> None:
    (tmp_path / "npk_cpu_sse41.dll").write_bytes(b"MZ damaged")
    monkeypatch.setattr(native_engine_dll, "cpu_level", lambda: 0)
    monkeypatch.setattr(native_engine_dll, "_CPU_BUILD_FOLDER", tmp_path)
    if answer == "wrong":
        monkeypatch.setattr(native_engine_dll, "_gets_sums_right", lambda _dll: False)

    assert native_engine_dll.native_cpu_dll("npk", environ={}) is None


@pytest.mark.parametrize("engine", [CpuParakeetAdapter(Path("not read")), CpuQwen3AsrAdapter(Path("not read"), "a/model")])
def test_an_engine_this_pc_has_no_build_of_says_so_and_skryb_starts_the_next_one(tmp_path, monkeypatch, engine) -> None:
    monkeypatch.setattr(native_engine_dll, "cpu_level", lambda: 0)
    monkeypatch.setattr(native_engine_dll, "_CPU_BUILD_FOLDER", tmp_path)

    with pytest.raises(OSError, match="part of Skryb is missing"):
        engine.load_model()


@pytest.mark.parametrize("engine", ["qasr", "nd"])
def test_a_processor_without_avx2_gets_none_of_the_engines_that_need_it(tmp_path, monkeypatch, engine: str) -> None:
    for build in ("avx2", "avxvnni", "avx512"):
        (tmp_path / f"{engine}_cpu_{build}.dll").touch()
    monkeypatch.setattr(native_engine_dll, "cpu_level", lambda: 0)
    monkeypatch.setattr(native_engine_dll, "_CPU_BUILD_FOLDER", tmp_path)

    assert native_engine_dll.native_cpu_dll(engine, environ={}) is None


def _random_model(out: PackWriter) -> None:
    """All of its layers have the same weights, or the file would take half a GB."""
    rng = np.random.default_rng(12)

    def floats(*shape: int, size: float = 1.0) -> np.ndarray:
        return rng.normal(0, size, shape).astype(np.float32)

    def five_values(outputs: int, inputs: int) -> np.ndarray:
        rows = np.empty(outputs, [("code", np.uint8, inputs), ("low", np.float32), ("high", np.float32)])
        rows["code"] = np.array([0, 1, 2, 8 + 1, 8 + 2])[rng.integers(0, 5, (outputs, inputs))]
        rows["low"], rows["high"] = rng.uniform(0.3, 0.6, outputs) / inputs**0.5, rng.uniform(1, 1.4, outputs) / inputs**0.5
        return rows

    for conv in ("conv0", "dw1", "dw2"):
        out.tensor(f"sub.{conv}.w", floats(9 * 256, size=0.3))
        out.tensor(f"sub.{conv}.b", floats(256, size=0.1))
    in_8_bits = {"sub.pw1": (256, 256), "sub.pw2": (256, 256), "sub.out": (1024, 4096)}
    in_4_bits = {
        "L0.ff1.w1": (4096, 1024), "L0.ff1.w2": (1024, 4096), "L0.ff2.w1": (4096, 1024), "L0.ff2.w2": (1024, 4096),
        "L0.qkv": (3072, 1024), "L0.pos": (1024, 1024), "L0.out": (1024, 1024), "L0.pw1": (2048, 1024), "L0.pw2": (1024, 1024),
    }
    for name, (outputs, inputs) in (in_8_bits | in_4_bits).items():
        weights = five_values(outputs, inputs) if name in in_4_bits else floats(outputs, inputs, size=inputs**-0.5)
        for tensor, array in linear(name, weights, floats(outputs, size=0.1)):
            out.tensor(tensor, array)
    for norm in ("ff1.ln", "ln_att", "ln_conv", "ff2.ln", "ln_out"):
        out.tensor(f"L0.{norm}.w", 1 + floats(1024, size=0.1))
        out.tensor(f"L0.{norm}.b", floats(1024, size=0.1))
    for name, size in (("u", 0.1), ("v", 0.1), ("dw.b", 0.1), ("dw.w", 0.3)):
        out.tensor(f"L0.{name}", floats(9 * 1024 if name == "dw.w" else 1024, size=size))
    first = [entry for entry in out._entries if entry[0].startswith(b"L0.")]
    out._entries += [[f"L{i}.".encode() + name[3:], at, size] for i in range(1, 24) for name, at, size in first]


@pytest.fixture(scope="module")
def random_model(tmp_path_factory) -> Path:
    return packed_once(tmp_path_factory.mktemp("random") / "parakeet.bin", _random_model)


def _dll_of(build: str, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A processor runs every build up to its best, but AVX-VNNI's only if that is it."""
    monkeypatch.delenv("TDT_CPU_DLL", raising=False)
    level = native_engine_dll._ask_cpu_level(dll) if (dll := native_engine_dll.native_tdt_dll()) else 0
    dll = native_engine_dll._CPU_BUILD_FOLDER / f"npk_cpu_{build}.dll"
    if not dll.is_file() or build not in ("sse41", *native_engine_dll._CPU_BUILDS[level]):
        pytest.skip(f"native/cpu isn't built, or this processor doesn't run {build}")
    return dll


@pytest.mark.parametrize("build", ["sse41", "avx2", "avxvnni", "avx512"])
def test_every_build_gets_its_sums_right_when_skryb_asks(monkeypatch, build: str) -> None:
    assert native_engine_dll._gets_sums_right(_dll_of(build, monkeypatch))


def _hears(build: str, model: Path, mel: np.ndarray, monkeypatch: pytest.MonkeyPatch) -> np.ndarray:
    engine = _Encoder(_dll_of(build, monkeypatch), model)
    heard = engine(mel)
    engine.close()
    return heard


@pytest.mark.parametrize("frames", [9, 300, 1001])
@pytest.mark.parametrize("build", ["sse41", "avxvnni", "avx512"])
def test_every_build_hears_the_same_in_a_sound(random_model: Path, monkeypatch, build: str, frames: int) -> None:
    mel = np.random.default_rng(frames).normal(size=(128, frames)).astype(np.float32)

    expected, heard = _hears("avx2", random_model, mel, monkeypatch), _hears(build, random_model, mel, monkeypatch)

    assert heard.shape == expected.shape == ((frames + 7) // 8, 1024)
    assert np.linalg.norm(heard - expected) < 0.05 * np.linalg.norm(expected)


class _Decoder:
    names: tuple[str, ...] = ()

    def __init__(self) -> None:
        self.names_per_clip: list[tuple[str, ...]] = []

    def set_names(self, names: list[str], pieces: list[str]) -> None:
        self.names = tuple(names)

    def log_mel(self, samples: np.ndarray) -> list[np.ndarray]:
        return [samples]

    def decode(self, encoded: np.ndarray) -> list[int]:
        self.names_per_clip.append(self.names)
        return [0, 1]


def test_a_name_on_the_list_reaches_the_decoder_before_the_next_clip_and_is_gone_once_it_is_removed() -> None:
    engine, decoder = CpuParakeetAdapter(Path("not read")), _Decoder()
    engine._decoder, engine._pieces, engine._encoder = decoder, ["\u2581Ngo", "zi"], lambda mel, drop: mel
    clip = AudioSegment(np.zeros(16_000, np.float32), 16_000)

    texts = [transcribe_with_terms(engine, clip, terms, "en").text for terms in ([], [Term("Ngozi"), Term("Zoë")], [])]

    assert decoder.names_per_clip == [(), ("Ngozi", "Zoë"), ()]
    assert texts == ["Ngozi"] * 3


def test_a_model_that_is_let_go_keeps_neither_its_encoder_nor_its_word_picker() -> None:
    engine, closed = CpuParakeetAdapter(Path("not read")), []
    engine._decoder, engine._encoder = _Decoder(), SimpleNamespace(close=lambda: closed.append(1))

    engine.dispose()
    engine.dispose()

    assert closed == [1]
    assert engine._encoder is None and engine._decoder is None


def test_while_someone_talks_on_only_the_last_part_is_read_again_and_any_part_can_be_cut_short() -> None:
    engine, so_far = CpuParakeetAdapter(Path("not read")), TextSoFar()
    read: list[tuple[float, bool]] = []

    def encode(mel: np.ndarray, drop: object) -> np.ndarray:
        read.append((round(len(mel) / 16_000, 1), drop is so_far.drop))
        return mel

    engine._decoder, engine._pieces, engine._encoder = _Decoder(), ["\u2581Ngo", "zi"], encode
    speech = np.random.default_rng(3).normal(0, 0.1, 70 * 16_000).astype(np.float32)
    for pause in (28.0, 56.0):
        speech[int(pause * 16_000):int((pause + 0.2) * 16_000)] = 0

    def hear(seconds: int, louder: float = 1.0) -> str:
        read.clear()
        return engine.transcribe(AudioSegment(speech[:seconds * 16_000] * np.float32(louder), 16_000), so_far).text

    assert (hear(20), read) == ("Ngozi", [(20.0, True)])
    assert (hear(40), read) == ("Ngozi Ngozi", [(28.1, True), (11.9, True)])
    assert (hear(70), read) == ("Ngozi Ngozi Ngozi", [(28.0, True), (13.9, True)])
    # A uniform boost gain change leaves finished earlier parts cached; only the growing last part runs.
    assert (hear(70, louder=1.5), read) == ("Ngozi Ngozi Ngozi", [(13.9, True)])
    so_far.drop.value = 1
    assert (hear(70), read) == ("", [])


@pytest.mark.parametrize("content", ["nothing", "another format", "no tensors"])
def test_the_engine_refuses_a_file_it_cannot_run_instead_of_crashing(tmp_path, monkeypatch, content: str) -> None:
    monkeypatch.setattr(native_engine_dll, "cpu_level", lambda: 1)
    dll = native_engine_dll.native_cpu_dll("npk", environ={})
    if dll is None:
        pytest.skip("native/cpu isn't built")
    file = tmp_path / "parakeet.bin"
    if content == "no tensors":
        packed_once(file, lambda out: out.tensor("unrelated", np.zeros(4)))
    else:
        file.write_bytes(b"" if content == "nothing" else b"NPK00001" * 1000)

    with pytest.raises(OSError):
        _Encoder(dll, file)
    file.unlink()  # and lets go of it
