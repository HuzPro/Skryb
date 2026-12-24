"""A model on a hard disk is read by one reader, one piece after the other. The disks here only pretend to take their time."""

from pathlib import Path

import pytest

from skryb.transcription import slow_disk
from skryb.transcription.slow_disk import read_from_a_slow_disk


class _Disk:
    """Needs *seconds* for each piece, and remembers from where on they were read."""

    def __init__(self, seconds: float) -> None:
        self.places: list[int] = []
        self._seconds, self._read = seconds, slow_disk._seconds_to_read

    def __call__(self, raw, place: int, room: bytearray) -> float:
        self._read(raw, place, room)
        self.places.append(place)
        return self._seconds


@pytest.fixture
def model(tmp_path, monkeypatch) -> Path:
    monkeypatch.setattr(slow_disk, "_AT_ONCE", 1000)
    (tmp_path / "model.bin").write_bytes(bytes(3500))
    return tmp_path / "model.bin"


def test_all_of_a_model_on_a_slow_disk_is_read_and_each_piece_brings_its_end_nearer(model, monkeypatch) -> None:
    monkeypatch.setattr(slow_disk, "_seconds_to_read", disk := _Disk(2.0))

    seconds_left = list(read_from_a_slow_disk(model, slow=4))

    assert disk.places[slow_disk._TRIED:] == [0, 1000, 2000, 3000]
    assert seconds_left == [7.0, 5.0, 3.0, 1.0]


def test_a_model_that_is_in_memory_or_on_a_fast_disk_is_left_to_the_engine(model, monkeypatch) -> None:
    monkeypatch.setattr(slow_disk, "_seconds_to_read", disk := _Disk(0.001))

    assert list(read_from_a_slow_disk(model, slow=4)) == [] and len(disk.places) == slow_disk._TRIED


def test_a_few_slow_moments_of_a_fast_disk_dont_make_it_a_slow_one(model, monkeypatch) -> None:
    times = iter([9.0, 0.001, 0.001, 9.0, 0.001])
    monkeypatch.setattr(slow_disk, "_seconds_to_read", lambda *_: next(times))

    assert list(read_from_a_slow_disk(model, slow=4)) == []
