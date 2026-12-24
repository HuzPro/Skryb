"""What somebody says is on disk while they still talk, and stays there only if Skryb closes before its text is there."""

import errno
import io
import os
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from skryb.core import text_file
from skryb.recording import unfinished
from skryb.recording.audio_segment import AudioSegment
from skryb.recording.unfinished import UnfinishedRecording, bring_back, delete_unfinished, unfinished_file
from tests.fakes.locked_files import scan_new_files

RATE = 16000
BLOCK = 1024
AN_EARLIER_START, THIS_START = "20261222T091500Z-9f8e7d6c", "20261223T143000Z-0a1b2c3d"
A_MOMENT = 0.01
LONG_ENOUGH_TO_SEE_NOTHING_HAPPEN = 0.15


def _sound(seconds: float, after: float = 0.0) -> np.ndarray:
    """Sound that tells for every sample when it was said, which 16 bits hold exactly."""
    first = round(after * RATE)
    return ((np.arange(first, first + round(seconds * RATE)) % 30011) - 15005).astype(np.float32) / 32768


def _say(recording: UnfinishedRecording, sound: np.ndarray) -> None:
    for start in range(0, sound.size, BLOCK):
        recording.feed(sound[start:start + BLOCK])


def _on_disk(path: Path) -> np.ndarray:
    return np.fromfile(path, "<i2") / np.float32(32768) if path.exists() else np.empty(0, np.float32)


def _until(happened: Callable[[], bool]) -> None:
    deadline = time.monotonic() + 10
    while not happened():
        assert time.monotonic() < deadline, "it never happened"
        time.sleep(0.001)


def _begin(folder: Path, **settings: object) -> tuple[UnfinishedRecording, Path]:
    path = unfinished_file(folder, THIS_START)
    recording = UnfinishedRecording(path, **{"piece_seconds": A_MOMENT, **settings})
    recording.start()
    return recording, path


def _left_behind(folder: Path, sound: np.ndarray, at: datetime, start: str = AN_EARLIER_START) -> Path:
    path = folder / "unfinished" / f"{start}-{at:%Y%m%dT%H%M%S%f}.pcm"
    path.parent.mkdir(exist_ok=True)
    path.write_bytes((sound * 32768).astype("<i2").tobytes())
    os.utime(path, (at.timestamp(), at.timestamp()))
    return path


class History:
    """Takes what comes back, as SessionDiagnostics does."""

    def __init__(self, folder: Path) -> None:
        self._folder = folder
        self.entries: list[tuple[AudioSegment, datetime]] = []
        self.has_room = True

    def save(self, audio: AudioSegment, at: datetime) -> Path | None:
        if not self.has_room:
            return None
        self.entries.append((audio, at))
        saved = self._folder / f"{len(self.entries):04d}.flac"
        saved.write_bytes(b"fLaC")
        return saved


def test_what_is_said_is_on_disk_piece_by_piece_while_somebody_still_talks(tmp_path: Path) -> None:
    recording, path = _begin(tmp_path)
    said = _sound(7.5)

    _say(recording, said[:2 * RATE])
    _until(lambda: _on_disk(path).size == 2 * RATE)
    _say(recording, said[2 * RATE:])
    _until(lambda: _on_disk(path).size == said.size)

    assert np.array_equal(_on_disk(path), said)
    recording.discard()
    _until(lambda: not path.exists())


def test_the_last_piece_of_a_long_recording_costs_no_more_than_the_first_as_nothing_is_written_twice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    written: list[int] = []

    class Disk(io.BufferedWriter):
        def write(self, data: bytes) -> int:
            written.append(len(data))
            return super().write(data)

    monkeypatch.setattr(Path, "open", lambda path, mode: Disk(io.FileIO(path, mode.replace("b", ""))))
    monkeypatch.setattr(unfinished, "put_on_disk", lambda file: file.flush())
    recording, path = _begin(tmp_path)
    piece = _sound(0.25)

    for pieces in range(1, 41):
        recording.feed(piece)
        _until(lambda pieces=pieces: len(written) == pieces)

    assert set(written) == {piece.size * 2}
    recording.leave(10)
    assert path.stat().st_size == sum(written)


def test_a_pause_writes_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pieces: list[int] = []
    monkeypatch.setattr(unfinished, "put_on_disk", lambda file: (pieces.append(file.tell()), file.flush()))
    recording, path = _begin(tmp_path)
    _say(recording, _sound(1.0))
    _until(lambda: _on_disk(path).size == RATE)
    before = len(pieces)

    time.sleep(LONG_ENOUGH_TO_SEE_NOTHING_HAPPEN)
    assert len(pieces) == before

    _say(recording, _sound(1.0, after=1.0))
    recording.leave(10)
    assert np.array_equal(_on_disk(path), _sound(2.0))


def test_what_goes_into_a_password_box_never_touches_the_disk(tmp_path: Path) -> None:
    recording, path = _begin(tmp_path, secret=lambda: True)

    _say(recording, _sound(3.0))
    time.sleep(LONG_ENOUGH_TO_SEE_NOTHING_HAPPEN)
    recording.end()
    time.sleep(LONG_ENOUGH_TO_SEE_NOTHING_HAPPEN)

    assert not path.parent.exists()
    assert not recording.leave(10)


@pytest.mark.parametrize("piece_seconds", [A_MOMENT, 60.0])
def test_a_recording_that_ends_in_a_password_box_goes_at_the_stop_key_without_a_word(
    tmp_path: Path, app_caplog: pytest.LogCaptureFixture, piece_seconds: float,
) -> None:
    written = threading.Event()
    asked: list[bool] = []

    def secret() -> bool:
        asked.append(written.is_set())
        return written.is_set()

    recording, path = _begin(tmp_path, secret=secret, piece_seconds=piece_seconds)
    _until(lambda: asked == [False])
    _say(recording, _sound(2.0))
    if piece_seconds == A_MOMENT:
        _until(path.exists)
    written.set()

    recording.end()

    _until(lambda: asked == [False, True])
    _until(lambda: not path.exists())
    assert not recording.leave(10)
    time.sleep(LONG_ENOUGH_TO_SEE_NOTHING_HAPPEN)
    assert not path.exists()
    assert app_caplog.records == []


def test_whoever_keeps_a_recording_can_wait_until_it_is_known_whether_it_ended_in_a_password_box(tmp_path: Path) -> None:
    looks, box_answers = iter([False, True]), threading.Event()

    def slow_box() -> bool:
        in_one = next(looks)
        return in_one and box_answers.wait(10)

    recording, _path = _begin(tmp_path, secret=slow_box, piece_seconds=60.0)
    _say(recording, _sound(2.0))
    recording.end()
    assert not recording.was_secret(wait=False)

    threading.Timer(0.05, box_answers.set).start()
    assert recording.was_secret()
    recording.discard()
    assert recording.was_secret()


def test_a_full_disk_makes_nobody_forget_that_a_recording_ended_in_a_password_box(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, app_caplog: pytest.LogCaptureFixture,
) -> None:
    looks = iter([False, True])
    monkeypatch.setattr(unfinished, "put_on_disk", MagicMock(side_effect=OSError(errno.ENOSPC, "No space left on device")))
    recording, _path = _begin(tmp_path, secret=lambda: next(looks))
    _say(recording, _sound(2.0))
    _until(lambda: app_caplog.records != [])

    recording.end()

    assert recording.was_secret()


def test_switching_off_save_my_dictations_in_the_middle_of_one_deletes_what_is_on_disk(tmp_path: Path) -> None:
    saving = [True]
    recording, path = _begin(tmp_path, wanted=lambda: saving[0])
    _say(recording, _sound(1.0))
    _until(path.exists)

    saving[0] = False

    _until(lambda: not path.exists())
    _say(recording, _sound(1.0, after=1.0))
    recording.end()
    time.sleep(LONG_ENOUGH_TO_SEE_NOTHING_HAPPEN)
    assert not path.exists()


def test_nothing_is_kept_for_somebody_who_does_not_save_their_dictations_and_nobody_looks_at_their_text_box(
    tmp_path: Path,
) -> None:
    looks_at_the_text_box = MagicMock(return_value=False)
    recording, path = _begin(tmp_path, wanted=lambda: False, secret=looks_at_the_text_box)

    _say(recording, _sound(1.0))
    recording.end()
    time.sleep(LONG_ENOUGH_TO_SEE_NOTHING_HAPPEN)

    assert not path.parent.exists()
    assert not recording.leave(10)
    looks_at_the_text_box.assert_not_called()


@pytest.mark.parametrize("pieces_before", [0, 3])
def test_a_full_disk_costs_the_file_and_one_line_in_the_log_and_the_dictation_goes_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, app_caplog: pytest.LogCaptureFixture, pieces_before: int,
) -> None:
    pieces: list[int] = []

    def fill_up(file: io.BufferedWriter) -> None:
        if len(pieces) == pieces_before:
            raise OSError(errno.ENOSPC, "No space left on device")
        file.flush()
        pieces.append(file.tell())

    monkeypatch.setattr(unfinished, "put_on_disk", fill_up)
    recording, path = _begin(tmp_path)
    for piece in range(pieces_before):
        _say(recording, _sound(0.5))
        _until(lambda piece=piece: len(pieces) == piece + 1)

    _say(recording, _sound(0.5))
    _until(lambda: app_caplog.records != [])
    _until(lambda: not path.exists())
    _say(recording, _sound(5.0))
    assert not recording.leave(10)

    time.sleep(LONG_ENOUGH_TO_SEE_NOTHING_HAPPEN)
    assert not path.exists()
    assert ["No space left on device" in record.getMessage() for record in app_caplog.records] == [True]


@pytest.mark.parametrize("stays_open", [False, True])
def test_a_virus_scanner_that_looks_at_the_file_as_the_text_comes_only_delays_its_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, app_caplog: pytest.LogCaptureFixture, stays_open: bool,
) -> None:
    unlink, refused = Path.unlink, []

    def unlink_if_closed(path: Path, missing_ok: bool = False) -> None:
        if stays_open or len(refused) < 5:
            refused.append(path)
            raise PermissionError(13, "The process cannot access the file", str(path))
        unlink(path, missing_ok)

    monkeypatch.setattr(Path, "unlink", unlink_if_closed)
    monkeypatch.setattr(text_file, "_RETRY_SECONDS", 0)
    recording, path = _begin(tmp_path)
    _say(recording, _sound(1.0))
    _until(path.exists)

    recording.discard()

    _until(lambda: app_caplog.records != [] if stays_open else not path.exists())
    assert len(app_caplog.records) == stays_open


def test_the_text_never_waits_for_a_disk_that_hangs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    spinning_up = threading.Event()
    monkeypatch.setattr(unfinished, "put_on_disk", lambda file: spinning_up.wait(10))
    recording, path = _begin(tmp_path)
    _say(recording, _sound(1.0))
    _until(path.exists)

    began = time.monotonic()
    _say(recording, _sound(1.0, after=1.0))
    recording.end()
    recording.discard()
    assert time.monotonic() - began < 1

    spinning_up.set()
    _until(lambda: not path.exists())


def test_closing_skryb_waits_until_the_last_words_are_on_disk_but_not_for_a_disk_that_hangs_and_says_which_it_was(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    recording, path = _begin(tmp_path, piece_seconds=60.0)
    _say(recording, _sound(3.2))
    assert recording.leave(10)
    assert np.array_equal(_on_disk(path), _sound(3.2))

    spinning_up = threading.Event()
    monkeypatch.setattr(unfinished, "put_on_disk", lambda file: spinning_up.wait(10))
    stuck, its_file = _begin(tmp_path / "a drive that has to wake up")
    _say(stuck, _sound(1.0))
    _until(its_file.exists)
    began = time.monotonic()
    assert not stuck.leave(0.1)
    assert time.monotonic() - began < 5
    spinning_up.set()


@pytest.mark.parametrize("seconds", [0.3, 0.4999375, 0.5, 6.0])
def test_a_recording_counts_as_left_for_the_next_start_only_when_that_brings_it_back(tmp_path: Path, seconds: float) -> None:
    recording, _path = _begin(tmp_path)
    _say(recording, _sound(seconds))

    kept = recording.leave(10)

    assert kept is (bring_back(tmp_path, "20261224T080000Z-the-next", History(tmp_path).save) is not None) is (seconds >= 0.5)


def test_everything_left_behind_goes_into_history_in_the_order_it_was_said_and_does_so_once(tmp_path: Path) -> None:
    history, evening = History(tmp_path), datetime(2026, 12, 22, 21, 40, tzinfo=UTC)
    for number, start in enumerate(["20261222T091500Z-9f8e7d6c", "20261222T214500Z-00ff00ff", "20261223T080000Z-12345678"]):
        for minutes in (0, 7):
            _left_behind(tmp_path, _sound(4.0 + number, after=minutes), evening + timedelta(hours=number, minutes=minutes), start)

    newest = bring_back(tmp_path, THIS_START, history.save)

    assert [at for _audio, at in history.entries] == [
        evening + timedelta(hours=hours, minutes=minutes) for hours in range(3) for minutes in (0, 7)
    ]
    assert np.array_equal(history.entries[-1][0].data, _sound(6.0, after=7))
    assert newest == (tmp_path / "0006.flac", 6.0)
    assert list((tmp_path / "unfinished").iterdir()) == []
    assert bring_back(tmp_path, THIS_START, history.save) is None
    assert len(history.entries) == 6


def test_a_dictation_of_this_very_start_is_not_taken_for_one_that_was_left_behind(tmp_path: Path) -> None:
    history = History(tmp_path)
    mine = _left_behind(tmp_path, _sound(2.0), datetime.now(UTC), THIS_START)

    assert bring_back(tmp_path, THIS_START, history.save) is None

    assert mine.exists() and history.entries == []


@pytest.mark.skipif(sys.platform != "win32", reason="Windows tells who still writes a file, and Skryb runs nowhere else")
def test_a_recording_another_skryb_still_writes_stays_with_it_and_comes_back_once_that_one_is_gone(tmp_path: Path) -> None:
    history = History(tmp_path)
    path = _left_behind(tmp_path, _sound(2.0), datetime(2026, 12, 23, 14, 29, tzinfo=UTC))
    other = subprocess.Popen(
        [sys.executable, "-c", "import sys, time; file = open(sys.argv[1], 'ab'); print('talking', flush=True); time.sleep(60)", path],
        stdout=subprocess.PIPE,
    )
    try:
        other.stdout.readline()
        assert bring_back(tmp_path, THIS_START, history.save) is None
        assert path.exists() and history.entries == []
    finally:
        other.kill()
        other.communicate()

    newest = bring_back(tmp_path, THIS_START, history.save)
    assert newest is not None and newest[1] == 2.0
    assert not path.exists() and len(history.entries) == 1


@pytest.mark.parametrize("already_as_skryb_starts", [False, True])
def test_a_virus_scanner_that_looks_at_a_recording_or_at_its_copy_in_history_costs_no_notice_and_brings_nothing_back_twice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, already_as_skryb_starts: bool,
) -> None:
    history = History(tmp_path)
    path = _left_behind(tmp_path, _sound(42.0), datetime(2026, 12, 22, 18, 0, tzinfo=UTC))
    scan_new_files(monkeypatch, *([path] if already_as_skryb_starts else []))

    assert bring_back(tmp_path, THIS_START, history.save) == (tmp_path / "0001.flac", 42.0)

    assert not path.exists()
    assert bring_back(tmp_path, "20261224T080000Z-the-next", history.save) is None
    assert len(history.entries) == 1


def test_one_that_history_has_no_room_for_stays_for_the_next_start(tmp_path: Path) -> None:
    history = History(tmp_path)
    history.has_room = False
    path = _left_behind(tmp_path, _sound(42.0), datetime(2026, 12, 22, 18, 0, tzinfo=UTC))

    assert bring_back(tmp_path, THIS_START, history.save) is None
    assert path.exists()

    history.has_room = True
    assert bring_back(tmp_path, THIS_START, history.save) == (tmp_path / "0001.flac", 42.0)
    assert not path.exists()


@pytest.mark.parametrize("sound", [
    np.empty(0, np.float32), _sound(0.3), np.zeros(12 * RATE, np.float32), np.full(12 * RATE, 2 / 32768, np.float32),
], ids=["an empty file", "a brush of the shortcut", "digital silence", "a muted microphone"])
def test_a_recording_with_nothing_in_it_is_deleted_and_never_mentioned_even_while_a_virus_scanner_looks_at_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sound: np.ndarray,
) -> None:
    history = History(tmp_path)
    path = _left_behind(tmp_path, sound, datetime(2026, 12, 22, 18, 0, tzinfo=UTC))
    scan_new_files(monkeypatch, path)

    assert bring_back(tmp_path, THIS_START, history.save) is None

    assert not path.exists() and history.entries == []


def test_a_recording_cut_off_in_the_middle_of_a_sample_comes_back_up_to_there(tmp_path: Path) -> None:
    history = History(tmp_path)
    path = _left_behind(tmp_path, _sound(5.0), datetime(2026, 12, 22, 18, 0, tzinfo=UTC))
    path.write_bytes(path.read_bytes()[:-1])

    bring_back(tmp_path, THIS_START, history.save)

    assert np.array_equal(history.entries[0][0].data, _sound(5.0)[:-1])


def test_one_that_cannot_be_opened_holds_up_none_of_the_others(
    tmp_path: Path, app_caplog: pytest.LogCaptureFixture,
) -> None:
    history, morning = History(tmp_path), datetime(2026, 12, 22, 8, 0, tzinfo=UTC)
    _left_behind(tmp_path, _sound(3.0), morning)
    (tmp_path / "unfinished" / f"{AN_EARLIER_START}-20261222T090000000000.pcm").mkdir()
    _left_behind(tmp_path, _sound(4.0), morning + timedelta(hours=2))

    newest = bring_back(tmp_path, THIS_START, history.save)

    assert newest is not None and newest[1] == 4.0
    assert [audio.duration_seconds for audio, _at in history.entries] == [3.0, 4.0]
    assert len(app_caplog.records) == 1


def test_deleting_takes_everything_or_only_what_is_older(tmp_path: Path) -> None:
    now = datetime(2026, 12, 23, 14, 30, tzinfo=UTC)
    old, recent = (_left_behind(tmp_path, _sound(1.0), now - timedelta(days=days)) for days in (8, 6))

    delete_unfinished(tmp_path, before=now - timedelta(days=7))
    assert not old.exists() and recent.exists()

    delete_unfinished(tmp_path)
    assert not recent.exists()


def test_without_anything_left_behind_there_is_nothing_to_do(tmp_path: Path) -> None:
    delete_unfinished(tmp_path / "never made")

    assert bring_back(tmp_path / "never made", THIS_START, History(tmp_path).save) is None
