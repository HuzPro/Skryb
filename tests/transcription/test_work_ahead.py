"""Reading a dictation at every pause while it is still being spoken, with an engine that notes what it is given."""

import threading
import time
from collections.abc import Callable

import numpy as np
import pytest

from skryb.recording.audio_segment import AudioSegment
from skryb.recording.speech_level import boost_quiet_speech
from skryb.transcription.result import TranscriptionResult
from skryb.transcription.work_ahead import TextSoFar, WorkAhead

BLOCK = 1024
KEPT = 2  # blocks after the last sound: 128 ms
ROOM, VOICE = 0.002, 0.2
_WAVE = np.sin(np.arange(BLOCK) * 0.3)


def _block(level: float) -> np.ndarray:
    return (level * _WAVE / np.abs(_WAVE).max()).astype(np.float32)


class Engine:
    """Writes how many blocks it read. While held, a run goes on until it is told to stop, and then until it may end."""

    def __init__(self) -> None:
        self.read: list[AudioSegment] = []
        self.dropped: list[bool] = []
        self.held = False
        self.may_end = threading.Event()
        self.may_end.set()
        self.broken = False
        self.seconds = 0.0
        self.began_at: list[float] = []
        self.ended_at: list[float] = []
        self._began = threading.Condition()

    def __call__(self, audio: AudioSegment, so_far: TextSoFar) -> TranscriptionResult:
        with self._began:
            self.read.append(AudioSegment(audio.data.copy(), audio.sample_rate))
            self.began_at.append(time.perf_counter())
            self._began.notify_all()
        if self.broken:
            self.broken = False
            raise RuntimeError("the graphics card is gone")
        while self.held and not so_far.drop.value:
            time.sleep(0.001)
        self.may_end.wait(timeout=10)
        time.sleep(self.seconds)
        self.dropped.append(bool(so_far.drop.value))
        self.ended_at.append(time.perf_counter())
        return TranscriptionResult(f"{audio.sample_count // BLOCK} blocks", "en", 1.0, 0.1)

    def wait_for_runs(self, count: int) -> None:
        with self._began:
            assert self._began.wait_for(lambda: len(self.read) >= count, timeout=10)

    @property
    def lengths(self) -> list[int]:
        return [audio.sample_count // BLOCK for audio in self.read]


class Dictation:
    """A microphone and a stop key around the worker, as the use case has them."""

    def __init__(
        self, engine: Engine, prepare: Callable[[AudioSegment], AudioSegment] = lambda audio: audio, tail: float = 0.0,
        only_at_pauses: bool = False, may_read: Callable[[], bool] = lambda: True,
    ) -> None:
        self.ahead = WorkAhead(engine, prepare, tail=tail, only_at_pauses=only_at_pauses, may_read=may_read)
        self.ahead.start()
        self.recording: list[np.ndarray] = []

    def hear(self, level: float, blocks: int) -> None:
        for _ in range(blocks):
            self.recording.append(_block(level))
            self.ahead.feed(self.recording[-1])

    def stop(self) -> tuple[AudioSegment, str]:
        self.ahead.finish()
        audio = self.ahead.cut(AudioSegment(np.concatenate(self.recording), 16000))
        return audio, self.ahead.text().text


def _still_working() -> bool:
    return any(thread.name == "work-ahead" for thread in threading.enumerate())


def test_the_text_made_at_the_last_pause_is_the_answer_however_long_the_speaker_waits_with_the_stop_key() -> None:
    engine = Engine()
    dictation = Dictation(engine)

    dictation.hear(VOICE, 15)
    dictation.hear(ROOM, KEPT)
    engine.wait_for_runs(1)
    dictation.hear(ROOM, 40)
    audio, text = dictation.stop()

    assert text == "17 blocks"
    assert engine.lengths == [17]
    assert np.array_equal(audio.data, engine.read[0].data)


def test_words_after_the_last_pause_are_read_too_and_the_run_they_made_stale_is_dropped() -> None:
    engine = Engine()
    engine.held = True
    dictation = Dictation(engine)

    dictation.hear(VOICE, 15)
    dictation.hear(ROOM, KEPT)
    engine.wait_for_runs(1)
    dictation.hear(VOICE, 4)
    dictation.ahead.finish()
    engine.held = False
    audio, text = dictation.stop()

    assert text == "21 blocks"
    assert engine.dropped == [True, False]
    assert np.array_equal(audio.data, engine.read[-1].data)


def test_someone_who_never_pauses_is_read_every_second_and_a_half() -> None:
    engine = Engine()
    dictation = Dictation(engine)

    dictation.hear(VOICE, 24)
    engine.wait_for_runs(1)
    dictation.hear(VOICE, 24)
    engine.wait_for_runs(2)

    assert engine.lengths == [24, 48]
    dictation.ahead.cancel(wait=True)


def test_an_engine_that_reads_only_at_pauses_waits_for_one_and_stops_as_soon_as_the_speaker_goes_on() -> None:
    engine = Engine()
    engine.held = True
    dictation = Dictation(engine, only_at_pauses=True)

    dictation.hear(VOICE, 60)
    dictation.hear(ROOM, KEPT)
    engine.wait_for_runs(1)
    dictation.hear(VOICE, 5)
    engine.held = False
    dictation.hear(ROOM, KEPT)
    engine.wait_for_runs(2)
    _, text = dictation.stop()

    assert text == "69 blocks"
    assert engine.lengths == [62, 69]
    assert engine.dropped == [True, False]


def test_nothing_is_read_while_an_older_dictation_needs_the_engine_and_all_of_it_from_the_next_block_on() -> None:
    engine, engine_is_free = Engine(), []
    dictation = Dictation(engine, may_read=lambda: bool(engine_is_free))

    dictation.hear(VOICE, 40)
    dictation.hear(ROOM, KEPT)
    time.sleep(0.1)
    assert engine.read == []
    engine_is_free.append(True)
    dictation.hear(ROOM, 1)
    engine.wait_for_runs(1)
    _audio, text = dictation.stop()

    assert text == "42 blocks"
    assert engine.lengths == [42]


def test_a_recording_that_was_never_read_along_is_read_after_the_stop_key() -> None:
    engine = Engine()
    dictation = Dictation(engine, may_read=lambda: False)

    dictation.hear(VOICE, 40)
    _audio, text = dictation.stop()

    assert text == "40 blocks"
    assert engine.lengths == [40]


def test_a_slow_card_gets_as_long_a_rest_as_each_run_took() -> None:
    engine = Engine()
    engine.seconds = 0.2
    dictation = Dictation(engine)

    dictation.hear(VOICE, 15)
    dictation.hear(ROOM, KEPT)
    engine.wait_for_runs(1)
    dictation.hear(VOICE, 5)
    dictation.hear(ROOM, KEPT)
    engine.wait_for_runs(2)

    assert engine.began_at[1] - engine.ended_at[0] > 0.1
    dictation.ahead.cancel(wait=True)


def test_a_paused_recording_is_read_at_once_and_the_stop_key_does_not_wait_for_more() -> None:
    engine = Engine()
    dictation = Dictation(engine, tail=60.0)

    dictation.hear(VOICE, 15)
    dictation.ahead.set_paused(True)
    engine.wait_for_runs(1)
    pressed_at = time.monotonic()
    _, text = dictation.stop()

    assert text == "15 blocks"
    assert engine.lengths == [15]
    assert time.monotonic() - pressed_at < 30


def test_the_stop_key_waits_until_the_last_word_has_rung_out() -> None:
    dictation = Dictation(Engine(), tail=60.0)
    dictation.hear(VOICE, 15)

    stopping = threading.Thread(target=dictation.ahead.finish)
    stopping.start()
    dictation.hear(VOICE, 1)
    dictation.hear(ROOM, KEPT)
    stopping.join(timeout=10)

    assert not stopping.is_alive()
    assert dictation.stop()[1] == "18 blocks"


def test_a_word_that_had_not_arrived_from_the_microphone_at_the_stop_key_is_kept() -> None:
    dictation = Dictation(Engine(), tail=60.0)
    dictation.hear(VOICE, 15)
    dictation.hear(ROOM, KEPT)

    stopping = threading.Thread(target=dictation.ahead.finish)
    stopping.start()
    stopping.join(timeout=0.2)
    assert stopping.is_alive()
    dictation.hear(VOICE, 2)
    dictation.hear(ROOM, KEPT)
    stopping.join(timeout=10)

    assert not stopping.is_alive()
    assert dictation.stop()[1] == "21 blocks"


def test_a_microphone_that_sends_nothing_more_holds_the_stop_key_up_for_the_tail_and_no_longer() -> None:
    dictation = Dictation(Engine(), tail=0.05)
    dictation.hear(VOICE, 15)
    dictation.hear(ROOM, KEPT)

    assert dictation.stop()[1] == "17 blocks"


def test_cancelling_drops_the_run_under_way_and_waits_for_its_end_only_when_the_engine_is_about_to_go() -> None:
    engine = Engine()
    engine.held = True
    engine.may_end.clear()
    dictation = Dictation(engine)
    dictation.hear(VOICE, 15)
    dictation.hear(ROOM, KEPT)
    engine.wait_for_runs(1)

    dictation.ahead.cancel()
    assert _still_working()
    engine.may_end.set()
    dictation.ahead.cancel(wait=True)

    assert engine.dropped == [True]
    assert not _still_working()


def test_a_run_that_fails_while_they_talk_costs_no_words() -> None:
    engine = Engine()
    engine.broken = True
    dictation = Dictation(engine)

    dictation.hear(VOICE, 15)
    dictation.hear(ROOM, KEPT)
    engine.wait_for_runs(1)
    dictation.hear(VOICE, 5)
    dictation.hear(ROOM, 5)

    assert dictation.stop()[1] == "24 blocks"


def test_quiet_speech_is_made_as_loud_for_every_run_as_for_the_whole_recording_in_one_go() -> None:
    engine = Engine()
    dictation = Dictation(engine, boost_quiet_speech)
    for runs, level in enumerate((0.02, 0.04, 0.031, 0.06, 0.05), start=1):
        dictation.hear(level, 15)
        dictation.hear(ROOM, KEPT)
        engine.wait_for_runs(runs)
    dictation.stop()

    recording = np.concatenate(dictation.recording)
    assert engine.lengths == [17, 34, 51, 68, 85]
    for run in engine.read:
        in_one_go = boost_quiet_speech(AudioSegment(recording[:run.sample_count], 16000))
        assert np.array_equal(run.data, in_one_go.data)


def test_a_loud_key_click_after_the_end_does_not_turn_quiet_speech_down() -> None:
    engine = Engine()
    dictation = Dictation(engine, boost_quiet_speech)
    dictation.hear(0.04, 20)
    dictation.ahead.finish()
    dictation.hear(0.5, 1)

    audio, text = dictation.stop()

    assert text == "20 blocks"
    assert np.array_equal(engine.read[-1].data, boost_quiet_speech(audio).data)


@pytest.mark.parametrize(("heard", "kept"), [
    pytest.param([(ROOM, 10), (VOICE, 30), (ROOM, 20)], 40 + KEPT, id="silence after the last word goes"),
    pytest.param([(ROOM, 10), (VOICE, 30), (ROOM, 5), (0.012, 6), (ROOM, 20)], 51 + KEPT, id="soft last words stay"),
    pytest.param([(0.005, 10), (VOICE, 30), (0.005, 5), (0.0125, 6), (0.005, 20)], 51 + KEPT, id="soft last words stay beside a fan"),
    pytest.param([(ROOM, 10), (1.0, 1), (0.02, 40), (ROOM, 20)], 51 + KEPT, id="a knock does not make quiet speech silence"),
    pytest.param([(0.05, 60)], 60, id="a steady hum counts as sound, so all of it stays"),
    pytest.param([(0.05, 20), (0.08, 30), (0.05, 20)], 70, id="nothing is cut when speech is barely louder than a fan"),
    pytest.param([(ROOM, 10), (VOICE, 30), (ROOM, 20), (0.6, 1)], 61, id="a key click keeps everything said before it"),
    pytest.param([(0.0, 50)], 50, id="a dead microphone's zeros are left as they are"),
    pytest.param([(VOICE, 30), (0.0, 30)], 30 + KEPT, id="a microphone that mutes itself between words"),
    pytest.param([(VOICE, 1)], 1, id="a tap shorter than the silence it ends in"),
    pytest.param([(ROOM, 10), *[(VOICE, 20), (ROOM, 9)] * 320, (ROOM, 90)], 10 + 29 * 320 - 9 + KEPT, id="ten minutes with pauses"),
])
def test_what_is_kept_of_a_recording_ends_shortly_after_its_last_sound(heard: list[tuple[float, int]], kept: int) -> None:
    ahead = WorkAhead(Engine(), tail=0.0)
    blocks = [_block(level) for level, count in heard for _ in range(count)]

    for block in blocks:
        ahead.feed(block)
    ahead.finish()

    assert ahead.cut(AudioSegment(np.concatenate(blocks), 16000)).sample_count == kept * BLOCK
