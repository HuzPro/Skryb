"""A video or audio file transcribed as a meeting, with fake decoding and fake models: no Windows, no GPU."""

import threading
import time
from collections.abc import Callable, Iterator, Sequence
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest
import soundfile
from PIL import Image

from skryb.meetings import file_session
from skryb.meetings.capture import RATE
from skryb.meetings.file_session import FileSession
from skryb.meetings.media_file import MediaFileError
from skryb.meetings.thumbnail import THUMBNAIL_JPG, Grab
from skryb.meetings.transcript import Event, Transcript
from skryb.people.terms import Term
from skryb.transcription.native_qwen3_asr_adapter import _LONG_CLIP_PIECE_SECONDS
from skryb.transcription.openvino_qwen3_asr_adapter import HINDI_PIECE_SECONDS
from tests.meetings.fakes import PHRASES, FakeModels, no_thumbnail, silence, talk, video_frame, voice

_WAIT_SECONDS = 10.0


def _two_people(turns: int) -> np.ndarray:
    """Two voices taking turns, each turn 2 s of speech and 1 s of quiet."""
    return np.concatenate([np.concatenate([voice(turn % 2, 2), silence(1)]) for turn in range(turns)])


class Rig:
    def __init__(self, tmp_path: Path, audio: np.ndarray | Exception, models: FakeModels | None = None,
                 decode_progress_calls: int = 3, gate: threading.Event | None = None, grab: Grab = no_thumbnail) -> None:
        self.events: list[Event] = []
        self.done = threading.Event()
        self.models = models or FakeModels()
        self.source = tmp_path / "Q3 planning – ٹیم.mp4"
        self.source.write_bytes(b"not read: the decoder is a fake")
        self._audio, self._calls, self._gate = audio, decode_progress_calls, gate
        self.session = FileSession(
            tmp_path / "Meetings" / "2026-10-29 14-05 Q3 planning", datetime(2026, 10, 29, 14, 5),
            source=self.source, models=self.models, people=tmp_path / "people.json",
            publish=self.events.append, on_done=lambda _session: self.done.set(), decode=self._decode,
            grab_thumbnail=grab,
        )

    def _decode(self, path: Path, progress: Callable[[float], None], cancelled: Callable[[], bool]) -> list[np.ndarray]:
        assert path == self.source
        for call in range(self._calls):
            progress((call + 1) / self._calls)
        if isinstance(self._audio, Exception):
            raise self._audio
        if self._gate is not None:
            self._gate.wait(_WAIT_SECONDS)
        return [self._audio]

    def run(self, wait: float = _WAIT_SECONDS) -> None:
        self.session.start()
        self.session.begin()
        assert self.done.wait(wait)

    def statuses(self) -> list[tuple[str, float | None]]:
        return [(e["status"], e["progress"]) for e in self.events if e["type"] == "status"]


def test_a_file_with_two_voices_becomes_a_meeting_with_a_line_per_turn(tmp_path: Path) -> None:
    rig = Rig(tmp_path, _two_people(4))

    rig.run()

    saved = Transcript.load(rig.session.folder)
    assert [(e.key, e.text) for e in saved.entries] == [
        ("them:0", PHRASES[0]), ("them:1", PHRASES[1]), ("them:0", PHRASES[0]), ("them:1", PHRASES[1]),
    ]
    sound, rate = soundfile.read(rig.session.folder / "them.flac")
    assert rate == RATE and len(sound) == 12 * RATE
    assert saved.seconds == 12.0 and saved.entries[-1].end < 12.0
    assert rig.events[-1]["seconds"] == 12.0
    assert rig.session.status == "Saved" and rig.session.warning is None
    assert rig.models.finished  # the labeller may look far ahead: all of the sound is there
    assert rig.models.released == 1


def test_a_talk_without_a_pause_is_cut_where_the_speaker_draws_breath_and_all_of_it_is_heard_once(tmp_path: Path) -> None:
    sound = talk(1, 60, breaths=(24.3, 48.9))
    rig = Rig(tmp_path, sound)
    heard: list[np.ndarray] = []
    rig.models.transcribe = lambda audio, _context: heard.append(audio) or PHRASES[1]

    rig.run()

    ends = np.cumsum([len(audio) for audio in heard]) / RATE
    assert len(ends) == 3 and 24.3 < ends[0] <= 24.5 and 48.9 < ends[1] <= 49.1
    np.testing.assert_array_equal(np.concatenate(heard), sound)


def test_a_speaker_is_heard_in_whole_lines_with_the_short_pauses_between_their_sentences(tmp_path: Path) -> None:
    sentence = np.concatenate([voice(0, 5), silence(1.2)])
    rig = Rig(tmp_path, np.concatenate([sentence, sentence, sentence, silence(1), sentence, sentence]))
    heard: list[float] = []
    rig.models.transcribe = lambda audio, _context: heard.append(round(len(audio) / RATE, 2)) or PHRASES[0]

    rig.run()

    assert heard == [17.4, 11.2]
    assert [(e.start, e.end) for e in Transcript.load(rig.session.folder).entries] == [(0.0, 17.4), (19.6, 30.8)]


def test_every_engine_takes_a_files_longest_line_in_one_piece() -> None:
    assert file_session._LONGEST_LINE_SECONDS < min(HINDI_PIECE_SECONDS, _LONG_CLIP_PIECE_SECONDS)


def test_progress_goes_from_reading_through_transcribing_to_saved(tmp_path: Path) -> None:
    rig = Rig(tmp_path, _two_people(4))

    rig.run()

    statuses = rig.statuses()
    order = [status for status, _ in statuses]
    assert order[0] == "Reading the file" and order[-1] == "Saved"
    assert order.index("Loading models") < order.index("Transcribing")
    transcribing = [progress for status, progress in statuses if status == "Transcribing"]
    assert transcribing == sorted(transcribing) and transcribing[-1] == 1.0
    assert all(e["source"] == "Q3 planning – ٹیم.mp4" for e in rig.events if e["type"] == "status")


def test_the_first_line_is_written_while_the_file_is_still_being_read(tmp_path: Path) -> None:
    rig = Rig(tmp_path, np.zeros(0, np.float32))
    line_written = threading.Event()
    transcribe = rig.models.transcribe
    seen_in_time: list[bool] = []

    def heard(audio: np.ndarray, context: str | None) -> str:
        line_written.set()
        return transcribe(audio, context)

    def decode(_path: Path, **_callbacks: object) -> Iterator[np.ndarray]:
        yield _two_people(2)
        yield _two_people(2)
        seen_in_time.append(line_written.wait(_WAIT_SECONDS))
        yield _two_people(2)

    rig.models.transcribe = heard
    rig.session._decode = decode
    rig.run()

    assert seen_in_time == [True]
    assert [e.text for e in Transcript.load(rig.session.folder).entries] == [PHRASES[0], PHRASES[1]] * 3


class _ToldAhead(FakeModels):
    """A model that writes several lines at once: each line it is asked for has to be the one it was told comes next."""

    def __init__(self, ahead: int = 15) -> None:
        super().__init__(ahead=ahead)
        self._next: np.ndarray | None = None

    def transcribe(self, audio: np.ndarray, terms: Sequence[Term]) -> str:
        assert self._next is None or audio is self._next
        self._next = self._expected[0] if self._expected else None
        return super().transcribe(audio, terms)


def test_a_model_that_writes_several_lines_at_once_knows_what_follows_and_the_lines_stay_in_order(tmp_path: Path) -> None:
    rig = Rig(tmp_path, _two_people(1200), models=_ToldAhead(15))

    rig.run(wait=120)

    assert [entry.text for entry in Transcript.load(rig.session.folder).entries] == [PHRASES[0], PHRASES[1]] * 600
    assert rig.models.known == [0, 2, 4, 6, 8, 10, 12, 14] + [15] * (1200 - 8 - 15) + list(range(14, -1, -1))
    transcribing = [progress for status, progress in rig.statuses() if status == "Transcribing"]
    assert transcribing == sorted(transcribing) and transcribing[-1] == 1.0


def test_the_first_text_waits_for_no_other_line_even_with_a_model_that_writes_several_at_once(tmp_path: Path) -> None:
    rig = Rig(tmp_path, np.zeros(0, np.float32), models=_ToldAhead())
    first_shown = threading.Event()
    shown_in_time: list[bool] = []
    rig.session.transcript.add = lambda *line, add=rig.session.transcript.add: (add(*line), first_shown.set())

    def decode(_path: Path, **_callbacks: object) -> Iterator[np.ndarray]:
        yield _two_people(2)
        yield silence(1)
        shown_in_time.append(first_shown.wait(_WAIT_SECONDS))
        yield _two_people(2)

    rig.session._decode = decode
    rig.run()

    assert shown_in_time == [True] and rig.models.known[0] == 0


def test_lines_that_could_wait_for_more_are_written_while_the_rest_of_the_file_is_still_being_read(tmp_path: Path) -> None:
    rig = Rig(tmp_path, np.zeros(0, np.float32), models=_ToldAhead())
    written: list[int] = []

    def decode(_path: Path, **_callbacks: object) -> Iterator[np.ndarray]:
        yield _two_people(6)
        yield silence(1)
        deadline = time.monotonic() + _WAIT_SECONDS
        while len(rig.models.known) < 5 and time.monotonic() < deadline:
            time.sleep(0.005)
        written.append(len(rig.models.known))
        yield _two_people(2)

    rig.session._decode = decode
    rig.run()

    assert written[0] >= 5
    assert [entry.text for entry in Transcript.load(rig.session.folder).entries][:6] == [PHRASES[0], PHRASES[1]] * 3


def test_cancelling_while_only_lines_already_heard_are_left_ends_with_the_line_under_way(tmp_path: Path) -> None:
    rig = Rig(tmp_path, _two_people(12), models=_ToldAhead())
    transcribe = rig.models.transcribe

    def cancelled_at_the_sixth(audio: np.ndarray, context: str | None) -> str:
        if len(rig.models.known) == 5:
            rig.session._cancel.set()
        return transcribe(audio, context)

    rig.models.transcribe = cancelled_at_the_sixth
    rig.run()

    assert len(Transcript.load(rig.session.folder).entries) == 6
    assert rig.session.warning == "You cancelled this. Everything written so far is saved."


def test_an_hour_long_file_publishes_progress_in_steps_not_for_every_block(tmp_path: Path) -> None:
    rig = Rig(tmp_path, _two_people(1200), decode_progress_calls=5000)  # an hour, 1,200 turns

    rig.run(wait=120)

    statuses = rig.statuses()
    assert len(Transcript.load(rig.session.folder).entries) == 1200
    assert len([s for s in statuses if s[0] == "Reading the file"]) <= 102
    assert len([s for s in statuses if s[0] == "Transcribing"]) <= 102


def test_cancelling_keeps_the_lines_so_far_and_says_so(tmp_path: Path) -> None:
    rig = Rig(tmp_path, _two_people(400))
    original = rig.models.transcribe
    count = 0

    def slow(audio: np.ndarray, context: str | None) -> str:
        nonlocal count
        count += 1
        if count == 5:
            threading.Thread(target=rig.session.stop).start()
        return original(audio, context)

    rig.models.transcribe = slow
    rig.run()

    saved = Transcript.load(rig.session.folder)
    assert 5 <= len(saved.entries) < 400
    assert saved.seconds == 1200.0  # all of the file's sound was read by then, and it plays
    assert rig.session.status == "Saved"
    assert rig.session.warning == "You cancelled this. Everything written so far is saved."
    assert rig.models.released == 1


def test_cancelling_while_the_file_is_read_saves_an_empty_meeting_without_loading_the_models(tmp_path: Path) -> None:
    gate = threading.Event()
    rig = Rig(tmp_path, _two_people(3), gate=gate)
    rig.session.start()
    rig.session.begin()
    stopper = threading.Thread(target=rig.session.stop)
    stopper.start()
    gate.set()
    stopper.join(_WAIT_SECONDS)

    assert rig.done.wait(_WAIT_SECONDS)
    assert rig.models.loaded == []
    assert Transcript.load(rig.session.folder).entries == []


@pytest.mark.parametrize(("audio", "warning"), [
    (MediaFileError("Windows stopped partway through reading the sound."), "Windows stopped partway through reading the sound."),
    (np.zeros(0, np.float32), "Q3 planning – ٹیم.mp4 has no sound to transcribe."),
])
def test_a_file_that_cant_be_transcribed_ends_saved_with_the_reason(tmp_path: Path, audio, warning: str) -> None:
    rig = Rig(tmp_path, audio)

    rig.run()

    assert rig.session.status == "Saved"
    assert rig.session.warning == warning
    assert rig.models.released == 1
    assert rig.events[-1]["warning"] == warning


def test_a_model_that_fails_to_load_is_reported_and_the_sound_is_still_saved(tmp_path: Path) -> None:
    rig = Rig(tmp_path, _two_people(2), models=FakeModels(fails=RuntimeError("hipMalloc: out of memory")))

    rig.run()

    assert rig.session.warning == (
        "Skryb stopped partway through the file. There isn't enough graphics memory. "
        "Close a game or another program that uses it, then try again."
    )
    assert (rig.session.folder / "them.flac").exists()


def test_lines_the_model_wasnt_there_for_are_written_with_the_next_ones(tmp_path: Path) -> None:
    rig = Rig(tmp_path, _two_people(4), models=FakeModels(missing=3))

    rig.run()

    assert [entry.text for entry in rig.session.transcript.entries] == [PHRASES[0], PHRASES[1]] * 2
    assert rig.session.warning is None


def test_a_file_whose_model_never_comes_back_ends_with_the_reason(tmp_path: Path) -> None:
    rig = Rig(tmp_path, _two_people(4), models=FakeModels(missing=float("inf")))

    rig.run()

    assert rig.session.status == "Saved"
    assert rig.session.warning == "Skryb stopped partway through the file. Not enough graphics memory."


def test_when_the_processor_takes_over_during_a_file_the_window_is_told_and_all_of_it_is_written(tmp_path: Path) -> None:
    took_over = "Your graphics card couldn't run the model, so your processor took over. There isn't enough graphics memory."
    rig = Rig(tmp_path, _two_people(4), models=FakeModels(news=took_over))

    rig.run()

    assert [entry.text for entry in rig.session.transcript.entries] == [PHRASES[0], PHRASES[1]] * 2
    assert rig.session.status == "Saved" and rig.session.warning == took_over


def test_the_state_names_the_file_and_its_progress(tmp_path: Path) -> None:
    rig = Rig(tmp_path, _two_people(2))
    rig.run()

    state = rig.session.state()

    assert state["source"] == "Q3 planning – ٹیم.mp4"
    assert state["status"] == "Saved" and state["id"] == "2026-10-29 14-05 Q3 planning"


def test_a_video_s_thumbnail_is_beside_its_transcript_by_the_time_the_meeting_is_saved(tmp_path: Path) -> None:
    rig = Rig(tmp_path, _two_people(2), grab=video_frame)

    rig.run()

    assert sorted(p.name for p in rig.session.folder.iterdir()) == ["them.flac", THUMBNAIL_JPG, "transcript.json", "transcript.md"]


def test_a_file_without_a_thumbnail_is_transcribed_as_usual(tmp_path: Path) -> None:
    rig = Rig(tmp_path, _two_people(2), grab=no_thumbnail)

    rig.run()

    assert not (rig.session.folder / THUMBNAIL_JPG).exists()
    assert len(Transcript.load(rig.session.folder).entries) == 2
    assert rig.session.status == "Saved" and rig.session.warning is None


@pytest.mark.parametrize("failure", [OSError("0x8004B200"), RuntimeError("the Shell crashed"), MemoryError()])
def test_a_thumbnail_that_fails_never_breaks_the_transcription(tmp_path: Path, failure: Exception) -> None:
    def broken(_path: Path, _size: int) -> Image.Image:
        raise failure

    rig = Rig(tmp_path, _two_people(4), grab=broken)

    rig.run()

    assert [e.text for e in Transcript.load(rig.session.folder).entries] == [PHRASES[0], PHRASES[1]] * 2
    assert rig.session.status == "Saved" and rig.session.warning is None
    assert not (rig.session.folder / THUMBNAIL_JPG).exists()


def test_a_thumbnail_that_hangs_holds_up_neither_the_lines_nor_the_saved_meeting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(file_session, "_THUMBNAIL_WAIT_SECONDS", 0.05)
    release = threading.Event()

    def hung(path: Path, size: int) -> Image.Image:
        release.wait(_WAIT_SECONDS)
        return video_frame(path, size)

    rig = Rig(tmp_path, _two_people(4), grab=hung)

    rig.run()
    lines = len(Transcript.load(rig.session.folder).entries)
    release.set()

    assert lines == 4 and rig.session.status == "Saved"
