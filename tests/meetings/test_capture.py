import sys
from types import SimpleNamespace

import numpy as np
import pytest

from skryb.meetings.capture import RATE, Capture, Resampler, Track, pick_output


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def stereo_block(rate: int, seconds: float, freq: float = 400.0) -> bytes:
    """400 Hz fits whole cycles in a 10 ms packet, so packets join without a phase jump."""
    t = np.arange(round(rate * seconds)) / rate
    tone = (0.5 * np.sin(2 * np.pi * freq * t)).astype(np.float32)
    return np.column_stack([tone, tone]).tobytes()


def play(track: Track, clock: FakeClock, rate: int, seconds: float) -> None:
    """Deliver audio in 10 ms packets the way WASAPI does."""
    for _ in range(round(seconds / 0.01)):
        clock.now += 0.01
        track.feed(stereo_block(rate, 0.01), rate, 2)


def peak_hz(audio: np.ndarray) -> float:
    spectrum = np.abs(np.fft.rfft(audio))
    return float(np.argmax(spectrum) * RATE / len(audio))


def test_steady_48k_stereo_becomes_16k_mono_of_the_same_duration() -> None:
    clock = FakeClock()
    track = Track(clock)
    track.start()
    play(track, clock, 48000, 10)
    audio = track.read()
    assert abs(len(audio) - 10 * RATE) < 0.05 * RATE
    assert abs(peak_hz(audio[RATE:9 * RATE]) - 400) < 2


def test_a_silent_gap_in_loopback_is_filled_so_later_audio_stays_on_time() -> None:
    clock = FakeClock()
    track = Track(clock)
    track.start()
    play(track, clock, 48000, 3)
    first = track.read()
    clock.now += 7  # nothing plays for 7 s, so WASAPI sends nothing
    play(track, clock, 48000, 2)
    second = track.read()
    total = np.concatenate([first, second])
    assert abs(len(total) - 12 * RATE) < 0.1 * RATE
    gap = total[round(3.2 * RATE):round(9.8 * RATE)]
    assert np.all(gap == 0)
    assert np.abs(total[round(10.2 * RATE):round(11.8 * RATE)]).max() > 0.4


def test_reading_during_a_long_silence_keeps_the_clock_moving() -> None:
    clock = FakeClock()
    track = Track(clock)
    track.start()
    total = 0
    for _ in range(600):  # a minute of 100 ms reads with nothing playing
        clock.now += 0.1
        total += len(track.read())
    assert abs(total - 60 * RATE) <= 0.06 * RATE


def test_an_hour_in_which_nothing_plays_stays_an_hour_long() -> None:
    clock = FakeClock()
    track = Track(clock)
    track.start()
    total = 0
    for _ in range(3600):
        clock.now += 1
        total += len(track.read())
    assert abs(total - 3600 * RATE) <= 0.06 * RATE


def test_a_meeting_goes_on_where_it_was_after_the_pc_slept() -> None:
    clock = FakeClock()
    track = Track(clock)
    track.start()
    play(track, clock, 48000, 3)
    before = track.read()
    play(track, clock, 48000, 0.05)  # not read yet when the PC goes to sleep
    clock.now += 20 * 60
    play(track, clock, 48000, 2)
    after = track.read()
    total = np.concatenate([before, after])
    assert abs(len(total) - 5.05 * RATE) < 0.1 * RATE
    assert np.abs(after[-RATE:]).max() > 0.4


def test_a_pc_that_sleeps_before_the_first_read_loses_nothing_said_before() -> None:
    clock = FakeClock()
    track = Track(clock)
    track.start()
    play(track, clock, 48000, 4)  # the speaker models are still loading, so nobody reads
    clock.now += 20 * 60
    audio = track.read()
    assert abs(len(audio) - 4 * RATE) < 0.1 * RATE
    assert np.abs(audio[:RATE]).max() > 0.4


@pytest.mark.parametrize("broken", [np.nan, np.inf, -np.inf, 1e20, -3e38, 5e4])
def test_a_sample_from_the_driver_that_is_no_sound_leaves_the_rest_of_the_meeting_as_it_was(broken: float) -> None:
    recorded = []
    for sample in (0.0, broken):
        clock = FakeClock()
        track = Track(clock)
        track.start()
        clock.now += 1
        block = np.frombuffer(stereo_block(48000, 1), np.float32).copy()
        block[1001] = sample
        track.feed(block.tobytes(), 48000, 2)
        recorded.append(track.read())

    np.testing.assert_array_equal(recorded[1], recorded[0])


def test_steady_audio_is_never_padded() -> None:
    clock = FakeClock()
    track = Track(clock)
    track.start()
    pieces = []
    for _ in range(300):  # 30 s read every 100 ms
        play(track, clock, 48000, 0.1)
        pieces.append(track.read())
    audio = np.concatenate(pieces)[RATE:-RATE]
    zero_runs = np.diff(np.flatnonzero(np.diff(np.concatenate([[0], audio == 0, [0]]).astype(int))))[::2]
    assert zero_runs.max(initial=0) < 10


def test_a_sample_rate_change_mid_stream_keeps_the_timeline() -> None:
    clock = FakeClock()
    track = Track(clock)
    track.start()
    play(track, clock, 192000, 4)  # a 192 kHz output device...
    play(track, clock, 44100, 4)  # ...then a headset at 44.1 kHz
    audio = track.read()
    assert abs(len(audio) - 8 * RATE) < 0.1 * RATE


@pytest.mark.parametrize("rate", [8000, 16000, 22050, 44100, 48000, 96000, 192000])
def test_every_common_device_rate_keeps_speech_tones_and_their_level(rate: int) -> None:
    t = np.arange(rate * 3) / rate
    audio = Resampler(rate)((0.5 * np.sin(2 * np.pi * 1000 * t)).astype(np.float32))
    assert abs(len(audio) - 3 * RATE) < 64
    middle = audio[RATE // 2:-RATE // 2]
    assert abs(peak_hz(middle) - 1000) < 2
    assert abs(np.sqrt(np.mean(middle**2)) - 0.5 / np.sqrt(2)) < 0.01


def test_sounds_above_what_16k_can_hold_are_filtered_out_rather_than_folded_into_speech() -> None:
    rate = 48000
    t = np.arange(rate * 2) / rate
    audio = Resampler(rate)((0.5 * np.sin(2 * np.pi * 11000 * t)).astype(np.float32))
    assert np.abs(audio[RATE // 2:-RATE // 2]).max() < 0.005  # 11 kHz would alias to 5 kHz


@pytest.mark.parametrize("rate", [44100, 48000])
def test_resampling_block_by_block_gives_exactly_what_one_pass_gives(rate: int) -> None:
    audio = np.random.default_rng(5).standard_normal(rate * 4).astype(np.float32)
    whole = Resampler(rate)(audio)
    blocks = Resampler(rate)
    pieces = [blocks(audio[at:at + rate // 100]) for at in range(0, len(audio), rate // 100)]
    assert np.array_equal(np.concatenate(pieces), whole)


def test_ten_minutes_at_44_1k_in_odd_sized_blocks_neither_gains_nor_loses_a_sample() -> None:
    resampler = Resampler(44100)
    block = np.zeros(44100 * 60 + 37, np.float32)
    produced = sum(len(resampler(block)) for _ in range(10))
    expected = len(block) * 10 * RATE / 44100
    assert abs(produced - expected) <= 16  # only the filter's half-width is held back


def test_the_meeting_device_is_kept_while_it_is_still_playing() -> None:
    busy = ["Headset (Jabra)", "Speakers (Realtek)"]
    assert pick_output(busy, "Headset (Jabra)", "Speakers (Realtek)", "Speakers (Realtek)") == "Headset (Jabra)"


def test_an_idle_device_gives_way_to_the_busy_communications_default() -> None:
    busy = ["Speakers (Realtek)", "Headset (Jabra)"]
    assert pick_output(busy, "Monitor (HDMI)", "Headset (Jabra)", "Speakers (Realtek)") == "Headset (Jabra)"


def test_any_busy_device_beats_idle_defaults() -> None:
    assert pick_output(["Voicemeeter Input"], None, "Headset", "Speakers") == "Voicemeeter Input"


def test_nothing_playing_keeps_the_current_device() -> None:
    assert pick_output([], "Speakers", "Headset", "Speakers") == "Speakers"
    assert pick_output([], None, "Headset", "Speakers") == "Speakers"
    assert pick_output([], None, None, None) is None


SPEAKERS, HEADPHONES = "Lautsprecher (Büro ✓)", "Headset (Contoso 40)"
DESK, HEADSET, WEBCAM = "{0.0.1.00000000}.{desk}", "{0.0.1.00000000}.{headset}", "{0.0.1.00000000}.{webcam}"
IN_USE = OSError(-9985, "Device unavailable")


class FakeStream:
    """One PyAudio opened: it ends with its device, for good, and a closed one can't even say so."""

    def __init__(self, pc: "FakePC", device: str) -> None:
        self._pc = pc
        self.device = device
        self.running = False
        self.closed = False

    def start_stream(self) -> None:
        self.running = True
        self._pc.most_recorded = max(self._pc.most_recorded, len(self._pc.recorded))

    def is_active(self) -> bool:
        if self.closed:
            raise OSError("Stream not open")
        return self.running

    def stop_stream(self) -> None:
        self.running = False

    def close(self) -> None:
        self.running, self.closed = False, True


class FakePC:
    """A PC whose devices come and go, and a PyAudio that lists only what was there when it started."""

    def __init__(self) -> None:
        self.loudspeakers = [SPEAKERS, HEADPHONES]
        self.windows_plays_on = SPEAKERS
        self.playing: list[str] = []  # where another program plays something
        self.microphones = {DESK: "Mikrofon (Büro ✓)", HEADSET: HEADPHONES}  # in Windows' order; a headset has one name for both its ends
        self.windows_own = DESK
        self.picked: str | None = None
        self.refusals: dict[str, OSError] = {}
        self.unlisted: set[str] = set()  # Windows has it, and PyAudio couldn't read it
        self.audios: list[FakeAudio] = []
        self.failing_starts = 0  # of PyAudio, from now on
        self.most_recorded = 0  # at any moment

    def to_record(self) -> list[str]:
        """What a dictation begun now would record, and else the one Windows uses."""
        windows_own = self.windows_own if self.microphones else ""
        return list(dict.fromkeys([self.picked if self.picked in self.microphones else windows_own, windows_own]))

    def start_audio(self) -> "FakeAudio":
        assert all(audio.ended for audio in self.audios), "PyAudio looks again only once every one of it has ended"
        if self.failing_starts:
            self.failing_starts -= 1
            raise OSError(-9986, "Internal PortAudio error")
        self.audios.append(FakeAudio(self))
        return self.audios[-1]

    def end_streams_of(self, device: str) -> None:
        for stream in self.audios[-1].streams:
            if stream.device == device:
                stream.running = False

    def unplug(self, microphone: str) -> str:
        self.end_streams_of(microphone)
        return self.microphones.pop(microphone)

    @property
    def recorded(self) -> list[str]:
        """What plays, by its name, and then the microphone, by Windows' id."""
        return sorted(stream.device for audio in self.audios for stream in audio.streams if stream.running)


class FakeAudio:
    def __init__(self, pc: FakePC) -> None:
        self._pc = pc
        self.streams: list[FakeStream] = []
        self.ended = False
        listed = [(one, name) for one, name in pc.microphones.items() if one not in pc.unlisted]
        loudspeakers = [name for name in pc.loudspeakers if name not in pc.unlisted]
        self._default = next((number for number, (one, _) in enumerate(listed, len(loudspeakers)) if one == pc.windows_own), -1)
        self._plays_on = pc.windows_plays_on
        # As PortAudio has them: what plays, the microphones, and what plays once more to be recorded.
        self._devices = [(name, name, 0, False) for name in loudspeakers]
        self._devices += [(one, name.encode()[:127].decode(errors="ignore"), 1, False) for one, name in listed]
        self._devices += [(name, f"{name} [Loopback]", 2, True) for name in loudspeakers]

    def _info(self, number: int) -> dict:
        if self.ended:
            raise OSError(-10000, "PortAudio not initialized")
        _, name, channels, loopback = self._devices[number]
        return {"name": name, "index": number, "defaultSampleRate": 48000.0, "maxInputChannels": channels, "isLoopbackDevice": loopback}

    def get_device_info_generator_by_host_api(self, *, host_api_type: int) -> list[dict]:
        assert host_api_type == 13
        return [self._info(number) for number in range(len(self._devices))]

    def get_loopback_device_info_generator(self) -> list[dict]:
        return [info for info in map(self._info, range(len(self._devices))) if info["isLoopbackDevice"]]

    def get_default_wasapi_loopback(self) -> dict:
        return next(info for info in self.get_loopback_device_info_generator() if self._plays_on in info["name"])

    def get_default_wasapi_device(self, *, d_in: bool) -> dict:
        if self._default < 0:
            raise OSError(-9996, "Invalid device")
        return self._info(self._default)

    def open(self, *, input_device_index: int, start: bool = True, **_format: object) -> FakeStream:
        if self.ended:
            raise OSError(-10000, "PortAudio not initialized")
        device = self._devices[input_device_index][0]
        if device in self._pc.refusals:
            raise self._pc.refusals[device]
        if device not in {*self._pc.microphones, *self._pc.loudspeakers}:
            raise OSError(-9992, "Insufficient memory")  # what PortAudio says of one that's unplugged
        self.streams.append(FakeStream(self._pc, device))
        if start:
            self.streams[-1].start_stream()
        return self.streams[-1]

    def terminate(self) -> None:
        for stream in self.streams:
            stream.close()
        self.ended = True


@pytest.fixture
def pc(monkeypatch) -> FakePC:
    pc = FakePC()
    monkeypatch.setitem(
        sys.modules, "pyaudiowpatch", SimpleNamespace(PyAudio=pc.start_audio, paFloat32=1, paContinue=0, paWASAPI=13),
    )
    monkeypatch.setattr(
        "skryb.meetings.capture._output_state", lambda: (pc.playing, pc.windows_plays_on, pc.windows_plays_on, pc.loudspeakers),
    )
    monkeypatch.setattr(
        "skryb.meetings.capture._devices", lambda _kind: [SimpleNamespace(id=one, FriendlyName=name) for one, name in pc.microphones.items()],
    )
    monkeypatch.setattr("skryb.recording.input_devices._windows_inputs", lambda: (0, list(pc.microphones.values())))
    monkeypatch.setattr("skryb.recording.microphone_trouble.is_blocked_by_windows", lambda: False)
    monkeypatch.setattr("skryb.meetings.capture._POLL_SECONDS", 3600.0)  # the tests say when two seconds are over
    monkeypatch.setitem(
        sys.modules, "comtypes", SimpleNamespace(CoInitialize=lambda: None, CoUninitialize=lambda: None),
    )
    return pc


@pytest.fixture
def start_meeting(pc: FakePC):
    meetings: list[Capture] = []

    def start() -> Capture:
        meetings.append(Capture(pc.to_record))
        meetings[-1].start()
        return meetings[-1]

    yield start
    for meeting in meetings:
        meeting.stop()
    assert pc.recorded == []
    assert pc.most_recorded <= 2, "Two microphones ran at once, so the recording has what was said twice"


def two_seconds_later(meeting: Capture) -> None:
    meeting._check_streams()


def test_a_meeting_whose_microphone_opens_has_nothing_to_warn_about(start_meeting, pc: FakePC) -> None:
    meeting = start_meeting()

    assert pc.recorded == [SPEAKERS, DESK]
    assert meeting.warning is None


def test_a_meeting_goes_on_without_a_busy_microphone_and_says_why(start_meeting, pc: FakePC) -> None:
    pc.refusals[DESK] = IN_USE

    meeting = start_meeting()

    assert pc.recorded == [SPEAKERS]
    assert meeting.warning == "Another app is using the microphone. Only what your PC plays is being recorded."


def test_a_meeting_says_when_windows_blocks_the_microphone(start_meeting, pc: FakePC, monkeypatch) -> None:
    monkeypatch.setattr("skryb.recording.microphone_trouble.is_blocked_by_windows", lambda: True)
    pc.refusals[DESK] = OSError(-9999, "Unanticipated host error")

    assert start_meeting().warning == (
        "Windows is blocking the microphone for Skryb. Only what your PC plays is being recorded."
    )


def test_a_meeting_without_any_microphone_says_so_and_records_the_first_one_plugged_in(start_meeting, pc: FakePC) -> None:
    pc.microphones, headset = {}, pc.microphones[HEADSET]

    meeting = start_meeting()
    two_seconds_later(meeting)

    assert meeting.warning == "No microphone found. Only what your PC plays is being recorded."
    assert pc.recorded == [SPEAKERS]
    assert len(pc.audios) == 1

    pc.microphones[HEADSET], pc.windows_own = headset, HEADSET
    two_seconds_later(meeting)

    assert pc.recorded == [SPEAKERS, HEADSET]
    assert meeting.warning == "Your microphone works now, so it's being recorded too."


def test_the_last_microphone_unplugged_in_the_middle_never_cuts_the_others_off(start_meeting, pc: FakePC) -> None:
    del pc.microphones[HEADSET]
    meeting = start_meeting()

    pc.unplug(DESK)
    for _ in range(30):
        two_seconds_later(meeting)

    assert pc.recorded == [SPEAKERS]
    assert len(pc.audios) == 1


def test_a_meeting_starts_even_if_windows_cannot_list_its_microphones_at_that_moment(start_meeting, pc: FakePC, monkeypatch) -> None:
    def refuses(_kind: str) -> list:
        raise RuntimeError("The audio service is just starting")

    monkeypatch.setattr("skryb.meetings.capture._devices", refuses)

    meeting = start_meeting()

    assert meeting.warning == "Couldn't open the microphone. Only what your PC plays is being recorded."

    two_seconds_later(meeting)

    assert pc.recorded == [SPEAKERS, DESK]


def test_a_meeting_records_the_picked_microphone_and_not_the_one_windows_uses(start_meeting, pc: FakePC) -> None:
    pc.picked = HEADSET

    start_meeting()

    assert pc.recorded == [SPEAKERS, HEADSET]


def test_of_two_microphones_with_one_name_it_records_the_picked_one(start_meeting, pc: FakePC) -> None:
    pc.microphones = {DESK: "Microphone (USB Audio Device)", WEBCAM: "Microphone (USB Audio Device)", HEADSET: "Microphone (USB Audio Device)"}

    for picked in (WEBCAM, HEADSET, DESK):
        pc.picked = picked
        meeting = start_meeting()
        assert pc.recorded == [SPEAKERS, picked]
        meeting.stop()


def test_a_name_too_long_for_pyaudio_is_no_obstacle(start_meeting, pc: FakePC) -> None:
    pc.microphones[HEADSET] = "Συστοιχία μικροφώνων (Τεχνολογία έξυπνου ήχου Contoso® για ψηφιακά μικρόφωνα)"
    pc.picked = HEADSET

    start_meeting()

    assert pc.recorded == [SPEAKERS, HEADSET]


def test_while_the_picked_microphone_refuses_it_records_the_one_windows_uses(start_meeting, pc: FakePC) -> None:
    pc.picked, pc.refusals[HEADSET] = HEADSET, IN_USE

    meeting = start_meeting()

    assert pc.recorded == [SPEAKERS, DESK]
    assert meeting.warning is None

    del pc.refusals[HEADSET]
    two_seconds_later(meeting)

    assert pc.recorded == [SPEAKERS, HEADSET]


def test_a_microphone_that_refuses_for_an_hour_never_interrupts_what_is_recorded(start_meeting, pc: FakePC) -> None:
    pc.picked, pc.refusals[HEADSET] = HEADSET, IN_USE
    meeting = start_meeting()
    recording = list(pc.audios[0].streams)

    for _ in range(1800):
        two_seconds_later(meeting)

    assert pc.audios[0].streams == recording
    assert [stream.running for stream in recording] == [True, True]


def test_unplugged_in_the_middle_it_gives_way_to_the_one_windows_uses_and_is_recorded_again_once_it_is_back(start_meeting, pc: FakePC) -> None:
    pc.picked = HEADSET
    meeting = start_meeting()

    name = pc.unplug(HEADSET)
    two_seconds_later(meeting)

    assert pc.recorded == [SPEAKERS, DESK]

    pc.microphones[HEADSET] = name
    two_seconds_later(meeting)

    assert pc.recorded == [SPEAKERS, HEADSET]
    assert len(pc.audios) == 1, "The others were cut off for it"


def test_plugged_in_after_the_start_it_is_recorded_and_so_are_the_others(start_meeting, pc: FakePC) -> None:
    pc.picked, name = HEADSET, pc.microphones.pop(HEADSET)
    meeting = start_meeting()

    assert pc.recorded == [SPEAKERS, DESK]

    pc.microphones[HEADSET] = name
    two_seconds_later(meeting)

    assert pc.recorded == [SPEAKERS, HEADSET]


def test_when_pyaudio_does_not_start_again_for_it_both_sides_are_back_two_seconds_later(start_meeting, pc: FakePC) -> None:
    name = pc.microphones.pop(HEADSET)
    pc.picked = HEADSET
    meeting = start_meeting()

    pc.microphones[HEADSET], pc.failing_starts = name, 1
    two_seconds_later(meeting)
    pc.unplug(HEADSET)
    two_seconds_later(meeting)

    assert pc.recorded == [SPEAKERS, DESK]


def test_it_follows_a_microphone_picked_in_the_middle_and_one_made_windows_own(start_meeting, pc: FakePC) -> None:
    meeting = start_meeting()

    pc.windows_own = HEADSET
    two_seconds_later(meeting)

    assert pc.recorded == [SPEAKERS, HEADSET]

    pc.picked = DESK
    two_seconds_later(meeting)

    assert pc.recorded == [SPEAKERS, DESK]


def test_one_that_pyaudio_cannot_list_cuts_the_others_off_no_more_than_once(start_meeting, pc: FakePC) -> None:
    meeting = start_meeting()
    pc.microphones[WEBCAM], pc.picked = "Kamera (Contoso)", WEBCAM
    pc.unlisted.add(WEBCAM)

    for _ in range(100):
        two_seconds_later(meeting)

    assert pc.recorded == [SPEAKERS, DESK]
    assert len(pc.audios) == 2


def test_a_headset_plugged_in_after_the_start_is_recorded_once_the_meeting_plays_there(start_meeting, pc: FakePC) -> None:
    pc.loudspeakers, pc.playing = [SPEAKERS], [SPEAKERS]
    meeting = start_meeting()

    pc.loudspeakers, pc.playing = [SPEAKERS, HEADPHONES], [HEADPHONES]
    two_seconds_later(meeting)
    two_seconds_later(meeting)

    assert pc.recorded == [HEADPHONES, DESK]
    assert meeting.output_name == HEADPHONES


def test_the_others_are_recorded_where_windows_plays_after_a_headset_is_unplugged_and_on_it_once_it_is_back(start_meeting, pc: FakePC) -> None:
    pc.windows_plays_on, pc.playing = HEADPHONES, [HEADPHONES]
    meeting = start_meeting()

    pc.end_streams_of(HEADPHONES)
    pc.loudspeakers, pc.windows_plays_on, pc.playing = [SPEAKERS], SPEAKERS, []
    two_seconds_later(meeting)

    assert pc.recorded == [SPEAKERS, DESK]

    pc.loudspeakers, pc.windows_plays_on, pc.playing = [SPEAKERS, HEADPHONES], HEADPHONES, [HEADPHONES]
    two_seconds_later(meeting)
    two_seconds_later(meeting)

    assert pc.recorded == [HEADPHONES, DESK]
    assert len(pc.audios) == 1, "The microphone was cut off for it"


def test_a_loudspeaker_another_program_keeps_to_itself_for_a_minute_is_recorded_again_after_it(start_meeting, pc: FakePC) -> None:
    meeting = start_meeting()

    pc.end_streams_of(SPEAKERS)
    pc.refusals[SPEAKERS] = IN_USE
    for _ in range(30):
        two_seconds_later(meeting)

    assert pc.recorded == [DESK]

    del pc.refusals[SPEAKERS]
    two_seconds_later(meeting)

    assert pc.recorded == [SPEAKERS, DESK]
    assert len(pc.audios) == 1, "The microphone was cut off for it"


def test_when_pyaudio_does_not_start_again_for_a_headset_both_sides_are_back_two_seconds_later(start_meeting, pc: FakePC) -> None:
    pc.loudspeakers, pc.playing = [SPEAKERS], [SPEAKERS]
    meeting = start_meeting()

    pc.loudspeakers, pc.playing, pc.failing_starts = [SPEAKERS, HEADPHONES], [HEADPHONES], 1
    for _ in range(3):
        two_seconds_later(meeting)

    assert pc.recorded == [HEADPHONES, DESK]


def test_a_loudspeaker_that_pyaudio_cannot_list_cuts_the_microphone_off_no_more_than_once(start_meeting, pc: FakePC) -> None:
    meeting = start_meeting()
    pc.unlisted.add("Fernseher (Contoso)")
    pc.loudspeakers, pc.playing = [SPEAKERS, "Fernseher (Contoso)"], ["Fernseher (Contoso)"]

    for _ in range(100):
        two_seconds_later(meeting)

    assert pc.recorded == [SPEAKERS, DESK]
    assert len(pc.audios) == 2


def test_a_meeting_told_to_leave_the_microphone_out_never_opens_one(start_meeting, pc: FakePC) -> None:
    pc.to_record = list

    meeting = start_meeting()
    two_seconds_later(meeting)

    assert pc.recorded == [SPEAKERS]
    assert meeting.warning is None


@pytest.mark.skipif(sys.platform != "win32", reason="pycaw is only there on Windows")
def test_of_a_device_with_seventy_properties_only_the_name_is_read(monkeypatch) -> None:
    from comtypes import GUID, COMError
    from pycaw.api.mmdeviceapi import PROPERTYKEY

    from skryb.meetings.capture import _devices

    asked, given_back = [], []

    def device(one: str, name: str | None) -> SimpleNamespace:
        def read(key: PROPERTYKEY) -> SimpleNamespace:
            asked.append((one, key.pid))
            if name is None:
                raise COMError(-2147023728, "Element not found", (None, None, None, 0, None))
            return SimpleNamespace(GetValue=lambda: name if key.pid == 14 else "", clear=lambda: given_back.append(one))

        properties = SimpleNamespace(
            GetCount=lambda: 70, GetAt=lambda number: PROPERTYKEY(GUID("{A45C254E-DF1C-4EFD-8020-67D146A850E0}"), number), GetValue=read,
        )
        return SimpleNamespace(GetId=lambda: one, GetState=lambda: 1, OpenPropertyStore=lambda _access: properties)

    devices = [device("{speakers}", SPEAKERS), device("{headphones}", HEADPHONES), device("{nameless}", None)]
    found = SimpleNamespace(GetCount=lambda: len(devices), Item=devices.__getitem__)
    monkeypatch.setattr("comtypes.CoCreateInstance", lambda *_args: SimpleNamespace(EnumAudioEndpoints=lambda *_which: found))

    listed = _devices("eRender")

    assert [(one.id, one.FriendlyName) for one in listed] == [("{speakers}", SPEAKERS), ("{headphones}", HEADPHONES), ("{nameless}", None)]
    assert asked == [("{speakers}", 14), ("{headphones}", 14), ("{nameless}", 14)]
    assert given_back == ["{speakers}", "{headphones}"]
