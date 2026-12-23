"""What a re-scan does to the streams that are open.

A re-scan restarts PortAudio, and that frees every stream. The stand-in
below gives a new stream the lowest address that is free, the way memory
is reused: on a real PC 3 of 12 recordings opened after a re-scan got the
address of the start sound from before it.
"""

import sys
import threading
import weakref

import numpy as np
import pytest

from skryb.core.exceptions import MicrophoneError
from skryb.history.service import play_audio
from skryb.recording import input_devices
from skryb.recording.audio_segment import AudioSegment
from skryb.recording.input_devices import SYSTEM_DEFAULT, Microphones, refresh_portaudio
from skryb.recording.sounddevice_adapter import SoundDeviceAdapter
from skryb.recording.sounddevice_cue_player import SoundDeviceCuePlayer


class FakePortAudio:
    """The parts of sounddevice that Skryb uses."""

    PortAudioError = type("PortAudioError", (Exception,), {})
    CallbackStop = type("CallbackStop", (Exception,), {})

    def __init__(self) -> None:
        self._initialized = 1
        self.open: dict[int, FakeStream] = {}
        self.restarts = 0
        self.fails_to_restart = 0
        self.fails_to_start: list[object] = []
        self.while_opening = self.while_restarting = lambda: None
        self.saved_recording: FakeStream | None = None

    def InputStream(self, **kwargs) -> "FakeStream":
        self.while_opening()
        return FakeStream(self, kwargs["device"])

    def OutputStream(self, *_args, **_kwargs) -> "FakeStream":
        return FakeStream(self, "speakers")

    def play(self, *_sound: object) -> None:
        """What the History page does: sounddevice keeps this stream itself."""
        self.saved_recording = FakeStream(self, "speakers")

    def stop(self) -> None:
        if self.saved_recording is not None:
            self.saved_recording.stop()
            self.saved_recording.close()

    def _terminate(self) -> None:
        if not self._initialized:
            raise self.PortAudioError("PortAudio not initialized")
        self.while_restarting()
        self._initialized = 0
        self.open.clear()

    def _initialize(self) -> None:
        if self.fails_to_restart:
            self.fails_to_restart -= 1
            raise self.PortAudioError("Windows' audio service isn't running")
        self._initialized = 1
        self.restarts += 1


class FakeStream:
    def __init__(self, portaudio: FakePortAudio, device: object) -> None:
        self.portaudio, self.device = portaudio, device
        self.address = next(n for n in range(1, 99) if n not in portaudio.open)
        portaudio.open[self.address] = self

    @property
    def closed(self) -> bool:
        return self.address == 0

    @property
    def stopped(self) -> bool:
        return True

    def start(self) -> None:
        if self.device in self.portaudio.fails_to_start:
            raise self.portaudio.PortAudioError("Device unavailable")

    def stop(self) -> None:
        pass

    abort = stop

    def close(self) -> None:
        self.portaudio.open.pop(self.address, None)
        self.address = 0


@pytest.fixture
def portaudio(monkeypatch) -> FakePortAudio:
    fake = FakePortAudio()
    monkeypatch.setitem(sys.modules, "sounddevice", fake)
    monkeypatch.setattr("skryb.recording.sounddevice_adapter.sd", fake)
    monkeypatch.setattr(input_devices, "_streams", weakref.WeakKeyDictionary())
    return fake


def _recorder(name: str = SYSTEM_DEFAULT, **indexes: int) -> SoundDeviceAdapter:
    return SoundDeviceAdapter(device_name=lambda: name, device_index=indexes.get)


def _still_hears(portaudio: FakePortAudio, device: object = None) -> bool:
    return device in [stream.device for stream in portaudio.open.values()]


class TestSoundsFromBeforeARescan:
    def test_the_start_sound_never_closes_a_recording_that_got_its_address(self, portaudio):
        player = SoundDeviceCuePlayer()
        player.play_start()
        refresh_portaudio()
        _recorder().start_recording()

        player.play_start()

        assert _still_hears(portaudio)

    def test_the_level_meter_never_closes_a_recording_that_got_its_address(self, portaudio):
        microphones = Microphones(query=lambda: ([], 0))
        microphones.start_meter(SYSTEM_DEFAULT, on_level=lambda _level: None)
        refresh_portaudio()
        _recorder().start_recording()

        microphones.stop_meter()

        assert _still_hears(portaudio)

    def test_a_dictation_played_back_never_closes_a_recording_that_got_its_address(self, portaudio):
        portaudio.play()
        refresh_portaudio()
        _recorder().start_recording()

        portaudio.stop()

        assert _still_hears(portaudio)

    def test_a_dictation_played_back_during_a_rescan_starts_once_that_is_over(self, portaudio):
        saved = AudioSegment(data=np.zeros(16000, np.float32), sample_rate=16000)
        listen = threading.Thread(target=play_audio, args=(saved,))

        def press_play_meanwhile() -> None:
            listen.start()
            listen.join(0.2)

        portaudio.while_restarting = press_play_meanwhile
        refresh_portaudio()
        listen.join(5)

        assert _still_hears(portaudio, "speakers")

    def test_the_next_sound_still_plays(self, portaudio):
        player = SoundDeviceCuePlayer()
        player.play_start()
        refresh_portaudio()

        player.play_stop()

        assert _still_hears(portaudio, "speakers")


class TestRescansDuringARecording:
    def test_a_rescan_leaves_an_open_recording_alone(self, portaudio):
        recorder = _recorder()
        recorder.start_recording()

        refresh_portaudio()

        assert portaudio.restarts == 0
        assert _still_hears(portaudio)

        recorder.stop_recording()
        refresh_portaudio()

        assert portaudio.restarts == 1

    def test_a_rescan_that_comes_while_the_microphone_opens_leaves_it_alone(self, portaudio):
        rescan = threading.Thread(target=refresh_portaudio)

        def rescan_meanwhile() -> None:
            rescan.start()
            rescan.join(0.2)

        portaudio.while_opening = rescan_meanwhile
        _recorder().start_recording()
        rescan.join(5)

        assert portaudio.restarts == 0
        assert _still_hears(portaudio)


class TestARescanThatFailedHalfway:
    def test_the_next_one_starts_portaudio_again(self, portaudio):
        portaudio.fails_to_restart = 1
        refresh_portaudio()
        assert portaudio.restarts == 0

        refresh_portaudio()

        assert portaudio.restarts == 1


class TestAMicrophoneThatOpensButWillNotStart:
    def test_a_chosen_one_gives_way_to_the_default_and_is_closed(self, portaudio):
        portaudio.fails_to_start = [7]
        recorder = _recorder("Blue Yeti", **{"Blue Yeti": 7})

        recorder.start_recording()

        assert recorder.device_name == SYSTEM_DEFAULT
        assert [stream.device for stream in portaudio.open.values()] == [None]

    def test_the_default_one_is_closed_and_stays_an_error(self, portaudio):
        portaudio.fails_to_start = [None]
        recorder = _recorder()

        with pytest.raises(MicrophoneError):
            recorder.start_recording()

        assert portaudio.open == {}
        assert not recorder.is_recording()
