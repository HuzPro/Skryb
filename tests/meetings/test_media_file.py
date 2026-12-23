"""Reading sound out of real files through Windows' Media Foundation. Windows only: CI on Linux skips these."""

import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile

from skryb.meetings.capture import RATE

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="Media Foundation is part of Windows")

_FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "media" / "tone-440hz.mp4"


def _peak_hz(audio: np.ndarray) -> float:
    window = audio[:RATE]
    return float(np.fft.rfftfreq(len(window), 1 / RATE)[np.abs(np.fft.rfft(window)).argmax()])


def test_a_video_s_sound_comes_out_as_16_khz_mono() -> None:
    from skryb.meetings.media_file import decode_audio

    audio = decode_audio(_FIXTURE)

    assert audio.dtype == np.float32
    assert abs(len(audio) / RATE - 2.0) < 0.1
    assert abs(_peak_hz(audio) - 440) < 2


def test_a_stereo_wav_at_another_rate_is_mixed_down_and_resampled(tmp_path: Path) -> None:
    from skryb.meetings.media_file import decode_audio

    t = np.arange(44100 * 3) / 44100
    stereo = np.stack([0.3 * np.sin(2 * np.pi * 300 * t), 0.3 * np.sin(2 * np.pi * 300 * t)], axis=1)
    path = tmp_path / "تقریر stereo.wav"
    soundfile.write(path, stereo, 44100)
    shares: list[float] = []

    audio = decode_audio(path, progress=shares.append)

    assert len(audio) == 3 * RATE
    assert abs(_peak_hz(audio) - 300) < 2
    assert shares and shares == sorted(shares) and shares[-1] <= 1.0


@pytest.mark.parametrize(("name", "codec", "rate"), [
    ("PTT-20261223-WA0007.opus", "OPUS", 48000),
    ("رسالة صوتية.ogg", "OPUS", 16000),
    ("AUDIO.OGG", "VORBIS", 44100),
])
def test_a_voice_message_from_whatsapp_or_telegram_is_read(tmp_path: Path, name: str, codec: str, rate: int) -> None:
    from skryb.meetings.media_file import check, decode_audio

    t = np.arange(rate * 20) / rate
    path = tmp_path / name
    with soundfile.SoundFile(path, "w", rate, 1, format="OGG", subtype=codec) as file:
        for block in np.array_split(0.3 * np.sin(2 * np.pi * 300 * t), 200):  # its Vorbis writer crashes on a long one
            file.write(block)
    shares: list[float] = []

    check(path)
    audio = decode_audio(path, progress=shares.append)

    assert audio.dtype == np.float32
    assert abs(len(audio) - 20 * RATE) < RATE // 50
    assert abs(_peak_hz(audio) - 300) < 2
    assert shares == sorted(shares) and shares[-1] == 1.0


@pytest.mark.parametrize(("content", "message"), [
    (b"OggS but not really", "couldn't read the sound in note.ogg"),
    (b"", "couldn't read the sound in note.ogg"),
    (None, "note.ogg isn't there any more."),
])
def test_a_broken_or_missing_voice_message_is_refused_with_a_sentence(
    tmp_path: Path, content: bytes | None, message: str,
) -> None:
    from skryb.meetings.media_file import MediaFileError, check

    path = tmp_path / "note.ogg"
    if content is not None:
        path.write_bytes(content)

    with pytest.raises(MediaFileError, match=message):
        check(path)


def test_reading_stops_once_cancelled_and_keeps_what_was_read(tmp_path: Path) -> None:
    from skryb.meetings.media_file import decode_audio

    path = tmp_path / "long.wav"
    soundfile.write(path, np.zeros(RATE * 60, np.float32), RATE)
    blocks = 0

    def cancelled() -> bool:
        nonlocal blocks
        blocks += 1
        return blocks > 3

    assert len(decode_audio(path, cancelled=cancelled)) < RATE * 60


@pytest.mark.parametrize(("content", "message"), [
    (b"this is not a video at all", "Skryb can't read .mp4 files yet. MP4, MOV, MKV, WebM"),
    (None, "isn't there any more."),
])
def test_a_file_windows_cant_read_is_refused_with_a_sentence(tmp_path: Path, content: bytes | None, message: str) -> None:
    from skryb.meetings.media_file import MediaFileError, check

    path = tmp_path / "meeting.mp4"
    if content is not None:
        path.write_bytes(content)

    with pytest.raises(MediaFileError, match=message):
        check(path)


def test_the_end_of_a_long_file_is_read_too(tmp_path: Path) -> None:
    from skryb.meetings.media_file import decode_audio

    path = tmp_path / "phone call.wav"
    soundfile.write(path, np.zeros(11025 * 60, np.float32), 11025)  # Windows hands it over in blocks of 1,102.5 samples

    assert len(decode_audio(path)) == RATE * 60
