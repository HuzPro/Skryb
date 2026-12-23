"""A saved meeting played back: every track mixed, as the meeting sounded, sent as one WAV read as it goes."""

import struct
from collections.abc import Generator
from contextlib import ExitStack
from pathlib import Path

import numpy as np

TRACKS = ("me", "them")
# A 16-bit mono WAV's header, after which sample i is at byte 44 + 2i.
WAV_HEADER_BYTES = 44
# Samples read from each track at a time: about two seconds, so memory stays flat however long the meeting.
_CHUNK_SAMPLES = 1 << 15
# The length soundfile gives a FLAC that a crash left without one.
_NO_LENGTH = (1 << 63) - 1


def mixed(tracks: list[np.ndarray]) -> np.ndarray:
    """The tracks played together; a shorter one simply ends early."""
    together = np.zeros(max((len(track) for track in tracks), default=0), np.float32)
    for track in tracks:
        together[:len(track)] += track
    return np.clip(together, -1.0, 1.0)


def recording(folder: Path) -> tuple[list[Path], int, int]:
    """The saved tracks in *folder*, their sample rate and the longest one's length in samples;
    FileNotFoundError when it has none. A track that never got any sound is an empty file, which is no track."""
    import soundfile

    paths = [path for path in (folder / f"{track}.flac" for track in TRACKS) if path.is_file() and path.stat().st_size]
    if not paths:
        raise FileNotFoundError(f"{folder} has no recording.")
    for path in paths:
        if soundfile.info(str(path)).frames == _NO_LENGTH:
            _write_missing_length(path)
    infos = [soundfile.info(str(path)) for path in paths]
    rates = {info.samplerate for info in infos}
    if len(rates) > 1:
        raise ValueError(f"{folder}'s tracks were recorded at different rates: {sorted(rates)}.")
    return paths, rates.pop(), max(info.frames for info in infos)


def _write_missing_length(path: Path) -> None:
    """A FLAC gets its length when it is closed, and soundfile can't read one without: count the sound a crash left, and write it in."""
    from skryb.meetings.media_file import decode_audio

    samples = len(decode_audio(path))
    with path.open("r+b") as flac:
        flac.seek(18)  # 28 bits of rate, channels and depth, then 36 bits of length
        fields = int.from_bytes(flac.read(8), "big")
        flac.seek(18)
        flac.write((fields >> 36 << 36 | samples).to_bytes(8, "big"))


def wav_header(rate: int, samples: int) -> bytes:
    data = 2 * samples
    return struct.pack(
        "<4sI4s4sIHHIIHH4sI", b"RIFF", 36 + data, b"WAVE", b"fmt ", 16, 1, 1, rate, 2 * rate, 2, 16, b"data", data,
    )


def wav_bytes(paths: list[Path], rate: int, samples: int, first: int, last: int) -> Generator[bytes, None, None]:
    """Bytes *first* to *last*, both included, of the tracks at *paths* mixed into a WAV of *samples* samples."""
    import soundfile

    header = wav_header(rate, samples)
    if first < WAV_HEADER_BYTES:
        yield header[first:last + 1]
    begin, end = max(first, WAV_HEADER_BYTES) - WAV_HEADER_BYTES, last + 1 - WAV_HEADER_BYTES
    if end <= begin:
        return
    with ExitStack() as files:
        tracks = [files.enter_context(soundfile.SoundFile(path)) for path in paths]
        for track in tracks:
            track.seek(min(begin // 2, track.frames))
        for sample in range(begin // 2, (end + 1) // 2, _CHUNK_SAMPLES):
            count = min(_CHUNK_SAMPLES, (end + 1) // 2 - sample)
            # A track that has ended reads as silence for the rest of the chunk.
            heard = [track.read(count, dtype="float32", always_2d=True).mean(axis=1) for track in tracks]
            pcm = (mixed([np.zeros(count, np.float32), *heard]) * 32767).astype("<i2").tobytes()
            yield pcm[max(begin - 2 * sample, 0):end - 2 * sample]
