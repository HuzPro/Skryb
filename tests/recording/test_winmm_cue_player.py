import io
import wave

import pytest

from skryb.recording.winmm_cue_player import WinmmCuePlayer


def _wav_info(raw: bytes) -> tuple[int, int, int, int]:
    with wave.open(io.BytesIO(raw), "rb") as wf:
        return wf.getnchannels(), wf.getsampwidth(), wf.getframerate(), wf.getnframes()


class TestWinmmCuePlayer:
    @pytest.mark.parametrize("method", ["play_start", "play_stop", "play_ready", "play_warning"])
    def test_plays_valid_pcm_wav_bytes_for_every_cue(self, method: str) -> None:
        played: list[bytes] = []
        player = WinmmCuePlayer(play_wav=played.append)

        getattr(player, method)()

        assert len(played) == 1
        channels, width, rate, frames = _wav_info(played[0])
        assert (channels, width, rate) == (1, 2, 16000)
        assert frames > 0

    def test_reuses_cached_wav_buffer_on_repeated_cues(self) -> None:
        played: list[bytes] = []
        player = WinmmCuePlayer(play_wav=played.append)

        player.play_start()
        player.play_start()

        assert len(played) == 2
        assert played[0] is played[1]

    def test_respects_enabled_and_volume_while_preview_still_plays(self) -> None:
        played: list[bytes] = []
        player = WinmmCuePlayer(
            enabled=lambda: False, volume=lambda: 0.6, play_wav=played.append,
        )

        player.play_start()
        player.preview("start", 0.0)
        player.preview("start", 0.8)
        player.preview("stop", 0.4)

        assert len(played) == 2
        assert played[0] != played[1]

    def test_swallows_playback_errors_without_raising(self) -> None:
        def broken(_wav: bytes) -> None:
            raise OSError("no audio device")

        player = WinmmCuePlayer(play_wav=broken)

        player.play_start()

    def test_warm_populates_cache_before_first_cue(self) -> None:
        played: list[bytes] = []
        player = WinmmCuePlayer(play_wav=played.append)

        player._warm_buffers()
        player.play_start()
        player.play_stop()

        assert len(played) == 2
        assert played[0] != played[1]
