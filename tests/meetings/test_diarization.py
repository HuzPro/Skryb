"""The streaming diarizer's NumPy side: chunking, features and the speaker cache. No GPU, no torch, no weights."""

import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from skryb.core.exceptions import GpuEngineError, TranscriptionError
from skryb.meetings import cpu_diarizer, diarization
from skryb.meetings.diarization import (
    DiarizerStream,
    NativeDiarizer,
    SpeakerCache,
    StreamingFeatures,
    slaney_mel_filters,
    speaker_cache_settings,
)
from skryb.meetings.openvino_diarizer import OFFLINE, STEP_ROWS
from skryb.meetings.segmenter import SILENCE

# The checkpoint's own values (nvidia/Nemotron-3-Diarization config.json and processor_config.json).
_FEATURES = {"feature_size": 128, "hop_length": 160, "n_fft": 512, "preemphasis": 0.97, "sampling_rate": 16000,
             "win_length": 400}
_STREAMING = {"fifo_length": 264, "speaker_cache_length": 264, "speaker_cache_update_period": 222,
              "speaker_cache_silence_frames_per_speaker": 1, "prediction_score_threshold": 0.25,
              "latest_frames_score_boost": 0.05, "min_positive_scores_rate": 0.5, "strong_boost_rate": 0.75,
              "weak_boost_rate": 1.5, "num_speakers": 8, "subsampling_factor": 8}
_OFFLINE = {"chunk_length": 340, "chunk_right_context": 40, "fifo_length": 40, "speaker_cache_update_period": 300}
_FIRST_CHUNK_SAMPLES = 103 * 160 + 200  # 104 mel frames with centred windows
_LATER_CHUNK_SAMPLES = 104 * 160 + 400  # 104 mel frames without


def _snapshot(tmp_path: Path) -> Path:
    config = {"audio_config": {"subsampling_factor": 8, "num_hidden_layers": 31}, "streaming_config": _STREAMING, **_OFFLINE}
    processor = {"feature_extractor": _FEATURES, "streaming_mode": "low_latency",
                 "streaming_modes": {"low_latency": [9, 4], "very_low_latency": [6, 2]}}
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (tmp_path / "processor_config.json").write_text(json.dumps(processor), encoding="utf-8")
    return tmp_path


def _speech(seconds: float, seed: int = 3) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * 16000)) / 16000
    return (0.3 * np.sin(2 * np.pi * 220 * t) + 0.05 * rng.standard_normal(t.size)).astype(np.float32)


class TestMelFilters:
    def test_they_match_librosas_slaney_filters(self) -> None:
        filters = slaney_mel_filters(16000, 512, 128)

        assert filters.shape == (128, 257) and filters.dtype == np.float32
        assert filters[0, 1] == pytest.approx(0.02837754227221012, rel=1e-6)
        assert filters[127, 250] == pytest.approx(0.005223188549280167, rel=1e-6)
        assert filters[64, 100] == 0.0
        assert int(filters[64].argmax()) == 55
        assert float(filters.sum()) == pytest.approx(4.090487480163574, rel=1e-6)


class TestStreamingFeatures:
    @pytest.fixture
    def features(self) -> StreamingFeatures:
        return StreamingFeatures(_FEATURES)

    def test_a_first_chunk_of_the_processors_size_gives_its_104_frames(self, features: StreamingFeatures) -> None:
        assert features(_speech(1.1)[:_FIRST_CHUNK_SAMPLES], center=True, last=False).shape == (104, 128)

    def test_a_later_chunk_of_the_processors_size_gives_its_104_frames(self, features: StreamingFeatures) -> None:
        assert features(_speech(1.1)[:_LATER_CHUNK_SAMPLES], center=False, last=False).shape == (104, 128)

    def test_the_last_chunk_is_padded_so_it_keeps_its_final_frame(self, features: StreamingFeatures) -> None:
        tail = _speech(0.4)[:3000]

        assert len(features(tail, center=False, last=True)) == len(features(tail, center=False, last=False)) + 1

    def test_silence_comes_out_at_the_log_floor(self, features: StreamingFeatures) -> None:
        out = features(np.zeros(_LATER_CHUNK_SAMPLES, np.float32), center=False, last=False)

        assert np.allclose(out, np.log(np.float32(2.0 ** -24)))

    def test_a_chunk_too_short_for_one_window_has_no_frames(self, features: StreamingFeatures) -> None:
        assert features(np.zeros(100, np.float32), center=False, last=False).shape == (0, 128)

    def test_a_streamed_chunk_matches_the_same_frames_of_one_centred_pass(self, features: StreamingFeatures) -> None:
        audio = _speech(3.0)
        whole = features(audio, center=True, last=False)
        start = 72 * 160 - 256  # the processor's audio_chunk_start for the second chunk

        later = features(audio[start:start + _LATER_CHUNK_SAMPLES], center=False, last=False)

        # Pre-emphasis restarts at the chunk's first sample, so only its very first frame may differ.
        assert np.allclose(later[1:], whole[73:73 + 103], atol=1e-4)


class _RecordingStep:
    def __init__(self, speaker: int) -> None:
        self.calls: list[tuple[int, int]] = []
        self.speaker = speaker

    def __call__(self, features: np.ndarray, lookahead: int) -> np.ndarray:
        self.calls.append((len(features), lookahead))
        frames = len(features) if lookahead == 0 else (len(features) // 8 - lookahead) * 8
        logits = np.full((frames, 8), -8.0, np.float32)
        logits[: frames // 2, self.speaker] = 8.0  # speech in the first half of every chunk
        return logits


class TestDiarizerStream:
    def test_a_long_meeting_fed_in_small_pieces_is_cut_the_way_the_processor_cuts_it(self, tmp_path: Path) -> None:
        step = _RecordingStep(speaker=2)
        stream = DiarizerStream(_snapshot(tmp_path), step)
        audio = _speech(60.0)

        labels = []
        for start in range(0, len(audio), 1234):
            labels += stream.push(audio[start:start + 1234], last=start + 1234 >= len(audio))

        assert step.calls[0] == (104, 4)
        assert set(step.calls[1:-1]) == {(104, 4)}
        assert step.calls[-1][1] == 0
        assert len(labels) == pytest.approx(6000, abs=8)  # one label per 10 ms
        assert set(labels) == {2, SILENCE}

    def test_a_finished_recording_is_cut_into_the_models_offline_chunks_and_every_10_ms_gets_one_label(self, tmp_path: Path) -> None:
        step = _RecordingStep(speaker=5)
        stream = DiarizerStream(_snapshot(tmp_path), step, finished=True)
        audio = _speech(200.0)

        labels = []
        for start in range(0, len(audio), 160000):
            labels += stream.push(audio[start:start + 160000], last=start + 160000 >= len(audio))

        assert step.calls[:-1] == [(3040, 40)] * 7  # 27.2 s of new sound and 3.2 s ahead of it, seven times
        assert step.calls[-1][1] == 0
        assert len(labels) == pytest.approx(20000, abs=8)
        assert set(labels) == {5, SILENCE}

    def test_an_engine_can_have_a_finished_recording_cut_to_sizes_of_its_own(self, tmp_path: Path) -> None:
        step = _RecordingStep(speaker=5)
        stream = DiarizerStream(_snapshot(tmp_path), step, finished=True, sizes=OFFLINE)

        labels = stream.push(_speech(60.0), last=True)

        assert step.calls[:-1] == [(265 * 8, 1)] * 2
        assert step.calls[-1][1] == 0
        assert len(labels) == pytest.approx(6000, abs=8)

    def test_audio_already_scored_is_let_go_of(self, tmp_path: Path) -> None:
        stream = DiarizerStream(_snapshot(tmp_path), _RecordingStep(speaker=0))

        for start in range(0, 16000 * 120, 8000):
            stream.push(_speech(0.5, seed=start))

        assert len(stream._audio) < 2 * _LATER_CHUNK_SAMPLES

    def test_a_meeting_shorter_than_one_window_gives_no_labels(self, tmp_path: Path) -> None:
        step = _RecordingStep(speaker=0)

        assert DiarizerStream(_snapshot(tmp_path), step).push(np.zeros(300, np.float32), last=True) == []
        assert step.calls == []


def _logits(rows: int, speakers: dict[int, slice]) -> np.ndarray:
    """Step logits [rows * 8][8]: each listed speaker clearly talking over its rows, everyone else silent."""
    logits = np.full((rows * 8, 8), -6.0, np.float32)
    for speaker, rows_spoken in speakers.items():
        logits[rows_spoken.start * 8:rows_spoken.stop * 8, speaker] = 6.0
    return logits


def _embeds(rows: int, start: int = 0) -> np.ndarray:
    return (np.arange(start, start + rows, dtype=np.float32)[:, None] * np.ones((1, 512), np.float32))


class TestSpeakerCache:
    def test_a_finished_recording_uses_the_models_offline_queue_and_a_live_meeting_the_streaming_one(self) -> None:
        config = {"streaming_config": _STREAMING, **_OFFLINE}

        live, finished = SpeakerCache(speaker_cache_settings(config, False)), SpeakerCache(speaker_cache_settings(config, True))

        assert (live.fifo_length, live.update_period, live.cache_length) == (264, 222, 264)
        assert (finished.fifo_length, finished.update_period, finished.cache_length) == (40, 300, 264)

    def test_the_offline_chunks_of_an_hour_long_recording_never_outgrow_what_the_engine_takes(self) -> None:
        cache = SpeakerCache(speaker_cache_settings({"streaming_config": _STREAMING, **_OFFLINE}, True))

        rows = []
        for step in range(133):  # an hour of 27.2 s chunks, three people taking turns
            step_input = np.concatenate([cache.get_embeds(), _embeds(380, step * 340)])
            rows.append(len(step_input))
            cache.update(step_input, _logits(len(step_input), {step % 3: slice(0, len(step_input))}), np.zeros(512), 340)

        assert max(rows) == 264 + 40 + 380
        assert cache.is_compressed and cache.num_cache_frames == 264

    def test_the_offline_chunks_for_the_npu_never_outgrow_its_fixed_graph(self) -> None:
        cache = SpeakerCache(speaker_cache_settings({"streaming_config": _STREAMING, **OFFLINE}, True))

        rows = []
        for step in range(172):  # an hour of 21.1 s chunks, three people taking turns
            step_input = np.concatenate([cache.get_embeds(), _embeds(265, step * 264)])
            rows.append(len(step_input))
            cache.update(step_input, _logits(len(step_input), {step % 3: slice(0, len(step_input))}), np.zeros(512), 264)

        assert max(rows) == 264 + 265 <= STEP_ROWS
        assert cache.is_compressed and cache.num_cache_frames == 264

    def test_chunks_fill_the_fifo_before_anything_reaches_the_cache(self) -> None:
        cache = SpeakerCache(_STREAMING)

        for step in range(29):  # 29 chunks of 9 frames = 261 frames, under the FIFO's 264
            step_input = np.concatenate([cache.get_embeds(), _embeds(13, step * 9)])
            cache.update(step_input, _logits(len(step_input), {0: slice(0, len(step_input))}), np.zeros(512), 9)

        assert (cache.num_cache_frames, cache.num_fifo_frames) == (0, 261)
        assert cache.get_embeds()[-1, 0] == 260

    def test_an_overflowing_fifo_moves_its_oldest_frames_to_the_cache_in_order(self) -> None:
        cache = SpeakerCache(_STREAMING)

        for step in range(30):
            step_input = np.concatenate([cache.get_embeds(), _embeds(13, step * 9)])
            cache.update(step_input, _logits(len(step_input), {1: slice(0, len(step_input))}), np.zeros(512), 9)

        assert cache.num_cache_frames == 222
        assert cache.num_fifo_frames == 270 - 222
        assert np.array_equal(cache.embeds[:222, 0], np.arange(222))
        assert not cache.is_compressed

    def test_a_full_cache_is_compressed_to_its_length_grouped_by_speaker_with_silence_slots(self) -> None:
        cache = SpeakerCache(_STREAMING)
        silence = np.full(512, -1.0, np.float32)

        for step in range(70):  # alternate two speakers every ~90 frames
            step_input = np.concatenate([cache.get_embeds(), _embeds(13, step * 9)])
            speaker = (step // 10) % 2
            cache.update(step_input, _logits(len(step_input), {speaker: slice(len(step_input) - 13, len(step_input))}),
                         silence, 9)

        assert cache.is_compressed
        assert cache.num_cache_frames == 264
        kept = cache.embeds[:264, 0]
        silence_slots = kept == -1.0
        assert silence_slots.sum() >= 2  # at least one reserved slot per speaker heard
        heard = kept[~silence_slots]
        assert len(np.unique(heard)) == len(heard)  # no frame kept twice

    def test_probabilities_of_a_compressed_cache_are_the_ones_stored_with_its_frames(self) -> None:
        cache = SpeakerCache(_STREAMING)
        for step in range(70):
            step_input = np.concatenate([cache.get_embeds(), _embeds(13, step * 9)])
            cache.update(step_input, _logits(len(step_input), {0: slice(0, len(step_input))}), np.zeros(512), 9)
        stored = cache.probs[:cache.num_cache_frames].copy()

        step_input = np.concatenate([cache.get_embeds(), _embeds(13, 9999)])
        cache.update(step_input, _logits(len(step_input), {}), np.zeros(512), 9)

        assert np.array_equal(cache.probs[:len(stored)][:10], stored[:10])


def _with_weights(snapshot: Path) -> Path:
    header = {name: {"dtype": "F32", "shape": shape, "data_offsets": [start, start + 4 * int(np.prod(shape))]}
              for name, shape, start in (("model.audio_tower.embedder.projection.weight", [512, 1024], 0),
                                         ("silence_embeds", [512], 512 * 1024 * 4))}
    raw = json.dumps(header).encode()
    weights = np.random.default_rng(1).standard_normal(513 * 1024).astype("<f4")
    (snapshot / "model.safetensors").write_bytes(len(raw).to_bytes(8, "little") + raw + weights.tobytes())
    return snapshot


def test_without_its_dll_the_native_diarizer_says_it_isnt_installed(tmp_path: Path) -> None:
    with pytest.raises(TranscriptionError, match="isn't installed"):
        NativeDiarizer(_with_weights(_snapshot(tmp_path)), dll_path=tmp_path / "nd.dll")


class _FakeEngine:
    """Who speaks depends on all it is given, and so on what the speaker cache has kept. Fails at step *fails_at*."""

    def __init__(self, fails_at: int | None = None) -> None:
        self.steps, self.freed, self._fails_at = 0, 0, fails_at
        self._weights = np.random.default_rng(5).standard_normal((512, 64)).astype(np.float32)

    def forward(self, step_input: np.ndarray) -> np.ndarray:
        if self.steps == self._fails_at:
            raise GpuEngineError("The native diarizer failed: hipStreamSynchronize(s): unspecified launch failure")
        self.steps += 1
        heard = step_input + step_input.mean(axis=0)
        return (heard / np.linalg.norm(heard, axis=1, keepdims=True) @ self._weights).reshape(-1, 8)

    def free(self) -> None:
        self.freed += 1


@pytest.mark.parametrize("finished", [False, True])
def test_a_card_that_fails_in_the_middle_of_a_meeting_leaves_the_rest_to_the_processor_and_everybody_keeps_their_number(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, finished: bool,
) -> None:
    snapshot, sound = _with_weights(_snapshot(tmp_path)), _speech(90)
    asked_for: list[Path] = []

    def labels(card: _FakeEngine, processor: _FakeEngine) -> list[int]:
        monkeypatch.setattr(diarization, "_Engine", lambda *_given: card)
        monkeypatch.setattr(cpu_diarizer, "open_engine", lambda folder: asked_for.append(folder) or processor)
        diarizer = NativeDiarizer(snapshot, tmp_path / "nd.dll", finished)
        found = [label for at in range(0, len(sound), 8000) for label in diarizer.push(sound[at:at + 8000], last=at + 8000 >= len(sound))]
        diarizer.dispose()
        return found

    card, processor = _FakeEngine(fails_at=2), _FakeEngine()
    in_one_go = _FakeEngine()

    assert labels(card, processor) == labels(in_one_go, _FakeEngine())
    assert asked_for == [snapshot], "once, and not for the card that never failed"
    assert (card.steps, card.steps + processor.steps) == (2, in_one_go.steps)
    assert (card.freed, processor.freed, in_one_go.freed) == (1, 1, 1)


def test_a_speaker_model_that_was_let_go_does_not_come_back_on_the_processor(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    card, on_the_processor = MagicMock(), MagicMock()
    card.forward.side_effect = TranscriptionError("The native diarizer was freed")
    monkeypatch.setattr(diarization, "_Engine", lambda *_given: card)
    monkeypatch.setattr(cpu_diarizer, "open_engine", on_the_processor)
    diarizer = NativeDiarizer(_with_weights(_snapshot(tmp_path)), tmp_path / "nd.dll")

    with pytest.raises(TranscriptionError, match="was freed"):
        diarizer.push(_speech(3))

    on_the_processor.assert_not_called()


def test_the_diarization_module_never_imports_torch() -> None:
    probe = "import sys, skryb.meetings.diarization; print('torch' in sys.modules or 'transformers' in sys.modules)"
    result = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, check=True)

    assert result.stdout.strip() == "False"
