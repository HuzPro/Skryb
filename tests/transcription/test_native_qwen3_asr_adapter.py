"""The native Qwen3-ASR adapter and its packer, without the DLL, a GPU or real weights.

Real-weights accuracy and speed are checked by hand with native/bench
(reference.py, qasr-bench.exe, compare.py) against the PyTorch reference.
"""

import ctypes
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from skryb.core.exceptions import GpuEngineError, TranscriptionError
from skryb.recording.audio_segment import AudioSegment
from skryb.transcription import native_qwen3_asr_adapter as adapter_module
from skryb.transcription import qwen3_asr_pack
from skryb.transcription.native_qwen3_asr_adapter import (
    NativeQwen3AsrAdapter,
    apply_punctuation_marks,
    packed_model_path,
)


def test_the_packed_file_lives_inside_the_snapshot_it_came_from(tmp_path: Path) -> None:
    assert packed_model_path(tmp_path) == tmp_path / ".qasr" / "qwen3-asr.bin"


def test_a_missing_dll_fails_with_the_build_command(tmp_path: Path) -> None:
    packed_model_path(tmp_path).parent.mkdir()
    packed_model_path(tmp_path).write_bytes(b"QASR0001")
    adapter = NativeQwen3AsrAdapter(tmp_path, dll_path=tmp_path / "missing.dll")

    with pytest.raises(TranscriptionError, match="build.sh"):
        adapter.load_model()


def test_transcribing_before_loading_is_refused(tmp_path: Path) -> None:
    adapter = NativeQwen3AsrAdapter(tmp_path, dll_path=tmp_path / "missing.dll")
    audio = AudioSegment(data=np.zeros(16000, dtype=np.float32), sample_rate=16000)

    with pytest.raises(TranscriptionError, match="isn't loaded"):
        adapter.transcribe(audio)


class _FakeQasr:
    """Stands in for qasr.dll: writes a fixed transcript into the caller's buffer."""

    def __init__(self, transcript: str | bytes, question_probability: float = -1.0) -> None:
        self._transcript = transcript.encode() if isinstance(transcript, str) else transcript
        self._question_probability = question_probability

    def qasr_question_probability(self, handle) -> float:  # noqa: ANN001
        return self._question_probability

    def qasr_transcribe(self, handle, samples, count, buffer, size) -> int:  # noqa: ANN001
        ctypes.memmove(buffer, self._transcript, len(self._transcript))
        return len(self._transcript)

    def qasr_stats(self, handle) -> bytes:  # noqa: ANN001
        return b"{}"


def test_spoken_urdu_written_in_hindi_script_is_typed_as_roman_urdu(tmp_path: Path) -> None:
    adapter = NativeQwen3AsrAdapter(tmp_path)
    adapter._lib, adapter._handle = _FakeQasr("Slack से निकाल रहे हैं, ठीक है?"), 1
    audio = AudioSegment(data=np.zeros(16000, dtype=np.float32), sample_rate=16000)

    assert adapter.transcribe(audio).text == "Slack se nikal rahe hain, theek hai?"


@pytest.mark.parametrize(("raw", "expected"), [
    ("हम काम कर रहे हैं".encode()[:-1], "hum kaam kar rahe hai"),
    ("हम काम कर रहे हैं".encode()[:-2], "hum kaam kar rahe hai"),
    ("ठीक है ".encode() + b"\xe0\xa4", "theek hai"),
    ("हम ठीक हैं".encode() + b"\xef\xbf\xbd", "hum theek hain"),
    ("हम ठीक हैं \ufffd\ufffd ".encode(), "hum theek hain"),
    (b"Ship it \xf0\x9f\x98", "Ship it"),
    (b"Ship it\x80\xbf", "Ship it"),
    (b"\xe0\xa4\xe0\xa4", ""),
    (b"\x80\x80", ""),
    ("Café résumé naïve".encode(), "Café résumé naïve"),
])
def test_truncated_trailing_utf8_bytes_or_replacement_chars_never_leak_into_text(
    tmp_path: Path, raw: bytes, expected: str,
) -> None:
    adapter = NativeQwen3AsrAdapter(tmp_path)
    adapter._lib, adapter._handle = _FakeQasr(raw), 1
    audio = AudioSegment(data=np.zeros(16000, dtype=np.float32), sample_rate=16000)

    text = adapter.transcribe(audio).text

    assert "\ufffd" not in text
    assert text == expected


def test_a_dictation_the_card_cannot_finish_is_an_error_the_loader_knows_as_the_cards(tmp_path: Path) -> None:
    adapter = NativeQwen3AsrAdapter(tmp_path)
    adapter._lib, adapter._handle = SimpleNamespace(qasr_transcribe=lambda *_args: -1), 1

    with pytest.raises(GpuEngineError, match="Qwen3-ASR stopped with an error"):
        adapter.warmup()


def test_dispose_before_loading_does_nothing(tmp_path: Path) -> None:
    NativeQwen3AsrAdapter(tmp_path).dispose()


def test_the_byte_decoder_maps_all_256_bytes_back_exactly_once() -> None:
    decoder = qwen3_asr_pack._byte_decoder()

    assert sorted(decoder.values()) == list(range(256))
    assert decoder["Ġ"] == ord(" ")
    assert decoder["Ċ"] == ord("\n")


def test_the_vocab_keeps_token_bytes_and_blanks_only_special_tokens(tmp_path: Path) -> None:
    tokenizer = {
        "model": {"vocab": {"Hello": 0, "Ġworld": 1, "Ã©": 2, "Ġ": 3}},
        "added_tokens": [
            {"id": 151645, "content": "<|im_end|>", "special": True},
            {"id": 151704, "content": "<asr_text>", "special": False},
        ],
    }
    (tmp_path / "tokenizer.json").write_text(json.dumps(tokenizer), encoding="utf-8")

    offsets, blob = qwen3_asr_pack._vocab(tmp_path)

    def piece(i: int) -> bytes:
        return blob[offsets[i]:offsets[i + 1]].tobytes()

    assert len(offsets) == 151936 + 1
    assert piece(0) == b"Hello"
    assert piece(1) == b" world"
    assert piece(2) == "é".encode()
    assert piece(151645) == b""
    assert piece(151704) == b"<asr_text>"
    assert piece(5000) == b""


def _transcribe(tmp_path: Path, transcript: str, probability: float, threshold: float | None = 0.3) -> str:
    adapter = NativeQwen3AsrAdapter(tmp_path, question_threshold=threshold)
    adapter._lib, adapter._handle = _FakeQasr(transcript, probability), 1
    return adapter.transcribe(AudioSegment(data=np.zeros(16000, dtype=np.float32), sample_rate=16000)).text


class TestHearingQuestions:
    def test_a_full_stop_the_engine_nearly_made_a_question_mark_becomes_one(self, tmp_path: Path) -> None:
        assert _transcribe(tmp_path, "Why not store it all in the same storage.", 0.37) == (
            "Why not store it all in the same storage?"
        )

    def test_a_full_stop_the_engine_was_sure_of_stays(self, tmp_path: Path) -> None:
        assert _transcribe(tmp_path, "Do the prod push stuff.", 0.04) == "Do the prod push stuff."

    def test_the_bar_itself_counts_as_a_question(self, tmp_path: Path) -> None:
        assert _transcribe(tmp_path, "This one, right.", 0.3) == "This one, right?"

    def test_switched_off_it_leaves_even_a_near_certain_question_alone(self, tmp_path: Path) -> None:
        assert _transcribe(tmp_path, "How long.", 0.99, threshold=None) == "How long."

    def test_an_ellipsis_is_never_turned_into_a_question(self, tmp_path: Path) -> None:
        assert _transcribe(tmp_path, "So I was thinking...", 0.9) == "So I was thinking..."

    def test_a_question_mark_the_engine_wrote_itself_is_kept(self, tmp_path: Path) -> None:
        assert _transcribe(tmp_path, "How big is the damage?", -1.0) == "How big is the damage?"

    def test_an_engine_built_before_the_readout_still_transcribes(self, tmp_path: Path) -> None:
        class _OlderQasr(_FakeQasr):
            def __getattribute__(self, name: str):  # noqa: ANN204
                if name == "qasr_question_probability":
                    raise AttributeError(name)
                return super().__getattribute__(name)

        adapter = NativeQwen3AsrAdapter(tmp_path)
        adapter._lib, adapter._handle = _OlderQasr("Is it done.", 0.9), 1
        audio = AudioSegment(data=np.zeros(16000, dtype=np.float32), sample_rate=16000)

        assert adapter.transcribe(audio).text == "Is it done."

    def test_only_the_last_full_stop_changes(self, tmp_path: Path) -> None:
        assert _transcribe(tmp_path, "Are you sure. Like we're good to disable the keys.", 0.5) == (
            "Are you sure. Like we're good to disable the keys?"
        )

    def test_urdu_in_hindi_script_still_becomes_roman_urdu_after_the_change(self, tmp_path: Path) -> None:
        assert _transcribe(tmp_path, "हाँ जी क्या बात हुई.", 0.4) == "haan ji kya baat hui?"

    def test_an_empty_transcript_stays_empty(self, tmp_path: Path) -> None:
        assert _transcribe(tmp_path, "", 0.9) == ""


class _FakeMarkedQasr(_FakeQasr):
    """Stands in for a qasr.dll that exports per-mark punctuation probabilities."""

    def __init__(self, transcript: str, marks: list[dict[str, object]] | bytes) -> None:
        super().__init__(transcript, question_probability=-1.0)
        self._marks_payload = marks if isinstance(marks, bytes) else json.dumps(marks).encode("utf-8")

    def qasr_punctuation_marks(self, handle: object) -> bytes:
        return self._marks_payload


def _mark(
    text: str,
    needle: str,
    p_dot: float,
    p_question: float,
    p_comma: float,
    *,
    is_final: bool = False,
) -> dict[str, object]:
    """Build a mark entry using the UTF-8 byte offset of the last char of *needle* in *text*."""
    raw = text.encode("utf-8")
    target = needle.encode("utf-8")
    offset = raw.index(target) + len(target) - 1
    return {
        "offset": offset,
        "mark": chr(raw[offset]),
        "p_dot": p_dot,
        "p_question": p_question,
        "p_comma": p_comma,
        "is_final": is_final,
    }


class TestPerMarkPunctuation:
    def test_mid_dictation_and_final_questions_are_both_promoted_while_confident_stops_stay(self) -> None:
        text = "Are you free tomorrow. We could meet at noon. Does that work."
        marks = [
            _mark(text, "tomorrow.", 0.55, 0.40, 0.05),
            _mark(text, "noon.", 0.94, 0.02, 0.04),
            _mark(text, "work.", 0.60, 0.35, 0.05, is_final=True),
        ]

        result = apply_punctuation_marks(text, marks)

        assert result == "Are you free tomorrow? We could meet at noon. Does that work?"

    @pytest.mark.parametrize(
        ("text", "needle"),
        [
            ("Pi is about 3.14 today.", "3."),
            ("We released v0.20 yesterday.", "v0."),
            ("Open example.com in a tab.", "example."),
            ("Ask Dr. Maya about it.", "Dr."),
            ("Use e.g. this format.", "e.g."),
            ("So I was thinking...", "..."),
        ],
    )
    def test_decimals_versions_domains_abbreviations_and_ellipses_are_never_altered(
        self, text: str, needle: str,
    ) -> None:
        marks = [_mark(text, needle, 0.1, 0.9, 0.0)]

        assert apply_punctuation_marks(text, marks) == text

    def test_a_final_stop_after_a_version_or_the_word_no_can_still_promote_to_a_question(self) -> None:
        version_text = "Did we ship v0.20."
        assert apply_punctuation_marks(
            version_text, [_mark(version_text, "v0.20.", 0.5, 0.45, 0.05, is_final=True)],
        ) == "Did we ship v0.20?"

        no_text = "Yes or no."
        assert apply_punctuation_marks(
            no_text, [_mark(no_text, "no.", 0.5, 0.45, 0.05, is_final=True)],
        ) == "Yes or no?"

    def test_a_comma_torn_non_final_stop_demotes_to_a_comma_and_lowercases_ordinary_words(self) -> None:
        text = "We checked the logs. Then restarted the service."
        marks = [_mark(text, "logs.", 0.55, 0.02, 0.43)]

        assert apply_punctuation_marks(text, marks) == "We checked the logs, then restarted the service."

    def test_a_stop_below_the_general_comma_bar_stays_before_non_conjunctions_but_demotes_before_conjunctions(
        self,
    ) -> None:
        plain = "We finished the build. Everything looked green."
        assert apply_punctuation_marks(plain, [_mark(plain, "build.", 0.65, 0.0, 0.35)]) == plain

        conjunction = "We finished the build. And pushed the patch."
        assert apply_punctuation_marks(
            conjunction, [_mark(conjunction, "build.", 0.65, 0.0, 0.35)],
        ) == "We finished the build, and pushed the patch."

        confident = "We finished the build. And pushed the patch."
        assert apply_punctuation_marks(confident, [_mark(confident, "build.", 0.90, 0.0, 0.10)]) == confident

    def test_a_final_stop_is_never_demoted_to_a_comma_even_when_comma_odds_are_high(self) -> None:
        text = "We finished the build."
        marks = [_mark(text, "build.", 0.50, 0.0, 0.50, is_final=True)]

        assert apply_punctuation_marks(text, marks) == text

    def test_a_stop_before_a_newline_is_never_demoted_to_a_comma(self) -> None:
        text = "First line.\nSecond line."
        marks = [_mark(text, "line.", 0.50, 0.0, 0.50)]

        assert apply_punctuation_marks(text, marks) == text

    def test_a_non_final_stop_more_torn_toward_comma_than_question_demotes_instead_of_asking(self) -> None:
        text = "We ran the suite. And watched the logs."
        marks = [_mark(text, "suite.", 0.40, 0.22, 0.38)]

        assert apply_punctuation_marks(text, marks) == "We ran the suite, and watched the logs."

    @pytest.mark.parametrize(
        ("text", "needle", "expected"),
        [
            ("We paused early. I'm checking now.", "early.", "We paused early, I'm checking now."),
            ("We paused early. I agree.", "early.", "We paused early, I agree."),
            ("We checked the logs. API latency spiked.", "logs.", "We checked the logs, API latency spiked."),
            ("Tell Maya soon. Maya already knows.", "soon.", "Tell Maya soon, Maya already knows."),
        ],
    )
    def test_demotion_preserves_capitals_for_I_acronyms_and_mid_sentence_names(
        self, text: str, needle: str, expected: str,
    ) -> None:
        marks = [_mark(text, needle, 0.52, 0.02, 0.46)]

        assert apply_punctuation_marks(text, marks) == expected

    def test_arabic_mid_dictation_marks_use_arabic_question_and_comma_characters(self) -> None:
        text = "متى نبدأ اليوم. نراجع الأرقام. وبعدين نرسل التقرير."
        marks = [
            _mark(text, "اليوم.", 0.50, 0.45, 0.05),
            _mark(text, "الأرقام.", 0.52, 0.02, 0.46),
            _mark(text, "التقرير.", 0.95, 0.02, 0.03, is_final=True),
        ]

        result = apply_punctuation_marks(text, marks, language="ar")

        assert result == "متى نبدأ اليوم؟ نراجع الأرقام، وبعدين نرسل التقرير."

    def test_adapter_consumes_per_mark_json_from_the_dll_before_romanizing(self, tmp_path: Path) -> None:
        text = "हाँ जी क्या बात हुई. सब ठीक है."
        marks = [
            _mark(text, "हुई.", 0.50, 0.45, 0.05),
            _mark(text, "है.", 0.90, 0.05, 0.05, is_final=True),
        ]
        adapter = NativeQwen3AsrAdapter(tmp_path)
        adapter._lib, adapter._handle = _FakeMarkedQasr(text, marks), 1
        audio = AudioSegment(data=np.zeros(16000, dtype=np.float32), sample_rate=16000)

        assert adapter.transcribe(audio).text == "haan ji kya baat hui? sab theek hai."

    def test_adapter_ignores_malformed_or_empty_mark_payloads_and_honors_threshold_none(self, tmp_path: Path) -> None:
        audio = AudioSegment(data=np.zeros(16000, dtype=np.float32), sample_rate=16000)
        text = "Are you sure. Let's check."
        marks = [_mark(text, "sure.", 0.50, 0.45, 0.05)]

        bad_adapter = NativeQwen3AsrAdapter(tmp_path)
        bad_adapter._lib, bad_adapter._handle = _FakeMarkedQasr(text, b"not-json"), 1
        assert bad_adapter.transcribe(audio).text == text

        off_adapter = NativeQwen3AsrAdapter(tmp_path, question_threshold=None)
        off_adapter._lib, off_adapter._handle = _FakeMarkedQasr(text, marks), 1
        assert off_adapter.transcribe(audio).text == text

    def test_messy_and_out_of_order_mark_entries_are_handled_safely(self) -> None:
        text = "Is it ready. We can ship."
        good_mark = _mark(text, "ready.", 0.50, 0.45, 0.05)
        messy_marks: list[dict[str, object]] = [
            {"offset": True, "p_dot": 0.5, "p_question": 0.5},
            {"offset": -1, "p_dot": 0.5, "p_question": 0.5},
            {"offset": 9999, "p_dot": 0.5, "p_question": 0.5},
            {"offset": 0, "p_dot": float("nan"), "p_question": float("inf")},
            good_mark,
            dict(good_mark),
        ]

        assert apply_punctuation_marks(text, messy_marks) == "Is it ready? We can ship."

    def test_a_long_unicode_dictation_with_thousands_of_marks_is_processed_accurately(self) -> None:
        unit = "Café ready. And moving on. "
        count = 1000
        text = (unit * count).rstrip()
        raw = text.encode("utf-8")
        marks: list[dict[str, object]] = []
        cursor = 0
        for index in range(count):
            first_dot = raw.index(b".", cursor)
            second_dot = raw.index(b".", first_dot + 1)
            marks.append({
                "offset": first_dot, "mark": ".",
                "p_dot": 0.55, "p_question": 0.02, "p_comma": 0.43, "is_final": False,
            })
            marks.append({
                "offset": second_dot, "mark": ".",
                "p_dot": 0.90, "p_question": 0.05, "p_comma": 0.05, "is_final": index == count - 1,
            })
            cursor = second_dot + 1

        result = apply_punctuation_marks(text, marks)

        assert result.count("Café ready, and moving on.") == count

    def test_question_starters_and_tags_promote_at_the_lower_cue_threshold_while_statements_do_not(self) -> None:
        starter = "What happened to the build."
        tag = "We can ship this today, right."
        plain = "We shipped the build today."

        assert apply_punctuation_marks(starter, [_mark(starter, "build.", 0.84, 0.16, 0.0, is_final=True)]) == (
            "What happened to the build?"
        )
        assert apply_punctuation_marks(tag, [_mark(tag, "right.", 0.85, 0.15, 0.0, is_final=True)]) == (
            "We can ship this today, right?"
        )
        assert apply_punctuation_marks(plain, [_mark(plain, "today.", 0.84, 0.16, 0.0, is_final=True)]) == plain

    def test_final_question_probability_is_reported_on_the_result(self, tmp_path: Path) -> None:
        text = "Are we ready."
        marks = [_mark(text, "ready.", 0.70, 0.30, 0.0, is_final=True)]
        adapter = NativeQwen3AsrAdapter(tmp_path)
        adapter._lib, adapter._handle = _FakeMarkedQasr(text, marks), 1
        audio = AudioSegment(data=np.zeros(16000, dtype=np.float32), sample_rate=16000)

        result = adapter.transcribe(audio)

        assert result.text == "Are we ready?"
        assert result.question_probability == pytest.approx(0.30)

    def test_clips_longer_than_forty_five_seconds_split_at_pauses_and_join_piece_text(self, tmp_path: Path) -> None:
        calls: list[int] = []

        class _CountingQasr(_FakeQasr):
            def qasr_transcribe(self, handle, samples, count, buffer, size) -> int:  # noqa: ANN001
                calls.append(int(count))
                piece = f"Part {len(calls)}."
                raw = piece.encode()
                ctypes.memmove(buffer, raw, len(raw))
                return len(raw)

        samples = np.full(16000 * 50, 0.2, dtype=np.float32)
        samples[16000 * 28 : 16000 * 29] = 0.0
        adapter = NativeQwen3AsrAdapter(tmp_path)
        adapter._lib, adapter._handle = _CountingQasr(""), 1

        result = adapter.transcribe(AudioSegment(data=samples, sample_rate=16000))

        assert len(calls) == 2 + 1  # and what is heard across the cut
        assert result.text == "Part 1. Part 2."


class TestQ8PackingAndHostPreload:
    def test_quantize_q8_packs_aligned_int8_and_scales_matching_bf16_values(self) -> None:
        rng = np.random.default_rng(7)
        values = rng.uniform(-0.5, 0.5, size=(12, 64)).astype(np.float32)
        values[3, :32] = 0.0  # all-zero group stays finite with scale 1
        bf16_bits = (values.view(np.uint32) >> 16).astype(np.uint16)

        blob = qwen3_asr_pack.quantize_q8(bf16_bits)

        q_bytes = 12 * 64
        s_off = -(-q_bytes // 256) * 256
        q = blob[:q_bytes].view(np.int8).reshape(12, 64)
        scales = blob[s_off:].view(np.float16).reshape(12, 2)
        reconstructed = q.astype(np.float32) * np.repeat(scales.astype(np.float32), 32, axis=1)
        bf16_ref = (bf16_bits.astype(np.uint32) << 16).view(np.float32)

        assert blob.nbytes == s_off + 12 * 2 * 2
        assert np.all(scales[3, 0] == np.float16(1.0))
        assert np.all(q[3, :32] == 0)
        assert np.max(np.abs(reconstructed - bf16_ref)) < 0.006

    def test_quantize_q8_rejects_width_not_divisible_by_thirty_two(self) -> None:
        with pytest.raises(ValueError, match="divisible by 32"):
            qwen3_asr_pack.quantize_q8(np.zeros((4, 48), dtype=np.uint16))

    def test_old_bf16_pack_is_upgraded_only_when_checkpoint_safetensors_are_present(self, tmp_path: Path) -> None:
        packed = packed_model_path(tmp_path)
        packed.parent.mkdir()
        packed.write_bytes(qwen3_asr_pack.PACK_MAGIC_BF16 + b"\x00" * 16)
        adapter = NativeQwen3AsrAdapter(tmp_path)

        assert adapter._needs_pack(packed) is False

        (tmp_path / "model.safetensors").write_bytes(b"")
        assert adapter._needs_pack(packed) is True

        packed.write_bytes(qwen3_asr_pack.PACK_MAGIC_Q8 + b"\x00" * 16)
        assert adapter._needs_pack(packed) is False

    def test_cuda_adapter_uses_and_claims_native_host_preload(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        from skryb.core import host_bridge
        from skryb.core.host_bridge import PreloadedQasr

        packed = packed_model_path(tmp_path)
        packed.parent.mkdir()
        packed.write_bytes(qwen3_asr_pack.PACK_MAGIC_Q8)

        monkeypatch.setattr(host_bridge, "host_owns_mutex", lambda: True)
        monkeypatch.setattr(
            host_bridge,
            "take_preloaded_qasr",
            lambda path: PreloadedQasr(dll_handle=111, engine_handle=222, load_ms=420.0) if path == packed else None,
        )
        fake_lib = _FakeQasr("")
        monkeypatch.setattr(
            "skryb.transcription.native_qwen3_asr_adapter._configure_library",
            lambda _lib: fake_lib,
        )
        monkeypatch.setattr(ctypes, "CDLL", lambda *_args, **_kwargs: fake_lib)

        adapter = NativeQwen3AsrAdapter(tmp_path, cuda=True)
        assert adapter.uses_native_host_preload is True
        adapter.load_model()
        assert adapter.is_model_loaded() is True
        assert adapter._handle == 222
        assert adapter.needs_startup_warmup is False


class _Card(_FakeQasr):
    """qasr.dll on a graphics card: every load gets a handle of its own, and only a loaded one can transcribe."""

    def __init__(self, transcript: str) -> None:
        super().__init__(transcript)
        self.loaded: list[int] = []
        self.loads = 0

    def qasr_load(self, path: bytes, error, size: int) -> int:  # noqa: ANN001
        self.loads += 1
        self.loaded.append(self.loads)
        return self.loads

    def qasr_free(self, handle: int) -> None:
        self.loaded.remove(handle)

    def qasr_transcribe(self, handle, samples, count, buffer, size) -> int:  # noqa: ANN001
        assert handle in self.loaded
        return super().qasr_transcribe(handle, samples, count, buffer, size)


class TestRest:
    CLIP = AudioSegment(data=np.zeros(16000, dtype=np.float32), sample_rate=16000)

    @pytest.fixture
    def card(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> _Card:
        packed_model_path(tmp_path).parent.mkdir()
        packed_model_path(tmp_path).write_bytes(qwen3_asr_pack.PACK_MAGIC_Q8)
        card = _Card("Wir treffen uns um zwölf.")
        monkeypatch.setattr(adapter_module, "_open_library", lambda _path: card)
        return card

    def test_nothing_stays_on_the_card_and_the_next_text_loads_the_model_again(self, tmp_path: Path, card: _Card) -> None:
        adapter = NativeQwen3AsrAdapter(tmp_path)
        adapter.load_model()

        adapter.rest()
        adapter.rest()
        assert card.loaded == []
        assert adapter.is_model_loaded()

        assert adapter.transcribe(self.CLIP).text == "Wir treffen uns um zwölf."
        assert card.loaded == [2]
        adapter.dispose()
        adapter.dispose()
        assert card.loaded == []
        with pytest.raises(TranscriptionError, match="isn't loaded"):
            adapter.transcribe(self.CLIP)

    @pytest.mark.parametrize(("load_ms", "on_the_card"), [(640.0, []), (3000.0, [222]), (21_500.0, [222])])
    def test_a_model_skryb_exe_took_long_to_load_stays(
        self, tmp_path: Path, card: _Card, monkeypatch: pytest.MonkeyPatch, load_ms: float, on_the_card: list[int],
    ) -> None:
        from skryb.core import host_bridge

        handed_over = [host_bridge.PreloadedQasr(dll_handle=111, engine_handle=222, load_ms=load_ms)]
        monkeypatch.setattr(host_bridge, "take_preloaded_qasr", lambda _path: handed_over.pop() if handed_over else None)
        monkeypatch.setattr(adapter_module, "_configure_library", lambda _lib: card)
        monkeypatch.setattr(ctypes, "CDLL", lambda *_args, **_kwargs: card)
        card.loaded.append(222)
        adapter = NativeQwen3AsrAdapter(tmp_path)
        adapter.load_model()

        adapter.rest()

        assert card.loaded == on_the_card
        assert adapter.transcribe(self.CLIP).text == "Wir treffen uns um zwölf."

    def test_packing_a_new_download_does_not_count_as_loading(
        self, tmp_path: Path, card: _Card, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        now = [0.0]
        monkeypatch.setattr(adapter_module, "time", SimpleNamespace(perf_counter=lambda: now[0]))
        packed_model_path(tmp_path).unlink()
        monkeypatch.setattr(NativeQwen3AsrAdapter, "_pack_snapshot", lambda _self, _packed: now.__setitem__(0, 95.0))
        adapter = NativeQwen3AsrAdapter(tmp_path)

        adapter.load_model()

        assert adapter.load_seconds == 0.0
