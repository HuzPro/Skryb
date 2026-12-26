"""Qwen3-ASR-1.7B on an Intel NPU or Intel graphics through OpenVINO, with no torch.

The audio encoder runs one 8 s window at a time at fp16 and Qwen3's text decoder runs with int8 weights in
the NPU plugin's own LLM pipeline (NPUW), which keeps the K/V cache on the device. Both graphs are built from
``model.safetensors`` in seconds the first time (``openvino_qwen3_asr_graph``), into
``snapshots/<sha>/.openvino``, and compiled once into OpenVINO's cache beside them.

A decoder pass reads all 1.7 GB of weights whether it checks one token or sixteen, so decoding is
speculative: a smaller engine (Phonon, or in a meeting whatever dictation runs) transcribes the clip while this
one encodes it, its text is the draft, each pass checks up to ``PASS_WIDTH`` drafted tokens, and the ones the
decoder would have written itself are kept. The text is exactly what greedy decoding gives; the draft only saves
passes. On a Core 5 320 a 10 s clip takes about 0.6 s this way against 2.5 s token by token, and 9 s through
transformers on the CPU.

Intel graphics run the same graphs when there is no NPU, or before it when they are a card of their own. That is
experimental: the graphs were never run on any. A device that refuses the decoder or computes something else than the
CPU hands over to the next one, in the end OpenVINO's CPU device. One that stops working mid-session hands over to the
CPU at once, because somebody is waiting for the text. The engine says so in ``device_note``.
"""

import logging
import threading
import time
from bisect import bisect_left
from collections import defaultdict
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from skryb.core.action_dispatcher import ThreadedActionDispatcher
from skryb.core.exceptions import TranscriptionError
from skryb.downloads.failure import in_words
from skryb.recording.audio_segment import AudioSegment
from skryb.transcription.cuts import mended
from skryb.transcription.engine import TranscriptionEngine
from skryb.transcription.hf_model_manager import loadable_snapshot_dir
from skryb.transcription.openvino_devices import (
    CPU, NPU, NPU_CONFIG, called, intel_graphics, saved_as, shown, surviving, trusted,
)
from skryb.transcription.openvino_parakeet_adapter import (
    delete_cache_directory, delete_graph, import_openvino, set_numpy_blas_threads, split_at_pauses,
)
from skryb.transcription.openvino_graph import open_checkpoint, opset, widen_bf16
from skryb.transcription.openvino_qwen3_asr_graph import (
    DECODER_FILENAME, EMBEDDING, ENCODER_FILENAME, REPLACED_DECODER_FILENAME, REPLACED_ENCODER_FILENAME,
    WINDOW_FRAMES, build, window_tokens,
)
from skryb.transcription.qwen3_asr_adapter import fold_loops, is_looping, new_token_budget
from skryb.transcription.qwen3_asr_prompt import ASR_TEXT_MARK, LANGUAGE_NAMES, NOBODY, SURE_OF_NOBODY, prompt_text
from skryb.transcription.qwen3_asr_vocabulary import Vocabulary
from skryb.transcription.result import TranscriptionResult
from skryb.transcription.roman_urdu import heard_language, romanize
from skryb.transcription.speculative_draft import Draft
from skryb.transcription.whisper_features import log_mel_features

_logger = logging.getLogger(__name__)

_SAMPLE_RATE = 16_000
_HOP_SAMPLES = 160
# Qwen3-ASR's feature extractor pads anything shorter than half a second with silence.
_SHORTEST_SAMPLES = 8_000
EXPORT_DIRECTORY_NAME = ".openvino"
CACHE_DIRECTORY_NAME = "compiled"
# Up to 0.32 OpenVINO named the files itself, gigabytes nothing reads any more.
_STALE_CACHE_DIRECTORY_NAMES = ("compiled-npu", "compiled-cpu")
_TOKEN_CACHE_LIMIT = 64
# Tokens checked per decoder pass. On a Core 5 320 a pass costs about 55 ms at 1 or 16 tokens; 32 is refused.
PASS_WIDTH = 16
# The prompt is prefilled 128 tokens at a time: a 3 s clip's 70-token prompt takes 0.14 s against 0.23 s at
# 256. Past three chunks NPUW's default "pyramid" attention gives wrong logits, so attention stays static.
PREFILL_CHUNK = 128
MAX_PROMPT_TOKENS = 1024
MAX_RESPONSE_TOKENS = 512
# 13 audio tokens a second: 45 s leaves room in the prompt for names to spell and the drafted tokens.
PIECE_SECONDS = 45
# Hindi script takes up to 17 tokens a second, and an answer stops at MAX_RESPONSE_TOKENS.
HINDI_PIECE_SECONDS = 28
_NPU_DECODER_CONFIG = {
    **NPU_CONFIG,
    "NPU_USE_NPUW": "YES",
    "NPUW_LLM": "YES",
    "NPUW_LLM_MAX_PROMPT_LEN": MAX_PROMPT_TOKENS,
    "NPUW_LLM_MIN_RESPONSE_LEN": MAX_RESPONSE_TOKENS,
    "NPUW_LLM_MAX_GENERATION_TOKEN_LEN": PASS_WIDTH,
    "NPUW_LLM_PREFILL_CHUNK_SIZE": PREFILL_CHUNK,
    "NPUW_LLM_PREFILL_ATTENTION_HINT": "STATIC",
    # Measured on Wildcat Lake NPU 5: cuts every 16-token pass from 65.5 ms to 54.6 ms with bit-identical logits.
    "NPUW_LLM_GENERATE_HINT": "BEST_PERF",
    "NPUW_LLM_OPTIMIZE_V_TENSORS": "YES",
    "NPUW_ATTN_NO_COPY": "YES",
}
# Per model folder. A settings change during a start, or a model picked again while its new decoder is still being made,
# would write the same files from two threads.
_ONE_LOAD_AT_A_TIME: defaultdict[str, threading.Lock] = defaultdict(threading.Lock)


class OpenVinoQwen3AsrAdapter(TranscriptionEngine):
    """Batch and meeting Qwen3-ASR. One call at a time, like every adapter here.

    *name* is the model's name in what the engine tells the user, such as which device it ended up on.

    *drafter*, when set, transcribes the same clip with another engine; its text drafts English decodes. When it
    isn't set by then, *draft_engine* loads behind the model, or behind the first English clip where dictation
    started in another language, and becomes the drafter.
    """

    name = "Qwen3-ASR"

    def __init__(
        self, model_dir: Path, repo_id: str, revision: str = "", language: str = "en",
        draft_engine: TranscriptionEngine | None = None,
    ) -> None:
        self._model_dir = model_dir
        self._repo_id = repo_id
        self._revision = revision
        self._language = language if language in LANGUAGE_NAMES else "en"
        self.drafter: Callable[[AudioSegment], str] | None = None
        self._draft_engine = draft_engine
        self._drafter_asked_for = False
        self._encoder: object = None
        self._encoder_req: tuple[object, object] | None = None
        self._decoder: _Decoder | None = None
        self._draft_pool: ThreadPoolExecutor | None = None
        self._blas_threads_before: int | None = None
        self._embedding: np.ndarray | None = None
        self._tokenizer: Vocabulary | None = None
        self._token_cache: dict[str, tuple[int, ...]] = {}
        self._eos: tuple[int, ...] = ()
        self._device: str | None = None
        self._audio_device: str | None = None
        self._note: str | None = None
        self._files: Path | None = None
        self._core: object = None
        self._ops: object = None
        # What went wrong on each device that wouldn't do, by graph file and device.
        self._refused: dict[tuple[str, str], str] = {}
        self._comparing = threading.Lock()
        self._lock = threading.Lock()

    @property
    def encoder_device(self) -> str | None:
        return self._device and shown(self._device)

    @property
    def device_note(self) -> str | None:
        return self._note

    def load_model(self) -> None:
        started_at = time.monotonic()
        openvino = import_openvino()
        snapshot = loadable_snapshot_dir(self._model_dir, self._repo_id, self._revision)
        self._core, self._ops, self._refused = openvino.Core(), opset(openvino), {}
        self._embedding, self._files = _load_embedding(snapshot), snapshot / EXPORT_DIRECTORY_NAME
        with ThreadPoolExecutor(1) as beside:
            tokenizer = beside.submit(_tokenizer, snapshot)
            if self._goes_on_with_the_old_decoder():
                ThreadedActionDispatcher().dispatch(
                    partial(self._prepare_the_new_decoder, openvino, snapshot, partial(_word_scores, self._embedding)))
            else:
                with _ONE_LOAD_AT_A_TIME[str(self._files)]:
                    self._build_and_bring_up(openvino, snapshot)
            self._tokenizer, self._eos = tokenizer.result()
        if self._device == NPU and self._blas_threads_before is None:
            self._blas_threads_before = set_numpy_blas_threads(1)
        _logger.info("[load_model %s openvino] on %s in %.2fs", self.name, self._device, time.monotonic() - started_at)
        if self._language == "en":
            self._ask_for_drafter()

    def _build_and_bring_up(self, openvino: object, snapshot: Path) -> None:
        """Both graphs, built when they aren't there yet. What they replaced is deleted."""
        if not (self._files / DECODER_FILENAME).is_file() or not (self._files / ENCODER_FILENAME).is_file():
            _logger.info("Building %s's OpenVINO graphs (once per download) in %s", self.name, self._files)
            build_started = time.monotonic()
            build(openvino, snapshot, self._files)
            _logger.info("Built in %.1fs", time.monotonic() - build_started)
        self._bring_up(devices(self._core))
        for stale in _STALE_CACHE_DIRECTORY_NAMES:
            delete_cache_directory(self._files / stale)
        delete_graph(self._files / REPLACED_DECODER_FILENAME)
        delete_graph(self._files / REPLACED_ENCODER_FILENAME)

    def _goes_on_with_the_old_decoder(self) -> bool:
        """Whether an update left the NPU's old decoder, so that dictation needn't wait over a minute for the new one."""
        if (self._files / DECODER_FILENAME).is_file() or not (self._files / REPLACED_DECODER_FILENAME).is_file():
            return False
        try:
            self._bring_up_as_before_the_update()
        except RuntimeError:  # no NPU, or it refuses the decoder
            return False
        return True

    def _bring_up_as_before_the_update(self) -> None:
        """OpenVINO finds what it compiled then by the options, so these are the ones of Skryb 0.32."""
        saved = {"CACHE_DIR": str(self._files / "compiled-npu")}
        dropped = {*NPU_CONFIG, "NPUW_LLM_GENERATE_HINT", "NPUW_LLM_OPTIMIZE_V_TENSORS", "NPUW_ATTN_NO_COPY"}
        config = {name: value for name, value in _NPU_DECODER_CONFIG.items() if name not in dropped}
        encoder_file = self._files / ENCODER_FILENAME
        if not encoder_file.is_file():
            encoder_file = self._files / REPLACED_ENCODER_FILENAME
        self._encoder = self._core.compile_model(str(encoder_file), NPU, saved)
        decoder = self._core.compile_model(str(self._files / REPLACED_DECODER_FILENAME), NPU, {**config, **saved})
        self._decoder, self._device, self._audio_device = _Decoder(decoder, on_npu=True), NPU, NPU

    def _prepare_the_new_decoder(
        self, openvino: object, snapshot: Path, word_scores: Callable[[object, str], np.ndarray],
    ) -> None:
        """For the next start, which waits for whatever isn't done when this fails or Skryb is closed before.

        It goes on when another model is picked, so nothing here may need what dispose() lets go of.
        """
        with _ONE_LOAD_AT_A_TIME[str(self._files)]:
            build(openvino, snapshot, self._files)
            self._compiled_on(NPU, self._files / ENCODER_FILENAME, NPU_CONFIG, _encoded_noise)
            self._compiled_on(NPU, self._files / DECODER_FILENAME, _NPU_DECODER_CONFIG, word_scores)
        _logger.info("%s's new decoder is ready for the next start", self.name)

    def _drafts_save_time(self) -> bool:
        # On the CPU a pass costs more the more tokens it checks, and the smaller engine takes as long as it saves.
        return self._device != CPU

    def _ask_for_drafter(self) -> None:
        if self._draft_engine is None or self.drafter is not None or self._drafter_asked_for or not self._drafts_save_time():
            return
        self._drafter_asked_for = True
        threading.Thread(target=self._bring_up_drafter, daemon=True, name="drafter").start()

    def _bring_up_drafter(self) -> None:
        """Dictation doesn't wait for this: until it is up, a pass writes one token."""
        try:
            self._draft_engine.load_model()
        except Exception:  # noqa: BLE001 - a draft only saves time
            _logger.warning("The drafting engine did not load, so %s writes token by token", self.name, exc_info=True)
            return
        with self._lock:
            if self._drafter_asked_for:
                self.drafter = lambda clip: self._draft_engine.transcribe(clip).text
                return
        self._draft_engine.dispose()  # dropped while it loaded

    def _bring_up(self, candidates: list[str]) -> None:
        """Both graphs, each on the first of *candidates* that takes it and computes what the CPU does."""
        encoder_file = self._files / ENCODER_FILENAME
        if not encoder_file.is_file():
            encoder_file = self._files / REPLACED_ENCODER_FILENAME
        decoder_file = self._files / DECODER_FILENAME
        if not decoder_file.is_file():  # still being made
            decoder_file = self._files / REPLACED_DECODER_FILENAME
        word_scores = partial(_word_scores, self._embedding)
        with ThreadPoolExecutor(2) as pool:
            encoder = pool.submit(self._compiled, candidates, encoder_file, NPU_CONFIG, _encoded_noise)
            decoder = pool.submit(self._compiled, candidates, decoder_file, _NPU_DECODER_CONFIG, word_scores)
            (self._encoder, self._audio_device), (compiled, self._device) = encoder.result(), decoder.result()
        self._encoder_req = None
        self._note = self._why_here()
        self._decoder = _Decoder(compiled, on_npu=self._device == NPU)
        if self._device not in (NPU, CPU):
            _logger.warning("Running %s on Intel graphics, which is experimental", self.name)

    def _compiled(
        self, candidates: list[str], path: Path, npu_config: dict, answer: Callable[[object, str], np.ndarray],
    ) -> tuple[object, str]:
        for device in candidates:
            try:
                return self._compiled_on(device, path, npu_config if device == NPU else {}, answer), device
            except RuntimeError as refusal:
                if device == CPU:
                    raise
                _logger.warning("The %s refused %s's %s", device, self.name, path.stem, exc_info=True)
                self._refused[path.name, device] = f"couldn't run it. {in_words(refusal)}"
        raise AssertionError("the CPU is always tried")

    def _compiled_on(
        self, device: str, path: Path, config: dict, answer: Callable[[object, str], np.ndarray],
    ) -> object:
        graph = self._graph_for(device, path)
        changed = None if isinstance(graph, str) else f"scores the last {PASS_WIDTH}"
        options, saved = saved_as(path.parent / CACHE_DIRECTORY_NAME, path, device, config, changed)
        if path.name == REPLACED_DECODER_FILENAME:
            options = config  # gone by the next start, so OpenVINO needn't keep 1.7 GB of it for the CPU
        with surviving(device, saved):
            compiled = self._core.compile_model(graph, device, options)
            on_cpu = lambda: self._on_cpu(path, answer)
            if device != CPU and not trusted(saved, lambda: answer(compiled, device), on_cpu):
                raise RuntimeError("Its results were wrong.")
        return compiled

    def _on_cpu(self, path: Path, answer: Callable[[object, str], np.ndarray]) -> np.ndarray:
        """*answer* from a copy of the graph on the CPU, one at a time: the decoder's takes 2 GB while it lasts."""
        with self._comparing:
            return answer(self._core.compile_model(self._graph_for(CPU, path), CPU), CPU)

    def _graph_for(self, device: str, path: Path) -> object:
        """The file as it is, except a decoder on anything but the NPU, whose own pipeline trims the scores itself."""
        if device == NPU or path.name in (ENCODER_FILENAME, REPLACED_ENCODER_FILENAME):
            return str(path)
        decoder = self._core.read_model(str(path))
        score_last_rows_only(self._ops, decoder)
        return decoder

    def _why_here(self) -> str | None:
        """Why the engine isn't on the first choice of device, for the user to see."""
        for (graph, device), problem in self._refused.items():
            if graph == DECODER_FILENAME:
                return f"{self.name} runs on your {called(self._device)}, because your {called(device)} {problem}"
        if self._audio_device != self._device:
            return f"Part of {self.name} runs on your {called(self._audio_device)}."
        return "Skryb couldn't use an NPU, so your processor is doing the work." if self._device == CPU else None

    def is_model_loaded(self) -> bool:
        return self._decoder is not None

    def transcribe(self, audio: AudioSegment) -> TranscriptionResult:
        return self.transcribe_prompted(audio, None, self._language)

    def transcribe_prompted(
        self, audio: AudioSegment, context: str | None, language: str | None,
    ) -> TranscriptionResult:
        if self._decoder is None:
            raise TranscriptionError("The model isn't loaded. Pick one on the Model page.")
        if audio.sample_rate != _SAMPLE_RATE:
            raise TranscriptionError(f"{self.name} needs {_SAMPLE_RATE} Hz audio, got {audio.sample_rate}")
        if language == "en":
            self._ask_for_drafter()
        started_at = time.monotonic()
        samples = np.ascontiguousarray(audio.data, dtype=np.float32)
        with self._lock:
            try:
                text = self._text(samples, context, language)
            except RuntimeError as failure:
                self._leave_the_device(failure)
                text = self._text(samples, context, language)
        return TranscriptionResult(
            # Qwen3-ASR has no Urdu: it writes spoken Urdu in Hindi script.
            text=romanize(fold_loops(text)),
            language=language or heard_language(text),
            language_probability=0.0,
            transcription_seconds=time.monotonic() - started_at,
        )

    def _leave_the_device(self, failure: RuntimeError) -> None:
        """Bring both graphs up on the CPU when a device stops working mid-session."""
        in_use = {self._device, self._audio_device} - {CPU, None}
        if not in_use:
            raise failure
        _logger.warning("%s stopped working on the %s, moving to the CPU", self.name, " and ".join(in_use), exc_info=failure)
        self._refused = {(DECODER_FILENAME, device): f"stopped working. {in_words(failure)}" for device in in_use}
        self._encoder = self._decoder = None
        self._bring_up([CPU])
        if self._drafter_asked_for:
            self._drop_the_smaller_engine()

    def _text(self, samples: np.ndarray, context: str | None, language: str | None) -> str:
        longest = HINDI_PIECE_SECONDS if language in ("hi", None) else PIECE_SECONDS
        pieces = split_at_pauses(samples, longest * _SAMPLE_RATE) or [samples]
        read = lambda piece, _: self._transcribe_piece(piece, context, language)
        return " ".join(filter(None, mended([read(piece, at) for at, piece in enumerate(pieces)], pieces, read)))

    def _transcribe_piece(self, samples: np.ndarray, context: str | None, language: str | None) -> str:
        # The draft is written while the encoder and the prompt run, so it costs next to no wait.
        if self._draft_pool is None:
            self._draft_pool = ThreadPoolExecutor(1)
        drafting = self._draft_pool.submit(self._draft, samples, language)
        audio = self._audio(samples)
        prefix, suffix = self._words_around(len(audio), context, language)
        told = self._told(suffix)
        prompt = np.concatenate([self._embeds(prefix), audio, self._embeds(suffix[:len(suffix) - len(told)])])
        budget = min(new_token_budget(samples.size / _SAMPLE_RATE), MAX_RESPONSE_TOKENS - PASS_WIDTH)
        tokens = self._decoder.decode(prompt, drafting.result, self._embeds, budget, self._eos, told, self._ids(NOBODY)[0])
        return self._finish(self._tokenizer.decode(tokens))

    def _words_around(self, audio_tokens: int, context: str | None, language: str | None) -> list[list[int]]:
        """The prompt before and after the audio. The oldest names stay out of one longer than the NPU takes.

        The CPU takes any length, but would work on such a prompt for longer than on the audio.
        """
        words = lambda hint: [self._ids(text) for text in self._prompt(hint, language)]
        fits = lambda hint: audio_tokens + sum(map(len, words(hint))) <= MAX_PROMPT_TOKENS
        if context and not fits(context):
            context = _with_the_newest_names(context, fits)
        return words(context)

    def _prompt(self, context: str | None, language: str | None) -> tuple[str, str]:
        return prompt_text(context, language)

    def _told(self, suffix: list[int]) -> list[int]:
        """The language's name and the mark after it, where *suffix* ends by telling the model the language."""
        return suffix[-2:] if suffix[-1:] == self._ids(ASR_TEXT_MARK) else []

    def _finish(self, text: str) -> str:
        return text.split(ASR_TEXT_MARK)[-1].strip()

    def _audio(self, samples: np.ndarray) -> np.ndarray:
        if samples.size < _SHORTEST_SAMPLES:
            samples = np.pad(samples, (0, _SHORTEST_SAMPLES - samples.size))
        mel = log_mel_features(samples)
        request = self._audio_request()
        out = []
        if request is not None and hasattr(request, "get_tensor"):
            mel_buf = request.get_tensor("mel").data
            valid_buf = request.get_tensor("valid").data
            audio_out = request.get_tensor("audio").data
            for start in range(0, mel.shape[1], WINDOW_FRAMES):
                window = mel[:, start:start + WINDOW_FRAMES]
                real = window.shape[1]
                mel_buf[0, :, :real] = window
                if real < WINDOW_FRAMES:
                    mel_buf[0, :, real:] = 0.0
                valid = window_tokens(real)
                valid_buf[0] = valid
                request.infer()
                out.append(np.asarray(audio_out)[:valid].copy())
            return np.concatenate(out)
        for start in range(0, mel.shape[1], WINDOW_FRAMES):
            window = mel[:, start:start + WINDOW_FRAMES]
            real = window.shape[1]
            window = np.pad(window, ((0, 0), (0, WINDOW_FRAMES - real)))
            valid = window_tokens(real)
            result = self._encoder.infer_new_request({"mel": window[None], "valid": np.array([valid], np.int64)})
            out.append(np.asarray(next(iter(result.values())))[:valid])
        return np.concatenate(out)

    def _audio_request(self) -> object | None:
        if self._encoder_req is not None and self._encoder_req[0] is self._encoder:
            return self._encoder_req[1]
        if hasattr(self._encoder, "create_infer_request"):
            request = self._encoder.create_infer_request()
            self._encoder_req = (self._encoder, request)
            return request
        return None

    def _draft(self, samples: np.ndarray, language: str | None) -> list[int]:
        """Another engine's transcript of the clip as token ids; nothing for other languages or without one."""
        if self.drafter is None or language != "en":
            return []
        try:
            text = self.drafter(AudioSegment(samples, _SAMPLE_RATE))
        except Exception:
            _logger.warning("The draft transcript failed; decoding without one", exc_info=True)
            return []
        return self._ids(text.strip()) if text.strip() else []

    def _ids(self, text: str) -> list[int]:
        cached = self._token_cache.get(text)
        if cached is not None:
            return list(cached)
        ids = self._tokenizer.encode(text)
        if len(self._token_cache) >= _TOKEN_CACHE_LIMIT:
            self._token_cache.clear()
        self._token_cache[text] = tuple(ids)
        return ids

    def _embeds(self, ids: list[int]) -> np.ndarray:
        return widen_bf16(self._embedding[np.asarray(ids, np.int64)]).reshape(len(ids), -1)

    def dispose(self) -> None:
        with self._lock:
            self._encoder = None
            self._encoder_req = None
            self._decoder = None
            self._embedding = None
            if self._draft_pool is not None:
                self._draft_pool.shutdown(wait=False)
                self._draft_pool = None
            if self._blas_threads_before is not None:
                set_numpy_blas_threads(self._blas_threads_before)
                self._blas_threads_before = None
            self._drop_the_smaller_engine()

    def _drop_the_smaller_engine(self) -> None:
        self.drafter, self._drafter_asked_for = None, False
        if self._draft_engine is not None:
            self._draft_engine.dispose()


class _Decoder:
    """Greedy decoding through the stateful decoder, checking drafted tokens a pass at a time.

    On the NPU, NPUW takes the position of the first token fed as where the cache now ends, so dropping
    rejected tokens is free. Other devices append whatever they are fed, so there a rejected token stays in the
    cache with its mask bit off. Cutting it out instead means reading the cache, which is in 8 bits, and writing it
    back rounded once more: that changed words.
    """

    def __init__(self, compiled: object, on_npu: bool) -> None:
        self._compiled = compiled
        self._request = compiled.create_infer_request()
        self._on_npu = on_npu
        self._cache_len = 0
        self._mask = np.zeros(0, np.int64)
        self._beam = np.zeros(1, np.int32)
        self._ones = np.ones(MAX_PROMPT_TOKENS + MAX_RESPONSE_TOKENS + PASS_WIDTH, np.int64)
        self._pos = np.arange(MAX_PROMPT_TOKENS + MAX_RESPONSE_TOKENS + PASS_WIDTH, dtype=np.int64)

    def decode(
        self, prompt: np.ndarray, drafted: Callable[[], list[int]], embeds: Callable[[list[int]], np.ndarray],
        budget: int, eos: tuple[int, ...], told: Sequence[int] = (), nobody: int = -1,
    ) -> list[int]:
        """What greedy decoding writes after *prompt* and *told*; *drafted* is asked for its guess once the prompt is in.

        *told* tells the model the language. Nothing is written where it would have named *nobody*.
        """
        self.start_over()
        # The draft starts after the prompt: NPUW fails when a rejected draft is cut back out of the prompt's chunk.
        rows = self.scores(prompt, 0)[-1:]
        if told and _likely(rows[0], nobody) > SURE_OF_NOBODY:
            return []
        guess = drafted()
        draft = Draft(guess + [eos[-1]] if guess else [])
        kept, proposal, tokens = len(prompt), [], []
        if told:
            proposal = draft.propose(PASS_WIDTH - len(told))
            rows = self.scores(embeds([*told, *proposal]), kept)[-1 - len(proposal):]
            kept += len(told)
        while True:
            accepted = 0
            while accepted < len(proposal) and int(rows[accepted].argmax()) == proposal[accepted]:
                accepted += 1
            new = proposal[:accepted] + [int(rows[accepted].argmax())]
            for token in new:
                if token in eos:
                    return tokens
                tokens.append(token)
                if len(tokens) == budget or is_looping(tokens, budget):
                    return tokens
            draft.advance(new)
            kept += accepted
            proposal = draft.propose(PASS_WIDTH - 1)
            feed = [new[-1]] + proposal
            rows = self.scores(embeds(feed), kept)[-len(feed):]
            kept += 1

    def start_over(self) -> None:
        self._request.reset_state()
        self._cache_len = 0
        self._mask = np.zeros(0, np.int64)

    def scores(self, embeds: np.ndarray, start: int) -> np.ndarray:
        """A score for every word piece after each of *embeds*, which go in at position *start*."""
        end = start + len(embeds)
        if self._on_npu:
            mask = self._ones[:end] if end <= len(self._ones) else np.ones(end, np.int64)
        else:
            if start < self._cache_len:
                self._mask[start - self._cache_len:] = 0
            self._mask = np.concatenate([self._mask, np.ones(len(embeds), np.int64)])
            mask = self._mask
        pos = self._pos[start:end] if end <= len(self._pos) else np.arange(start, end, dtype=np.int64)
        result = self._request.infer({
            "inputs_embeds": embeds[None], "attention_mask": mask[None],
            "position_ids": pos[None], "beam_idx": self._beam,
        })
        self._cache_len = end
        return result[self._compiled.output("logits")][0]


def _likely(scores: np.ndarray, token: int) -> float:
    """How sure the model is of *token*, from 0 to 1."""
    return 1 / np.exp(np.float64(scores) - scores[token]).sum()


def _with_the_newest_names(hint: str, fits: Callable[[str], bool]) -> str | None:
    """*hint* with as many of the names at the end of its list as fit; None when not even the last one does."""
    opening, _, listed = hint.partition(": ")
    names = listed.split(", ")
    without_the_first = lambda count: f"{opening}: {', '.join(names[count:])}"
    left_out = bisect_left(range(len(names)), True, key=lambda count: fits(without_the_first(count)))
    return without_the_first(left_out) if left_out < len(names) else None


def _load_embedding(snapshot: Path) -> np.ndarray:
    return open_checkpoint(snapshot).bf16_rows(EMBEDDING)


def devices(core: object) -> list[str]:
    """Where to try a graph, best first. On paper built-in graphics beat the NPU too, but the NPU was measured."""
    cards, built_in = intel_graphics(core)
    return [*cards, *(device for device in core.available_devices if device == NPU), *built_in, CPU]


def score_last_rows_only(ops: object, decoder: object) -> None:
    """Word scores for the last PASS_WIDTH tokens fed instead of for the whole prompt.

    Only the last row of a prompt is read, and every row costs a pass over the 311 M value word table.
    """
    head = decoder.output("logits").get_node().input_value(0).get_node()
    row = lambda at: ops.constant(np.array([at], np.int64))
    kept = ops.slice(head.input_value(0), row(-PASS_WIDTH), row(np.iinfo(np.int64).max), row(1), row(1))
    head.input(0).replace_source_output(kept.output(0))
    decoder.validate_nodes_and_infer_types()


def _encoded_noise(encoder: object, device: str) -> np.ndarray:
    """What the audio encoder makes of a window of noise, two thirds of it real."""
    mel = np.random.default_rng(0).uniform(-1, 1, encoder.input("mel").shape).astype(np.float32)
    valid = window_tokens(WINDOW_FRAMES * 2 // 3)
    result = encoder.infer_new_request({"mel": mel, "valid": np.array([valid], np.int64)})
    return np.asarray(next(iter(result.values())))[:valid]


def _word_scores(embedding: np.ndarray, decoder: object, device: str) -> np.ndarray:
    """The decoder's scores after a prompt and after a full pass on top of it, the two ways it is used.

    The prompt goes past three chunks, where NPUW's scores have been wrong. The one row it gives counts as much as the
    pass's sixteen.
    """
    run = _Decoder(decoder, on_npu=device == NPU)
    run.start_over()
    prompt = widen_bf16(embedding[100:100 + 3 * PREFILL_CHUNK + 16])
    after_prompt = np.repeat(run.scores(prompt, 0)[-1:], PASS_WIDTH, axis=0)
    return np.concatenate([after_prompt, run.scores(prompt[:PASS_WIDTH], len(prompt))[-PASS_WIDTH:]])


def _tokenizer(snapshot: Path) -> tuple[Vocabulary, tuple[int, ...]]:
    import json

    generation = json.loads((snapshot / "generation_config.json").read_text(encoding="utf-8"))
    eos = generation["eos_token_id"]
    return Vocabulary(snapshot), tuple(eos if isinstance(eos, list) else [eos])
