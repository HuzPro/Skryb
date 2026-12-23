"""Tests for :class:`NanoParakeetAdapter`.

``nano_parakeet`` is patched at the module boundary via
``sys.modules`` so tests never import the real backend
adapter tests.
"""

from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from skryb.core.exceptions import (
    EngineDependencyMissingError,
    TranscriptionError,
)
from skryb.recording.audio_segment import AudioSegment
from skryb.transcription.engine import TranscriptionEngine
from skryb.transcription.result import TranscriptionResult


def _make_audio(samples: int = 16000) -> AudioSegment:
    return AudioSegment(
        data=np.zeros(samples, dtype=np.float32),
        sample_rate=16000,
    )


def _mocked_modules() -> dict:
    return {"nano_parakeet": MagicMock(), "torch": MagicMock()}


class TestNanoParakeetAdapterLoadModel:
    @patch.dict("sys.modules", _mocked_modules())
    def test_should_load_model_via_from_pretrained_with_fp32_on_cpu(self) -> None:
        # CPU requests fp32: bf16 weights crash the fp32 joint matmul on CPU.
        import torch
        from nano_parakeet import from_pretrained

        from skryb.transcription.nano_parakeet_adapter import (
            NanoParakeetAdapter,
        )

        adapter = NanoParakeetAdapter(
            repo_id="nvidia/parakeet-tdt-0.6b-v2",
            device="cpu",
            model_dir=Path("/tmp/models"),
        )

        adapter.load_model()

        from_pretrained.assert_called_once_with(
            model_name="nvidia/parakeet-tdt-0.6b-v2",
            device="cpu",
            dtype=torch.float32,
        )
        assert adapter.is_model_loaded() is True

    @patch.dict("sys.modules", _mocked_modules())
    def test_should_pass_cuda_device_to_from_pretrained(self) -> None:
        import torch
        from nano_parakeet import from_pretrained

        from skryb.transcription.nano_parakeet_adapter import (
            NanoParakeetAdapter,
        )

        adapter = NanoParakeetAdapter(
            repo_id="nvidia/parakeet-tdt-0.6b-v3",
            device="cuda",
            model_dir=Path("/tmp/models"),
        )

        adapter.load_model()

        from_pretrained.assert_called_once_with(
            model_name="nvidia/parakeet-tdt-0.6b-v3",
            device="cuda",
            dtype=torch.bfloat16,
        )

    @patch.dict("sys.modules", _mocked_modules())
    def test_should_request_bfloat16_dtype_for_throughput_and_vram(
        self,
    ) -> None:
        # The dtype sweep at tests/performance/.results/
        # dtype_comparison_chunked_results.json showed bf16 cuts long-
        # audio latency roughly 2x vs fp32 (4.78s vs 6.72s for 9 min)
        # and the chunked-VRAM peak stays under 4.2 GB. End-to-end
        # verification through this adapter on RDNA4 (gfx1200) produced
        # identical text to fp32 with no dtype-mismatch crash, so the
        # adapter requests bf16 explicitly.
        import torch
        from nano_parakeet import from_pretrained

        from skryb.transcription.nano_parakeet_adapter import (
            NanoParakeetAdapter,
        )

        adapter = NanoParakeetAdapter(
            repo_id="nvidia/parakeet-tdt-0.6b-v3",
            device="cuda",
            model_dir=Path("/tmp/models"),
        )
        adapter.load_model()

        kwargs = from_pretrained.call_args.kwargs
        assert kwargs["dtype"] is torch.bfloat16

    @patch.dict("sys.modules", _mocked_modules())
    def test_should_route_hf_hub_download_through_app_models_dir_during_load(
        self,
    ) -> None:
        # nano_parakeet calls ``hf_hub_download`` from inside its
        # ``from_pretrained`` - we patch the module-level function so
        # those internal calls land in our app's models dir, with
        # ``local_files_only`` short-circuiting the upstream freshness
        # HEAD request. The patch is active only for the duration of
        # ``from_pretrained``; we simulate that here by making
        # ``from_pretrained`` exercise the patched function before
        # returning.
        import nano_parakeet
        from nano_parakeet import from_pretrained

        original_hf_download = MagicMock()
        nano_parakeet.hf_hub_download = original_hf_download

        def call_hf_download_during_load(**kwargs: object) -> object:
            nano_parakeet.hf_hub_download(
                repo_id=kwargs["model_name"],
                filename="parakeet.nemo",
            )
            return MagicMock()

        from_pretrained.side_effect = call_hf_download_during_load

        from skryb.transcription.nano_parakeet_adapter import (
            NanoParakeetAdapter,
        )

        adapter = NanoParakeetAdapter(
            repo_id="nvidia/parakeet-tdt-0.6b-v2",
            device="cpu",
            model_dir=Path("/app/models"),
        )
        adapter.load_model()

        original_hf_download.assert_called_once_with(
            repo_id="nvidia/parakeet-tdt-0.6b-v2",
            filename="parakeet.nemo",
            cache_dir=str(Path("/app/models")),
            local_files_only=True,
        )

    @patch.dict("sys.modules", _mocked_modules())
    def test_should_restore_original_hf_hub_download_after_load(self) -> None:
        # Module-level mutation lasts only for the ``from_pretrained``
        # call. Without restoring, back-to-back adapter loads stomp
        # each other's closures and any code that imported the
        # original function after the first load runs against a stale
        # patch.
        import nano_parakeet

        original_hf_download = MagicMock()
        nano_parakeet.hf_hub_download = original_hf_download

        from skryb.transcription.nano_parakeet_adapter import (
            NanoParakeetAdapter,
        )

        adapter = NanoParakeetAdapter(
            repo_id="nvidia/parakeet-tdt-0.6b-v2",
            device="cpu",
            model_dir=Path("/app/models"),
        )
        adapter.load_model()

        assert nano_parakeet.hf_hub_download is original_hf_download

    @patch.dict("sys.modules", _mocked_modules())
    def test_should_restore_original_hf_hub_download_when_load_raises(
        self,
    ) -> None:
        # Even on a failed model load, the module-global must come
        # back so the next attempt sees a clean slate. The restore
        # belongs in a finally block, not after the call.
        import nano_parakeet
        from nano_parakeet import from_pretrained

        original_hf_download = MagicMock()
        nano_parakeet.hf_hub_download = original_hf_download
        from_pretrained.side_effect = RuntimeError("kernel compile failed")

        from skryb.transcription.nano_parakeet_adapter import (
            NanoParakeetAdapter,
        )

        adapter = NanoParakeetAdapter(
            repo_id="nvidia/parakeet-tdt-0.6b-v2",
            device="cpu",
            model_dir=Path("/app/models"),
        )
        with pytest.raises(RuntimeError):
            adapter.load_model()

        assert nano_parakeet.hf_hub_download is original_hf_download

    def test_should_report_not_loaded_before_load(self) -> None:
        from skryb.transcription.nano_parakeet_adapter import (
            NanoParakeetAdapter,
        )

        adapter = NanoParakeetAdapter(
            repo_id="nvidia/parakeet-tdt-0.6b-v2",
            device="cpu",
            model_dir=Path("/tmp/models"),
        )

        assert adapter.is_model_loaded() is False


class TestNanoParakeetAdapterTranscribe:
    @patch.dict("sys.modules", _mocked_modules())
    def test_should_return_transcribed_text_in_result(self) -> None:
        from nano_parakeet import from_pretrained

        from skryb.transcription.nano_parakeet_adapter import (
            NanoParakeetAdapter,
        )

        model = from_pretrained.return_value
        model.transcribe.return_value = " Hello, world! "

        adapter = NanoParakeetAdapter(
            repo_id="nvidia/parakeet-tdt-0.6b-v2",
            device="cpu",
            model_dir=Path("/tmp/models"),
        )
        adapter.load_model()

        result = adapter.transcribe(_make_audio())

        assert isinstance(result, TranscriptionResult)
        assert result.text == "Hello, world!"
        assert result.transcription_seconds >= 0.0

    @patch.dict("sys.modules", _mocked_modules())
    def test_should_pass_numpy_audio_data_to_model(self) -> None:
        from nano_parakeet import from_pretrained

        from skryb.transcription.nano_parakeet_adapter import (
            NanoParakeetAdapter,
        )

        model = from_pretrained.return_value
        model.transcribe.return_value = "text"

        adapter = NanoParakeetAdapter(
            repo_id="nvidia/parakeet-tdt-0.6b-v2",
            device="cpu",
            model_dir=Path("/tmp/models"),
        )
        adapter.load_model()
        audio = _make_audio()

        adapter.transcribe(audio)

        passed_audio = model.transcribe.call_args[0][0]
        assert np.array_equal(passed_audio, audio.data)


    @patch.dict("sys.modules", _mocked_modules())
    def test_should_raise_when_transcribing_before_load(self) -> None:
        from skryb.transcription.nano_parakeet_adapter import (
            NanoParakeetAdapter,
        )

        adapter = NanoParakeetAdapter(
            repo_id="nvidia/parakeet-tdt-0.6b-v2",
            device="cpu",
            model_dir=Path("/tmp/models"),
        )

        with pytest.raises(TranscriptionError, match="isn't loaded"):
            adapter.transcribe(_make_audio())


class TestNanoParakeetAdapterChunking:
    """Long audio is split into <=60 s chunks before being handed to the
    underlying model, then each chunk's transcription is joined with a
    single space. The unchunked path on a 9-minute clip allocates ~9 GB
    of activation memory and only just fits on a 16 GB card; chunking
    keeps the peak under ~4 GB. Audio that fits in a single chunk takes
    the same one-shot transcribe call as before.
    """

    @patch.dict("sys.modules", _mocked_modules())
    def test_should_call_model_transcribe_once_when_audio_fits_in_single_chunk(
        self,
    ) -> None:
        from nano_parakeet import from_pretrained

        from skryb.transcription.nano_parakeet_adapter import (
            NanoParakeetAdapter,
        )

        model = from_pretrained.return_value
        model.transcribe.return_value = "short clip"
        adapter = NanoParakeetAdapter(
            repo_id="nvidia/parakeet-tdt-0.6b-v3",
            device="cpu",
            model_dir=Path("/tmp/models"),
        )
        adapter.load_model()

        adapter.transcribe(_make_audio(samples=16000))

        assert model.transcribe.call_count == 1

    @patch.dict("sys.modules", _mocked_modules())
    def test_should_cut_long_audio_in_its_pauses_into_chunks_of_at_most_60_seconds(self) -> None:
        from nano_parakeet import from_pretrained

        from skryb.transcription.nano_parakeet_adapter import (
            NanoParakeetAdapter,
        )

        model = from_pretrained.return_value
        model.transcribe.return_value = "chunk"
        adapter = NanoParakeetAdapter(
            repo_id="nvidia/parakeet-tdt-0.6b-v3",
            device="cpu",
            model_dir=Path("/tmp/models"),
        )
        adapter.load_model()
        # 130 s of speech with two pauses of 0.3 s in it.
        samples = np.random.default_rng(3).normal(0, 0.1, 130 * 16000).astype(np.float32)
        for pause in (57, 113):
            samples[pause * 16000:pause * 16000 + 4800] = 0.0

        adapter.transcribe(AudioSegment(data=samples, sample_rate=16000))

        chunks = [call.args[0] for call in model.transcribe.call_args_list]
        first, second = np.cumsum([chunk.size for chunk in chunks])[:-1] / 16000
        assert np.array_equal(np.concatenate(chunks), samples)
        assert 57 <= first <= 57.3 and 113 <= second <= 113.3

    @patch.dict("sys.modules", _mocked_modules())
    def test_should_concatenate_text_from_each_chunk_with_single_space(
        self,
    ) -> None:
        from nano_parakeet import from_pretrained

        from skryb.transcription.nano_parakeet_adapter import (
            NanoParakeetAdapter,
        )

        model = from_pretrained.return_value
        model.transcribe.side_effect = [
            "  first chunk.  ",
            " second chunk.",
            "third chunk.",
        ]
        adapter = NanoParakeetAdapter(
            repo_id="nvidia/parakeet-tdt-0.6b-v3",
            device="cpu",
            model_dir=Path("/tmp/models"),
        )
        adapter.load_model()

        result = adapter.transcribe(_make_audio(samples=130 * 16000))

        assert result.text == "first chunk. second chunk. third chunk."

    @patch.dict("sys.modules", _mocked_modules())
    def test_should_emit_text_from_single_chunk_unchanged_when_audio_short(
        self,
    ) -> None:
        from nano_parakeet import from_pretrained

        from skryb.transcription.nano_parakeet_adapter import (
            NanoParakeetAdapter,
        )

        model = from_pretrained.return_value
        model.transcribe.return_value = "  hello world  "
        adapter = NanoParakeetAdapter(
            repo_id="nvidia/parakeet-tdt-0.6b-v3",
            device="cpu",
            model_dir=Path("/tmp/models"),
        )
        adapter.load_model()

        result = adapter.transcribe(_make_audio(samples=16000))

        assert result.text == "hello world"

    @patch.dict("sys.modules", _mocked_modules())
    def test_should_skip_empty_chunk_text_when_joining(self) -> None:
        from nano_parakeet import from_pretrained

        from skryb.transcription.nano_parakeet_adapter import (
            NanoParakeetAdapter,
        )

        model = from_pretrained.return_value
        model.transcribe.side_effect = ["first.", "   ", "third."]
        adapter = NanoParakeetAdapter(
            repo_id="nvidia/parakeet-tdt-0.6b-v3",
            device="cpu",
            model_dir=Path("/tmp/models"),
        )
        adapter.load_model()

        result = adapter.transcribe(_make_audio(samples=130 * 16000))

        assert result.text == "first. third."


class TestNanoParakeetAdapterWarmup:
    """Smoke test: the inherited default warmup runs end-to-end through
    parakeet's transcribe path so CUDA/ROCm kernels are compiled before
    the first user-triggered transcription."""

    @patch.dict("sys.modules", _mocked_modules())
    def test_should_invoke_model_transcribe_during_warmup(self) -> None:
        from nano_parakeet import from_pretrained

        from skryb.transcription.nano_parakeet_adapter import (
            NanoParakeetAdapter,
        )

        model = from_pretrained.return_value
        model.transcribe.return_value = ""
        adapter = NanoParakeetAdapter(
            repo_id="nvidia/parakeet-tdt-0.6b-v3",
            device="cpu",
            model_dir=Path("/tmp/models"),
        )
        adapter.load_model()

        adapter.warmup()

        assert model.transcribe.call_count == 1


class TestNanoParakeetAdapterDispose:
    @patch.dict("sys.modules", _mocked_modules())
    def test_should_clear_model_on_dispose(self) -> None:
        from skryb.transcription.nano_parakeet_adapter import (
            NanoParakeetAdapter,
        )

        adapter = NanoParakeetAdapter(
            repo_id="nvidia/parakeet-tdt-0.6b-v2",
            device="cpu",
            model_dir=Path("/tmp/models"),
        )
        adapter.load_model()

        adapter.dispose()

        assert adapter.is_model_loaded() is False

    @patch.dict("sys.modules", _mocked_modules())
    def test_should_release_gpu_cache_on_dispose(self) -> None:
        import sys
        torch_mock = MagicMock()
        sys.modules["torch"] = torch_mock

        from skryb.transcription.nano_parakeet_adapter import (
            NanoParakeetAdapter,
        )

        adapter = NanoParakeetAdapter(
            repo_id="nvidia/parakeet-tdt-0.6b-v2",
            device="cuda",
            model_dir=Path("/tmp/models"),
        )
        adapter.load_model()

        adapter.dispose()

        torch_mock.cuda.empty_cache.assert_called_once()

    @patch.dict("sys.modules", _mocked_modules())
    def test_should_skip_gpu_cache_release_on_cpu_dispose(self) -> None:
        import sys
        torch_mock = MagicMock()
        sys.modules["torch"] = torch_mock

        from skryb.transcription.nano_parakeet_adapter import (
            NanoParakeetAdapter,
        )

        adapter = NanoParakeetAdapter(
            repo_id="nvidia/parakeet-tdt-0.6b-v2",
            device="cpu",
            model_dir=Path("/tmp/models"),
        )
        adapter.load_model()

        adapter.dispose()

        torch_mock.cuda.empty_cache.assert_not_called()

    def test_should_not_raise_on_dispose_when_not_loaded(self) -> None:
        from skryb.transcription.nano_parakeet_adapter import (
            NanoParakeetAdapter,
        )

        adapter = NanoParakeetAdapter(
            repo_id="nvidia/parakeet-tdt-0.6b-v2",
            device="cpu",
            model_dir=Path("/tmp/models"),
        )

        adapter.dispose()


class TestNanoParakeetAdapterIsATranscriptionEngine:
    def test_should_implement_transcription_engine_interface(self) -> None:
        from skryb.transcription.nano_parakeet_adapter import (
            NanoParakeetAdapter,
        )

        adapter = NanoParakeetAdapter(
            repo_id="nvidia/parakeet-tdt-0.6b-v2",
            device="cpu",
            model_dir=Path("/tmp/models"),
        )

        assert isinstance(adapter, TranscriptionEngine)


class TestNanoParakeetAdapterDependencyMissing:
    """When the ``nano_parakeet`` package is not installed,
    :meth:`NanoParakeetAdapter.load_model` must raise
    :class:`EngineDependencyMissingError` with an actionable install
    hint instead of leaking a bare ``ImportError``.
    """

    def test_should_raise_engine_dependency_missing_when_backend_not_installed(
        self,
    ) -> None:
        from skryb.transcription.nano_parakeet_adapter import (
            NanoParakeetAdapter,
        )

        adapter = NanoParakeetAdapter(
            repo_id="nvidia/parakeet-tdt-0.6b-v2",
            device="cpu",
            model_dir=Path("/tmp/models"),
        )

        with patch.dict(
            "sys.modules", {"nano_parakeet": None, "torch": MagicMock()}
        ):
            with pytest.raises(EngineDependencyMissingError) as exc_info:
                adapter.load_model()

        message = str(exc_info.value).lower()
        assert "nano-parakeet" in message
        assert "pip install" in message


class _ListeningDecoder:
    """The CPU's decoder, in a clip where somebody says "Ngozi": answers with how many frames it was given."""

    def __init__(self, library: Path, tensors: dict) -> None:
        self.names: tuple[str, ...] = ()
        self.names_heard = 0
        self.tensors = tensors

    def set_names(self, names: list[str], pieces: list[str]) -> None:
        self.names = tuple(names)

    def decode(self, encoded: np.ndarray) -> list[int]:
        self.names_heard = int("Ngozi" in self.names)
        return [len(encoded)]


class _GraphedModel:
    """nano-parakeet's model on a graphics card: 100 encoder frames, of which 60 are the clip."""

    sp = MagicMock(**{"GetPieceSize.return_value": 2, "IdToPiece.side_effect": ["a", "b"].__getitem__})

    def state_dict(self) -> dict:
        import torch

        return {"decoder.embed.weight": torch.ones(2, dtype=torch.bfloat16), "encoder.weight": torch.ones(2)}

    def transcribe(self, samples: np.ndarray) -> str:
        import torch

        return " ".join(map(str, self._tdt_decode_graphed(torch.ones(100, 4), 60, False)))

    def _tdt_decode_graphed(self, encoded: object, frames: int, timestamps: bool = False) -> list[str]:
        return ["from", "the", "card"]


class TestNamesInParakeet:
    def test_a_listed_name_that_was_said_changes_the_text_and_nothing_else_does(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from skryb.transcription import nano_parakeet_adapter as module

        monkeypatch.setattr(module, "native_tdt_dll", lambda: Path("tdt_cpu.dll"))
        monkeypatch.setattr("skryb.transcription.native_tdt_decoder.NativeTdtDecoder", _ListeningDecoder)
        adapter = module.NanoParakeetAdapter("moondream/parakeet-ultra", "cuda", Path("/tmp/models"))
        adapter._model = _GraphedModel()
        texts = []

        for names in ([], ["Ngozi"], ["Zoe"], ["Ngozi", "Zoe"], []):
            adapter.set_hotwords(names)
            texts.append(adapter.transcribe(_make_audio()).text)

        assert texts == ["from the card", "60", "from the card", "60", "from the card"]
        assert list(adapter._names_decoder.tensors) == ["decoder.embed.weight"]

    def test_the_model_goes_on_working_for_live_text_once_the_engine_that_listened_for_names_is_gone(
        self, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        from skryb.transcription import nano_parakeet_adapter as module

        monkeypatch.setattr(module, "native_tdt_dll", lambda: Path("tdt_cpu.dll"))
        monkeypatch.setattr("skryb.transcription.native_tdt_decoder.NativeTdtDecoder", _ListeningDecoder)
        adapter = module.NanoParakeetAdapter("moondream/parakeet-ultra", "cpu", Path("/tmp/models"))
        shared = adapter._model = _GraphedModel()
        adapter.set_hotwords(["Ngozi"])

        adapter.dispose()

        assert shared.transcribe(np.zeros(16000, dtype=np.float32)) == "from the card"
