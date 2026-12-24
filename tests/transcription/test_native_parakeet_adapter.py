import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from skryb.core.exceptions import TranscriptionError
from skryb.recording.audio_segment import AudioSegment
from skryb.transcription import native_parakeet_adapter as adapter_module
from skryb.transcription.native_parakeet_adapter import NativeParakeetAdapter, packed_model_path


def test_the_packed_file_sits_in_the_snapshot_it_came_from(tmp_path: Path) -> None:
    snapshot = tmp_path / "snapshots" / "73175eb"

    assert packed_model_path(snapshot / "model.safetensors") == snapshot / ".npk" / "parakeet.bin"


def test_a_bark_model_packs_beside_its_unpacked_weights_not_inside_them(tmp_path: Path) -> None:
    snapshot = tmp_path / "snapshots" / "85db2ad"

    assert packed_model_path(snapshot / ".bark" / "model.safetensors") == snapshot / ".npk" / "parakeet.bin"


def test_loading_a_model_that_is_not_downloaded_says_so(tmp_path: Path) -> None:
    adapter = NativeParakeetAdapter(tmp_path, "moondream/parakeet-ultra", dll_path=tmp_path / "npk.dll")

    with pytest.raises(TranscriptionError, match="The model isn't completely downloaded"):
        adapter.load_model()
    assert adapter.is_model_loaded() is False


def test_an_engine_that_cannot_start_is_an_error_the_loader_retries_on_the_cpu(tmp_path: Path) -> None:
    # The loader's CPU retry catches RuntimeError, as it does for torch's GPU errors.
    with pytest.raises(RuntimeError, match="native/cuda/build.py for NVIDIA"):
        adapter_module._open_library(tmp_path / "npk_cuda.dll")


def test_on_nvidia_it_looks_for_the_nvidia_build(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NPK_CUDA_DLL", str(tmp_path / "missing.dll"))

    assert NativeParakeetAdapter(tmp_path, "moondream/parakeet-ultra", cuda=True)._dll_path == Path("npk_cuda.dll")


def test_a_dictation_the_card_cannot_finish_is_an_error_the_loader_knows_as_the_cards(tmp_path: Path) -> None:
    adapter = NativeParakeetAdapter(tmp_path, "moondream/parakeet-ultra")
    adapter._lib, adapter._handle = SimpleNamespace(npk_transcribe=lambda *_args: -1), 1

    with pytest.raises(adapter_module.GpuEngineError, match="Parakeet stopped with an error"):
        adapter.warmup()


def test_transcribing_before_loading_is_refused(tmp_path: Path) -> None:
    adapter = NativeParakeetAdapter(tmp_path, "moondream/parakeet-ultra")

    with pytest.raises(TranscriptionError, match="isn't loaded"):
        adapter.transcribe(object())


def _phonon_download(models: Path, *, packed: bool = False) -> Path:
    revision = "da200358d638886bc96c758c672ad5568828b119"
    repo = models / "models--FermionResearch--Phonon-2.5-English"
    snapshot = repo / "snapshots" / revision
    snapshot.mkdir(parents=True)
    (repo / "refs").mkdir()
    (repo / "refs" / "main").write_text(revision)
    artifact = {"filename": "phonon-2.5-en.bps.tar.zst", "profile": "five-value-25-en"}
    (snapshot / "config.json").write_text(json.dumps({"artifact": artifact}), encoding="utf-8")
    if packed:
        (snapshot / ".npk").mkdir()
        (snapshot / ".npk" / "parakeet.bin").write_bytes(b"NPK00001")
    return snapshot


class TestPhononOnTheNativeEngine:
    """Phonon is Parakeet v3's network: its container is expanded and packed like Parakeet's own weights."""

    @pytest.fixture
    def packs(self, monkeypatch: pytest.MonkeyPatch) -> list:
        packed = []
        monkeypatch.setattr(adapter_module, "_phonon_state", lambda snapshot: {"from": snapshot})
        monkeypatch.setattr(
            "skryb.transcription.parakeet_pack.pack_state", lambda state, out: packed.append((state, out)),
        )
        return packed

    def test_the_first_load_packs_it_from_its_own_snapshot(self, tmp_path: Path, packs: list) -> None:
        snapshot = _phonon_download(tmp_path)
        adapter = NativeParakeetAdapter(tmp_path, "FermionResearch/Phonon-2.5-English", dll_path=tmp_path / "npk.dll")

        with pytest.raises(TranscriptionError, match="native/parakeet/build.sh"):
            adapter.load_model()

        assert packs == [({"from": snapshot}, snapshot / ".npk" / "parakeet.bin")]

    def test_a_later_load_reuses_the_packed_file(self, tmp_path: Path, packs: list) -> None:
        _phonon_download(tmp_path, packed=True)
        adapter = NativeParakeetAdapter(tmp_path, "FermionResearch/Phonon-2.5-English", dll_path=tmp_path / "npk.dll")

        with pytest.raises(TranscriptionError, match="native/parakeet/build.sh"):
            adapter.load_model()

        assert packs == []

    def test_a_packed_file_that_a_power_cut_emptied_is_packed_again(self, tmp_path: Path, packs: list) -> None:
        snapshot = _phonon_download(tmp_path, packed=True)
        (snapshot / ".npk" / "parakeet.bin").write_bytes(bytes(1000))
        adapter = NativeParakeetAdapter(tmp_path, "FermionResearch/Phonon-2.5-English", dll_path=tmp_path / "npk.dll")

        with pytest.raises(TranscriptionError, match="native/parakeet/build.sh"):
            adapter.load_model()

        assert len(packs) == 1

    def test_an_archive_that_is_gone_and_one_that_lacks_a_tensor_are_to_be_downloaded_again(self, tmp_path: Path, monkeypatch) -> None:
        _phonon_download(tmp_path)
        adapter = NativeParakeetAdapter(tmp_path, "FermionResearch/Phonon-2.5-English", dll_path=tmp_path / "npk.dll")

        with pytest.raises(TranscriptionError, match="The model isn't completely downloaded. Download it again on the Model page."):
            adapter.load_model()
        monkeypatch.setattr(adapter_module, "_phonon_state", lambda _snapshot: {})
        with pytest.raises(TranscriptionError, match="The model is damaged. Download it again on the Model page."):
            adapter.load_model()

    def test_a_snapshot_with_no_phonon_config_is_reported_as_not_downloaded(self, tmp_path: Path, packs: list) -> None:
        snapshot = _phonon_download(tmp_path)
        (snapshot / "config.json").write_text("{}", encoding="utf-8")
        adapter = NativeParakeetAdapter(tmp_path, "FermionResearch/Phonon-2.5-English", dll_path=tmp_path / "npk.dll")

        with pytest.raises(TranscriptionError, match="isn't completely downloaded"):
            adapter.load_model()
        assert packs == []


def test_the_engine_and_its_packer_never_import_torch() -> None:
    probe = (
        "import sys, skryb.transcription.native_parakeet_adapter, skryb.transcription.parakeet_pack;"
        "from skryb.transcription.parakeet_pack import _bundled_tokenizer;"
        "assert _bundled_tokenizer().is_file();"
        "print('torch' in sys.modules)"
    )
    result = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, check=True)

    assert result.stdout.strip() == "False"


class _Engine:
    """The graphics card's engine: writes a text by itself."""

    def npk_transcribe(self, handle, samples, count, text, size) -> int:
        text.value = b"no goatee"
        return 9

    def npk_stats(self, handle) -> bytes:
        return b"{}"


class _EngineThatGoesQuiet(_Engine):
    """Phonon's habit, made certain: after half a word it writes nothing more of the piece."""

    def npk_transcribe(self, handle, samples, count, text, size) -> int:
        heard = np.rint(np.ctypeslib.as_array(samples, (count,))).astype(int)
        written = []
        for sound in np.split(heard, np.flatnonzero(np.diff(heard)) + 1):
            if sound[0] and sound.size < _WORD_SAMPLES:
                break
            written += [f"word{sound[0]}"] if sound[0] else []
        text.value = " ".join(written).encode()
        return len(text.value)


_WORD_SAMPLES = 8_000


def test_a_ten_minute_dictation_keeps_every_word_because_no_piece_of_it_begins_in_the_middle_of_one(tmp_path: Path) -> None:
    adapter = NativeParakeetAdapter(tmp_path, "FermionResearch/Phonon-2.5-English")
    adapter._lib, adapter._handle = _EngineThatGoesQuiet(), 1
    # Half a second for each word and 0.23 s of a quiet room after it, so that no minute ends between two words.
    words = np.repeat(np.arange(1, 822), _WORD_SAMPLES).reshape(-1, _WORD_SAMPLES)
    samples = np.pad(words, ((0, 0), (0, 3_680))).reshape(-1) + np.random.default_rng(6).normal(0, 0.01, 821 * 11_680)

    text = adapter.transcribe(AudioSegment(data=samples.astype(np.float32), sample_rate=16_000)).text

    assert text.split() == [f"word{number}" for number in range(1, 822)]


class _EngineWithFrames(_Engine):
    def npk_frames(self, handle, frames, max_frames) -> int:
        frames[0], frames[640] = 1, 2
        return 2


class _ListeningDecoder:
    """The CPU's decoder, in a clip where somebody says "Ngozi"."""

    def __init__(self, library: Path, tensors: dict) -> None:
        self.names: tuple[str, ...] = ()
        self.names_heard = 0

    def set_names(self, names: list[str], pieces: list[str]) -> None:
        self.names = tuple(names)

    def decode_projected(self, frames: np.ndarray) -> list[int]:
        self.names_heard = int("Ngozi" in self.names)
        return frames[:, 0].astype(int).tolist()


@pytest.mark.parametrize(("engine", "with_names"), [(_EngineWithFrames(), "no Ngozi"), (_Engine(), "no goatee")])
def test_a_listed_name_that_was_said_changes_the_text_and_nothing_else_does(
    engine: _Engine, with_names: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(adapter_module, "native_tdt_dll", lambda: Path("tdt_cpu.dll"))
    monkeypatch.setattr("skryb.transcription.native_tdt_decoder.NativeTdtDecoder", _ListeningDecoder)
    monkeypatch.setattr("skryb.transcription.parakeet_pack.decoder_half", lambda packed: ({}, ["", "\u2581no", "\u2581Ngozi"]))
    monkeypatch.setattr(NativeParakeetAdapter, "_packed_model", lambda self: tmp_path)
    adapter = NativeParakeetAdapter(tmp_path, "moondream/parakeet-ultra")
    adapter._lib, adapter._handle = engine, 1
    clip = AudioSegment(data=np.zeros(16_000, np.float32), sample_rate=16_000)
    texts = []

    for names in ([], ["Ngozi"], ["Zoe"], ["Ngozi", "Zoe"], []):
        adapter.set_hotwords(names)
        texts.append(adapter.transcribe(clip).text)

    assert texts == ["no goatee", with_names, "no goatee", with_names, "no goatee"]


def test_a_model_that_rested_is_loaded_again_for_the_next_text_and_still_hears_the_listed_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    loaded: list[int] = []

    class Card(_EngineWithFrames):
        def npk_load(self, path: bytes, error, size: int) -> int:
            loaded.append(1)
            return 1

        def npk_free(self, handle: int) -> None:
            loaded.remove(handle)

        def npk_transcribe(self, handle, samples, count, text, size) -> int:
            assert loaded == [handle]
            return super().npk_transcribe(handle, samples, count, text, size)

    monkeypatch.setattr(adapter_module, "native_tdt_dll", lambda: Path("tdt_cpu.dll"))
    monkeypatch.setattr("skryb.transcription.native_tdt_decoder.NativeTdtDecoder", _ListeningDecoder)
    monkeypatch.setattr("skryb.transcription.parakeet_pack.decoder_half", lambda packed: ({}, ["", "\u2581no", "\u2581Ngozi"]))
    monkeypatch.setattr(NativeParakeetAdapter, "_packed_model", lambda self: tmp_path)
    monkeypatch.setattr(adapter_module, "_open_library", lambda _path: Card())
    adapter = NativeParakeetAdapter(tmp_path, "moondream/parakeet-ultra")
    adapter.load_model()

    adapter.rest()
    assert loaded == []
    assert adapter.is_model_loaded()

    adapter.set_hotwords(["Ngozi"])
    assert adapter.transcribe(AudioSegment(data=np.zeros(16_000, np.float32), sample_rate=16_000)).text == "no Ngozi"
    assert loaded == [1]


def test_the_decoder_read_back_from_a_packed_file_is_the_one_that_went_in(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from skryb.transcription import parakeet_pack

    monkeypatch.setattr(parakeet_pack, "_LAYERS", 0)
    shapes = {
        "decoder.embed.weight": (8193, 640), "joint.enc.weight": (640, 1024), "joint.pred.weight": (640, 640),
        "joint.joint_net.2.weight": (8198, 640), "joint.enc.bias": (640,), "joint.pred.bias": (640,), "joint.joint_net.2.bias": (8198,),
        **{f"decoder.lstm.weight_{part}_l{layer}": (2560, 640) for part in ("ih", "hh") for layer in (0, 1)},
        **{f"decoder.lstm.bias_{part}_l{layer}": (2560,) for part in ("ih", "hh") for layer in (0, 1)},
    }
    rng = np.random.default_rng(5)
    # Eighths survive bf16 as they are.
    state = {name: (rng.integers(-15, 16, shape) / 8).astype(np.float32) for name, shape in shapes.items()}
    small = {"conv.0": (256, 9), "conv.2": (256, 9), "conv.3": (256, 256), "conv.5": (256, 9), "conv.6": (256, 256), "out": (1024, 4096)}
    for name, shape in small.items():
        state[f"encoder.pre_encode.{name}.weight"] = np.zeros(shape, np.float32)
        state[f"encoder.pre_encode.{name}.bias"] = np.zeros(shape[0], np.float32)

    parakeet_pack.pack_state(state, tmp_path / "parakeet.bin")
    tensors, pieces = parakeet_pack.decoder_half(tmp_path / "parakeet.bin")

    for layer in (0, 1):
        ih, hh = f"decoder.lstm.bias_ih_l{layer}", f"decoder.lstm.bias_hh_l{layer}"
        state[ih], state[hh] = state[ih] + state[hh], np.zeros(2560, np.float32)
    assert {name: array.shape for name, array in tensors.items()} == shapes
    assert all(np.array_equal(tensors[name], state[name]) for name in shapes)
    assert len(pieces) == 8192 and pieces.count("\u2581the") == 1
