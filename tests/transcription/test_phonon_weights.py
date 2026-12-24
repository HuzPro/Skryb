"""Phonon's download, made up here in small: the archive that is unpacked in memory, and one tensor at a time out of it."""

import hashlib
import io
import json
import tarfile
from pathlib import Path

import numpy as np
import pytest
import zstandard

from skryb.core.exceptions import TranscriptionError
from skryb.transcription import phonon_weights
from skryb.transcription.openvino_graph import widen_bf16
from skryb.transcription.openvino_int8_weights import int8_rows
from skryb.transcription.parakeet_pack import bf16
from skryb.transcription.phonon_weights import PhononWeights

_MATRIX, _POINTWISE = "encoder.layers.0.feed_forward1.linear1", "encoder.layers.0.conv.pointwise_conv1"


def _five_values(sign: np.ndarray, is_high: np.ndarray, low: np.ndarray, high: np.ndarray) -> bytes:
    """A matrix as Phonon's file holds it: five signs a byte, to the base of 3, then a bit for each weight that isn't 0, which
    says whether it is its row's high or its low, then these two of every row."""
    rows, columns = sign.shape
    filled = np.random.default_rng(2).integers(-1, 2, (rows, -(-columns // 5) * 5))  # what fills up a row's last byte means nothing
    filled[:, :columns] = sign
    fives = ((filled.reshape(rows, -1, 5) + 1) * 3 ** np.arange(5)).sum(axis=2)
    bits = np.packbits(is_high[sign != 0], bitorder="little")
    return b"".join(part.tobytes() for part in (fives.astype(np.uint8), bits, low.astype(np.float16), high.astype(np.float16)))


def _six_bits(weights: np.ndarray, scale: np.ndarray) -> bytes:
    """Four weights of -32 to 31 in 3 bytes, the first in the lowest bits, then the scale of every row."""
    fours = np.pad(weights.reshape(-1) + 32, (0, -weights.size % 4)).reshape(-1, 4)
    numbers = (fours << np.arange(0, 24, 6)).sum(axis=1)
    return b"".join(int(number).to_bytes(3, "little") for number in numbers) + scale.astype(np.float16).tobytes()


def _container(tensors: list[tuple[str, str, list[int], bytes]]) -> bytes:
    """*tensors*, each with its name, kind and shape, as Phonon's file."""
    index = json.dumps({"index": [{"n": n, "k": k, "shape": s, "b": len(b)} for n, k, s, b in tensors]}).encode()
    return len(index).to_bytes(8, "little") + index + b"".join(b for *_, b in tensors)


def _weights(tensors: list[tuple[str, str, list[int], bytes]]) -> PhononWeights:
    return PhononWeights(np.frombuffer(_container(tensors), np.uint8))


@pytest.fixture(scope="module")
def numbers() -> dict[str, np.ndarray]:
    """What the tensors of ``weights`` hold, the packed ones as their signs, their choices and both sizes of their rows."""
    rng = np.random.default_rng(11)
    made = {}
    for name, rows in ((_MATRIX, 4096), (_POINTWISE, 2048)):
        low, high = (rng.uniform(*span, rows).astype(np.float16) for span in ((0.001, 0.05), (0.05, 0.4)))
        low[3] = high[3] = 0
        low[5] = high[5]
        made[name] = rng.integers(-1, 2, (rows, 1024)), rng.random((rows, 1024)) < 0.3, low, high
    for name, shape in (("decoder.embedding.weight", (50, 641)), ("encoder.layers.0.conv.depthwise_conv.weight", (1024, 1, 9))):
        made[name] = rng.integers(-32, 32, shape), rng.uniform(0.001, 0.01, shape[0]).astype(np.float16)
    made["encoder.layers.0.norm_out.bias"] = rng.standard_normal(1024).astype(np.float16)
    return made


@pytest.fixture(scope="module")
def weights(numbers) -> PhononWeights:
    tensors = [(name, "five_value", [*numbers[name][0].shape], _five_values(*numbers[name])) for name in (_MATRIX, _POINTWISE)]
    tensors += [(name, "int6", [*numbers[name][0].shape], _six_bits(*numbers[name])) for name in numbers if name.endswith(".weight")]
    tensors.append(("encoder.layers.0.norm_out.bias", "fp16", [1024], numbers["encoder.layers.0.norm_out.bias"].tobytes()))
    return _weights(tensors)


def test_every_tensor_is_found_under_transformers_name_and_read_in_fp32(numbers, weights) -> None:
    assert list(weights.header) == [_MATRIX + ".weight", _POINTWISE + ".weight", *list(numbers)[2:]]
    for name in (_MATRIX, _POINTWISE):
        sign, is_high, low, high = numbers[name]
        expected = sign * np.where(is_high, high[:, None], low[:, None]).astype(np.float32)
        np.testing.assert_array_equal(weights[name + ".weight"], expected[:, :, None] if name == _POINTWISE else expected)
    for name in ("decoder.embedding.weight", "encoder.layers.0.conv.depthwise_conv.weight"):
        whole, scale = numbers[name]
        np.testing.assert_array_equal(weights[name], whole * scale.astype(np.float32).reshape(-1, *[1] * (whole.ndim - 1)))
    np.testing.assert_array_equal(weights["encoder.layers.0.norm_out.bias"], numbers["encoder.layers.0.norm_out.bias"])
    assert {weights[name].dtype for name in weights.header} == {np.dtype(np.float32)}


def test_a_tensor_stored_in_a_way_nobody_knows_is_refused() -> None:
    with pytest.raises(ValueError, match="p is stored as int5"):
        _weights([("p", "int5", [1, 8], bytes(7))])["p"]


def test_packed_matrices_come_out_in_8_bits_exactly_as_from_their_full_numbers(weights) -> None:
    for name in weights.header:
        rows, scale = weights.int8_rows(name)
        expected_rows, expected_scale = int8_rows(weights[name])

        assert rows.dtype == np.int8 and np.array_equal(rows, expected_rows)
        np.testing.assert_array_equal(scale, expected_scale)


def _assert_rows_hold(rows: np.ndarray, numbers: np.ndarray) -> None:
    """*rows* say of every number whether it is 0, its row's largest size or the one below, and whether it is negative."""
    numbers = widen_bf16(bf16(numbers))
    sizes = np.abs(numbers)
    high = sizes.max(axis=1, keepdims=True)
    low = np.where(sizes < high, sizes, 0).max(axis=1, keepdims=True)
    np.testing.assert_array_equal(np.stack([rows["low"], rows["high"]], axis=1), np.hstack([low, high]))
    np.testing.assert_array_equal(rows["code"], np.select([sizes == 0, sizes == high], [0, 2], 1) + 8 * (numbers < 0))


def test_a_matrix_read_without_expanding_it_holds_the_same_numbers(weights) -> None:
    for name in _MATRIX + ".weight", _POINTWISE + ".weight":
        _assert_rows_hold(weights.five_values(name), weights[name].squeeze())


def test_what_a_row_holds_is_told_by_its_weights_and_not_by_the_two_sizes_the_file_gives_for_it() -> None:
    rng = np.random.default_rng(5)
    low, high = np.array([(1, 2), (0, 0), (1, 1), (0, 2), (1, 0), (2, 1), (1, 2), (1, 2), (1, 2)], np.float32).T / 10
    sign, is_high = rng.integers(-1, 2, (9, 60)), rng.random((9, 60)) < 0.3
    is_high[6], is_high[7], sign[8] = False, True, 0  # nothing has the larger size, nothing the smaller, all of it is 0

    weights = _weights([("p", "five_value", [9, 60], _five_values(sign, is_high, low, high))])

    _assert_rows_hold(weights.five_values("p.weight"), weights["p.weight"])


def _refuses(weights: PhononWeights, why: str) -> None:
    for read in (weights.__getitem__, weights.int8_rows, weights.five_values):
        with pytest.raises(ValueError, match=why):
            read("p.weight")


@pytest.mark.parametrize("size", [-0.1, np.nan, np.inf])
def test_a_row_with_a_size_below_0_or_none_at_all_is_refused(size: float) -> None:
    row = _five_values(np.ones((1, 5), int), np.zeros((1, 5), bool), np.array([size]), np.array([0.2]))

    _refuses(_weights([("p", "five_value", [1, 5], row)]), "sizes are below 0 or no numbers")


def test_a_tensor_larger_than_any_of_this_model_is_refused_before_memory_is_taken_for_it() -> None:
    _refuses(_weights([("p", "five_value", [1_000_000, 1_000_000], b"")]), "p.weight is")


def test_a_tensor_that_is_not_packed_is_read_as_it_is(weights) -> None:
    for name in "decoder.embedding.weight", "encoder.layers.0.norm_out.bias":
        np.testing.assert_array_equal(weights.five_values(name), weights[name])


_SMALL = _container([("norm.bias", "fp16", [4], np.arange(4, dtype=np.float16).tobytes())])


def _download(folder: Path, container: bytes = _SMALL, manifest: dict | None = None, *, manifest_first: bool = True) -> Path:
    """A snapshot as Fermion Research's repo has it. *manifest* is what its archive says of the container, where that isn't true."""
    described = {"path": "model.fermion", "original_bytes": len(container), "original_sha256": hashlib.sha256(container).hexdigest()}
    manifest = json.dumps({"files": [described | (manifest or {})]}).encode()
    files = [("bps_manifest.json", manifest), ("config.json", b"{}"), ("model.fermion", container)]
    written = io.BytesIO()
    with tarfile.open(fileobj=written, mode="w") as archive:
        for name, content in files if manifest_first else files[::-1]:
            entry = tarfile.TarInfo(name)
            entry.size = len(content)
            archive.addfile(entry, io.BytesIO(content))
    (folder / "phonon.bps.tar.zst").write_bytes(zstandard.compress(written.getvalue()))
    (folder / "config.json").write_text(json.dumps({"artifact": {"filename": "phonon.bps.tar.zst"}}), encoding="utf-8")
    return folder


def test_a_download_is_read_without_writing_anything_to_the_disk(tmp_path: Path) -> None:
    snapshot = _download(tmp_path)

    np.testing.assert_array_equal(phonon_weights.phonon_weights(snapshot)["norm.bias"], [0, 1, 2, 3])

    assert sorted(file.name for file in snapshot.iterdir()) == ["config.json", "phonon.bps.tar.zst"]


@pytest.mark.parametrize("config", [
    "", "{not json", '{"model_id": "x"}', '{"artifact": {"profile": "p"}}', '{"artifact": null}', '{"artifact": {"filename": null}}',
    '{"artifact": {"filename": ""}}', '{"artifact": {"filename": ".."}}', '{"artifact": {"filename": "gone.bps.tar.zst"}}',
])
def test_without_a_config_and_the_archive_that_it_names_the_download_is_not_complete(tmp_path: Path, config: str) -> None:
    (_download(tmp_path) / "config.json").write_text(config, encoding="utf-8")

    with pytest.raises(TranscriptionError, match="The model isn't completely downloaded."):
        phonon_weights.phonon_weights(tmp_path)


def test_an_archive_outside_the_download_is_not_read(tmp_path: Path) -> None:
    snapshot, another = tmp_path / "abc", tmp_path / "another"
    for folder in (snapshot, another):
        folder.mkdir()
    archive = _download(another) / "phonon.bps.tar.zst"

    for name in ("../another/phonon.bps.tar.zst", str(archive)):
        (snapshot / "config.json").write_text(json.dumps({"artifact": {"filename": name}}), encoding="utf-8")
        with pytest.raises(TranscriptionError, match="The model isn't completely downloaded."):
            phonon_weights.phonon_weights(snapshot)


@pytest.mark.parametrize("manifest", [
    {"original_sha256": "0" * 64}, {"original_bytes": len(_SMALL) + 1}, {"original_bytes": "many"}, {"path": "another"},
])
def test_an_archive_that_holds_something_else_than_it_says_is_called_damaged(tmp_path: Path, manifest: dict) -> None:
    _download(tmp_path, manifest=manifest)

    with pytest.raises(TranscriptionError, match="The model is damaged. Download it again on the Model page."):
        phonon_weights.phonon_weights(tmp_path)


def test_an_archive_whose_manifest_does_not_come_first_is_called_damaged(tmp_path: Path) -> None:
    with pytest.raises(TranscriptionError, match="The model is damaged"):
        phonon_weights.phonon_weights(_download(tmp_path, manifest_first=False))


def test_a_container_that_says_it_is_larger_than_this_model_is_refused_before_memory_is_taken_for_it(tmp_path: Path, monkeypatch) -> None:
    says, unpacked = 1 << 29, b""
    manifest = json.dumps({"files": [{"path": "model.fermion", "original_bytes": says, "original_sha256": ""}]}).encode()
    for name, size, content in (("bps_manifest.json", len(manifest), manifest), ("model.fermion", says, _SMALL)):
        entry = tarfile.TarInfo(name)
        entry.size = size
        unpacked += entry.tobuf() + content.ljust(-(-len(content) // tarfile.BLOCKSIZE) * tarfile.BLOCKSIZE, b"\0")
    (_download(tmp_path) / "phonon.bps.tar.zst").write_bytes(zstandard.compress(unpacked))
    monkeypatch.setattr(np, "empty", lambda *_: pytest.fail("memory was taken"))

    with pytest.raises(TranscriptionError, match="The model is damaged"):
        phonon_weights.phonon_weights(tmp_path)


def test_lists_longer_than_those_of_this_model_are_not_read(tmp_path: Path) -> None:
    padding = " " * (1 << 20)
    index = json.dumps({"index": [], "note": padding}).encode()

    for archive in ({"manifest": {"note": padding}}, {"container": len(index).to_bytes(8, "little") + index}):
        with pytest.raises(TranscriptionError, match="The model is damaged"):
            phonon_weights.phonon_weights(_download(tmp_path, **archive))


def test_a_header_of_the_archive_that_is_larger_than_this_model_is_not_read_to_its_end(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(phonon_weights, "_MOST_UNPACKED", 1 << 20, raising=False)
    archive, header = _download(tmp_path) / "phonon.bps.tar.zst", io.BytesIO()
    tarfile.open(fileobj=header, mode="w", pax_headers={"comment": "x" * (1 << 21)})
    archive.write_bytes(zstandard.compress(header.getvalue() + zstandard.decompress(archive.read_bytes())))

    with pytest.raises(TranscriptionError, match="The model is damaged"):
        phonon_weights.phonon_weights(tmp_path)


def test_an_archive_that_lost_its_end_or_a_byte_is_called_damaged(tmp_path: Path) -> None:
    rng = np.random.default_rng(3)
    snapshot = _download(tmp_path, _container([("norm.bias", "fp16", [40_000], rng.integers(0, 256, 80_000).astype(np.uint8).tobytes())]))
    archive = snapshot / "phonon.bps.tar.zst"
    whole = archive.read_bytes()

    for damaged in (b"", whole[:100], whole[:-1000], whole[:40_000] + bytes([whole[40_000] ^ 1]) + whole[40_001:]):
        archive.write_bytes(damaged)
        with pytest.raises(TranscriptionError, match="The model is damaged"):
            phonon_weights.phonon_weights(snapshot)
