import errno
import json
import os
import shutil
import stat
import sys
import threading
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, call

import pytest

from tests.fakes.config import FakeConfig
from tests.fakes.licensing import AllowAllLicensePolicy
from tests.fakes.links import move_behind_a_link
from skryb.core.exceptions import LicenseNotAcceptedError
from skryb.downloads.archives import Archive, ArchivesJob
from skryb.downloads.hf_repo_resolver import ResolvedFile, ResolvedRepo
from skryb.downloads.model_download_job import ModelDownloadError
from skryb.transcription import hf_model_manager
from skryb.transcription.hf_model_manager import HuggingFaceModelManager, delete_inside_downloads
from skryb.transcription.license_policy import LicensePolicy
from skryb.transcription import license_policy as license_policy_module
from skryb.transcription.model_info import (
    PARAKEET_MODELS,
    ModelInfo,
)
from skryb.transcription.model_manager import ModelManager


_PINNED_SHA = "1e28271b79edc97635783bea65abc89195a09ed3"
_LEGACY_SHA = "0000000000000000000000000000000000000000"

_PINNED_MODEL = ModelInfo(
    name="pinned-example", size_mb=10, description="Example",
    repo_id="example/pinned", revision=_PINNED_SHA,
    compatible_engines=("nano_parakeet",),
)

# Unpinned, so it tracks main, and saved as one .nemo file.
_NEMO_MODEL = ModelInfo(
    name="example-nemo", size_mb=10, description="Example",
    repo_id="example/nemo", compatible_engines=("nano_parakeet",),
)

_GATED_MODEL_NAME = "gated-example"
_GATED_MODEL = ModelInfo(
    name=_GATED_MODEL_NAME, size_mb=10, description="Example", repo_id="example/gated",
    license_id="example-nc", compatible_engines=("nano_parakeet",),
)

_EXAMPLE_MODEL = ModelInfo(
    name="example-transformers", size_mb=10, description="Example",
    repo_id="example/transformers", compatible_engines=("nano_parakeet",),
)

_SHARD_NAMES = (
    "model-00001-of-00002.safetensors",
    "model-00002-of-00002.safetensors",
)


def _make_manager(
    tmp_path: Path,
    *,
    download_manager: MagicMock | None = None,
    resolver: MagicMock | None = None,
    models: dict[str, ModelInfo] | None = None,
    license_policy: LicensePolicy | None = None,
    pytorch: ArchivesJob | None = None,
) -> HuggingFaceModelManager:
    return HuggingFaceModelManager(
        models_dir=tmp_path,
        download_manager=download_manager or MagicMock(),
        resolver=resolver or MagicMock(),
        file_downloader=MagicMock(),
        models=models or {_NEMO_MODEL.name: _NEMO_MODEL},
        license_policy=license_policy or AllowAllLicensePolicy(),
        comes_along=lambda info: pytorch if info.needs_pytorch else None,
    )


def _model_dir(root: Path) -> Path:
    return root / "models--example--nemo"


def _write_refs_main(model_dir: Path, sha: str = "abc123") -> None:
    refs_main = model_dir / "refs" / "main"
    refs_main.parent.mkdir(parents=True, exist_ok=True)
    refs_main.write_text(sha)


def _write_nemo_snapshot(root: Path, *, with_ref: bool = True) -> Path:
    model_dir = _model_dir(root)
    snapshot = model_dir / "snapshots" / "abc123"
    snapshot.mkdir(parents=True)
    (snapshot / "parakeet.nemo").touch()
    if with_ref:
        _write_refs_main(model_dir)
    return model_dir


def _write_transformers_snapshot(root: Path, weight_files: dict[str, str]) -> None:
    model_dir = root / "models--example--transformers"
    snapshot = model_dir / "snapshots" / "abc123"
    snapshot.mkdir(parents=True)
    (snapshot / "config.json").touch()
    for filename, content in weight_files.items():
        (snapshot / filename).write_text(content)
    _write_refs_main(model_dir)


def _shard_index_json(shard_names: tuple[str, ...]) -> str:
    return json.dumps({
        "metadata": {"total_size": 8},
        "weight_map": {
            f"encoder.layer.{position}.weight": name
            for position, name in enumerate(shard_names)
        },
    })


def _write_sharded_snapshot(
    root: Path, *, shards_on_disk: tuple[str, ...], index_text: str = "",
) -> None:
    weight_files = {
        "model.safetensors.index.json": index_text
        or _shard_index_json(_SHARD_NAMES),
    }
    weight_files.update({shard_name: "" for shard_name in shards_on_disk})
    _write_transformers_snapshot(root, weight_files)


def _example_model_is_installed(tmp_path: Path) -> bool:
    manager = _make_manager(
        tmp_path, models={_EXAMPLE_MODEL.name: _EXAMPLE_MODEL},
    )
    return manager.is_installed(_EXAMPLE_MODEL.name)


def _pinned_manager(tmp_path: Path) -> HuggingFaceModelManager:
    return _make_manager(tmp_path, models={_PINNED_MODEL.name: _PINNED_MODEL})


def _write_pinned_snapshot(
    root: Path, *, snapshot_sha: str = _PINNED_SHA, refs_sha: str = _PINNED_SHA,
) -> Path:
    model_dir = root / "models--example--pinned"
    snapshot = model_dir / "snapshots" / snapshot_sha
    snapshot.mkdir(parents=True)
    (snapshot / "config.json").touch()
    (snapshot / "model.safetensors").touch()
    if refs_sha:
        _write_refs_main(model_dir, refs_sha)
    return model_dir


class TestHuggingFaceModelManagerCatalog:
    def test_should_list_supplied_models(self, tmp_path: Path) -> None:
        manager = _make_manager(tmp_path, models=PARAKEET_MODELS)

        assert [model.name for model in manager.list_models()] == [
            "parakeet-ultra",
        ]
        assert manager.has_model("parakeet-ultra") is True
        assert manager.has_model("unknown") is False


class TestHuggingFaceModelManagerInstallation:
    def test_should_return_false_when_model_is_not_downloaded(
        self, tmp_path: Path,
    ) -> None:
        assert _make_manager(tmp_path).is_installed(_NEMO_MODEL.name) is False

    def test_should_accept_nemo_snapshot(self, tmp_path: Path) -> None:
        _write_nemo_snapshot(tmp_path)

        assert _make_manager(tmp_path).is_installed(_NEMO_MODEL.name) is True

    def test_should_reject_snapshot_without_refs_main(
        self, tmp_path: Path,
    ) -> None:
        _write_nemo_snapshot(tmp_path, with_ref=False)

        assert _make_manager(tmp_path).is_installed(_NEMO_MODEL.name) is False

    def test_should_reject_ref_to_missing_snapshot(self, tmp_path: Path) -> None:
        model_dir = _model_dir(tmp_path)
        model_dir.mkdir(parents=True)
        _write_refs_main(model_dir, "missing")

        assert _make_manager(tmp_path).is_installed(_NEMO_MODEL.name) is False

    def test_should_accept_single_file_safetensors_layout(
        self, tmp_path: Path,
    ) -> None:
        _write_transformers_snapshot(tmp_path, {"model.safetensors": ""})

        assert _example_model_is_installed(tmp_path) is True


class TestPackedArchiveInstallation:
    """Phonon-2 ships its whole model as one zstd tar beside a config.json."""

    def test_a_snapshot_holding_the_archive_is_installed(self, tmp_path: Path) -> None:
        _write_transformers_snapshot(tmp_path, {"phonon-2.bps.tar.zst": "zstd tar"})

        assert _example_model_is_installed(tmp_path) is True

    def test_the_repos_metadata_without_the_archive_is_not_installed(
        self, tmp_path: Path,
    ) -> None:
        _write_transformers_snapshot(
            tmp_path, {"packed_manifest.json": "{}", "fermion_container.py": "", "NOTICE": ""},
        )

        assert _example_model_is_installed(tmp_path) is False

    def test_an_archive_still_downloading_is_not_installed(self, tmp_path: Path) -> None:
        snapshot = tmp_path / "models--example--transformers" / "snapshots" / "abc123"
        snapshot.mkdir(parents=True)
        (snapshot / "config.json").touch()
        (snapshot / "phonon-2.bps.tar.zst").write_text("first chunks")

        assert _example_model_is_installed(tmp_path) is False



def test_a_folder_that_cannot_be_deleted_yet_leaves_the_same_one_of_other_models_to_be_deleted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    for model in ("a", "b", "c"):
        (tmp_path / f"models--{model}" / "snapshots" / "abc" / ".made").mkdir(parents=True)
    delete_whole = hf_model_manager.delete_whole

    def one_is_open(folder: Path, models_dir: Path) -> None:
        if "models--b" in folder.parts:
            raise PermissionError(folder)
        delete_whole(folder, models_dir)

    monkeypatch.setattr(hf_model_manager, "delete_whole", one_is_open)

    delete_inside_downloads(".made", tmp_path)

    assert [path.parts[-4] for path in tmp_path.glob("models--*/snapshots/*/.made")] == ["models--b"]


def test_a_folder_in_a_model_that_is_a_link_to_another_drive_is_deleted_there(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    models_dir, other_drive = tmp_path / "models", tmp_path / "other drive"
    snapshot = models_dir / "models--a" / "snapshots" / "abc"
    (snapshot / ".made").mkdir(parents=True)
    (snapshot / "config.json").write_text("{}", encoding="utf-8")
    move_behind_a_link(models_dir / "models--a", other_drive)
    there, rename = other_drive.resolve(), Path.rename

    def rename_on_one_drive(folder: Path, to: Path) -> Path:
        if folder.resolve().is_relative_to(there) != to.resolve().is_relative_to(there):
            raise OSError(errno.EXDEV, "The system cannot move the file to a different disk drive")
        return rename(folder, to)

    monkeypatch.setattr(Path, "rename", rename_on_one_drive)

    delete_inside_downloads(".made", models_dir)

    assert [path.name for path in snapshot.iterdir()] == ["config.json"]


class TestALeftoverBarkDownload:
    """The Underdog Bark models were dropped; their downloads stay on disk untouched."""

    @staticmethod
    def _write_bark_download(root: Path) -> Path:
        model_dir = root / "models--ConwayResearch--Underdog-Bark-3.0"
        snapshot = model_dir / "snapshots" / "85db2ad18ab41e534a222ee253c29191d77ed919"
        (snapshot / ".bark").mkdir(parents=True)
        (snapshot / "model.bark").write_bytes(b"\x00" * 4096)
        (snapshot / ".bark" / "model.safetensors").write_bytes(b"\x00" * 8192)
        (snapshot / "NOTICE").write_text("Underdog Bark 3.0 © Conway Research, CC-BY-4.0", encoding="utf-8")
        _write_refs_main(model_dir, "85db2ad18ab41e534a222ee253c29191d77ed919")
        return model_dir

    def test_it_is_not_listed_or_installed_and_its_files_are_kept(self, tmp_path: Path) -> None:
        bark = self._write_bark_download(tmp_path)
        before = sorted(path.relative_to(tmp_path) for path in bark.rglob("*"))
        manager = _make_manager(tmp_path)

        assert "underdog-bark-3.0" not in [model.name for model in manager.list_models()]
        assert manager.has_model("underdog-bark-3.0") is False
        assert manager.is_installed("underdog-bark-3.0") is False
        assert sorted(path.relative_to(tmp_path) for path in bark.rglob("*")) == before

    def test_a_snapshot_holding_only_model_bark_is_not_a_complete_model(self, tmp_path: Path) -> None:
        model_dir = tmp_path / "models--example--transformers"
        snapshot = model_dir / "snapshots" / "abc123"
        snapshot.mkdir(parents=True)
        (snapshot / "model.bark").write_bytes(b"\x00" * 4096)
        (snapshot / "NOTICE").write_text("CC-BY-4.0", encoding="utf-8")
        _write_refs_main(model_dir)

        assert _example_model_is_installed(tmp_path) is False


class TestShardedSafetensorsInstallation:
    """``model.safetensors.index.json`` is a manifest, so its presence
    proves nothing about the weights: a cancelled 8 GB download leaves
    the index on disk beside zero shards. Only every shard the index
    names makes the snapshot loadable.
    """

    def test_should_accept_snapshot_holding_every_shard(
        self, tmp_path: Path,
    ) -> None:
        _write_sharded_snapshot(tmp_path, shards_on_disk=_SHARD_NAMES)

        assert _example_model_is_installed(tmp_path) is True

    def test_should_reject_index_with_no_shard_on_disk(
        self, tmp_path: Path,
    ) -> None:
        _write_sharded_snapshot(tmp_path, shards_on_disk=())

        assert _example_model_is_installed(tmp_path) is False

    def test_should_reject_index_with_only_some_shards_on_disk(
        self, tmp_path: Path,
    ) -> None:
        _write_sharded_snapshot(tmp_path, shards_on_disk=_SHARD_NAMES[:1])

        assert _example_model_is_installed(tmp_path) is False

    def test_should_reject_unparseable_index(self, tmp_path: Path) -> None:
        _write_sharded_snapshot(
            tmp_path, shards_on_disk=_SHARD_NAMES, index_text="{ not json",
        )

        assert _example_model_is_installed(tmp_path) is False

    def test_should_reject_index_without_a_weight_map(
        self, tmp_path: Path,
    ) -> None:
        _write_sharded_snapshot(
            tmp_path,
            shards_on_disk=_SHARD_NAMES,
            index_text=json.dumps({"metadata": {"total_size": 8}}),
        )

        assert _example_model_is_installed(tmp_path) is False


class TestPinnedModelInstallation:
    """A pinned model counts as installed only when ``refs/main`` names
    the pinned commit. ``refs/main`` is written last, after every file
    lands, so it is the completion barrier - reading the snapshot
    directory instead would call a half-finished download installed.
    """

    def test_should_accept_snapshot_when_refs_main_names_the_pin(
        self, tmp_path: Path,
    ) -> None:
        _write_pinned_snapshot(tmp_path)

        assert _pinned_manager(tmp_path).is_installed(_PINNED_MODEL.name) is True

    def test_should_reject_legacy_cache_at_a_different_commit(
        self, tmp_path: Path,
    ) -> None:
        _write_pinned_snapshot(
            tmp_path, snapshot_sha=_LEGACY_SHA, refs_sha=_LEGACY_SHA,
        )

        assert _pinned_manager(tmp_path).is_installed(_PINNED_MODEL.name) is False

    def test_should_reject_complete_pinned_snapshot_without_refs_main(
        self, tmp_path: Path,
    ) -> None:
        _write_pinned_snapshot(tmp_path, refs_sha="")

        assert _pinned_manager(tmp_path).is_installed(_PINNED_MODEL.name) is False

    def test_should_reject_pinned_snapshot_while_refs_main_still_lags(
        self, tmp_path: Path,
    ) -> None:
        # Re-download over a legacy cache: the pinned snapshot directory
        # is already on disk while ``refs/main`` still names the old
        # commit, so the pinned files may be mid-flight.
        _write_pinned_snapshot(tmp_path, refs_sha=_LEGACY_SHA)

        assert _pinned_manager(tmp_path).is_installed(_PINNED_MODEL.name) is False

    @pytest.mark.parametrize(("on_disk", "small_is_there", "full_is_there"), [
        ({"model.q8_0.gguf": ""}, True, False),
        ({"model.safetensors": ""}, True, True),
        ({}, False, False),
    ])
    def test_a_model_with_a_small_file_runs_from_either_and_the_full_one_only_from_its_own(
        self, tmp_path: Path, on_disk: dict[str, str], small_is_there: bool, full_is_there: bool,
    ) -> None:
        small = replace(_EXAMPLE_MODEL, name="example-small", weights="model.q8_0.gguf")
        _write_transformers_snapshot(tmp_path, on_disk)
        manager = _make_manager(tmp_path, models={info.name: info for info in (_EXAMPLE_MODEL, small)})

        assert manager.is_installed(small.name) is small_is_there
        assert manager.is_installed(_EXAMPLE_MODEL.name) is full_is_there


class TestHuggingFaceModelManagerOperations:
    def test_get_model_path_should_reflect_installation(
        self, tmp_path: Path,
    ) -> None:
        assert _make_manager(tmp_path).get_model_path(_NEMO_MODEL.name) is None
        model_dir = _write_nemo_snapshot(tmp_path)

        assert _make_manager(tmp_path).get_model_path(_NEMO_MODEL.name) == model_dir

    def test_download_should_resolve_and_enqueue(self, tmp_path: Path) -> None:
        resolver = MagicMock()
        resolver.resolve.return_value = ResolvedRepo(
            requested_revision="",
            canonical_commit="sha123",
            files=[
                ResolvedFile(
                    filename="model.nemo",
                    size=100,
                    url=(
                        "https://huggingface.co/example/"
                        "nemo/resolve/sha123/model.nemo"
                    ),
                ),
            ],
        )
        download_manager = MagicMock()
        expected_handle = MagicMock()
        download_manager.enqueue.return_value = expected_handle
        manager = _make_manager(
            tmp_path, resolver=resolver, download_manager=download_manager,
        )

        handle = manager.download(_NEMO_MODEL.name)

        resolver.resolve.assert_called_once_with("example/nemo", "", "")
        job = download_manager.enqueue.call_args.args[0]
        assert job.job_id == _NEMO_MODEL.name
        assert job.repo_id == "example/nemo"
        assert job.commit_sha == "sha123"
        assert job.others_to_come() is download_manager.others_to_come.return_value
        download_manager.others_to_come.assert_called_once_with(_NEMO_MODEL.name)
        assert handle is expected_handle

    def test_a_download_can_be_paused_resumed_and_cancelled_by_a_manager_that_did_not_start_it(self, tmp_path: Path) -> None:
        download_manager = MagicMock()

        handle = _make_manager(tmp_path, download_manager=download_manager).download_handle(_NEMO_MODEL.name)
        handle.pause()
        handle.resume()
        handle.cancel()

        assert download_manager.method_calls == [
            call.pause(_NEMO_MODEL.name), call.resume(_NEMO_MODEL.name), call.cancel(_NEMO_MODEL.name),
        ]

    def test_download_should_request_the_models_pinned_revision(
        self, tmp_path: Path,
    ) -> None:
        resolver = MagicMock()
        resolver.resolve.return_value = ResolvedRepo(
            requested_revision=_PINNED_SHA,
            canonical_commit=_PINNED_SHA,
            files=[],
        )
        download_manager = MagicMock()
        manager = _make_manager(
            tmp_path,
            resolver=resolver,
            download_manager=download_manager,
            models={_PINNED_MODEL.name: _PINNED_MODEL},
        )

        manager.download(_PINNED_MODEL.name)

        resolver.resolve.assert_called_once_with("example/pinned", _PINNED_SHA, "")
        assert download_manager.enqueue.call_args.args[0].commit_sha == _PINNED_SHA

    def test_a_model_with_a_preparation_step_runs_it_as_its_download_finishes_and_others_run_none(
        self, tmp_path: Path,
    ) -> None:
        resolver = MagicMock()
        resolver.resolve.return_value = ResolvedRepo(requested_revision="", canonical_commit="sha", files=[])
        download_manager = MagicMock()
        prepared: list[Path] = []
        manager = HuggingFaceModelManager(
            models_dir=tmp_path, download_manager=download_manager, resolver=resolver, file_downloader=MagicMock(),
            models={_NEMO_MODEL.name: _NEMO_MODEL, _PINNED_MODEL.name: _PINNED_MODEL},
            license_policy=AllowAllLicensePolicy(), post_install={_PINNED_MODEL.name: prepared.append},
        )

        manager.download(_PINNED_MODEL.name)
        manager.download(_NEMO_MODEL.name)
        pinned_job, nemo_job = (call.args[0] for call in download_manager.enqueue.call_args_list)
        pinned_job.post_install(tmp_path / "snapshot")
        nemo_job.post_install(tmp_path / "other")

        assert prepared == [tmp_path / "snapshot"]

    def test_the_room_for_the_file_a_model_is_packed_into_is_asked_for_before_its_download_starts(self, tmp_path: Path) -> None:
        resolver, download_manager = MagicMock(), MagicMock()
        resolver.resolve.return_value = ResolvedRepo(requested_revision="", canonical_commit="sha", files=[])
        packed = replace(_PINNED_MODEL, packed_mb=473)
        manager = _make_manager(tmp_path, download_manager=download_manager, resolver=resolver, models={packed.name: packed})

        manager.download(packed.name)

        assert download_manager.enqueue.call_args.args[0].room_after() == 473_000_000

    def test_a_model_that_brings_something_along_is_made_ready_once_that_is_here_too(self, tmp_path: Path) -> None:
        resolver, download_manager, order = MagicMock(), MagicMock(), []
        download_manager.others_to_come.return_value = 0
        resolver.resolve.return_value = ResolvedRepo(requested_revision="", canonical_commit="sha", files=[])
        what_it_runs_on = SimpleNamespace(total_bytes=88_000_000, room_needed=lambda: 0, run=lambda *_: order.append("what it runs on"))
        manager = HuggingFaceModelManager(
            models_dir=tmp_path, download_manager=download_manager, resolver=resolver, file_downloader=MagicMock(),
            models={_PINNED_MODEL.name: _PINNED_MODEL}, license_policy=AllowAllLicensePolicy(),
            post_install={_PINNED_MODEL.name: lambda snapshot: order.append(snapshot.name)}, comes_along=lambda _info: what_it_runs_on,
        )

        manager.download(_PINNED_MODEL.name)
        download_manager.enqueue.call_args.args[0].run(MagicMock(), threading.Event(), threading.Event())

        assert order == ["what it runs on", "sha"]

    def test_delete_should_remove_model_directory(self, tmp_path: Path) -> None:
        model_dir = _write_nemo_snapshot(tmp_path)
        manager = _make_manager(tmp_path)

        manager.delete(_NEMO_MODEL.name)

        assert model_dir.exists() is False

    def test_delete_should_remove_a_pinned_model_cache(
        self, tmp_path: Path,
    ) -> None:
        model_dir = _write_pinned_snapshot(tmp_path)
        manager = _pinned_manager(tmp_path)

        manager.delete(_PINNED_MODEL.name)

        assert model_dir.exists() is False
        assert manager.is_installed(_PINNED_MODEL.name) is False

    def test_a_model_that_ran_on_an_intel_npu_goes_with_the_read_only_files_compiled_for_it(self, tmp_path: Path) -> None:
        model_dir = _write_nemo_snapshot(tmp_path)
        compiled = next((model_dir / "snapshots").iterdir()) / ".openvino" / "compiled" / "1676111272740885876.blob"
        compiled.parent.mkdir(parents=True)
        compiled.write_bytes(b"compiled")
        compiled.chmod(stat.S_IREAD)

        _make_manager(tmp_path).delete(_NEMO_MODEL.name)

        assert list(tmp_path.iterdir()) == []

    @pytest.mark.skipif(sys.platform != "win32", reason="only Windows holds on to a folder with an open file in it")
    @pytest.mark.parametrize("on_another_drive", [False, True])
    def test_a_model_whose_files_an_engine_has_open_is_refused_and_left_whole(
        self, tmp_path: Path, on_another_drive: bool,
    ) -> None:
        model_dir = _write_nemo_snapshot(tmp_path / "models")
        if on_another_drive:
            move_behind_a_link(model_dir, tmp_path / "other drive")
        before = sorted(model_dir.rglob("*"))

        with open(next(model_dir.rglob("*.nemo")), "rb"), pytest.raises(PermissionError):
            _make_manager(tmp_path / "models").delete(_NEMO_MODEL.name)

        assert len(before) == 5 and sorted(model_dir.rglob("*")) == before

    def test_a_model_kept_on_another_drive_through_a_link_is_deleted_there_too(self, tmp_path: Path) -> None:
        models_dir, other_drive = tmp_path / "models", tmp_path / "other drive"
        real = move_behind_a_link(_write_nemo_snapshot(models_dir), other_drive)
        neighbour = other_drive / "holiday.jpg"
        neighbour.write_bytes(b"jpg")
        manager = _make_manager(models_dir)
        assert manager.is_installed(_NEMO_MODEL.name)

        manager.delete(_NEMO_MODEL.name)

        assert not real.exists() and list(other_drive.iterdir()) == [neighbour]
        assert list(models_dir.iterdir()) == []

    def test_a_link_to_a_drive_that_is_gone_is_cleared_away(self, tmp_path: Path) -> None:
        models_dir = tmp_path / "models"
        model_dir = _write_nemo_snapshot(models_dir)
        real = move_behind_a_link(model_dir, tmp_path / "other drive")
        model_dir.rename(models_dir / ".deleting-0a1b2c3d")
        real.rename(tmp_path / "elsewhere")

        _make_manager(models_dir).delete(_NEMO_MODEL.name)

        assert os.listdir(models_dir) == []

    def test_a_model_with_a_link_to_a_file_that_never_arrived_can_be_deleted(self, tmp_path: Path) -> None:
        model_dir = _write_nemo_snapshot(tmp_path)
        try:
            (model_dir / "snapshots" / "abc123" / "tokenizer.json").symlink_to(model_dir / "blobs" / "never-arrived")
        except OSError:
            pytest.skip("Windows makes links only in its Developer Mode")

        _make_manager(tmp_path).delete(_NEMO_MODEL.name)

        assert list(tmp_path.iterdir()) == []

    @pytest.mark.parametrize("next_step", ["delete", "download"])
    def test_what_a_virus_scanner_holds_does_not_stop_a_delete_and_goes_with_the_next_delete_or_download(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, app_caplog: pytest.LogCaptureFixture, next_step: str,
    ) -> None:
        resolver = MagicMock()
        resolver.resolve.return_value = ResolvedRepo(requested_revision="", canonical_commit="abc123", files=[])
        manager = _make_manager(tmp_path, resolver=resolver)

        def held(folder: Path) -> None:
            raise PermissionError(13, "The process cannot access the file", str(folder))

        with monkeypatch.context() as scanning:
            scanning.setattr("skryb.transcription.hf_model_manager.shutil.rmtree", held)
            for _ in range(2):
                _write_nemo_snapshot(tmp_path)
                manager.delete(_NEMO_MODEL.name)
        assert not _model_dir(tmp_path).exists() and len(list(tmp_path.iterdir())) == 2
        assert "Could not delete all of" in app_caplog.text

        getattr(manager, next_step)(_NEMO_MODEL.name)

        assert list(tmp_path.iterdir()) == []

    def test_should_implement_model_manager_interface(self, tmp_path: Path) -> None:
        assert isinstance(_make_manager(tmp_path), ModelManager)


class TestLicenceGatedDownload:
    """Acquiring weights is gated: a model whose licence has not been
    accepted must not be fetched, and nothing may be enqueued or even
    resolved on its behalf.
    """

    @pytest.fixture(autouse=True)
    def _shipped_licence(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(license_policy_module, "_license_bytes", lambda _license_id: b"Example licence")

    def _gated_manager(
        self, tmp_path: Path, config: FakeConfig,
    ) -> tuple[HuggingFaceModelManager, MagicMock, MagicMock]:
        resolver = MagicMock()
        download_manager = MagicMock()
        manager = _make_manager(
            tmp_path,
            resolver=resolver,
            download_manager=download_manager,
            models={_GATED_MODEL_NAME: _GATED_MODEL},
            license_policy=LicensePolicy(config),
        )
        return manager, resolver, download_manager

    def test_should_refuse_to_download_a_model_whose_licence_is_unaccepted(
        self, tmp_path: Path,
    ) -> None:
        manager, resolver, download_manager = self._gated_manager(
            tmp_path, FakeConfig(),
        )

        with pytest.raises(LicenseNotAcceptedError, match=_GATED_MODEL_NAME):
            manager.download(_GATED_MODEL_NAME)

        assert resolver.resolve.called is False
        assert download_manager.enqueue.called is False

    def test_should_download_once_the_licence_has_been_accepted(
        self, tmp_path: Path,
    ) -> None:
        config = FakeConfig()
        manager, resolver, download_manager = self._gated_manager(
            tmp_path, config,
        )
        resolver.resolve.return_value = ResolvedRepo(
            requested_revision="", canonical_commit="sha123", files=[],
        )
        LicensePolicy(config).accept(_GATED_MODEL)

        manager.download(_GATED_MODEL_NAME)

        assert download_manager.enqueue.called is True

    def test_should_leave_an_ungated_model_downloadable(
        self, tmp_path: Path,
    ) -> None:
        resolver = MagicMock()
        resolver.resolve.return_value = ResolvedRepo(
            requested_revision="", canonical_commit="sha123", files=[],
        )
        download_manager = MagicMock()
        manager = _make_manager(
            tmp_path,
            resolver=resolver,
            download_manager=download_manager,
            license_policy=LicensePolicy(FakeConfig()),
        )

        manager.download(_NEMO_MODEL.name)

        assert download_manager.enqueue.called is True


class TestAModelThatRunsOnPytorch:
    _LIVE = replace(_NEMO_MODEL, size_mb=2470, needs_pytorch=True)

    def _pytorch(self, tmp_path: Path, *, here: bool) -> ArchivesJob:
        target = tmp_path / "pytorch" / "amd_rocm"
        if here:
            (target / "torch").mkdir(parents=True)
            (target / "torch" / "__init__.py").touch()
        files = (Archive("https://example.org/torch.whl", 821_065_907, "a" * 64), Archive("https://example.org/rocm.whl", 1_134_758_140, "b" * 64))
        return ArchivesJob("pytorch", files, target, "torch/__init__.py", MagicMock())

    def _manager(self, tmp_path: Path, pytorch: ArchivesJob | None, downloads: MagicMock | None = None) -> HuggingFaceModelManager:
        resolver = MagicMock()
        resolver.resolve.return_value = ResolvedRepo("example/nemo", "abc123", [ResolvedFile("parakeet.nemo", 2_470_000_000, "https://example.org/nemo")])
        return _make_manager(
            tmp_path, models={self._LIVE.name: self._LIVE, _PINNED_MODEL.name: _PINNED_MODEL},
            pytorch=pytorch, download_manager=downloads, resolver=resolver,
        )

    @pytest.mark.parametrize(("model_here", "pytorch_here", "installed"), [(True, True, True), (True, False, False), (False, True, False)])
    def test_it_is_installed_once_its_files_and_pytorch_are_both_here(self, tmp_path, model_here, pytorch_here, installed) -> None:
        if model_here:
            _write_nemo_snapshot(tmp_path)

        assert self._manager(tmp_path, self._pytorch(tmp_path, here=pytorch_here)).is_installed(self._LIVE.name) is installed

    def test_where_no_pytorch_has_to_be_fetched_its_own_files_are_enough(self, tmp_path: Path) -> None:
        _write_nemo_snapshot(tmp_path)
        manager = self._manager(tmp_path, None)

        assert manager.is_installed(self._LIVE.name) is True
        assert [info.display_size for info in manager.list_models()] == ["2.5 GB", "10 MB"]

    def test_the_size_shown_counts_pytorch_while_it_still_has_to_come(self, tmp_path: Path) -> None:
        missing, here = (self._manager(tmp_path, self._pytorch(tmp_path, here=here)).list_models() for here in (False, True))

        assert [info.display_size for info in missing] == ["4.4 GB", "10 MB"]
        assert [info.display_size for info in here] == ["2.5 GB", "10 MB"]

    @pytest.mark.parametrize("pytorch_here", [True, False])
    def test_one_download_with_one_bar_brings_both(self, tmp_path: Path, pytorch_here: bool) -> None:
        downloads = MagicMock()
        self._manager(tmp_path, self._pytorch(tmp_path, here=pytorch_here), downloads).download(self._LIVE.name)

        job = downloads.enqueue.call_args.args[0]
        assert job.job_id == self._LIVE.name
        # The same either way, or the bar of a download that goes on after a pause would jump.
        assert job.total_bytes == 2_470_000_000 + 821_065_907 + 1_134_758_140

    def test_a_disk_with_room_for_the_model_but_not_for_pytorch_is_told_before_anything_is_fetched(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(shutil, "disk_usage", lambda _folder: SimpleNamespace(free=8_000_000_000))
        downloads = MagicMock()
        downloads.others_to_come.return_value = 0
        self._manager(tmp_path, self._pytorch(tmp_path, here=False), downloads).download(self._LIVE.name)

        with pytest.raises(ModelDownloadError, match=r"You need 8\.4 GB free for this, and there's 8\.0 GB at"):
            downloads.enqueue.call_args.args[0].run(lambda _done, _total: None, threading.Event(), threading.Event())

    def test_any_other_model_comes_without_it(self, tmp_path: Path) -> None:
        downloads = MagicMock()
        self._manager(tmp_path, self._pytorch(tmp_path, here=False), downloads).download(_PINNED_MODEL.name)

        assert downloads.enqueue.call_args.args[0].total_bytes == 2_470_000_000
