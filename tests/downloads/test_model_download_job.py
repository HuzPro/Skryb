import shutil
import threading
from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from skryb.downloads.hf_repo_resolver import ResolvedFile
from skryb.downloads.model_download_job import (
    ModelDownloadJob,
    ModelDownloadError,
)


@dataclass
class _FakeDownloader:
    """Stand-in for ChunkedFileDownloader - writes a file synchronously."""

    payloads: dict[str, bytes]
    calls: list = None

    def __post_init__(self):
        self.calls = []

    def download(self, plan, on_progress, cancel_event, pause_event):
        self.calls.append(plan.url)
        plan.target.parent.mkdir(parents=True, exist_ok=True)
        data = self.payloads[plan.target.name]
        plan.target.write_bytes(data)
        on_progress(len(data))


class TestModelDownloadJobHappyPath:
    def test_should_download_every_file_and_write_refs_main(self, tmp_path):
        resolved = [
            ResolvedFile(filename="config.json", size=3, url="u/config.json"),
            ResolvedFile(filename="model.safetensors", size=4, url="u/model.safetensors"),
        ]
        payloads = {"config.json": b"{}\n", "model.safetensors": b"WGHT"}
        downloader = _FakeDownloader(payloads=payloads)
        job = ModelDownloadJob(
            job_id="parakeet-ultra",
            repo_id="nvidia/parakeet-tdt-0.6b-v3",
            commit_sha="sha123",
            files=resolved,
            models_dir=tmp_path,
            file_downloader=downloader,
        )

        job.run(
            on_progress=lambda done, total: None,
            cancel_event=threading.Event(),
            pause_event=threading.Event(),
        )

        snapshot = (
            tmp_path / "models--nvidia--parakeet-tdt-0.6b-v3"
            / "snapshots" / "sha123"
        )
        assert (snapshot / "config.json").read_bytes() == b"{}\n"
        assert (snapshot / "model.safetensors").read_bytes() == b"WGHT"
        refs_main = (
            tmp_path / "models--nvidia--parakeet-tdt-0.6b-v3"
            / "refs" / "main"
        )
        assert refs_main.read_text() == "sha123"

    def test_should_aggregate_progress_across_files(self, tmp_path):
        resolved = [
            ResolvedFile(filename="a.json", size=100, url="u/a"),
            ResolvedFile(filename="b.json", size=200, url="u/b"),
        ]
        payloads = {"a.json": b"A" * 100, "b.json": b"B" * 200}
        downloader = _FakeDownloader(payloads=payloads)
        job = ModelDownloadJob(
            job_id="parakeet-ultra",
            repo_id="r",
            commit_sha="sha",
            files=resolved,
            models_dir=tmp_path,
            file_downloader=downloader,
        )
        progress_events: list[tuple[int, int]] = []

        def on_progress(done: int, total: int) -> None:
            progress_events.append((done, total))

        job.run(
            on_progress=on_progress,
            cancel_event=threading.Event(),
            pause_event=threading.Event(),
        )

        assert progress_events[-1] == (300, 300)
        assert all(total == 300 for _, total in progress_events)

    def test_a_resumed_download_keeps_files_already_finished_and_fetches_only_the_rest(self, tmp_path):
        resolved = [
            ResolvedFile(filename="model-00001-of-00002.safetensors", size=6, url="u/1"),
            ResolvedFile(filename="model-00002-of-00002.safetensors", size=6, url="u/2"),
            ResolvedFile(filename="config.json", size=3, url="u/c"),
        ]
        snapshot = tmp_path / "models--IFM--Example" / "snapshots" / "sha"
        snapshot.mkdir(parents=True)
        (snapshot / "model-00001-of-00002.safetensors").write_bytes(b"SHARD1")
        (snapshot / "config.json").write_bytes(b"{")  # cut short: fetched again
        downloader = _FakeDownloader(payloads={"model-00002-of-00002.safetensors": b"SHARD2", "config.json": b"{}!"})
        job = ModelDownloadJob(job_id="example", repo_id="IFM/Example", commit_sha="sha", files=resolved,
                               models_dir=tmp_path, file_downloader=downloader)
        progress: list[tuple[int, int]] = []

        job.run(on_progress=lambda done, total: progress.append((done, total)),
                cancel_event=threading.Event(), pause_event=threading.Event())

        assert downloader.calls == ["u/2", "u/c"]
        assert (snapshot / "model-00001-of-00002.safetensors").read_bytes() == b"SHARD1"
        assert progress[0] == (6, 15) and progress[-1] == (15, 15)

    def test_total_bytes_equals_sum_of_file_sizes(self, tmp_path):
        resolved = [
            ResolvedFile(filename="a", size=100, url="u/a"),
            ResolvedFile(filename="b", size=250, url="u/b"),
            ResolvedFile(filename="c", size=50, url="u/c"),
        ]
        job = ModelDownloadJob(
            job_id="x",
            repo_id="r",
            commit_sha="s",
            files=resolved,
            models_dir=tmp_path,
            file_downloader=MagicMock(),
        )

        assert job.total_bytes == 400


class TestModelDownloadJobPostInstall:
    def test_should_run_the_post_install_step_on_the_finished_snapshot(
        self, tmp_path,
    ):
        refs_main = tmp_path / "models--org--repo" / "refs" / "main"
        seen: list[tuple[str, bool]] = []
        job = ModelDownloadJob(
            job_id="x",
            repo_id="org/repo",
            commit_sha="sha123",
            files=[ResolvedFile(filename="config.json", size=3, url="u/c")],
            models_dir=tmp_path,
            file_downloader=_FakeDownloader(payloads={"config.json": b"{}"}),
            post_install=lambda snapshot: seen.append(
                (snapshot.name, refs_main.exists())
            ),
        )

        job.run(
            on_progress=lambda done, total: None,
            cancel_event=threading.Event(),
            pause_event=threading.Event(),
        )

        assert seen == [("sha123", True)]

    def test_should_not_run_the_post_install_step_on_a_failed_download(
        self, tmp_path,
    ):
        downloader = MagicMock()
        downloader.download.side_effect = RuntimeError("boom")
        calls: list[object] = []
        job = ModelDownloadJob(
            job_id="x",
            repo_id="r",
            commit_sha="s",
            files=[ResolvedFile(filename="a", size=1, url="u/a")],
            models_dir=tmp_path,
            file_downloader=downloader,
            post_install=calls.append,
        )

        with pytest.raises(ModelDownloadError):
            job.run(
                on_progress=lambda d, t: None,
                cancel_event=threading.Event(),
                pause_event=threading.Event(),
            )

        assert calls == []


class TestModelDownloadJobErrors:
    @pytest.mark.parametrize(("others", "said"), [
        (0, "You need 11.6 GB free for this, and there's 11.4 GB at {folder}. Free up some space, then try again."),
        (2_400_000_000, "You need 11.6 GB free for this, and there's 9.0 GB at {folder} once the other downloads are in. "
                        "Free up some space, then try again."),
    ])
    def test_a_model_the_disk_has_no_room_for_is_refused_with_the_numbers_before_anything_is_fetched(
        self, tmp_path, monkeypatch, others, said,
    ):
        monkeypatch.setattr(shutil, "disk_usage", lambda _folder: SimpleNamespace(free=11_480_000_000))
        downloader = MagicMock()
        job = ModelDownloadJob(
            job_id="x", repo_id="r", commit_sha="s",
            files=[ResolvedFile(filename="config.json", size=1_200, url="u/c"),
                   ResolvedFile(filename="model-1.safetensors", size=6_000_000_000, url="u/1"),
                   ResolvedFile(filename="model-2.safetensors", size=5_520_000_000, url="u/2")],
            models_dir=tmp_path, file_downloader=downloader, others_to_come=lambda: others,
        )

        with pytest.raises(ModelDownloadError) as refused:
            job.run(on_progress=lambda d, t: None, cancel_event=threading.Event(), pause_event=threading.Event())

        assert str(refused.value) == said.format(folder=tmp_path)
        downloader.download.assert_not_called()

    def test_should_wrap_file_downloader_errors(self, tmp_path):
        resolved = [ResolvedFile(filename="a", size=1, url="u/a")]
        downloader = MagicMock()
        downloader.download.side_effect = RuntimeError("boom")
        job = ModelDownloadJob(
            job_id="x",
            repo_id="r",
            commit_sha="s",
            files=resolved,
            models_dir=tmp_path,
            file_downloader=downloader,
        )

        with pytest.raises(ModelDownloadError):
            job.run(
                on_progress=lambda d, t: None,
                cancel_event=threading.Event(),
                pause_event=threading.Event(),
            )
