"""PyTorch for a graphics card that Skryb's own engine can't use, as the Model page offers and downloads it."""

import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from skryb.downloads.archives import InstallError
from skryb.downloads.download_manager import DownloadManager
from skryb.ui.pytorch_handlers import PytorchApi
from tests.ui.rig import QWEN, Rig

_PAGE = f"/api/engines?model={QWEN}"


class PytorchDownload:
    """2 GB that come in two pieces, the second one once a test lets it."""

    job_id, total_bytes = "pytorch", 1_985_334_120

    def __init__(self, folder: Path) -> None:
        self.target = folder / "amd_rocm"
        self.rest_may_come = threading.Event()
        self.discarded = False

    def room_needed(self) -> int:
        return 3 * self.total_bytes

    def run(self, on_progress: Callable[[int, int], None], cancel_event: threading.Event, pause_event: threading.Event) -> None:
        on_progress(500_000_000, self.total_bytes)
        while not self.rest_may_come.wait(0.01):
            if cancel_event.is_set() or pause_event.is_set():
                raise InstallError("It was stopped before it was finished.")
        on_progress(self.total_bytes, self.total_bytes)

    def discard(self) -> None:
        self.discarded = True


class Card:
    """A PC whose processor took over from a card that PyTorch could use, until PyTorch does."""

    def __init__(self, make_rig: Callable[..., Rig], folder: Path, free_bytes: int = 90_000_000_000) -> None:
        self.download: PytorchDownload | None = PytorchDownload(folder)
        self.kept_from_the_next_start_on: list[bool] = []

        def api(bus: Any, hub: Any) -> PytorchApi:
            self.downloads = DownloadManager(bus)
            return PytorchApi(
                lambda: self.download, self.downloads, hub, wanted=lambda: self.kept_from_the_next_start_on.append(True),  # type: ignore[arg-type]
                free_bytes=lambda _folder: free_bytes,
            )

        self.rig = make_rig(pytorch=api)

    def offer(self) -> Any:
        return self.rig.call("GET", _PAGE)[1]["pytorch"]

    def press(self, button: str) -> tuple[int, Any]:
        return self.rig.call("POST", f"/api/models/pytorch/{button}")

    def shows(self, state: str | None) -> Any:
        for _ in range(500):
            download = (self.offer() or {}).get("download")
            if (download and download["state"]) == state:
                return download
            time.sleep(0.01)
        raise AssertionError(f"It shows {self.offer()}, not {state}")


@pytest.fixture
def card(make_rig: Callable[..., Rig], tmp_path: Path) -> Card:
    return Card(make_rig, tmp_path)


def test_the_page_offers_it_like_a_model_with_its_size_while_the_processor_does_the_work(card: Card) -> None:
    offer = card.offer()

    assert (offer["name"], offer["label"], offer["display_size"]) == ("pytorch", "PyTorch (slower)", "2.0 GB")
    assert offer["installed"] is False and offer["download"] is None


def test_where_the_card_works_there_is_nothing_to_offer_and_nothing_to_download(card: Card) -> None:
    card.download = None

    assert card.offer() is None
    status, answer = card.press("download")
    assert status == 409 and "nothing was downloaded" in answer["error"]
    assert card.kept_from_the_next_start_on == []


def test_a_core_without_it_answers_as_before(rig: Rig) -> None:
    assert rig.call("GET", _PAGE)[1]["pytorch"] is None


def test_it_shows_how_far_it_is_and_can_be_paused_gone_on_with_and_called_off(card: Card) -> None:
    download = card.download
    assert download is not None

    assert card.press("download")[0] == 202
    assert card.shows("downloading")["bytes_total"] == download.total_bytes
    assert card.kept_from_the_next_start_on == [True]  # before it is all here, or a restart would throw away what is
    card.press("pause")
    card.shows("paused")
    card.press("resume")
    card.shows("downloading")
    card.press("cancel")
    card.shows(None)

    assert download.discarded


def test_a_finished_download_no_longer_shows_as_one(card: Card) -> None:
    assert card.download is not None
    card.press("download")
    card.shows("downloading")

    card.download.rest_may_come.set()

    card.shows(None)


def test_without_room_for_it_on_the_disk_nothing_is_begun(make_rig: Callable[..., Rig], tmp_path: Path) -> None:
    card = Card(make_rig, tmp_path, free_bytes=4_200_000_000)

    status, answer = card.press("download")

    assert status == 409
    assert answer["error"] == "You need 6.0 GB free for this, and there's 4.2 GB. Free up some space, then try again."
    assert card.shows(None) is None and card.kept_from_the_next_start_on == []
