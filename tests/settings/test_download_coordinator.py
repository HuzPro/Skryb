from skryb.settings.download_coordinator import DownloadCoordinator
from tests.fakes.model_manager import FakeModelManager


def test_starting_a_download_asks_the_model_manager_for_it() -> None:
    manager = FakeModelManager()

    DownloadCoordinator(manager).start("parakeet-ultra")

    assert manager.download_calls == ["parakeet-ultra"]


def test_a_download_begun_in_the_first_setup_can_be_paused_resumed_and_cancelled_in_the_settings_window() -> None:
    manager = FakeModelManager()
    DownloadCoordinator(manager).start("parakeet-ultra")
    settings_window = DownloadCoordinator(manager)

    settings_window.pause("parakeet-ultra")
    settings_window.resume("parakeet-ultra")
    settings_window.cancel("parakeet-ultra")

    assert manager.download_commands == [("pause", "parakeet-ultra"), ("resume", "parakeet-ultra"), ("cancel", "parakeet-ultra")]
    assert manager.download_calls == ["parakeet-ultra"]  # resuming looks nothing up on the internet
