import logging

from skryb.transcription.model_manager import ModelManager


_logger = logging.getLogger(__name__)


class DownloadCoordinator:
    """The settings UI's commands for downloads, by model name.

    It keeps no list of its own: a download begun in the first-run setup goes on in the settings window,
    which has another coordinator.
    """

    def __init__(self, model_manager: ModelManager) -> None:
        self._model_manager = model_manager

    def start(self, name: str) -> None:
        _logger.info("download.start: '%s'", name)
        self._model_manager.download(name)
        _logger.info("download.start: '%s' enqueued", name)

    def pause(self, name: str) -> None:
        self._model_manager.download_handle(name).pause()

    def resume(self, name: str) -> None:
        self._model_manager.download_handle(name).resume()

    def cancel(self, name: str) -> None:
        self._model_manager.download_handle(name).cancel()
