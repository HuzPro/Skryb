import threading

from skryb.core.event_bus import SimpleEventBus
from skryb.core.events import (
    DownloadCompletedEvent,
    DownloadFailedEvent,
    DownloadStateChangedEvent,
)
from skryb.settings.model_installation_cache import ModelInstallationCache
from skryb.transcription.model_info import ModelInfo
from skryb.transcription.model_manager import ModelManager


class _FakeModelManager(ModelManager):
    """In-memory ModelManager stub - counts is_installed() calls."""

    def __init__(self, installed: dict[str, bool] | None = None):
        self._installed = dict(installed or {})
        self.is_installed_call_count = 0

    def list_models(self) -> list[ModelInfo]:
        return [ModelInfo(name=name, size_mb=1, description="") for name in self._installed]

    def has_model(self, name: str) -> bool:
        return name in self._installed

    def is_installed(self, name: str) -> bool:
        self.is_installed_call_count += 1
        return self._installed.get(name, False)

    def download(self, name):
        raise NotImplementedError

    def download_handle(self, name):
        raise NotImplementedError

    def delete(self, name: str) -> None:
        self._installed.pop(name, None)

    def get_model_path(self, name: str):
        return None


class TestModelInstallationCacheFallback:
    def test_should_delegate_to_model_manager_on_first_call(self):
        manager = _FakeModelManager({"parakeet-ultra": True})
        bus = SimpleEventBus()
        cache = ModelInstallationCache(manager, bus)

        assert cache.is_installed("parakeet-ultra") is True
        assert manager.is_installed_call_count == 1

    def test_should_return_false_when_model_not_installed(self):
        manager = _FakeModelManager({"parakeet-ultra": False})
        cache = ModelInstallationCache(manager, SimpleEventBus())

        assert cache.is_installed("parakeet-ultra") is False


class TestModelInstallationCacheHit:
    def test_should_return_cached_value_without_hitting_model_manager(self):
        manager = _FakeModelManager({"parakeet-ultra": True})
        cache = ModelInstallationCache(manager, SimpleEventBus())

        cache.is_installed("parakeet-ultra")
        cache.is_installed("parakeet-ultra")
        cache.is_installed("parakeet-ultra")

        assert manager.is_installed_call_count == 1

    def test_should_populate_all_models_eagerly(self):
        manager = _FakeModelManager({"test-model": False, "parakeet-ultra": True, "nemotron-speech-streaming-en-0.6b": False})
        cache = ModelInstallationCache(manager, SimpleEventBus())

        cache.populate_all()

        assert cache.is_installed("test-model") is False
        assert cache.is_installed("parakeet-ultra") is True
        assert cache.is_installed("nemotron-speech-streaming-en-0.6b") is False
        # populate_all hit each once; reads after are cached.
        assert manager.is_installed_call_count == 3


class TestModelInstallationCacheInvalidation:
    def test_should_invalidate_entry_when_download_completes(self):
        manager = _FakeModelManager({"parakeet-ultra": False})
        bus = SimpleEventBus()
        cache = ModelInstallationCache(manager, bus)

        cache.is_installed("parakeet-ultra")  # cached as False
        manager._installed["parakeet-ultra"] = True  # simulate on-disk change
        bus.publish(DownloadCompletedEvent(job_id="parakeet-ultra"))

        assert cache.is_installed("parakeet-ultra") is True

    def test_should_invalidate_entry_when_download_fails(self):
        manager = _FakeModelManager({"parakeet-ultra": True})
        bus = SimpleEventBus()
        cache = ModelInstallationCache(manager, bus)

        cache.is_installed("parakeet-ultra")
        manager._installed["parakeet-ultra"] = False
        bus.publish(DownloadFailedEvent(job_id="parakeet-ultra", error="net"))

        assert cache.is_installed("parakeet-ultra") is False

    def test_a_model_cancelled_after_its_last_file_arrived_is_looked_up_again(self):
        manager = _FakeModelManager({"jais-asr": True})
        bus = SimpleEventBus()
        cache = ModelInstallationCache(manager, bus)

        assert cache.is_installed("jais-asr") is True
        bus.publish(DownloadStateChangedEvent(job_id="jais-asr", state="paused"))
        assert manager.is_installed_call_count == 1
        manager._installed["jais-asr"] = False
        bus.publish(DownloadStateChangedEvent(job_id="jais-asr", state="cancelled"))

        assert cache.is_installed("jais-asr") is False

    def test_should_invalidate_explicit_name(self):
        manager = _FakeModelManager({"parakeet-ultra": True})
        cache = ModelInstallationCache(manager, SimpleEventBus())

        cache.is_installed("parakeet-ultra")
        manager._installed["parakeet-ultra"] = False
        cache.invalidate("parakeet-ultra")

        assert cache.is_installed("parakeet-ultra") is False

    def test_should_clear_all_cached_entries_when_clear_is_called(self):
        manager = _FakeModelManager({"test-model": True, "parakeet-ultra": True})
        cache = ModelInstallationCache(manager, SimpleEventBus())
        cache.is_installed("test-model")
        cache.is_installed("parakeet-ultra")
        calls_before_clear = manager.is_installed_call_count

        cache.clear()
        cache.is_installed("test-model")
        cache.is_installed("parakeet-ultra")

        assert manager.is_installed_call_count == calls_before_clear + 2


class TestModelInstallationCacheThreadSafety:
    def test_should_serialize_concurrent_populate_and_reads(self):
        manager = _FakeModelManager({"a": True, "b": False, "c": True})
        cache = ModelInstallationCache(manager, SimpleEventBus())
        errors: list[BaseException] = []

        def reader():
            try:
                for _ in range(200):
                    cache.is_installed("a")
                    cache.is_installed("b")
                    cache.is_installed("c")
            except BaseException as exc:  # pragma: no cover
                errors.append(exc)

        def populator():
            try:
                for _ in range(50):
                    cache.populate_all()
            except BaseException as exc:  # pragma: no cover
                errors.append(exc)

        threads = [threading.Thread(target=reader) for _ in range(4)]
        threads.append(threading.Thread(target=populator))
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert errors == []
