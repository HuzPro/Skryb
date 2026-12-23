import threading
from unittest.mock import MagicMock

import pytest

from tests.fakes.dispatcher import DeferredActionDispatcher, InlineActionDispatcher
from skryb.core.event_bus import SimpleEventBus
from skryb.core.events import (
    EngineLoadCompletedEvent,
    EngineLoadFailedEvent,
    EngineLoadStartedEvent,
)
from skryb.core.exceptions import EngineSwapError
from skryb.settings.engine_hot_swap import (
    EngineHotSwapCoordinator,
    NullEngineHotSwap,
)
from skryb.transcription.engine_install import make_engine_installer


def _installer_for(engine):
    return make_engine_installer(
        engine, lambda use_case, loaded: use_case.set_engine(loaded),
    )


def _collect(bus: SimpleEventBus, *event_types) -> list:
    events: list = []
    for et in event_types:
        bus.subscribe(et, events.append)
    return events


class TestEngineHotSwapCoordinatorStartSwap:
    def test_should_publish_load_started_event(self):
        bus = SimpleEventBus()
        started = _collect(bus, EngineLoadStartedEvent)

        coord = EngineHotSwapCoordinator(
            use_case=MagicMock(),
            event_bus=bus,
            loader=lambda: MagicMock(),
            action_dispatcher=InlineActionDispatcher(),
        )
        coord.start_swap("nemotron-speech-streaming-en-0.6b")

        assert len(started) == 1
        assert started[0].model_name == "nemotron-speech-streaming-en-0.6b"

    def test_should_replace_engine_on_use_case_when_loader_succeeds(self):
        bus = SimpleEventBus()
        use_case = MagicMock()
        new_engine = MagicMock()

        coord = EngineHotSwapCoordinator(
            use_case=use_case,
            event_bus=bus,
            loader=lambda: _installer_for(new_engine),
            action_dispatcher=InlineActionDispatcher(),
        )
        coord.start_swap("nemotron-speech-streaming-en-0.6b")

        use_case.set_engine.assert_called_once_with(new_engine)

    def test_should_load_new_engine_before_installing_it(self):
        bus = SimpleEventBus()
        use_case = MagicMock()
        call_order: list[str] = []

        def loader():
            call_order.append("load")
            return _installer_for(MagicMock())

        use_case.set_engine.side_effect = lambda _e: call_order.append("install")

        coord = EngineHotSwapCoordinator(
            use_case=use_case,
            event_bus=bus,
            loader=loader,
            action_dispatcher=InlineActionDispatcher(),
        )
        coord.start_swap("nemotron-speech-streaming-en-0.6b")

        assert call_order == ["load", "install"]

    def test_should_not_call_dispose_current_engine_during_swap(self):
        use_case = MagicMock()

        coord = EngineHotSwapCoordinator(
            use_case=use_case,
            event_bus=SimpleEventBus(),
            loader=lambda: MagicMock(),
            action_dispatcher=InlineActionDispatcher(),
        )
        coord.start_swap("nemotron-speech-streaming-en-0.6b")

        use_case.dispose_current_engine.assert_not_called()

    def test_should_not_dispose_new_engine_on_happy_path(self):
        new_engine = MagicMock()

        coord = EngineHotSwapCoordinator(
            use_case=MagicMock(),
            event_bus=SimpleEventBus(),
            loader=lambda: _installer_for(new_engine),
            action_dispatcher=InlineActionDispatcher(),
        )
        coord.start_swap("nemotron-speech-streaming-en-0.6b")

        new_engine.dispose.assert_not_called()

    def test_should_dispose_new_engine_when_set_engine_rejects(self):
        new_engine = MagicMock()
        use_case = MagicMock()
        use_case.set_engine.side_effect = EngineSwapError(
            "Can only swap engine when idle"
        )

        coord = EngineHotSwapCoordinator(
            use_case=use_case,
            event_bus=SimpleEventBus(),
            loader=lambda: _installer_for(new_engine),
            action_dispatcher=InlineActionDispatcher(),
        )
        coord.start_swap("nemotron-speech-streaming-en-0.6b")

        new_engine.dispose.assert_called_once_with()

    def test_should_publish_failed_event_when_set_engine_rejects_non_idle_state(self):
        bus = SimpleEventBus()
        failed = _collect(bus, EngineLoadFailedEvent)
        use_case = MagicMock()
        use_case.set_engine.side_effect = EngineSwapError("Skryb is still loading a model. Try again in a moment.")

        coord = EngineHotSwapCoordinator(
            use_case=use_case,
            event_bus=bus,
            loader=lambda: _installer_for(MagicMock()),
            action_dispatcher=InlineActionDispatcher(),
        )
        coord.start_swap("nemotron-speech-streaming-en-0.6b")

        assert [event.error for event in failed] == ["Skryb is still loading a model. Try again in a moment."]

    def test_should_not_touch_use_case_engine_when_loader_fails(self):
        use_case = MagicMock()

        def broken_loader():
            raise RuntimeError("cuda oom")

        coord = EngineHotSwapCoordinator(
            use_case=use_case,
            event_bus=SimpleEventBus(),
            loader=broken_loader,
            action_dispatcher=InlineActionDispatcher(),
        )
        coord.start_swap("nemotron-speech-streaming-en-0.6b")

        use_case.dispose_current_engine.assert_not_called()
        use_case.set_engine.assert_not_called()

    def test_should_publish_failed_event_on_loader_exception(self):
        bus = SimpleEventBus()
        failed = _collect(bus, EngineLoadFailedEvent)

        def broken_loader():
            raise RuntimeError("CUDA out of memory. Tried to allocate 20.00 MiB.")

        coord = EngineHotSwapCoordinator(
            use_case=MagicMock(),
            event_bus=bus,
            loader=broken_loader,
            action_dispatcher=InlineActionDispatcher(),
        )
        coord.start_swap("nemotron-speech-streaming-en-0.6b")

        assert len(failed) == 1
        assert failed[0].model_name == "nemotron-speech-streaming-en-0.6b"
        assert failed[0].error.startswith("There isn't enough graphics memory. ")

    def test_should_raise_when_swap_already_in_progress(self):
        dispatcher = DeferredActionDispatcher()
        coord = EngineHotSwapCoordinator(
            use_case=MagicMock(),
            event_bus=SimpleEventBus(),
            loader=lambda: MagicMock(),
            action_dispatcher=dispatcher,
        )
        coord.start_swap("nemotron-speech-streaming-en-0.6b")

        with pytest.raises(EngineSwapError, match="still loading a model"):
            coord.start_swap("nemotron-speech-streaming-en-0.6b")

    def test_should_allow_new_swap_after_previous_finishes(self):
        bus = SimpleEventBus()
        completed = _collect(bus, EngineLoadCompletedEvent)
        coord = EngineHotSwapCoordinator(
            use_case=MagicMock(),
            event_bus=bus,
            loader=lambda: MagicMock(),
            action_dispatcher=InlineActionDispatcher(),
        )

        coord.start_swap("test-model")
        coord.start_swap("nemotron-speech-streaming-en-0.6b")

        assert len(completed) == 2

    def test_dictation_stays_on_the_old_model_until_the_new_one_has_loaded_and_after_one_that_could_not(self):
        live_while_loading: list[str] = []
        loads = iter([MagicMock(), RuntimeError("The model's files are damaged.")])

        def loader():
            live_while_loading.append(coord.live_model())
            loaded = next(loads)
            if isinstance(loaded, Exception):
                raise loaded
            return loaded

        coord = EngineHotSwapCoordinator(
            use_case=MagicMock(), event_bus=SimpleEventBus(), loader=loader,
            action_dispatcher=InlineActionDispatcher(), live_model="parakeet-ultra",
        )

        coord.start_swap("phonon-2.5-english")
        assert coord.live_model() == "phonon-2.5-english"
        coord.start_swap("qwen3-asr-1.7b")

        assert coord.live_model() == "phonon-2.5-english"
        assert live_while_loading == ["parakeet-ultra", "phonon-2.5-english"]

    def test_in_the_first_setup_no_model_is_in_use_yet(self):
        assert NullEngineHotSwap().live_model() == ""

    def test_null_hot_swap_reports_not_busy(self):
        null = NullEngineHotSwap()

        assert null.is_busy() is False

    def test_null_hot_swap_raises_when_start_called(self):
        null = NullEngineHotSwap()

        with pytest.raises(EngineSwapError, match="Finish setting up Skryb first"):
            null.start_swap("parakeet-ultra")

    def test_should_publish_failed_event_when_loader_exceeds_timeout(self):
        bus = SimpleEventBus()
        failed = _collect(bus, EngineLoadFailedEvent)
        let_loader_return = threading.Event()

        def hanging_loader():
            let_loader_return.wait(timeout=5.0)
            return MagicMock()

        coord = EngineHotSwapCoordinator(
            use_case=MagicMock(),
            event_bus=bus,
            loader=hanging_loader,
            action_dispatcher=InlineActionDispatcher(),
            timeout_seconds=0.05,
        )
        try:
            coord.start_swap("nemotron-speech-streaming-en-0.6b")
        finally:
            let_loader_return.set()

        assert len(failed) == 1
        assert failed[0].model_name == "nemotron-speech-streaming-en-0.6b"
        assert "stopped waiting" in failed[0].error

    def test_should_not_install_engine_when_loader_times_out(self):
        use_case = MagicMock()
        let_loader_return = threading.Event()

        def hanging_loader():
            let_loader_return.wait(timeout=5.0)
            return MagicMock()

        coord = EngineHotSwapCoordinator(
            use_case=use_case,
            event_bus=SimpleEventBus(),
            loader=hanging_loader,
            action_dispatcher=InlineActionDispatcher(),
            timeout_seconds=0.05,
        )
        try:
            coord.start_swap("nemotron-speech-streaming-en-0.6b")
        finally:
            let_loader_return.set()

        use_case.set_engine.assert_not_called()

    def test_is_busy_reflects_swap_lifecycle(self):
        dispatcher = DeferredActionDispatcher()
        coord = EngineHotSwapCoordinator(
            use_case=MagicMock(),
            event_bus=SimpleEventBus(),
            loader=lambda: MagicMock(),
            action_dispatcher=dispatcher,
        )

        assert coord.is_busy() is False
        coord.start_swap("nemotron-speech-streaming-en-0.6b")
        assert coord.is_busy() is True

        dispatcher.drain_all()
        assert coord.is_busy() is False
