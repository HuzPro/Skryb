import pytest


@pytest.fixture(autouse=True)
def _never_ask_this_computer_about_its_microphones(monkeypatch) -> None:
    monkeypatch.setattr("skryb.recording.input_devices._windows_inputs", lambda: None)
    monkeypatch.setattr("skryb.recording.microphone_trouble.is_blocked_by_windows", lambda: False)
