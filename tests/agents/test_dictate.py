"""``skryb dictate``: starting and stopping a dictation from another program, against the app's own API server."""

import subprocess
from collections.abc import Iterator
from unittest.mock import MagicMock

import pytest

from skryb.agents import cli
from skryb.agents.running_app import AppAddress, address_path
from skryb.bootstrap import _dictation_actions
from skryb.core.event_bus import SimpleEventBus
from skryb.ui.api_server import ApiResponse, ApiServer
from skryb.ui.event_hub import EventHub
from tests.agents.conftest import REPO, Home

NOT_RUNNING = "Skryb isn't running. Start Skryb, then run this again.\n"


class StandInApp:
    def __init__(self) -> None:
        self.asked: list[str] = []
        self.state = "idle"
        self.server = ApiServer(EventHub(SimpleEventBus()), poll_seconds=0.02)
        self.server.bind([
            ("GET", "/api/app", lambda _request: ApiResponse(200, {"version": "0.31.0", "state": self.state})),
            ("POST", "/api/dictation/{action}", self._dictate),
        ])
        self.server.start()

    def _dictate(self, request: object) -> ApiResponse:
        self.asked.append(request.params["action"])
        return ApiResponse(204)


@pytest.fixture
def app(home: Home) -> Iterator[StandInApp]:
    started = StandInApp()
    AppAddress(address_path()).publish(started.server.port, started.server.token)
    yield started
    started.server.stop()


@pytest.mark.parametrize(("typed", "asked"), [
    ([], "toggle"), (["toggle"], "toggle"), (["start"], "start"), (["stop"], "stop"), (["cancel"], "cancel"),
])
def test_each_word_reaches_the_running_app(typed: list[str], asked: str, app: StandInApp, capsys) -> None:
    assert cli.run(["dictate", *typed]) == 0

    assert app.asked == [asked]
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("state", ["loading", "idle", "recording", "transcribing", "error"])
def test_status_prints_what_the_app_is_doing_and_changes_nothing(state: str, app: StandInApp, capsys) -> None:
    app.state = state

    assert cli.run(["dictate", "status"]) == 0

    assert capsys.readouterr().out == f"{state}\n"
    assert app.asked == []


def test_without_a_running_app_it_says_to_start_skryb(home: Home, capsys) -> None:
    assert cli.run(["dictate", "start"]) == 1

    assert capsys.readouterr().err == NOT_RUNNING


def test_a_word_it_does_not_know_is_refused_before_the_app_is_asked(app: StandInApp, capsys) -> None:
    with pytest.raises(SystemExit) as refused:
        cli.run(["dictate", "begin"])

    assert refused.value.code == 2
    assert "invalid choice: 'begin'" in capsys.readouterr().err
    assert app.asked == []


def test_the_skryb_command_itself_passes_it_on_without_starting_the_app(home: Home, app: StandInApp) -> None:
    done = subprocess.run(home.command("dictate"), capture_output=True, cwd=REPO, env=home.env(), timeout=60)

    assert (done.returncode, done.stdout, done.stderr) == (0, b"", b"")
    assert app.asked == ["toggle"]


@pytest.mark.parametrize("recording", [False, True])
def test_start_never_ends_a_dictation_that_is_already_going(recording: bool) -> None:
    use_case = MagicMock()
    use_case.is_recording.return_value = recording

    _dictation_actions(use_case)["start"]()

    assert use_case.on_hotkey_activated.called is not recording


def test_toggle_stop_and_cancel_do_what_the_shortcut_the_pill_and_esc_do() -> None:
    use_case = MagicMock()
    actions = _dictation_actions(use_case)

    actions["toggle"]()
    use_case.on_hotkey_activated.assert_called_once_with()
    actions["stop"]()
    use_case.on_hotkey_deactivated.assert_called_once_with()
    actions["cancel"]()
    use_case.on_cancel.assert_called_once_with()
