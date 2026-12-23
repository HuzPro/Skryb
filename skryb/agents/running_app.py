"""The running Skryb, reached from the command line: where its API listens, and handing it a file to transcribe.

``skryb transcribe`` never loads a model of its own, since the app may have the GPU busy: it asks the
running app to transcribe the file as a meeting, waits for that meeting, and reads it from its folder.
"""

from __future__ import annotations

import json
import logging
import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

from skryb.core.paths import local_data_dir
from skryb.meetings.query import Meeting, MeetingLibrary, QueryError, write_atomic

if TYPE_CHECKING:
    import urllib.error
    import urllib.request

_logger = logging.getLogger(__name__)

ADDRESS_FILE = "api-address.json"
_NOT_RUNNING = "Skryb isn't running. Start Skryb, then run this again."
_TIMEOUT_SECONDS = 10.0
_POLL_SECONDS = 1.0


class AppNotRunning(QueryError):
    pass


class AppRefused(QueryError):
    """The app said no; the message is its own sentence."""


def address_path() -> Path:
    return local_data_dir() / ADDRESS_FILE


class AppAddress:
    """Where this copy's API listens, left in a file for ``skryb transcribe`` to find, and removed on quit.

    The token in it is already on the settings window's command line, which every program this
    user runs can read, so the file shows them nothing they couldn't see before.
    """

    def __init__(self, path: Path) -> None:
        self._path = path

    def publish(self, port: int, token: str) -> None:
        try:
            self._write(port, token)
        except OSError:
            _logger.warning("Couldn't leave the API's address for skryb transcribe in %s", self._path, exc_info=True)

    def _write(self, port: int, token: str) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        write_atomic(self._path, json.dumps({"port": port, "token": token, "pid": os.getpid()}))

    def dispose(self) -> None:
        # A copy restarting in this one's place may have written its own already.
        if _read_address(self._path).get("pid") == os.getpid():
            self._path.unlink(missing_ok=True)


class RunningApp:
    def __init__(self, port: int, token: str, timeout: float = _TIMEOUT_SECONDS) -> None:
        import urllib.request

        self._url = f"http://127.0.0.1:{port}"
        self._token = token
        self._timeout = timeout
        # Loopback only: a proxy set for the internet must never see this.
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    @classmethod
    def find(cls, path: Path | None = None) -> "RunningApp":
        """The copy that wrote the address file, once it has answered; a file left by a crash finds nothing."""
        address = _read_address(path or address_path())
        port, token = address.get("port"), address.get("token")
        if not isinstance(port, int) or not isinstance(token, str):
            raise AppNotRunning(_NOT_RUNNING)
        app = cls(port, token)
        app.call("GET", "/api/app")
        return app

    def state(self) -> str:
        """What the app is doing: loading, idle, recording, transcribing or error."""
        info = self.call("GET", "/api/app")
        return str(info.get("state")) if isinstance(info, dict) else "error"

    def call(self, method: str, path: str, body: object = None) -> object:
        import urllib.error
        import urllib.request

        request = urllib.request.Request(
            self._url + path,
            data=None if body is None else json.dumps(body).encode("utf-8"),
            method=method,
            headers={"Authorization": f"Bearer {self._token}", "Content-Type": "application/json"},
        )
        try:
            return self._exchange(request)
        except urllib.error.HTTPError as refusal:
            raise _refused(refusal) from None
        except (urllib.error.URLError, OSError, ValueError) as exc:  # no answer, or not the app answering
            raise AppNotRunning(_NOT_RUNNING) from exc

    def _exchange(self, request: urllib.request.Request) -> object:
        with self._opener.open(request, timeout=self._timeout) as response:
            raw = response.read()
        return json.loads(raw) if raw else None


def transcribe(
    app: RunningApp,
    library: MeetingLibrary,
    file: Path,
    language: str,
    *,
    report: Callable[[str], None],
    sleep: Callable[[float], None] = time.sleep,
) -> Meeting:
    """Have the app transcribe *file* as a meeting of its own, wait for it to finish, and return that meeting."""
    before = {meeting.title for meeting in library.meetings()}
    app.call("POST", "/api/meetings/files", {"path": str(file), "language": language})
    folder = _wait_for_the_meeting(app, report, sleep)
    meetings = library.meetings()
    found = next((m for m in meetings if m.title == folder), None) or next(
        (m for m in meetings if m.title not in before), None,
    )
    if found is None:
        raise QueryError("Skryb finished the file, but its meeting isn't in the meetings folder any more.")
    return found


def _wait_for_the_meeting(app: RunningApp, report: Callable[[str], None], sleep: Callable[[float], None]) -> str | None:
    """The folder name of the meeting in progress, once it is no longer in progress."""
    seen: str | None = None
    shown = ""
    while True:
        answer = app.call("GET", "/api/meetings/live")
        live = answer.get("meeting") if isinstance(answer, dict) else None
        if not isinstance(live, dict) or (seen is not None and live.get("id") != seen):
            return seen
        seen = str(live.get("id"))
        progress = live.get("progress")
        status = str(live.get("status") or "Working")
        if isinstance(progress, int | float):
            status += f" {round(progress * 100)}%"
        if live.get("warning"):
            status += f" ({live['warning']})"
        if status != shown:
            report(status)
            shown = status
        sleep(_POLL_SECONDS)


def _refused(refusal: urllib.error.HTTPError) -> QueryError:
    with refusal:
        raw = refusal.read()
    if refusal.code == 401:
        return AppNotRunning(_NOT_RUNNING)
    try:
        said = json.loads(raw).get("error")
    except (ValueError, AttributeError):
        said = None
    return AppRefused(said if isinstance(said, str) and said else f"Skryb refused it (HTTP {refusal.code}).")


def _read_address(path: Path) -> dict[str, object]:
    try:
        raw: object = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return raw if isinstance(raw, dict) else {}
