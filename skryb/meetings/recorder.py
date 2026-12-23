"""Starts and stops meeting recordings, from the tray or the window, one at a time."""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

from skryb.downloads.failure import in_words
from skryb.meetings.storage import MeetingSettings, new_meeting_folder, rename_meeting
from skryb.meetings.transcript import English, Event

if TYPE_CHECKING:
    from skryb.meetings.file_session import Decode, FileSession
    from skryb.meetings.session import MeetingCapture, Models, Session
    from skryb.meetings.thumbnail import Grab

_logger = logging.getLogger(__name__)
_FILE_BUSY = "Skryb is transcribing a file. Cancel it on the Meetings page first."
_LANGUAGES = ("en", "ur", "ar")


class MeetingError(Exception):
    """A meeting that could not start or stop; the message is a sentence to show as is."""


def _nothing(_recording: bool) -> None:
    return None


def _no_english() -> English | None:
    return None


def _ignore_started(_meeting_id: str, _folder: Path, _is_file: bool) -> None:
    return None


def _ignore_stopping(_meeting_id: str) -> None:
    return None


def _ignore_saved(_old_id: str, _final_id: str, _final_folder: Path, _is_file: bool) -> None:
    return None


class MeetingRecorder:
    def __init__(
        self,
        *,
        settings: Callable[[], MeetingSettings],
        missing_models: Callable[[str], list[str]],
        make_models: Callable[[MeetingSettings], Models],
        make_capture: Callable[[bool], MeetingCapture],
        publish: Callable[[Event], None],
        people: Path,
        on_change: Callable[[bool], None] = _nothing,
        clock: Callable[[], datetime] = datetime.now,
        check_file: Callable[[Path], None] | None = None,
        decode_file: Decode | None = None,
        grab_thumbnail: Grab | None = None,
        english: Callable[[], English | None] = _no_english,
        on_session_started: Callable[[str, Path, bool], None] = _ignore_started,
        on_session_stopping: Callable[[str], None] = _ignore_stopping,
        on_session_saved: Callable[[str, str, Path, bool], None] = _ignore_saved,
    ) -> None:
        self._english = english
        self._on_session_started = on_session_started
        self._on_session_stopping = on_session_stopping
        self._on_session_saved = on_session_saved
        self._settings = settings
        self._missing_models = missing_models
        self._make_models = make_models
        self._make_capture = make_capture
        self._publish = publish
        self._people = people
        self._on_change = on_change
        self._clock = clock
        self._turn = threading.Lock()  # one start or stop at a time
        self._handover = threading.Lock()  # a file that finishes by itself hands itself over under this
        self._check_file = check_file
        self._decode_file = decode_file
        self._grab_thumbnail = grab_thumbnail
        self._current: Session | FileSession | None = None
        self._last: Session | FileSession | None = None
        self._later_name: str | None = None  # given while the meeting still records; its folder takes it once saved

    def is_recording(self) -> bool:
        return self._current is not None

    def is_recording_meeting(self, meeting_id: str) -> bool:
        current = self._current
        return current is not None and current.folder.name == meeting_id

    def recording_started(self) -> datetime | None:
        current = self._current
        return None if current is None else current.transcript.started

    def live(self) -> dict[str, object] | None:
        """The meeting being recorded or still finishing its transcript; none once it is saved."""
        session = self._current or self._last
        if session is None or (session is self._last and session.status == "Saved"):
            return None
        return {"recording": session is self._current, **session.state(), "name": self._later_name}

    def transcribing_file(self) -> bool:
        return _is_file_session(self._current)

    def live_session(self, meeting_id: str) -> Session | FileSession | None:
        session = self._current or self._last
        return session if session is not None and session.folder.name == meeting_id else None

    def name_later(self, meeting_id: str, name: str) -> bool:
        """Keep *name* for the meeting still recording or finishing, for its folder once saved; False for any other."""
        with self._handover:
            session = self._current or self._last
            if session is None or session.folder.name != meeting_id or session.status == "Saved":
                return False
            self._later_name = name
            return True

    def let_go(self, meeting_id: str) -> None:
        """Forget a saved meeting about to be renamed or deleted; one still being recorded or transcribed is refused."""
        with self._handover:
            if self._current is not None and self._current.folder.name == meeting_id:
                raise MeetingError("This meeting is still being recorded or transcribed. Stop it first.")
            if self._last is not None and self._last.folder.name == meeting_id:
                self._last = None

    def start(self) -> None:
        with self._turn:
            if _is_file_session(self._current):
                raise MeetingError(_FILE_BUSY)
            if self._current is not None:
                return
            settings = self._settings()
            missing = self._missing_models(settings.language)
            if missing:
                raise MeetingError(f"Download the meeting models first. You still need {' and '.join(missing)}.")
            from skryb.meetings.session import Session

            started = self._clock()
            session = Session(
                new_meeting_folder(settings.folder, started), started,
                capture=self._make_capture(settings.record_microphone),
                models=self._make_models(settings),
                people=self._people,
                publish=self._publish,
                record_microphone=settings.record_microphone,
            )
            session.transcript.english = self._english()
            try:
                session.start()
            except Exception as exc:
                _logger.exception("Could not start a meeting recording")
                raise MeetingError(f"Couldn't start recording. {in_words(exc)}") from exc
            self._current = session
            _logger.info("Meeting recording started in %s", session.folder)
        self._on_session_started(session.folder.name, session.folder, False)
        self._publish({"type": "started", **session.state()})
        self._on_change(True)

    def transcribe_file(self, path: Path, language: str) -> None:
        """Transcribe a video or audio file as a meeting of its own, in English, (Roman) Urdu or Arabic."""
        if language not in _LANGUAGES:
            raise MeetingError("Pick English, Urdu or Arabic for the file.")
        with self._turn:
            if self._current is not None:
                raise MeetingError(_FILE_BUSY if _is_file_session(self._current) else
                                   "A meeting is being recorded. Stop it before transcribing a file.")
            missing = self._missing_models(language)
            if missing:
                raise MeetingError(f"Download the meeting models first. You still need {' and '.join(missing)}.")
            from skryb.meetings.file_session import FileSession
            from skryb.meetings.media_file import MediaFileError, check, decode_pieces
            from skryb.meetings.thumbnail import grab_shell_thumbnail

            check_file = self._check_file or check
            decode_file = self._decode_file or decode_pieces
            grab_thumbnail = self._grab_thumbnail or grab_shell_thumbnail
            try:
                check_file(path)
            except MediaFileError as exc:
                raise MeetingError(str(exc)) from exc
            settings = replace(self._settings(), language=language)
            started = self._clock()
            session = FileSession(
                new_meeting_folder(settings.folder, started, path.stem), started,
                source=path,
                models=self._make_models(settings),
                people=self._people,
                publish=self._publish,
                on_done=self._file_done,
                decode=decode_file,
                grab_thumbnail=grab_thumbnail,
            )
            session.transcript.english = self._english()
            try:
                session.start()
            except OSError as exc:
                raise MeetingError(f"Couldn't make a folder for this meeting. {in_words(exc)}") from exc
            self._current = session
            _logger.info("Transcribing %s into %s", path, session.folder)
        self._on_session_started(session.folder.name, session.folder, True)
        self._publish({"type": "started", **session.state()})
        session.begin()

    def _file_done(self, session: FileSession) -> None:
        """A file that finished by itself (not cancelled) stops being the meeting in progress."""
        with self._handover:
            if self._current is not session:
                return
            self._last, self._current = session, None  # in this order: never held by neither
        _logger.info("Transcribed %s into %s", session.source, session.folder)
        self._on_session_stopping(session.folder.name)
        saved = self._saved(session)
        self._publish(saved)
        self._notify_saved(session, saved, is_file=True)

    def stop(self) -> None:
        with self._turn:
            with self._handover:
                session = self._current
                if session is None:
                    return
                # In this order: held by neither, its text would be read, and finished, as a saved meeting's.
                self._last, self._current = session, None
            is_file = _is_file_session(session)
            if not is_file:
                self._on_change(False)
            session.stop()
            _logger.info("Meeting saved in %s", session.folder)
            self._on_session_stopping(session.folder.name)
            saved = self._saved(session)
        self._publish(saved)
        self._notify_saved(session, saved, is_file=is_file)

    def _notify_saved(self, session: Session | FileSession, saved: Event, *, is_file: bool) -> None:
        old_id = str(saved.get("id", session.folder.name))
        final_id = str(saved.get("saved_as") or old_id)
        final_folder = Path(str(saved["folder"])) if isinstance(saved.get("folder"), str) else session.folder
        self._on_session_saved(old_id, final_id, final_folder, is_file)

    def _saved(self, session: Session | FileSession) -> Event:
        """The ``saved`` event, once the folder has the name given while recording; ``saved_as`` is its new id."""
        with self._handover:
            name, self._later_name = self._later_name, None
        event: Event = {"type": "saved", "id": session.folder.name}
        if name is None:
            return event
        try:
            renamed = rename_meeting(session.folder, name)
        except OSError:
            _logger.exception("Could not give %s the name it got while recording", session.folder)
            return event
        with self._handover:
            if self._last is session:
                self._last = None  # it holds the old folder; the saved meeting is read from the new one
        return {**event, "saved_as": renamed.name, "folder": str(renamed)}

    def dispose(self) -> None:
        """On quit: the audio files close and the lines so far stay saved; the rest is not transcribed."""
        session = self._current or self._last
        if session is not None:
            session.close_quickly()

    def toggle(self) -> None:
        if _is_file_session(self._current):
            raise MeetingError(_FILE_BUSY)
        if self.is_recording():
            self.stop()
        else:
            self.start()


def _is_file_session(session: object) -> bool:
    if session is None:
        return False
    from skryb.meetings.file_session import FileSession

    return isinstance(session, FileSession)
