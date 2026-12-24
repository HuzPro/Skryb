"""The Meetings window's endpoints: start and stop, a file to transcribe, the live meeting, and the saved ones.

The live meeting's lines, names and status reach the window as ``meeting``
server events. A saved meeting is read from its folder once and kept, so
corrections, names and English arriving together all land in the one copy.
A saved meeting can be played and corrected; one still being recorded or
transcribed can't, since Skryb would record its own playback.
"""

import logging
import os
import re
import threading
from collections.abc import Callable
from pathlib import Path

from skryb.agents.formats import FORMATS, render
from skryb.core.action_dispatcher import ThreadedActionDispatcher
from skryb.core.recycle_bin import move_to_recycle_bin
from skryb.downloads.failure import in_words
from skryb.meetings import journal
from skryb.meetings.model_files import MeetingModelFiles
from skryb.meetings.query import Meeting, read_meeting
from skryb.meetings.recorder import MeetingError, MeetingRecorder
from skryb.meetings.storage import MeetingSummaryCache, meeting_folder, rename_meeting
from skryb.meetings.transcript import EditRefused, English, Transcript, is_speaker_key
from skryb.ui.api_server import ApiError, ApiRequest, ApiResponse, Route, download_refusal
from skryb.ui.event_hub import EventHub
from skryb.ui.shapes import Fields

THUMBNAIL_JPG = "thumbnail.jpg"

_logger = logging.getLogger(__name__)

_NAME_CHARS = 60
_STILL_RECORDING = "This meeting is still being recorded or transcribed. Stop it first."
_BYTE_RANGE = re.compile(r"bytes=([0-9]{1,15})-([0-9]{0,15})")
_LINE_ID = re.compile(r"[0-9]{1,15}")
_NO_CONTENT = ApiResponse(204)
_ACCEPTED = ApiResponse(202)
_IN_BACKGROUND = ThreadedActionDispatcher()


def _no_english() -> English | None:
    return None


class MeetingApi:
    def __init__(
        self,
        recorder: MeetingRecorder,
        hub: EventHub,
        *,
        folder: Callable[[], Path],
        model_files: MeetingModelFiles,
        open_path: Callable[[Path], None],
        run_in_background: Callable[[Callable[[], None]], None] = _IN_BACKGROUND.dispatch,
        recycle: Callable[[Path], None] = move_to_recycle_bin,
        english: Callable[[], English | None] = _no_english,
        cache_path: Path | None = None,
    ) -> None:
        self._english = english
        self._recorder = recorder
        self._hub = hub
        self._folder = folder
        self._model_files = model_files
        self._open_path = open_path
        self._run_in_background = run_in_background
        self._recycle = recycle
        self._meetings_cache = MeetingSummaryCache(cache_path=cache_path)
        # Each saved meeting's one transcript, by its folder.
        # Kept until Skryb quits or the meeting is renamed or deleted, undo steps and all; let the least
        # recently opened go if opening hundreds of meetings in one run makes memory grow.
        self._kept: dict[str, Transcript] = {}
        self._keeping = threading.Lock()

    def routes(self) -> list[Route]:
        return [
            ("GET", "/api/meetings", self._overview),
            ("GET", "/api/meetings/live", self._live),
            ("POST", "/api/meetings/start", self._start),
            ("POST", "/api/meetings/stop", self._stop),
            ("POST", "/api/meetings/files", self._transcribe_file),
            ("POST", "/api/meetings/models/download", self._download_models),
            ("POST", "/api/meetings/folder/open", self._open_meetings_folder),
            ("GET", "/api/meetings/{id}", self._read),
            ("GET", "/api/meetings/{id}/thumbnail", self._thumbnail),
            ("GET", "/api/meetings/{id}/audio.wav", self._audio),
            ("GET", "/api/meetings/{id}/text", self._text),
            ("POST", "/api/meetings/{id}/export", self._export),
            ("POST", "/api/meetings/{id}/english", self._request_english),
            ("POST", "/api/meetings/{id}/rename", self._rename),
            ("POST", "/api/meetings/{id}/name", self._rename_meeting),
            ("DELETE", "/api/meetings/{id}", self._delete_meeting),
            ("POST", "/api/meetings/{id}/open", self._open_meeting),
            ("POST", "/api/meetings/{id}/lines/{entry_id}/text", self._edit_line),
            ("POST", "/api/meetings/{id}/lines/{entry_id}/revert", self._revert_line),
            ("DELETE", "/api/meetings/{id}/lines/{entry_id}", self._delete_line),
            ("POST", "/api/meetings/{id}/lines/{entry_id}/speaker", self._move_line),
            ("POST", "/api/meetings/{id}/lines/{entry_id}/join", self._join_line),
            ("POST", "/api/meetings/{id}/replace", self._replace),
            ("POST", "/api/meetings/{id}/speakers/merge", self._merge_speakers),
            ("POST", "/api/meetings/{id}/undo", self._undo),
        ]

    def publish(self, event: dict[str, object]) -> None:
        self._hub.publish("meeting", event)

    def recording(self) -> bool:
        return self._recorder.is_recording()

    def needs(self, model: str) -> bool:
        return self._model_files.needs(model)

    def warm_cache_in_background(self) -> None:
        """Pre-load the NVMe meetings summary cache after startup reaches IDLE."""
        threading.Thread(
            target=self._meetings_cache.warm_from_disk,
            args=(self._folder(),),
            name="meetings-index-warm",
            daemon=True,
        ).start()

    def _overview(self, _request: ApiRequest) -> ApiResponse:
        models_ready, views = self._model_files.overview()
        return ApiResponse(200, {
            "recording": self._recorder.is_recording(),
            "folder": str(self._folder()),
            "models_ready": models_ready,
            "models": [
                {**view, "download": self._hub.download_of(str(view["name"]))}
                for view in views
            ],
            "meetings": [summary.json() for summary in self._meetings_cache.list_meetings(self._folder())],
        })

    def _live(self, _request: ApiRequest) -> ApiResponse:
        return ApiResponse(200, {"meeting": self._recorder.live()})

    def _start(self, _request: ApiRequest) -> ApiResponse:
        try:
            self._recorder.start()
        except MeetingError as exc:
            raise ApiError(400, str(exc)) from exc
        return _ACCEPTED

    def _transcribe_file(self, request: ApiRequest) -> ApiResponse:
        path, language = _file_request(request.body)
        try:
            self._recorder.transcribe_file(path, language)
        except MeetingError as exc:
            raise ApiError(400, str(exc)) from exc
        return _ACCEPTED

    def _stop(self, _request: ApiRequest) -> ApiResponse:
        self._run_in_background(self._recorder.stop)
        return _ACCEPTED

    def _download_models(self, _request: ApiRequest) -> ApiResponse:
        try:
            self._model_files.download_missing()
        except Exception as exc:
            _logger.exception("The meeting models' download did not start")
            raise download_refusal("the meeting models", exc) from exc
        return _ACCEPTED

    def _open_meetings_folder(self, _request: ApiRequest) -> ApiResponse:
        folder = self._folder()
        try:
            folder.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise ApiError(400, f"Couldn't create {folder}. {in_words(exc)}") from exc
        self._open_path(folder)
        return _NO_CONTENT

    def _read(self, request: ApiRequest) -> ApiResponse:
        return ApiResponse(200, self._transcript(request).view())

    def _thumbnail(self, request: ApiRequest) -> ApiResponse:
        """The JPEG kept from the video the meeting was made from."""
        picture = self._meeting_folder(request) / THUMBNAIL_JPG
        try:
            jpeg = picture.read_bytes()
        except OSError as exc:
            raise ApiError(404, "This meeting has no thumbnail.") from exc
        return ApiResponse(200, jpeg, "image/jpeg")

    def _text(self, request: ApiRequest) -> ApiResponse:
        """The whole transcript as plain text, for the clipboard."""
        meeting = self._written(request)
        return ApiResponse(200, {"text": render(meeting, meeting.lines, "txt")})

    def _export(self, request: ApiRequest) -> ApiResponse:
        """The transcript written to the file asked for, as the kind of file its name ends in."""
        (chosen,) = _text_fields(request.body, ("path",), "Say which file to save.")
        path = Path(chosen)
        kind = path.suffix.lower().lstrip(".")
        if kind not in FORMATS:
            raise ApiError(400, "Save it as a .txt, .md, .srt or .vtt file.")
        meeting = self._written(request)
        try:
            path.write_text(render(meeting, meeting.lines, kind), encoding="utf-8")
        except OSError as exc:
            raise ApiError(400, f"Couldn't save {path.name}. {in_words(exc)}") from exc
        return _NO_CONTENT

    def _written(self, request: ApiRequest) -> Meeting:
        try:
            return read_meeting(self._meeting_folder(request))
        except (OSError, ValueError) as exc:
            raise ApiError(400, f"Couldn't read this meeting's text. {in_words(exc)}") from exc

    def _audio(self, request: ApiRequest) -> ApiResponse:
        """The whole saved meeting, every track mixed, as a WAV read as it is sent; a ``Range`` header gets
        those bytes of it, so a player can seek."""
        from skryb.meetings.playback import WAV_HEADER_BYTES, wav_bytes

        self._refuse_while_recording(request)
        paths, rate, samples = self._recording(self._meeting_folder(request))
        size = WAV_HEADER_BYTES + 2 * samples
        wanted = _byte_range(request.headers.get("range", ""), size)
        if wanted is None:
            return ApiResponse(
                200, wav_bytes(paths, rate, samples, 0, size - 1), "audio/wav", (("Accept-Ranges", "bytes"),), size,
            )
        first, last = wanted
        if first > last:
            return ApiResponse(416, b"", headers=(("Content-Range", f"bytes */{size}"),))
        return ApiResponse(
            206, wav_bytes(paths, rate, samples, first, last), "audio/wav",
            (("Accept-Ranges", "bytes"), ("Content-Range", f"bytes {first}-{last}/{size}")), last - first + 1,
        )

    def _recording(self, folder: Path) -> tuple[list[Path], int, int]:
        from skryb.meetings.media_file import MediaFileError
        from skryb.meetings.playback import recording

        try:
            return recording(folder)
        except (OSError, RuntimeError, ValueError, MediaFileError) as exc:  # soundfile's errors are RuntimeErrors
            raise ApiError(404, "Couldn't play this meeting's recording.", str(exc)) from exc

    def _rename(self, request: ApiRequest) -> ApiResponse:
        key, name = _rename_request(request.body)
        if not is_speaker_key(key):
            raise ApiError(400, "That speaker isn't in this meeting.")
        transcript = self._transcript(request)
        try:
            transcript.rename(key, name)
        except OSError as exc:
            raise ApiError(400, f"Couldn't save the new name. {in_words(exc)}") from exc
        return _NO_CONTENT

    def _request_english(self, request: ApiRequest) -> ApiResponse:
        """English for the meeting's Arabic lines that have none yet; each line comes back as an ``entry`` event."""
        english = self._english()
        if english is None:
            raise ApiError(409, "Show English under Arabic is off, or its model is still downloading.")
        return ApiResponse(200, {"lines": self._transcript(request).request_english(english)})

    def _edit_line(self, request: ApiRequest) -> ApiResponse:
        (text,) = _text_fields(request.body, ("text",), "Say what the line should say.")
        return self._change(request, lambda transcript: transcript.edit(_line_id(request), text))

    def _revert_line(self, request: ApiRequest) -> ApiResponse:
        return self._change(request, lambda transcript: transcript.revert(_line_id(request)))

    def _delete_line(self, request: ApiRequest) -> ApiResponse:
        return self._change(request, lambda transcript: transcript.delete(_line_id(request)))

    def _move_line(self, request: ApiRequest) -> ApiResponse:
        (key,) = _text_fields(request.body, ("key",), "Say who said the line.")
        if key != "new" and not is_speaker_key(key):
            raise ApiError(400, "That speaker isn't in this meeting.")
        return self._change(request, lambda transcript: transcript.move(_line_id(request), key))

    def _join_line(self, request: ApiRequest) -> ApiResponse:
        return self._change(request, lambda transcript: transcript.join(_line_id(request)))

    def _replace(self, request: ApiRequest) -> ApiResponse:
        find, replacement = _text_fields(request.body, ("find", "replace"), "Say which words to replace, and with what.")
        return self._change(request, lambda transcript: {"changed": transcript.replace(find, replacement)})

    def _merge_speakers(self, request: ApiRequest) -> ApiResponse:
        source, target = _text_fields(request.body, ("from", "into"), "Say which speaker to merge into which.")
        return self._change(request, lambda transcript: transcript.merge(source, target))

    def _undo(self, request: ApiRequest) -> ApiResponse:
        return self._change(request, lambda transcript: transcript.undo())

    def _change(self, request: ApiRequest, change: Callable[[Transcript], dict[str, object] | None]) -> ApiResponse:
        """Make *change* to a saved meeting's transcript; the answer is all of the transcript after it."""
        transcript = self._editable(request)
        try:
            extra = change(transcript)
        except LookupError as exc:
            raise ApiError(404, str(exc)) from exc
        except EditRefused as exc:
            raise ApiError(409, str(exc)) from exc
        except ValueError as exc:
            raise ApiError(400, str(exc)) from exc
        except OSError as exc:
            raise ApiError(400, f"Couldn't save that change. {in_words(exc)}") from exc
        return ApiResponse(200, {**transcript.view(), **(extra or {})})

    def _editable(self, request: ApiRequest) -> Transcript:
        """A saved meeting's transcript; a line whose words change asks for English again while Show English is on."""
        self._refuse_while_recording(request)
        transcript = self._transcript(request)
        transcript.english = self._english()
        return transcript

    def _refuse_while_recording(self, request: ApiRequest) -> None:
        """Skryb records what the speakers play, so a meeting it is still recording is neither played nor changed."""
        live = self._recorder.live_session(request.params["id"])
        if live is not None and live.status != "Saved":
            raise ApiError(409, _STILL_RECORDING)

    def _transcript(self, request: ApiRequest) -> Transcript:
        """The meeting's one transcript: the recorder's while it holds the meeting, else the one kept for it."""
        live = self._recorder.live_session(request.params["id"])
        if live is not None:
            return live.transcript
        folder = self._meeting_folder(request)
        with self._keeping:
            try:
                transcript = self._up_to_date(folder, self._kept.get(os.path.normcase(folder)))
            except (OSError, ValueError) as exc:
                raise ApiError(400, f"Couldn't read this meeting's text. {in_words(exc)}") from exc
            self._kept[os.path.normcase(folder)] = transcript
        return transcript

    def _up_to_date(self, folder: Path, kept: Transcript | None) -> Transcript:
        """*kept*, read again if its files changed under it, or the meeting read for the first time."""
        if kept is not None:
            kept.reload_if_changed()
            return kept
        meeting_id = folder.name
        transcript = Transcript.load(folder, lambda event: self.publish({**event, "id": meeting_id}))
        if journal.exists(folder):
            self._finish_cut_short(transcript)
        return transcript

    def _finish_cut_short(self, transcript: Transcript) -> None:
        """Complete the files of a meeting that a crash or a power cut ended, with how long its sound is."""
        try:
            _paths, rate, samples = self._recording(transcript.folder)
        except ApiError:  # no sound, or none that can be read
            transcript.finish()
        else:
            transcript.finish(samples / rate)
        self.publish({"type": "saved", "id": transcript.folder.name})  # the list reads it again

    def _rename_meeting(self, request: ApiRequest) -> ApiResponse:
        name = _name_request(request.body)
        if self._recorder.name_later(request.params["id"], name):
            return ApiResponse(200, {"id": request.params["id"], "later": True})
        folder = self._released_folder(request)
        try:
            renamed = rename_meeting(folder, name)
        except OSError as exc:
            raise ApiError(400, f"Couldn't rename this meeting. {in_words(exc)}") from exc
        return ApiResponse(200, {"id": renamed.name})

    def _delete_meeting(self, request: ApiRequest) -> ApiResponse:
        folder = self._released_folder(request)
        try:
            self._recycle(folder)
        except OSError as exc:
            raise ApiError(400, f"Couldn't delete this meeting. {in_words(exc)}") from exc
        return _NO_CONTENT

    def _released_folder(self, request: ApiRequest) -> Path:
        """A saved meeting's folder, once neither the recorder nor this keeps its transcript."""
        folder = self._meeting_folder(request)
        try:
            self._recorder.let_go(folder.name)
        except MeetingError as exc:
            raise ApiError(400, str(exc)) from exc
        with self._keeping:
            self._kept.pop(os.path.normcase(folder), None)
        return folder

    def _open_meeting(self, request: ApiRequest) -> ApiResponse:
        self._open_path(self._meeting_folder(request))
        return _NO_CONTENT

    def _meeting_folder(self, request: ApiRequest) -> Path:
        folder = meeting_folder(self._folder(), request.params["id"])
        if folder is None:
            raise ApiError(404, "That meeting isn't in your meetings folder any more.")
        return folder


def _file_request(body: object) -> tuple[Path, str]:
    try:
        fields = Fields(body, "body")
        path, language = Path(fields.text("path").strip()), fields.text("language")
    except ValueError as exc:
        raise ApiError(400, "Say which file to transcribe and in which language.", str(exc)) from exc
    if not path.is_absolute() or not path.is_file():
        raise ApiError(400, f"{path.name or 'That file'} isn't there any more.")
    return path, language


def _byte_range(header: str, size: int) -> tuple[int, int] | None:
    """The first and last byte a ``bytes=a-b`` or ``bytes=a-`` range asks for, the last cut to *size*; none for
    no range or a kind this doesn't serve, which gets the whole file."""
    match = _BYTE_RANGE.fullmatch(header.strip())
    if match is None:
        return None
    last = int(match[2]) if match[2] else size - 1
    return int(match[1]), min(last, size - 1)


def _line_id(request: ApiRequest) -> int:
    """The line named in the address; one that can't be a line's id is a line not in the meeting."""
    raw = request.params["entry_id"]
    return int(raw) if _LINE_ID.fullmatch(raw) else -1


def _text_fields(body: object, keys: tuple[str, ...], error: str) -> list[str]:
    try:
        fields = Fields(body, "body")
        return [fields.text(key) for key in keys]
    except ValueError as exc:
        raise ApiError(400, error, str(exc)) from exc


def _name_request(body: object) -> str:
    try:
        return Fields(body, "body").text("name")
    except ValueError as exc:
        raise ApiError(400, "Say what to call the meeting.", str(exc)) from exc


def _rename_request(body: object) -> tuple[str, str]:
    try:
        fields = Fields(body, "body")
        return fields.text("key"), fields.text("name")[:_NAME_CHARS]
    except ValueError as exc:
        raise ApiError(400, "Say which speaker to rename and the new name.", str(exc)) from exc
