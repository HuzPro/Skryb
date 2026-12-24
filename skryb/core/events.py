import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path


@dataclass(frozen=True)
class DomainEvent:
    timestamp: float = field(default_factory=time.time)


@dataclass(frozen=True)
class RecordingStartedEvent(DomainEvent):
    pass


@dataclass(frozen=True)
class RecordingStoppingEvent(DomainEvent):
    """The stop key came; the microphone still listens a moment for the end of the last word."""


@dataclass(frozen=True)
class RecordingStoppedEvent(DomainEvent):
    pass


@dataclass(frozen=True)
class RecordingCappedEvent(DomainEvent):
    max_duration_seconds: float = 0.0


@dataclass(frozen=True)
class RecordingPausedEvent(DomainEvent):
    pass


@dataclass(frozen=True)
class RecordingResumedEvent(DomainEvent):
    pass


@dataclass(frozen=True)
class RecordingCancelledEvent(DomainEvent):
    """``recoverable`` when the discarded audio can still be transcribed."""

    recoverable: bool = False


@dataclass(frozen=True)
class MicrophoneMissingEvent(DomainEvent):
    """The chosen microphone is gone or won't open; recording uses the Windows default."""

    name: str = ""


@dataclass(frozen=True)
class MicrophoneLateEvent(DomainEvent):
    """The microphone opened a second ago and still hasn't sent any sound."""


@dataclass(frozen=True)
class MicrophoneStoppedEvent(DomainEvent):
    """The recording microphone sends nothing any more, not even silence."""


@dataclass(frozen=True)
class MicrophoneFailedEvent(DomainEvent):
    """A recording ended, or never began, because of the microphone; ``message`` tells the user why.

    ``settings`` is the page of Windows' settings that helps, if one does.
    """

    message: str = ""
    settings: str = ""


@dataclass(frozen=True)
class MicrophoneSilentEvent(DomainEvent):
    """The recording microphone has sent nothing but digital silence."""

    device_name: str = ""
    seconds_silent: float = 0.0


@dataclass(frozen=True)
class MicrophoneAudioResumedEvent(DomainEvent):
    pass


@dataclass(frozen=True)
class MicrophoneConnectedEvent(DomainEvent):
    """A microphone was plugged in; ``will_be_used`` if the next recording picks it."""

    name: str = ""
    will_be_used: bool = False


@dataclass(frozen=True)
class RecordingCapWarningEvent(DomainEvent):
    remaining_seconds: float = 0.0


@dataclass(frozen=True)
class TranscriptionStartedEvent(DomainEvent):
    """The engine has the audio; ``estimated_seconds`` is None without history."""

    audio_seconds: float = 0.0
    estimated_seconds: float | None = None


@dataclass(frozen=True)
class StateChangedEvent(DomainEvent):
    old_state: str = ""
    new_state: str = ""


@dataclass(frozen=True)
class TextPastedEvent(DomainEvent):
    """Ctrl+V has just gone out with a dictation. Published on the GUI thread."""


@dataclass(frozen=True)
class TranscriptionCompletedEvent(DomainEvent):
    text: str = ""
    transcription_seconds: float = 0.0


@dataclass(frozen=True)
class TranscriptionFailedEvent(DomainEvent):
    """``recoverable`` when the recording can be transcribed again."""

    error: str = ""
    recoverable: bool = False


@dataclass(frozen=True)
class OftenUnsureEvent(DomainEvent):
    """The model was unsure of 2 of the last 10 dictations, as it is of a language it doesn't know, and there is no other to ask."""


@dataclass(frozen=True)
class DictationBroughtBackEvent(DomainEvent):
    """Skryb closed before a dictation had its text. As much of the sound as it saved is in history now, as *recording*."""

    recording: Path = Path()
    audio_seconds: float = 0.0


@dataclass(frozen=True)
class TranscriptionEmptyEvent(DomainEvent):
    """A recording ended without any words in it.

    ``silent`` when it was too quiet to try, ``recoverable`` when it is kept,
    to be played or tried again.
    """

    audio_seconds: float = 0.0
    transcription_seconds: float = 0.0
    silent: bool = False
    recoverable: bool = False


@dataclass(frozen=True)
class ErrorOccurredEvent(DomainEvent):
    error: str = ""


@dataclass(frozen=True)
class DownloadProgressEvent(DomainEvent):
    job_id: str = ""
    bytes_done: int = 0
    bytes_total: int = 0
    speed_bps: float = 0.0
    eta_seconds: float | None = None
    silent: bool = False  # the server has sent nothing for about fifteen seconds


@dataclass(frozen=True)
class DownloadStateChangedEvent(DomainEvent):
    job_id: str = ""
    state: str = ""


@dataclass(frozen=True)
class DownloadCompletedEvent(DomainEvent):
    job_id: str = ""


@dataclass(frozen=True)
class DownloadFailedEvent(DomainEvent):
    job_id: str = ""
    error: str = ""


# Without a name, these three are about the model in use.
@dataclass(frozen=True)
class EngineLoadStartedEvent(DomainEvent):
    model_name: str = ""


@dataclass(frozen=True)
class EngineLoadCompletedEvent(DomainEvent):
    model_name: str = ""  # empty for the model already in use, which is back after a rest it couldn't end at first


@dataclass(frozen=True)
class EngineLoadFailedEvent(DomainEvent):
    model_name: str = ""  # empty for the model already in use, which couldn't come back from its rest
    error: str = ""


@dataclass(frozen=True)
class ModelDeletionStartedEvent(DomainEvent):
    """Published before a model's files are removed: Windows deletes none that is open."""
    name: str = ""


@dataclass(frozen=True)
class ModelDeletedEvent(DomainEvent):
    """Published after a model's files are removed and its cache cleared.

    The settings UI subscribes to this so the affected row's button
    flips from "Delete" back to "Download" without a manual refresh.
    """
    name: str = ""


@dataclass(frozen=True)
class DeliveryFailedEvent(DomainEvent):
    """Dictated text did not reach a text field; ``reason`` says why.

    ``reason`` is a :class:`skryb.output.app_aware_delivery.DeliveryFailure`
    value, and ``process`` the app in front, such as ``"notepad.exe"``, or ""
    when Windows won't say. Published on the GUI thread, once the text is on
    the clipboard or could not be put there either (``clipboard_busy``).
    """

    reason: str = ""
    text: str = ""
    process: str = ""


@dataclass(frozen=True)
class NoLastDictationEvent(DomainEvent):
    """Paste-last, copy-last, undo-last or restore-raw was asked for before anything was dictated."""


@dataclass(frozen=True)
class UndoUnavailableEvent(DomainEvent):
    """Undo-last was asked for after the cursor moved or nothing was pasted."""


@dataclass(frozen=True)
class RetryStartedEvent(DomainEvent):
    """A cancelled or failed recording is being transcribed again."""


class SessionChange(Enum):
    LOCKED = "locked"
    UNLOCKED = "unlocked"
    ASLEEP = "asleep"
    AWAKE = "awake"


@dataclass(frozen=True)
class SessionChangedEvent(DomainEvent):
    """The PC was locked, unlocked, put to sleep or woken; it can wake up locked. Published on the GUI thread."""

    change: SessionChange = SessionChange.UNLOCKED
