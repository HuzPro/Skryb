class SkrybError(Exception):
    pass


class AudioRecorderError(SkrybError):
    pass


class MicrophoneError(AudioRecorderError):
    """A microphone that can't be used; the message is what the user is told.

    ``settings`` is the page of Windows' settings that helps, if one does.
    """

    def __init__(self, message: str, settings: str = "") -> None:
        super().__init__(message)
        self.settings = settings


class TranscriptionError(SkrybError):
    pass


class GpuEngineError(TranscriptionError, RuntimeError):
    """A native GPU engine would not start or dictate on this GPU (driver, memory, or its self-check failed).

    A RuntimeError like torch's GPU errors, so the engine loader retries on the CPU.
    """


class ModelReloadError(TranscriptionError):
    """A model that had given its graphics memory back couldn't be loaded again."""


class EngineDependencyMissingError(TranscriptionError):
    """The Python package backing an engine is not installed.

    Raised by adapter ``load_model()`` implementations when the lazy
    backend import fails. The message is for the log and for whoever runs
    a source checkout (e.g. ``"nano-parakeet not installed: pip install
    nano-parakeet"``); the window and the tray say that a part of Skryb is
    missing.
    """
    pass


class EngineWarmupError(TranscriptionError):
    """Engine warmup raised an unrecoverable error.

    Distinct from ``EngineDependencyMissingError`` so callers can tell
    "the engine cannot run at all" from "warmup hit a transient backend
    quirk". The bootstrap warmup helper only converts unrecoverable
    underlying errors (``ImportError``, ``FileNotFoundError``,
    ``OSError``) into this exception; transient ``RuntimeError``\\ s
    stay swallowed so a backend quirk on silent audio doesn't crash
    startup.
    """
    pass


class EngineSwapError(SkrybError):
    """Raised when a transcription engine hot-swap cannot be performed.

    Covers both rejected requests (swap already in progress, app not
    idle, first-run setup) and unrecoverable failures during the swap
    itself. Carries the operator-facing reason in the message.
    """
    pass


class OutputError(SkrybError):
    pass


class ConfigurationError(SkrybError):
    pass


class LicenseNotAcceptedError(SkrybError):
    """A gated model was acquired or used without a current acceptance.

    Raised by
    :meth:`~skryb.transcription.license_policy.LicensePolicy.assert_accepted`
    from every path that downloads, builds, or loads weights whose licence
    the user has not agreed to at the digest the app displays. The message
    is surfaced verbatim to the user, so it names the model and the terms.
    """
    pass


class HotkeyError(SkrybError):
    pass
