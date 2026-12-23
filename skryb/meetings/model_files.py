"""The models a meeting needs on disk, and fetching the ones that are missing.

Every meeting needs speaker labels and Qwen3-ASR; Urdu and Auto meetings
need the Roman Urdu model too. Arabic meetings need Jais-ASR in Qwen3-ASR's
place, unless Qwen3-ASR is downloaded and Jais-ASR isn't: then Qwen3-ASR
hears the Arabic, and no download is asked for. A PC that can't tell people
apart isn't asked for the speaker labels.
"""

from collections.abc import Callable, Sequence

from skryb.meetings.models import DIARIZER, JAIS_ASR, QWEN3_ASR, ROMAN_URDU, SMALL_DIARIZER, URDU_LANGUAGES
from skryb.transcription.engine_types import HardwareProfile
from skryb.transcription.model_info import ModelInfo, get_model_info
from skryb.transcription.native_engine_dll import native_cpu_dll

_DISPLAY_NAMES = {
    DIARIZER.name: "Speaker labels", SMALL_DIARIZER.name: "Speaker labels", QWEN3_ASR: "Qwen3-ASR speech-to-text",
    ROMAN_URDU.name: "Roman Urdu speech-to-text", JAIS_ASR: "Jais-ASR Arabic speech-to-text",
}
# Downloaded by the meetings' own model manager; Qwen3-ASR is one of dictation's models.
_MEETING_ONLY = (DIARIZER.name, SMALL_DIARIZER.name, ROMAN_URDU.name)


def diarizer_for(hardware: HardwareProfile | None) -> ModelInfo | None:
    """The speaker model's file for this PC: the full one for a graphics card or an NPU, and while that isn't known yet.
    None when all there is is a processor too old for it."""
    if hardware is None or hardware.kind != "cpu" or hardware.has_npu:
        return DIARIZER
    return SMALL_DIARIZER if native_cpu_dll("nd") is not None else None


class MeetingModelFiles:
    def __init__(
        self,
        *,
        language: Callable[[], str],
        diarizer: Callable[[], ModelInfo | None],
        meeting_only: Callable[[], Sequence[ModelInfo]],
        meeting_only_installed: Callable[[str], bool],
        download_meeting_only: Callable[[str], None],
        is_installed: Callable[[str], bool],
        start_download: Callable[[str], None],
    ) -> None:
        self._language = language
        self._diarizer = diarizer
        self._meeting_only = meeting_only
        self._meeting_only_installed = meeting_only_installed
        self._download_meeting_only = download_meeting_only
        self._is_installed = is_installed
        self._start_download = start_download

    def installed(self, name: str) -> bool:
        return self._meeting_only_installed(name) if name in _MEETING_ONLY else self._is_installed(name)

    def overview(self) -> tuple[bool, list[dict[str, object]]]:
        """Models ready flag and per-model views from a single pass of install checks."""
        models = self._all()
        status = {info.name: self.installed(info.name) for info in models}
        speakers = [name for name in status if name in (DIARIZER.name, SMALL_DIARIZER.name)]
        language = self._language()
        if language == "ar":
            needed = [*speakers, QWEN3_ASR if status[QWEN3_ASR] and not status[JAIS_ASR] else JAIS_ASR]
        elif language in URDU_LANGUAGES:
            needed = [*speakers, QWEN3_ASR, ROMAN_URDU.name]
        else:
            needed = [*speakers, QWEN3_ASR]
        ready = all(status[name] for name in needed)
        views = [
            {
                "name": info.name, "label": _DISPLAY_NAMES[info.name], "display_size": info.display_size,
                "description": info.description, "installed": status[info.name],
            }
            for info in models
        ]
        return ready, views

    def asr_model(self, language: str) -> str:
        """The speech-to-text model a meeting in *language* runs."""
        return next(name for name in self._needed(language) if name in (QWEN3_ASR, JAIS_ASR))

    def missing(self, language: str | None = None) -> list[str]:
        """What a meeting in *language* (the meeting setting when not given) still needs to download."""
        return [_DISPLAY_NAMES[name] for name in self._needed(language or self._language()) if not self.installed(name)]

    def download_missing(self) -> None:
        """What the meeting setting still needs, or else every meeting model not downloaded yet."""
        names = [name for name in self._needed(self._language()) if not self.installed(name)]
        # Jais-ASR is 11 GB of Arabic: fetched for an Arabic meeting, never as one of "the rest".
        rest = (info.name for info in self._all() if info.name != JAIS_ASR and not self.installed(info.name))
        for name in names or rest:
            if name in _MEETING_ONLY:
                self._download_meeting_only(name)
            else:
                self._start_download(name)

    def _all(self) -> tuple[ModelInfo, ...]:
        # A size is the whole download's, which on some PCs brings more than the model along.
        meeting_only = {info.name: info for info in self._meeting_only()}
        speakers = [meeting_only[name] for name in self._speaker_model()]
        return (*speakers, get_model_info(QWEN3_ASR), meeting_only[ROMAN_URDU.name], get_model_info(JAIS_ASR))

    def _speaker_model(self) -> list[str]:
        diarizer = self._diarizer()
        return [] if diarizer is None else [diarizer.name]

    def _needed(self, language: str) -> tuple[str, ...]:
        if language == "ar":
            only_qwen = self.installed(QWEN3_ASR) and not self.installed(JAIS_ASR)
            return (*self._speaker_model(), QWEN3_ASR if only_qwen else JAIS_ASR)
        everyone = (*self._speaker_model(), QWEN3_ASR)
        return (*everyone, ROMAN_URDU.name) if language in URDU_LANGUAGES else everyone
