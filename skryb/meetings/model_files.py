"""The models a meeting needs on disk, and fetching the ones that are missing.

Every meeting needs speaker labels and a model that writes down what is said,
which ``MeetingModelFiles.asr_model`` picks. Urdu and Auto meetings need the
Roman Urdu model too. A PC that can't tell people apart isn't asked for the
speaker labels.
"""

from collections.abc import Callable, Sequence

from skryb.meetings.models import DIARIZER, JAIS_ASR, QWEN3_ASR, ROMAN_URDU, SMALL_DIARIZER, URDU_LANGUAGES
from skryb.transcription.engine_types import HardwareProfile
from skryb.transcription.model_info import COHERE, COHERE_MODELS, COHERE_NANO, ModelInfo, get_model_info, model_label
from skryb.transcription.native_engine_dll import native_cpu_dll

_DISPLAY_NAMES = {
    DIARIZER.name: "Speaker labels", SMALL_DIARIZER.name: "Speaker labels", QWEN3_ASR: "Qwen3-ASR speech-to-text",
    ROMAN_URDU.name: "Roman Urdu speech-to-text", JAIS_ASR: "Jais-ASR Arabic speech-to-text",
}
# Downloaded by the meetings' own model manager. The others are dictation's models, too.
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
        dictation_model: Callable[[], str],
        offered: Callable[[], str],
        diarizer: Callable[[], ModelInfo | None],
        meeting_only: Callable[[], Sequence[ModelInfo]],
        meeting_only_installed: Callable[[str], bool],
        download_meeting_only: Callable[[str], None],
        is_installed: Callable[[str], bool],
        start_download: Callable[[str], None],
    ) -> None:
        self._language = language
        self._dictation_model = dictation_model
        self._offered = offered  # what writes a meeting down here once it is downloaded, if nothing that can is there
        self._diarizer = diarizer
        self._meeting_only = meeting_only
        self._meeting_only_installed = meeting_only_installed
        self._download_meeting_only = download_meeting_only
        self._is_installed = is_installed
        self._start_download = start_download

    def installed(self, name: str) -> bool:
        return self._meeting_only_installed(name) if name in _MEETING_ONLY else self._is_installed(name)

    def overview(self) -> tuple[bool, list[dict[str, object]]]:
        """Whether a meeting can start, and what there is to know about each model."""
        views = [
            {
                "name": info.name, "label": _label(info.name), "display_size": info.display_size,
                "description": info.description, "installed": self.installed(info.name),
            }
            for info in self._all()
        ]
        return not self.missing(), views

    def asr_model(self, language: str, dictation: str = "", without: str = "") -> str:
        """The speech-to-text model of a meeting in *language* while dictation has the model *dictation*. All of the rule is here.

        It is there or has to be downloaded. *without* tells which one it would be if that one were deleted.
        """
        here = lambda name: name != without and self.installed(name)
        if language == "ar":  # what Cohere's models make of an Arabic meeting isn't known yet
            return QWEN3_ASR if here(QWEN3_ASR) and not here(JAIS_ASR) else JAIS_ASR
        dictation = dictation or self._dictation_model()
        # That one is loaded already, and Cohere's models make fewer mistakes in meetings than Qwen3-ASR.
        shared = [dictation] if dictation in COHERE_MODELS else []
        found = next(filter(here, (*shared, QWEN3_ASR, COHERE, COHERE_NANO)), None)
        return found or (shared[0] if shared else self._offered())

    def needs(self, name: str) -> bool:
        """Whether a meeting would ask for a download if the speech-to-text model *name* were deleted."""
        language = self._language()
        if not self.installed(name) or self.asr_model(language) != name:
            return False
        instead = self.asr_model(language, without=name)
        return instead == name or not self.installed(instead)

    def missing(self, language: str | None = None) -> list[str]:
        """What a meeting in *language* (the meeting setting when not given) still needs to download."""
        return [_label(name) for name in self._needed(language or self._language()) if not self.installed(name)]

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
        asr = [get_model_info(name) for name in dict.fromkeys(map(self.asr_model, ("en", self._language()))) if name != JAIS_ASR]
        return (*speakers, *asr, meeting_only[ROMAN_URDU.name], get_model_info(JAIS_ASR))

    def _speaker_model(self) -> list[str]:
        diarizer = self._diarizer()
        return [] if diarizer is None else [diarizer.name]

    def _needed(self, language: str) -> tuple[str, ...]:
        everyone = (*self._speaker_model(), self.asr_model(language))
        return (*everyone, ROMAN_URDU.name) if language in URDU_LANGUAGES else everyone


def _label(name: str) -> str:
    return _DISPLAY_NAMES.get(name) or model_label(name)
