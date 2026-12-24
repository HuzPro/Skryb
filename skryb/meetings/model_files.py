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
# Said of Cohere's small model, which makes 0.67 to 0.75 of its mistakes, near the microphone and across the room.
_BETTER_IN_ARABIC = "In our tests it made a quarter fewer mistakes in Arabic meetings than Qwen3-ASR."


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
        offered: Callable[[str], str],
        diarizer: Callable[[], ModelInfo | None],
        meeting_only: Callable[[], Sequence[ModelInfo]],
        meeting_only_installed: Callable[[str], bool],
        download_meeting_only: Callable[[str], None],
        is_installed: Callable[[str], bool],
        start_download: Callable[[str], None],
    ) -> None:
        self._language = language
        self._dictation_model = dictation_model
        self._offered = offered  # by its language: what writes a meeting down here once it is downloaded, if nothing that can is there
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
        better = self._better()
        views = [
            {
                "name": info.name, "label": _label(info.name), "display_size": info.display_size,
                "description": _BETTER_IN_ARABIC if info.name == better else info.description, "installed": self.installed(info.name),
            }
            for info in self._all()
        ]
        return not self.missing(), views

    def asr_model(self, language: str, dictation: str = "", without: str = "") -> str:
        """The speech-to-text model of a meeting in *language* while dictation has the model *dictation*. All of the rule is here.

        It is there or has to be downloaded. *without* tells which one it would be if that one were deleted.
        """
        here = lambda name: name != without and self.installed(name)
        dictation = dictation or self._dictation_model()
        # That one is loaded already. Cohere's models make no more mistakes in meetings than Qwen3-ASR, and in Arabic fewer than Jais-ASR.
        shared = [dictation] if dictation in COHERE_MODELS else []
        others = (COHERE, COHERE_NANO, JAIS_ASR, QWEN3_ASR) if language == "ar" else (QWEN3_ASR, COHERE, COHERE_NANO)
        found = next(filter(here, (*shared, *others)), None)
        return found or (shared[0] if shared else self._offered(language))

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
        """What the meeting setting still needs, or else a better model for it, or else every meeting model not downloaded yet."""
        names = [name for name in self._needed(self._language()) if not self.installed(name)]
        better = self._better()
        for name in names or ([better] if better else [info.name for info in self._all() if not self.installed(info.name)]):
            if name in _MEETING_ONLY:
                self._download_meeting_only(name)
            else:
                self._start_download(name)

    def _better(self) -> str | None:
        """A Cohere model that is worth its download, because Qwen3-ASR, the worst of all in Arabic, writes the meetings for now."""
        language = self._language()
        offered = self._offered(language)
        return offered if language == "ar" and self.asr_model(language) == QWEN3_ASR and offered in COHERE_MODELS else None

    def _all(self) -> list[ModelInfo]:
        # A size is the whole download's, which on some PCs brings more than the model along.
        meeting_only = {info.name: info for info in self._meeting_only()}
        write = [self.asr_model("en"), self.asr_model(self._language()), self._better(), ROMAN_URDU.name]
        if self.installed(JAIS_ASR):
            write.append(JAIS_ASR)
        return [meeting_only.get(name) or get_model_info(name) for name in dict.fromkeys((*self._speaker_model(), *write)) if name]

    def _speaker_model(self) -> list[str]:
        diarizer = self._diarizer()
        return [] if diarizer is None else [diarizer.name]

    def _needed(self, language: str) -> tuple[str, ...]:
        everyone = (*self._speaker_model(), self.asr_model(language))
        return (*everyone, ROMAN_URDU.name) if language in URDU_LANGUAGES else everyone


def _label(name: str) -> str:
    return _DISPLAY_NAMES.get(name) or model_label(name)
