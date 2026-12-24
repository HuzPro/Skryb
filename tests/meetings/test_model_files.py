"""Which models a meeting needs on disk, by meeting language, and what the download button fetches."""

from dataclasses import replace
from pathlib import Path

import pytest

from skryb.meetings import model_files
from skryb.meetings.model_files import MeetingModelFiles, diarizer_for
from skryb.meetings.models import DIARIZER, ROMAN_URDU, SMALL_DIARIZER
from skryb.transcription.engine_types import HardwareProfile

_ALL = ("nemotron-3-diarization", "nemotron-3-diarization-small", "qwen3-asr-1.7b", "whisper-hindi2hinglish-apex", "jais-asr")
_ONLY_A_PROCESSOR = HardwareProfile("cpu", "Intel(R) Core(TM) i5-10210U", None)
_BIG, _NANO, _QWEN, _JAIS = "cohere-transcribe-2.0", "cohere-transcribe-2.0-nano", "qwen3-asr-1.7b", "jais-asr"
_DICTATION_MODELS = (_QWEN, _JAIS, _BIG, _NANO)


@pytest.fixture(autouse=True)
def _a_processor_that_tells_people_apart(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(model_files, "native_cpu_dll", lambda engine: Path(f"{engine}_cpu_avx2.dll"))


class Rig:
    """A PC with every model but Cohere's and the *missing* ones, and with those that are *here*."""

    def __init__(
        self, language: str, *, missing: tuple[str, ...] = (), here: tuple[str, ...] = (), dictation: str = "parakeet-ultra",
        offered: str = _QWEN, offered_in_arabic: str = _NANO, hardware: HardwareProfile | None = None,
    ) -> None:
        self.language, self.dictation = language, dictation
        self.installed = {name: name in here or name in _ALL and name not in missing for name in (*_ALL, _BIG, _NANO)}
        self.meeting_only_downloads: list[str] = []
        self.dictation_downloads: list[str] = []
        self.meeting_only = [DIARIZER, ROMAN_URDU, SMALL_DIARIZER]
        self.files = MeetingModelFiles(
            language=lambda: self.language,
            dictation_model=lambda: self.dictation,
            offered=lambda language: offered_in_arabic if language == "ar" else offered,
            diarizer=lambda: diarizer_for(hardware),
            meeting_only=lambda: self.meeting_only,
            meeting_only_installed=self._meeting_only_installed,
            download_meeting_only=self.meeting_only_downloads.append,
            is_installed=self._dictation_installed,
            start_download=self.dictation_downloads.append,
        )

    def _meeting_only_installed(self, name: str) -> bool:
        assert name not in _DICTATION_MODELS, f"{name} is one of dictation's models"
        return self.installed[name]

    def _dictation_installed(self, name: str) -> bool:
        assert name in _DICTATION_MODELS, f"{name} is a meeting-only model"
        return self.installed[name]


def test_an_english_meeting_is_ready_without_the_roman_urdu_model() -> None:
    rig = Rig("en", missing=("whisper-hindi2hinglish-apex",))

    assert rig.files.missing() == []


@pytest.mark.parametrize("language", ["ur", "auto"])
def test_urdu_and_auto_meetings_need_the_roman_urdu_model_too(language: str) -> None:
    rig = Rig(language, missing=_ALL)

    assert rig.files.missing() == ["Speaker labels", "Qwen3-ASR speech-to-text", "Roman Urdu speech-to-text"]


def test_a_language_passed_in_wins_over_the_meeting_setting() -> None:
    rig = Rig("en", missing=("whisper-hindi2hinglish-apex",))

    assert rig.files.missing("ur") == ["Roman Urdu speech-to-text"]


@pytest.mark.parametrize("language", ["en", "ur", "auto"])
def test_the_models_card_lists_the_roman_urdu_model_in_every_language_and_jais_asr_only_for_who_has_it(language: str) -> None:
    rig = Rig(language, missing=("whisper-hindi2hinglish-apex", _JAIS))

    _ready, views = rig.files.overview()

    assert [view["label"] for view in views] == ["Speaker labels", "Qwen3-ASR speech-to-text", "Roman Urdu speech-to-text"]
    assert [view["installed"] for view in views] == [True, True, False]
    assert views[2]["display_size"] == "1.6 GB"
    rig.installed[_JAIS] = True
    assert rig.files.overview()[1][3]["label"] == "Jais-ASR Arabic speech-to-text"


def test_a_model_that_brings_pytorch_along_is_listed_with_the_size_of_both() -> None:
    rig = Rig("ur", missing=("whisper-hindi2hinglish-apex",))
    rig.meeting_only[1] = replace(ROMAN_URDU, size_mb=3612)

    ready, views = rig.files.overview()

    assert ready is False
    assert [view["display_size"] for view in views] == ["397 MB", "4.1 GB", "3.6 GB", "11.5 GB"]


def test_a_fresh_english_install_downloads_only_what_english_meetings_need() -> None:
    rig = Rig("en", missing=_ALL)

    rig.files.download_missing()

    assert rig.meeting_only_downloads == ["nemotron-3-diarization"]
    assert rig.dictation_downloads == ["qwen3-asr-1.7b"]


def test_a_fresh_urdu_install_downloads_all_three() -> None:
    rig = Rig("ur", missing=_ALL)

    rig.files.download_missing()

    assert rig.meeting_only_downloads == ["nemotron-3-diarization", "whisper-hindi2hinglish-apex"]
    assert rig.dictation_downloads == ["qwen3-asr-1.7b"]


def test_with_english_ready_the_download_button_fetches_the_roman_urdu_model() -> None:
    rig = Rig("en", missing=("whisper-hindi2hinglish-apex",))

    rig.files.download_missing()

    assert rig.meeting_only_downloads == ["whisper-hindi2hinglish-apex"]
    assert rig.dictation_downloads == []


def test_with_everything_installed_the_download_button_fetches_nothing() -> None:
    rig = Rig("auto")

    rig.files.download_missing()

    assert rig.meeting_only_downloads == [] and rig.dictation_downloads == []


@pytest.mark.parametrize(("dictation", "here", "written_by"), [
    (_BIG, (_QWEN, _JAIS, _BIG, _NANO), _BIG),
    (_NANO, (_QWEN, _JAIS, _BIG, _NANO), _NANO),
    (_QWEN, (_QWEN, _JAIS, _BIG, _NANO), _BIG),
    (_JAIS, (_QWEN, _JAIS, _NANO), _NANO),
    (_QWEN, (_QWEN, _JAIS), _JAIS),
    ("phonon-2.5-english", (_JAIS,), _JAIS),
    ("parakeet-ultra", (_QWEN,), _QWEN),
])
def test_an_arabic_meeting_is_written_by_a_cohere_model_else_by_jais_asr_and_by_qwen_only_where_neither_is_there(
    dictation: str, here: tuple[str, ...], written_by: str,
) -> None:
    rig = Rig("ar", missing=(_QWEN, _JAIS, "whisper-hindi2hinglish-apex"), here=here, dictation=dictation)

    assert rig.files.asr_model("ar") == written_by
    assert rig.files.missing() == [] and rig.files.overview()[0]


@pytest.mark.parametrize(("offered", "asked_for"), [
    (_NANO, "Cohere Transcribe 2.0 Nano"),
    (_JAIS, "Jais-ASR Arabic speech-to-text"),  # on an NVIDIA card
    (_QWEN, "Qwen3-ASR speech-to-text"),
])
def test_an_arabic_meeting_asks_for_the_model_that_is_offered_where_none_is_there(offered: str, asked_for: str) -> None:
    rig = Rig("ar", missing=(_QWEN, _JAIS, "whisper-hindi2hinglish-apex"), offered_in_arabic=offered)

    ready, views = rig.files.overview()

    assert not ready and rig.files.missing() == [asked_for] and asked_for in [view["label"] for view in views]
    rig.files.download_missing()
    assert rig.dictation_downloads == [offered] and rig.meeting_only_downloads == []


@pytest.mark.parametrize("dictation", [_QWEN, "parakeet-ultra"])
def test_until_a_cohere_model_is_downloaded_qwen_writes_arabic_meetings_and_the_page_offers_one_with_the_reason_and_its_size(
    dictation: str,
) -> None:
    rig = Rig("ar", missing=(_JAIS, "whisper-hindi2hinglish-apex"), dictation=dictation)

    ready, views = rig.files.overview()

    assert ready and rig.files.asr_model("ar") == _QWEN
    assert [view["label"] for view in views] == [
        "Speaker labels", "Qwen3-ASR speech-to-text", "Cohere Transcribe 2.0 Nano", "Roman Urdu speech-to-text",
    ]
    assert (views[2]["installed"], views[2]["display_size"]) == (False, "916 MB")
    assert views[2]["description"] == "In our tests it made a quarter fewer mistakes in Arabic meetings than Qwen3-ASR."
    rig.files.download_missing()
    assert rig.dictation_downloads == [_NANO] and rig.meeting_only_downloads == []
    rig.installed[_NANO] = True
    assert rig.files.asr_model("ar") == _NANO
    assert rig.files.overview()[1][2]["description"] == "Fast on any PC, in 14 languages."


@pytest.mark.parametrize(("language", "in_arabic", "here"), [("en", _NANO, ()), ("auto", _NANO, ()), ("ar", _JAIS, ()), ("ar", _NANO, (_JAIS,))])
def test_no_other_model_is_offered_in_other_languages_on_an_nvidia_card_or_beside_jais_asr(
    language: str, in_arabic: str, here: tuple[str, ...],
) -> None:
    rig = Rig(language, missing=(_JAIS,), here=here, dictation=_QWEN, offered=_NANO, offered_in_arabic=in_arabic)

    ready, views = rig.files.overview()

    assert ready and all(view["installed"] for view in views)
    rig.files.download_missing()
    assert rig.dictation_downloads == []


@pytest.mark.parametrize("language", ["en", "ur", "auto"])
def test_only_arabic_meetings_run_jais_asr(language: str) -> None:
    assert Rig(language).files.asr_model(language) == "qwen3-asr-1.7b"


@pytest.mark.parametrize(("dictation", "here", "written_by"), [
    (_BIG, (_QWEN, _BIG, _NANO), _BIG),
    (_NANO, (_QWEN, _BIG, _NANO), _NANO),
    (_QWEN, (_QWEN, _BIG, _NANO), _QWEN),
    ("phonon-2.5-english", (_QWEN, _BIG, _NANO), _QWEN),
    ("parakeet-ultra", (_BIG, _NANO), _BIG),
    ("nemotron-speech-streaming-en-0.6b", (_NANO,), _NANO),
])
@pytest.mark.parametrize("language", ["en", "ur", "auto"])
def test_a_meeting_is_written_by_dictations_model_if_it_can_be_and_else_by_one_that_is_there(
    language: str, dictation: str, here: tuple[str, ...], written_by: str,
) -> None:
    rig = Rig(language, missing=(_QWEN,), here=here, dictation=dictation)

    assert rig.files.asr_model(language) == written_by
    assert rig.files.missing() == [] and rig.files.overview()[0]


def test_a_model_picked_for_dictation_during_a_meeting_decides_and_not_the_one_in_the_settings() -> None:
    rig = Rig("en", here=(_BIG, _NANO), dictation="phonon-2.5-english")

    assert [rig.files.asr_model("en", dictation) for dictation in (_BIG, _QWEN, _NANO, "")] == [_BIG, _QWEN, _NANO, _QWEN]


@pytest.mark.parametrize(("dictation", "offered", "label"), [
    ("phonon-2.5-english", _NANO, "Cohere Transcribe 2.0 Nano"),
    ("parakeet-ultra", _QWEN, "Qwen3-ASR speech-to-text"),
    (_BIG, _NANO, "Cohere Transcribe 2.0"),  # still on its way
])
def test_where_no_model_can_write_a_meeting_one_is_offered_and_nothing_else_is_downloaded(
    dictation: str, offered: str, label: str,
) -> None:
    rig = Rig("en", missing=(_QWEN, "whisper-hindi2hinglish-apex", "jais-asr"), dictation=dictation, offered=offered)

    ready, views = rig.files.overview()

    assert not ready and rig.files.missing() == [label]
    assert [view["label"] for view in views] == ["Speaker labels", label, "Roman Urdu speech-to-text"]
    rig.files.download_missing()
    assert rig.dictation_downloads == [_BIG if dictation == _BIG else offered] and rig.meeting_only_downloads == []


@pytest.mark.parametrize(("language", "dictation", "here", "needed"), [
    ("en", _NANO, (_QWEN, _NANO), []),
    ("en", _BIG, (_QWEN, _BIG, _NANO), []),
    ("en", "phonon-2.5-english", (_QWEN,), [_QWEN]),
    ("en", "phonon-2.5-english", (_QWEN, _NANO), []),
    ("ur", "parakeet-ultra", (_NANO,), [_NANO]),
    ("ar", _NANO, (_QWEN, _NANO), []),
    ("ar", _QWEN, (_QWEN,), [_QWEN]),
    ("ar", _QWEN, (_QWEN, _JAIS), []),
    ("ar", "parakeet-ultra", (_NANO,), [_NANO]),
    ("ar", "parakeet-ultra", (_JAIS,), [_JAIS]),
    ("en", "phonon-2.5-english", (), []),
])
def test_meetings_need_a_model_when_another_would_have_to_be_downloaded_without_it(
    language: str, dictation: str, here: tuple[str, ...], needed: list[str],
) -> None:
    rig = Rig(language, missing=(_QWEN, _JAIS), here=here, dictation=dictation, offered=_NANO)

    assert [name for name in _DICTATION_MODELS if rig.files.needs(name)] == needed


@pytest.mark.parametrize("language", ["en", "ar"])
def test_downloading_the_rest_never_fetches_eleven_gigabytes_of_arabic(language: str) -> None:
    rig = Rig(language, missing=("whisper-hindi2hinglish-apex", _JAIS), here=(_NANO,))

    rig.files.download_missing()

    assert rig.meeting_only_downloads == ["whisper-hindi2hinglish-apex"] and rig.dictation_downloads == []


@pytest.mark.parametrize(("hardware", "chosen"), [
    (_ONLY_A_PROCESSOR, SMALL_DIARIZER),
    (HardwareProfile("cpu", "AMD Radeon RX 6800 XT", None, problem="Its driver crashed."), SMALL_DIARIZER),
    (HardwareProfile("cpu", "Intel(R) Core(TM) Ultra 5 125U", None, has_npu=True), DIARIZER),
    (HardwareProfile("amd_rocm", "AMD Radeon RX 9060 XT", "gfx1200"), DIARIZER),
    (HardwareProfile("nvidia_cuda", "NVIDIA GeForce RTX 3060", "sm_86"), DIARIZER),
    (None, DIARIZER),
])
def test_only_a_pc_whose_processor_does_the_work_gets_the_small_speaker_model(hardware, chosen) -> None:
    assert diarizer_for(hardware) is chosen


@pytest.mark.parametrize("language", ["en", "ur", "auto", "ar"])
def test_the_meetings_page_names_the_size_that_is_downloaded_and_downloads_that_file_alone(language: str) -> None:
    rig = Rig(language, missing=_ALL, hardware=_ONLY_A_PROCESSOR)

    ready, views = rig.files.overview()
    rig.files.download_missing()

    assert not ready
    assert (views[0]["label"], views[0]["display_size"]) == ("Speaker labels", "107 MB")
    assert "Speaker labels" in rig.files.missing()
    assert rig.meeting_only_downloads[0] == "nemotron-3-diarization-small"
    assert "nemotron-3-diarization" not in rig.meeting_only_downloads


@pytest.mark.parametrize(("language", "asked_for"), [
    ("en", ["Qwen3-ASR speech-to-text"]), ("ar", ["Cohere Transcribe 2.0 Nano"]),
    ("ur", ["Qwen3-ASR speech-to-text", "Roman Urdu speech-to-text"]),
])
def test_a_processor_too_old_to_tell_people_apart_is_never_asked_for_the_speaker_model(
    monkeypatch: pytest.MonkeyPatch, language: str, asked_for: list[str],
) -> None:
    monkeypatch.setattr(model_files, "native_cpu_dll", lambda _engine: None)
    rig = Rig(language, missing=_ALL, hardware=_ONLY_A_PROCESSOR)

    assert rig.files.missing() == asked_for
    rig.files.download_missing()
    for name in (*rig.dictation_downloads, *rig.meeting_only_downloads):
        rig.installed[name] = True
    ready, views = rig.files.overview()
    rig.files.download_missing()

    assert ready
    assert [view["label"] for view in views] == [asked_for[0], "Roman Urdu speech-to-text"]
    assert not any("diarization" in name for name in rig.meeting_only_downloads)


@pytest.mark.parametrize("hardware", [
    HardwareProfile("cpu", "Intel(R) Core(TM) Ultra 5 125U", None, has_npu=True), HardwareProfile("nvidia_cuda", "NVIDIA GeForce RTX 3060", "sm_86"), None,
])
def test_a_graphics_card_or_an_npu_tells_people_apart_whatever_the_processor(monkeypatch: pytest.MonkeyPatch, hardware) -> None:
    monkeypatch.setattr(model_files, "native_cpu_dll", lambda _engine: None)

    assert diarizer_for(hardware) is DIARIZER


def test_the_rest_of_the_models_never_include_the_speaker_model_for_other_pcs() -> None:
    rig = Rig("en", missing=("nemotron-3-diarization", "whisper-hindi2hinglish-apex"), hardware=_ONLY_A_PROCESSOR)

    rig.files.download_missing()

    assert rig.meeting_only_downloads == ["whisper-hindi2hinglish-apex"]
