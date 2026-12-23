import pytest

from skryb.transcription.result import TranscriptionResult


class TestTranscriptionResultCreation:
    def test_should_store_transcribed_text(self):
        result = TranscriptionResult(
            text="hello world",
            language="en",
            language_probability=0.95,
            transcription_seconds=1.5,
        )

        assert result.text == "hello world"
        assert result.language == "en"
        assert result.language_probability == 0.95
        assert result.transcription_seconds == 1.5

    def test_should_detect_empty_text(self):
        result = TranscriptionResult(
            text="",
            language="en",
            language_probability=0.0,
            transcription_seconds=0.0,
        )

        assert result.is_empty is True

    def test_should_detect_whitespace_only_as_empty(self):
        result = TranscriptionResult(
            text="   \n\t  ",
            language="en",
            language_probability=0.0,
            transcription_seconds=0.0,
        )

        assert result.is_empty is True

    def test_should_detect_non_empty_text(self):
        result = TranscriptionResult(
            text="some words",
            language="en",
            language_probability=0.9,
            transcription_seconds=2.0,
        )

        assert result.is_empty is False


class TestTranscriptionResultImmutability:
    def test_should_be_immutable(self):
        result = TranscriptionResult(
            text="hello",
            language="en",
            language_probability=0.9,
            transcription_seconds=1.0,
        )

        with pytest.raises(AttributeError):
            result.text = "changed"


def _read(text: str) -> str:
    return TranscriptionResult(text, "en", 0.0, 0.0).text


class TestLettersParakeetHasNoWordPieceFor:
    """Our own engines write "<unk>" there. Those that leave the spelling to SentencePiece write " \u2047 "."""

    @pytest.mark.parametrize("unknown", ["<unk>", " \u2047 "])
    def test_greek_words_end_in_their_sigma(self, unknown: str) -> None:
        heard = f"Ο ζαμπίτο{unknown} του Βελίδη είναι καλό{unknown}, είπε ο Μάρτο{unknown}. Τι{unknown}; Τη{unknown}".strip()

        assert _read(heard) == "Ο ζαμπίτος του Βελίδη είναι καλός, είπε ο Μάρτος. Τις; Της"

    @pytest.mark.parametrize("unknown", ["<unk>", " \u2047 "])
    @pytest.mark.parametrize("heard, read", [
        ("Ο προ{0}πολογισμός του Μα{0}ου.", "Ο προϋπολογισμός του Μαΐου."),
        ("Il-ħanut ta{0} Zorbit b{0}kollox.", "Il-ħanut ta' Zorbit b'kollox."),
    ])
    def test_the_other_letters_of_greek_and_maltese_come_back_too(self, unknown: str, heard: str, read: str) -> None:
        assert _read(heard.format(unknown)) == read

    @pytest.mark.parametrize("unknown", ["<unk>", " \u2047 "])
    @pytest.mark.parametrize("heard, read", [
        ("The Zorbit{0} is new.", "The Zorbit is new."),
        ("The Zorbit{0}{0} is new.", "The Zorbit is new."),
        ("Write to zorbit{0}example.", "Write to zorbitexample."),
        ("One {0} two", "One two"),
        ("One {0}, two", "One, two"),
        ("{0} one", "one"),
        ("{0}urbo and {0}ora", "urbo and ora"),
        ("one {0}", "one"),
        ("a {0}Zorbit{0}, he said", "a Zorbit, he said"),
        ("και {0} ζαμπίτο", "και ζαμπίτο"),
        ("{0}", ""),
    ])
    def test_anything_else_is_left_out_without_a_trace(self, unknown: str, heard: str, read: str) -> None:
        assert _read(heard.format(unknown).strip()) == read

    def test_other_text_stays_exactly_as_it_was(self) -> None:
        text = "  Two  spaces,\na line and ζαμπίτο \n"

        assert _read(text) == text
