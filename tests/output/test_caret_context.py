import pytest

from skryb.output.caret_context import (
    NO_CONTEXT,
    CaretContext,
    fit_to_context,
)


class TestUnknownContext:
    @pytest.mark.parametrize("text", ["Hello there. ", "hello", "", "  spaced  "])
    def test_should_return_the_transcript_unchanged(self, text: str) -> None:
        assert fit_to_context(text, NO_CONTEXT) == text


class TestCapitalisationFromWhatPrecedes:
    def test_should_lowercase_a_sentence_initial_capital_mid_sentence(self) -> None:
        context = CaretContext("Hello, I'm ", "here for water", ". ")

        result = fit_to_context("Near harry potter. ", context)

        assert result == "near harry potter"

    def test_should_capitalise_after_a_sentence_ending(self) -> None:
        context = CaretContext("Some text. ", "", "")

        result = fit_to_context("hello there. ", context)

        assert result == "Hello there. "

    def test_should_capitalise_after_a_newline(self) -> None:
        context = CaretContext("Note:\n", "", "")

        result = fit_to_context("hello", context)

        assert result == "Hello"

    def test_should_keep_the_pronoun_i_capitalised(self) -> None:
        context = CaretContext("Hello, I'm ", "here for water", ". ")

        result = fit_to_context("I'm near harry potter.", context)

        assert result == "I'm near harry potter"

    def test_should_keep_an_acronym_capitalised(self) -> None:
        context = CaretContext("NASA said ", "", "")

        result = fit_to_context("NASA rocks.", context)

        assert result == "NASA rocks."

    def test_should_lowercase_after_a_comma(self) -> None:
        context = CaretContext("Hello, ", "", "")

        result = fit_to_context("Then we left.", context)

        assert result == "then we left."

    def test_should_lowercase_after_a_closing_bracket(self) -> None:
        context = CaretContext("(as agreed) ", "", "")

        result = fit_to_context("We left.", context)

        assert result == "we left."

    def test_should_lowercase_only_the_first_word(self) -> None:
        context = CaretContext("Hello, I'm ", "here for water", ". ")

        result = fit_to_context("Near Harry Potter.", context)

        assert result == "near Harry Potter"


class TestEdgeWhitespace:
    def test_should_restore_the_leading_space_of_the_selection(self) -> None:
        context = CaretContext("Hello, I'm", " here for water", ". ")

        result = fit_to_context("Near harry potter.", context)

        assert result == " near harry potter"

    def test_should_prefix_a_space_when_the_caret_touches_the_previous_word(
        self,
    ) -> None:
        context = CaretContext("one", "", "")

        result = fit_to_context("Two.", context)

        assert result == " two."

    def test_should_append_a_space_when_the_caret_touches_the_next_word(self) -> None:
        context = CaretContext("Hello, I'm ", "here", "water. ")

        result = fit_to_context("Near.", context)

        assert result == "near "

    def test_should_not_append_a_space_when_the_next_word_is_already_spaced(
        self,
    ) -> None:
        context = CaretContext("Hello, I'm ", "here", " water. ")

        result = fit_to_context("Near.", context)

        assert result == "near"


class TestTerminalPunctuationFromWhatFollows:
    def test_should_drop_punctuation_when_punctuation_follows(self) -> None:
        context = CaretContext("Hello, I'm ", "here for water", ". ")

        result = fit_to_context("Near harry potter. ", context)

        assert result == "near harry potter"

    def test_a_capital_after_a_replaced_word_is_not_taken_as_a_new_sentence(self) -> None:
        context = CaretContext("one ", "two", " Three.")

        result = fit_to_context("Two.", context)

        assert result == "two"


class TestInvisibleCharacters:
    def test_should_capitalise_in_an_empty_composer_paragraph(self) -> None:
        context = CaretContext("\ufeff", "", "\ufeff\n")

        result = fit_to_context("Hello there.", context)

        assert result == "Hello there."

    def test_should_capitalise_at_the_start_of_an_empty_field(self) -> None:
        context = CaretContext("", "", "\n")

        result = fit_to_context("Hello there.", context)

        assert result == "Hello there."

    def test_should_capitalise_after_an_object_replacement_on_its_own_line(
        self,
    ) -> None:
        context = CaretContext("\ufffc\n\ufffc", "", "")

        result = fit_to_context("hello there.", context)

        assert result == "Hello there."

    def test_should_keep_the_full_stop_before_an_object_replacement(self) -> None:
        context = CaretContext("", "", "\n\ufffc\nSend")

        result = fit_to_context("Hello there.", context)

        assert result == "Hello there."


class TestEndOfLine:
    @pytest.mark.parametrize(
        "before, after",
        [
            ("﻿", "\n"),
            ("", "\n"),
            ("", "\r\n"),
            ("First line.\n", "  \nSecond line."),
            ("Café. ", "\n￼\nSend"),
        ],
    )
    def test_should_keep_the_trailing_space_when_only_a_line_break_follows(
        self, before: str, after: str,
    ) -> None:
        context = CaretContext(before, "", after)

        result = fit_to_context("Okay. ", context)

        assert result == "Okay. "

    def test_should_space_the_next_dictation_even_when_the_caret_cannot_be_read(
        self,
    ) -> None:
        first = fit_to_context("Okay. ", CaretContext("﻿", "", "\n"))
        second = fit_to_context("Good luck. Take care. ", NO_CONTEXT)

        assert first + second == "Okay. Good luck. Take care. "


class TestUnreadableNeighbours:
    @pytest.mark.parametrize("text", ["Hello there.", "hello there."])
    def test_should_leave_the_case_alone_after_an_unknown_symbol(
        self, text: str,
    ) -> None:
        context = CaretContext("… ", "", "")

        assert fit_to_context(text, context) == text

    def test_should_keep_the_full_stop_before_an_unknown_symbol(self) -> None:
        context = CaretContext("", "", "*")

        result = fit_to_context("Hello there.", context)

        assert result == "Hello there."


class TestEdgesOfTheText:
    @pytest.mark.parametrize(
        ("before", "selected", "after", "text", "expected"),
        [
            ("Hello there.", "", "", "How are you?", " How are you?"),
            ("Hello there.", "", "", "how are you?", " How are you?"),
            ("Hello there?", "", "", "Sure.", " Sure."),
            ("Hello there!", "", "", "sure.", " Sure."),
            ("Hello there", "", "", "How are you?", " how are you?"),
            ("Hello there,", "", "", "How are you?", " how are you?"),
            ("Buy these:", "", "", "Apples.", " apples."),
            ("Hello there. ", "", "", "how are you?", "How are you?"),
            ("Hello there.\n", "", "", "how are you?", "How are you?"),
            ('He said "hi."', "", "", "then we left.", ' Then we left.'),
            ('the word "hi"', "", "", "Is odd.", " is odd."),
            ("(see above)", "", "", "Then we left.", " then we left."),
            ("(see above.)", "", "", "then we left.", " Then we left."),
            ('He said "', "", "", "Hello.", "Hello."),
            ("Wait…", "", "", "Maybe.", " Maybe."),
        ],
        ids=[
            "after a full stop",
            "after a full stop, lowercase dictation",
            "after a question mark",
            "after an exclamation mark",
            "after a bare word",
            "after a comma",
            "after a colon",
            "after a full stop and a space",
            "after a newline",
            "after a quoted sentence",
            "after a quoted word",
            "after a closing bracket",
            "after a bracketed sentence",
            "after an opening quote",
            "after an ellipsis",
        ],
    )
    def test_should_fit_an_append_at_the_end(
        self, before: str, selected: str, after: str, text: str, expected: str,
    ) -> None:
        assert fit_to_context(text, CaretContext(before, selected, after)) == expected

    @pytest.mark.parametrize(
        ("before", "selected", "after", "text", "expected"),
        [
            ("", "", "Hello there.", "Good morning.", "Good morning. "),
            ("", "", "Hello there.", "good morning", "Good morning "),
            ("", "", "hello there.", "Well.", "Well "),
            ("", "", "\nHello there.", "Good morning.", "Good morning."),
            ("", "", " Hello there.", "good morning.", "Good morning."),
        ],
        ids=[
            "before a sentence",
            "before a sentence, unpunctuated dictation",
            "before a lowercase word",
            "before a newline",
            "before a space",
        ],
    )
    def test_should_fit_a_prepend_at_the_start(
        self, before: str, selected: str, after: str, text: str, expected: str,
    ) -> None:
        assert fit_to_context(text, CaretContext(before, selected, after)) == expected

    @pytest.mark.parametrize(
        ("before", "selected", "after", "text", "expected"),
        [
            ("Can you do this", ".", "", "?", "?"),
            ("Can you do this", ".", "", "Right?", " right?"),
            ("Can you do this", ".", "", "Is it done?", " is it done?"),
            ("Can you do this", ".", "", ", right?", ", right?"),
            ("Can you do this", " .", "", "?", "?"),
            ("Can you do this", ".", " Thanks.", "?", "?"),
            ("Can you do this", ".", " thanks", "?", "?"),
            ("One. Two", ".", " Three.", "Four.", " four."),
        ],
        ids=[
            "with a bare question mark",
            "with a short question",
            "with a longer question",
            "with a punctuation-led continuation",
            "with its leading space selected too",
            "before another sentence",
            "before a lowercase word",
            "with words before another sentence",
        ],
    )
    def test_should_fit_a_replaced_trailing_full_stop(
        self, before: str, selected: str, after: str, text: str, expected: str,
    ) -> None:
        assert fit_to_context(text, CaretContext(before, selected, after)) == expected

    @pytest.mark.parametrize(
        ("before", "selected", "after", "text", "expected"),
        [
            ("Hello there", " friend.", "", "Pal.", " pal."),
            ("", "Hello ", "there.", "Hi.", "Hi "),
            ("One. ", "Two. Three", " four.", "Five six.", "Five six"),
            ("One.", " Two.", "", "three.", " Three."),
            ("", "Hello.", "", "hi.", "Hi."),
        ],
        ids=[
            "last word with its leading space",
            "first word with its trailing space",
            "across a sentence boundary",
            "last sentence with its leading space",
            "the whole text",
        ],
    )
    def test_should_fit_a_replaced_selection(
        self, before: str, selected: str, after: str, text: str, expected: str,
    ) -> None:
        assert fit_to_context(text, CaretContext(before, selected, after)) == expected


class TestReplacementTakesTheShapeOfTheSelection:
    """Re-dictating over selected words, the way they get fixed by voice."""

    @pytest.mark.parametrize(
        ("before", "selected", "after", "text", "expected"),
        [
            (
                "I love what you did with the ", "Quin ", "Three's ASR engine. ",
                "Quentin.", "quentin ",
            ),
            (
                "So the end of the sentence can be phrased a bit ", "better worded. ", "",
                "More clearly.", "more clearly. ",
            ),
            ("I have a ", "good ", "word for this. ", "Better.", "better "),
            ("", "Hey there. ", "How are you?", "hello.", "Hello. "),
            ("", "Hi ", "Bob, how are you?", "Hello.", "Hello "),
            ("Ask ", "nasa ", "about it.", "NASA.", "NASA "),
            ("We met ", "Tom", " yesterday.", "Thomas.", "thomas"),
            ("Café is ", "très ", "bien. ", "Très.", "très "),
            ("Ship it", "", "", "Today.", " today."),
            ("cheap and easy to attain", ", I guess.", " ", "In terms of ease.", " in terms of ease."),
            (
                "Here is the plan. ", "which slack channel ", "",
                "There are two channels. We use the first one.",
                "There are two channels. We use the first one. ",
            ),
        ],
        ids=[
            "a capitalised selection mid-sentence does not force an unknown word uppercase",
            "the end of a sentence, full stop and space selected too",
            "a word in the middle",
            "a whole first sentence",
            "a first word before a name",
            "an acronym the engine capitalised",
            "a capitalised selection without trailing space still lowercases an ordinary replacement",
            "accented words",
            "appending at the very end still ends the sentence",
            "a selection starting with punctuation and the word I",
            "several sentences dictated over a fragment keep their ending",
        ],
    )
    def test_fits_like_the_text_it_replaced(
        self, before: str, selected: str, after: str, text: str, expected: str,
    ) -> None:
        assert fit_to_context(text, CaretContext(before, selected, after)) == expected


class TestSelectionWithNothingReadBeforeIt:
    """Zen and some web views report the selection with nothing around it."""

    @pytest.mark.parametrize(
        ("selected", "after", "text", "expected"),
        [
            ("bought milk. ", "", "Picked up some bread.", "picked up some bread. "),
            ("bought milk.", "", "Picked up some bread.", "picked up some bread."),
            ("bought milk", "", "Picked up some bread.", "picked up some bread"),
            ("bought milk. ", "Then I went home.", "Picked up bread.", "picked up bread. "),
            ("None. ", "", "halal.", "Halal. "),
            ("Make it up. ", "", "Make it work.", "Make it work. "),
            ("I think so. ", "", "We think so.", "We think so. "),
            ("bought milk. ", "", "I bought bread.", "I bought bread. "),
            ("bought milk. ", "", "NASA called.", "NASA called. "),
            ("3 apples. ", "", "Four apples.", "Four apples. "),
            ("über cool. ", "", "Sehr gut.", "sehr gut. "),
            ("bought milk. ", "", "...", "... "),
        ],
        ids=[
            "the end of a sentence with its full stop and space",
            "the end of a sentence without the space",
            "words from the middle without a full stop",
            "the end of a sentence before the next one",
            "a capitalised sentence start keeps its capital",
            "a whole field selected",
            "the word I says nothing about the sentence",
            "the dictation's own I stays capitalised",
            "an acronym in the dictation stays capitalised",
            "a selection starting with a digit leaves the case alone",
            "a lowercase non-ASCII first letter",
            "a dictation of punctuation only",
        ],
    )
    def test_takes_the_case_of_the_selection(
        self, selected: str, after: str, text: str, expected: str,
    ) -> None:
        assert fit_to_context(text, CaretContext("", selected, after)) == expected

    def test_a_caret_at_the_start_of_the_field_still_starts_a_sentence(self) -> None:
        context = CaretContext("", "", "Then home.")

        assert fit_to_context("bought milk.", context).startswith("Bought")

    def test_a_known_sentence_ending_before_the_selection_still_wins(self) -> None:
        context = CaretContext("Here is the plan. ", "which slack channel ", "")

        assert fit_to_context("There are two.", context) == "There are two "


class TestInsertingWithoutASelection:
    @pytest.mark.parametrize(
        ("before", "after", "text", "expected"),
        [
            ("I spoke with ", "NASA today.", "The.", "the "),
            ("We use the ", "API every day.", "Public.", "public "),
            ("Done. ", "Next we eat.", "then we rest.", "Then we rest. "),
            ("Done.\n", "Next we eat.", "then we rest.", "Then we rest. "),
            ("This is ", "a test.", "Really.", "really "),
        ],
        ids=[
            "before an acronym inside a sentence",
            "before a capitalised word inside a sentence",
            "between two sentences",
            "at the start of a line before a sentence",
            "before a lowercase word",
        ],
    )
    def test_ends_a_sentence_only_at_a_sentence_boundary(
        self, before: str, after: str, text: str, expected: str,
    ) -> None:
        assert fit_to_context(text, CaretContext(before, "", after)) == expected


class TestArabicPunctuation:
    @pytest.mark.parametrize("following", ["، وبعدين نشوف.", "؛ وبعدين نشوف.", "؟"])
    def test_an_arabic_mark_that_follows_takes_the_place_of_the_full_stop(self, following: str) -> None:
        assert fit_to_context("بكرة الصبح.", CaretContext("أرسل التقرير", "", following)) == " بكرة الصبح"

    def test_a_sentence_after_an_arabic_question_mark_gets_its_space(self) -> None:
        assert fit_to_context("زين.", CaretContext("شلونك؟", "", "")) == " زين."

    def test_an_arabic_sentence_after_a_question_and_a_space_is_left_alone(self) -> None:
        assert fit_to_context("بكرة الصبح.", CaretContext("متى نرسل التقرير؟ ", "", "")) == "بكرة الصبح."


class TestMidSentenceReplacementCasing:
    @pytest.mark.parametrize(
        ("before", "selected", "after", "text", "expected"),
        [
            ("Check your ", "DMs", " later.", "Messages.", "messages"),
            ("About an ", "R ", "ago.", "Hour.", "hour "),
            ("Ask the ", "W ", "about it.", "Dev.", "dev "),
            ("Ask ", "Mikaela", " tomorrow.", "The temporary dev.", "the temporary dev"),
            ("Ask ", "Mikaela ", "tomorrow.", "GitHub.", "GitHub "),
            ("Ask ", "Mikaela ", "tomorrow.", "I'm ready.", "I'm ready "),
            ("Tell the ", "rep ", "about it.", "Account Manager.", "Account Manager "),
            ("Tell the ", "rep ", "about it.", "Senior Account Manager.", "Senior Account Manager "),
            ("Tell the ", "rep ", "about it.", "Vice President of Sales.", "Vice President of Sales "),
            ("We visited ", "place ", "last year.", "Northwind Labs.", "Northwind Labs "),
            ("Order the ", "drink ", "please.", "Café Crème.", "Café Crème "),
            ("Meet ", "someone ", "today.", "In New York.", "in New York "),
            ("Ask ", "someone ", "today.", "The Account Manager.", "the Account Manager "),
            ("We should ", "use ", "now.", "Open GitHub.", "open GitHub "),
            ("We should ", "test ", "now.", "Check API.", "check API "),
            ("We should ", "ping ", "today.", "Ask Mikaela about the build.", "ask Mikaela about the build "),
            ("Say ", "word ", "now.", "Hello, Mikaela.", "hello, Mikaela "),
        ],
    )
    def test_ordinary_replacements_lowercase_mid_sentence_while_deliberate_capitals_and_titles_stay(
        self, before: str, selected: str, after: str, text: str, expected: str,
    ) -> None:
        assert fit_to_context(text, CaretContext(before, selected, after)) == expected

    @pytest.mark.parametrize(
        ("before", "selected", "after", "text", "preserve", "expected"),
        [
            ("We use ", "cloud ", "here.", "Kestrel.", ("Kestrel",), "Kestrel "),
            ("We met ", "Tom", " yesterday.", "Quentin.", ("Quentin",), "Quentin"),
            ("Tell the ", "rep ", "tomorrow.", "Account Manager.", ("Account Manager",), "Account Manager "),
            ("We use ", "cloud ", "here.", "Kestrel's plan.", ("Kestrel",), "Kestrel's plan "),
            ("We use ", "cloud ", "here.", "Kestrels fly.", ("Kestrel",), "kestrels fly "),
            ("Cut me some ", "", "", "slack.", ("Slack",), "slack."),
            ("", "cloud ", "", "Kestrel.", ("Kestrel",), "Kestrel "),
            ("Note:\n- tent\n- stove", "", "", "Kestrel", ("Kestrel",), "\n- Kestrel"),
        ],
    )
    def test_preserved_terms_keep_their_case_mid_sentence_without_touching_lowercase_words(
        self, before: str, selected: str, after: str, text: str, preserve: tuple[str, ...], expected: str,
    ) -> None:
        assert fit_to_context(text, CaretContext(before, selected, after), preserve_case=preserve) == expected


class TestEndOfFieldSentenceReplacement:
    def test_a_full_sentence_over_an_unended_fragment_at_end_of_field_keeps_its_period(self) -> None:
        context = CaretContext("I think we should ", "fix it", "")

        first = fit_to_context("Rewrite this whole section from scratch before Friday. ", context)
        second = fit_to_context("Then run the tests. ", CaretContext(context.before + first, "", ""))

        assert first == "rewrite this whole section from scratch before Friday. "
        assert second == "Then run the tests. "

    def test_a_six_word_sentence_at_end_of_line_before_a_newline_keeps_its_period(self) -> None:
        context = CaretContext("Here is the plan. ", "which channel", "\nNext paragraph.")

        result = fit_to_context("We should check the logs today.", context)

        assert result == "We should check the logs today."

    def test_a_short_patch_over_an_unended_fragment_still_drops_its_period(self) -> None:
        context = CaretContext("I think we should ", "fix it", "")

        assert fit_to_context("Update it now.", context) == "update it now"
        assert fit_to_context("I'm not sure about that.", context) == "I'm not sure about that"

    def test_a_short_question_or_exclamation_over_an_unended_fragment_at_end_keeps_its_mark(self) -> None:
        context = CaretContext("I think we should ", "fix it", "")

        assert fit_to_context("Does that work?", context) == "does that work?"
        assert fit_to_context("Looks great!", context) == "looks great!"
        assert fit_to_context("متى نبدأ؟", CaretContext("أرسل التقرير ", "غدا", "")) == "متى نبدأ؟"

    def test_a_long_replacement_mid_line_still_drops_its_period_before_following_words(self) -> None:
        context = CaretContext("I think we should ", "fix it", " before lunch.")

        result = fit_to_context("Rewrite this whole section from scratch before Friday.", context)

        assert result == "rewrite this whole section from scratch before Friday"


class TestColonAndSlashCommandStarts:
    @pytest.mark.parametrize(
        ("before", "after", "text", "expected"),
        [
            ("What do you think of this post: ", "", "The layout feels much cleaner now.", "The layout feels much cleaner now."),
            ("What do you think of this post: ", "", "we should ship it today.", "We should ship it today."),
            ("What do you think of this post: ", "", "Does this work?", "Does this work?"),
            ("Note: ", "", "First check logs. Then restart.", "First check logs. Then restart."),
            ("Buy these: ", "", "Milk and eggs.", "milk and eggs."),
            ("At 12:", "", "Thirty in the afternoon we left.", " thirty in the afternoon we left."),
            ("Note: ", " and more.", "Check the layout and spacing.", "check the layout and spacing"),
            ("/plan ", "", "Check the auth flow.", "Check the auth flow."),
            ("/plan ", "", "check the auth flow.", "Check the auth flow."),
            ("/grill-me ", "", "Let's design the cache.", "Let's design the cache."),
            ("/deploy:check ", "", "Look at casing.", "Look at casing."),
            ("/plan", "", "Check the auth flow.", " Check the auth flow."),
            ("First line.\n/compact ", "", "Focus on the pipeline.", "Focus on the pipeline."),
            ("/plan Check ", "", "This part.", "this part."),
            ("Run /plan ", "", "Now.", "now."),
            ("/usr/bin/env ", "", "Python.", "python."),
            ("Done. ", "", "https://example.com", "https://example.com"),
            ("Done. ", "", "/plan", "/plan"),
            ("Done. ", "", "iPhone works.", "iPhone works."),
        ],
    )
    def test_colon_sentences_and_leading_slash_commands_keep_sentence_start_case(
        self, before: str, after: str, text: str, expected: str,
    ) -> None:
        assert fit_to_context(text, CaretContext(before, "", after)) == expected
