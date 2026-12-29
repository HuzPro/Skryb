import re
from dataclasses import replace

import pytest

from skryb.output.dictionary_config import (
    DictionaryConfig,
    DictionaryOptions,
    LiteralRule,
    RegexRule,
)
from skryb.output.caret_context import CaretContext
from skryb.people.terms import Term
from skryb.output.text_pipeline import (
    PipelineMode,
    TextPipeline,
    TokenKind,
    build_pipeline,
    tokenize,
)


def _batch(
    text: str,
    rules: tuple[LiteralRule | RegexRule, ...] = (),
    options: DictionaryOptions | None = None,
) -> str:
    return TextPipeline.for_batch(
        DictionaryConfig(options=options or DictionaryOptions(), rules=rules)
    ).process(text)


class TestTokenizer:
    def test_should_preserve_word_whitespace_and_punctuation_spans(self) -> None:
        tokens = tokenize("Hi,  café!")

        assert [(token.text, token.start, token.end, token.kind) for token in tokens] == [
            ("Hi", 0, 2, TokenKind.WORD),
            (",", 2, 3, TokenKind.PUNCTUATION),
            ("  ", 3, 5, TokenKind.WHITESPACE),
            ("café", 5, 9, TokenKind.WORD),
            ("!", 9, 10, TokenKind.PUNCTUATION),
        ]


class TestFillerRemoval:
    @pytest.mark.parametrize("filler", ["um", "uh", "uhh", "umm", "erm"])
    def test_should_remove_only_the_exact_fillers(self, filler: str) -> None:
        options = DictionaryOptions(remove_fillers=True)

        result = _batch(f"I {filler} agree", options=options)

        assert result == "I agree"

    @pytest.mark.parametrize("filler", ["ummmm", "uhhh", "ermmm"])
    def test_should_remove_elongated_fillers(self, filler: str) -> None:
        options = DictionaryOptions(remove_fillers=True)

        result = _batch(f"I {filler} agree", options=options)

        assert result == "I agree"

    def test_should_match_fillers_case_insensitively(self) -> None:
        options = DictionaryOptions(remove_fillers=True)

        assert _batch("UHH yes", options=options) == "Yes"

    def test_should_not_remove_fillers_inside_words_or_expand_the_list(self) -> None:
        options = DictionaryOptions(remove_fillers=True)

        result = _batch("a drum and an umbrella like so well actually", options=options)

        assert result == "a drum and an umbrella like so well actually"

    def test_should_leave_one_comma_when_a_filler_is_comma_wrapped(self) -> None:
        options = DictionaryOptions(remove_fillers=True)

        result = _batch("I was, um, thinking", options=options)

        assert result == "I was, thinking"

    @pytest.mark.parametrize(("spoken", "expected"), [
        ("Start the, uh, engine.", "Start the engine. "),
        ("The, um, uh, engine is warm.", "The engine is warm. "),
        ("We, um, uh engine room people, agree.", "We engine room people, agree. "),
        ("Send it to, um, Ana and, uh, Bo.", "Send it to Ana and Bo. "),
        ("I’m, uh, late because, uh, the bus broke down.", "I’m late because the bus broke down. "),
        ("The parcel that, uh, Ana sent is here.", "The parcel that Ana sent is here. "),
    ])
    def test_no_comma_stays_where_a_filler_was_after_a_word_no_clause_ends_on(self, spoken: str, expected: str) -> None:
        assert _batch(spoken, options=DictionaryOptions(remove_fillers=True)) == expected

    @pytest.mark.parametrize(("spoken", "expected"), [
        ("The shed is dry, uh, and the paint is not.", "The shed is dry, and the paint is not. "),
        ("Whatever it may be, um, we ship on Friday.", "Whatever it may be, we ship on Friday. "),
        ("Bring the ladder, um, uh, Ana.", "Bring the ladder, Ana. "),
    ])
    def test_one_comma_stays_where_a_clause_can_end_before_a_filler(self, spoken: str, expected: str) -> None:
        assert _batch(spoken, options=DictionaryOptions(remove_fillers=True)) == expected

    @pytest.mark.parametrize("spoken", ["Uh-huh, that works.", "Uh-oh, it leaks.", "Well, uh-huh.", "She said uh-uh."])
    def test_a_word_with_a_filler_and_a_hyphen_stays_whole(self, spoken: str) -> None:
        assert _batch(spoken, options=DictionaryOptions(remove_fillers=True)) == spoken + " "

    def test_two_fillers_at_the_end_both_go(self) -> None:
        assert _batch("Water the plants, uh, um", options=DictionaryOptions(remove_fillers=True)) == "Water the plants"

    def test_thousands_of_fillers_go_with_their_commas(self) -> None:
        spoken = " ".join(["Open the, uh, gate, um, please."] * 2000)
        assert _batch(spoken, options=DictionaryOptions(remove_fillers=True)).strip() == " ".join(["Open the gate, please."] * 2000)

    def test_should_drop_the_trailing_comma_of_a_leading_filler(self) -> None:
        options = DictionaryOptions(remove_fillers=True)

        result = _batch("Um, hello", options=options)

        assert result == "Hello"

    def test_should_drop_the_leading_comma_of_a_sentence_final_filler(self) -> None:
        options = DictionaryOptions(remove_fillers=True)

        result = _batch("I was, um.", options=options)

        assert result == "I was. "

    def test_should_preserve_text_when_the_module_is_off(self) -> None:
        assert _batch("I um agree") == "I um agree"

    def test_should_preserve_unrelated_existing_spacing(self) -> None:
        options = DictionaryOptions(remove_fillers=True)

        assert _batch("I  agree um now", options=options) == "I  agree now"

    @pytest.mark.parametrize(("spoken", "expected"), [
        ("Ah.", ""),
        ("Ahh, can the parcel go today?", "Can the parcel go today? "),
        ("The oven is hot. Ah, put the tray in.", "The oven is hot. Put the tray in. "),
        ("Water the, ah. Garden plants", "Water the garden plants"),
        ("Fine. Ah. The bus was late.", "Fine. The bus was late. "),
        ("Paint the fence, ah blue.", "Paint the fence, blue. "),
    ])
    def test_ah_set_off_by_a_comma_or_a_sentence_edge_is_a_filler(self, spoken: str, expected: str) -> None:
        assert _batch(spoken, options=DictionaryOptions(remove_fillers=True)) == expected

    @pytest.mark.parametrize("spoken", [
        "Tea or ah coffee, please",
        "Aha, found it",
        "Ahmed said hi",
        "Ah-ha, there it is",
        "Ask Ah Lin for the keys",
    ])
    def test_ah_inside_a_sentence_or_a_word_stays(self, spoken: str) -> None:
        assert _batch(spoken, options=DictionaryOptions(remove_fillers=True)) == spoken

    def test_a_filler_that_is_a_sentence_of_its_own_goes_with_its_full_stop(self) -> None:
        options = DictionaryOptions(remove_fillers=True)
        assert _batch("Um. Yeah. Just um continue.", options=options) == "Yeah. Just continue. "
        assert _batch("Right then. Um. Who brought cake?", options=options) == "Right then. Who brought cake? "

    @pytest.mark.parametrize(("spoken", "expected"), [
        ("Close the the gate.", "Close the gate. "),
        ("I I think so.", "I think so. "),
        ("We we, it it it it rained.", "We, it rained. "),
        ("This, this, this, this one fits.", "This one fits. "),
        ("Where Where are the scissors?", "Where are the scissors? "),
        ("In, in Lisbon, sure.", "In Lisbon, sure. "),
        ("It's, it's late.", "It's late. "),
        ("Well, I’m, I’m, I’m fine.", "Well, I’m fine. "),
        ("Bring some, some tape.", "Bring some tape. "),
        ("Not, not ten.", "Not ten. "),
        ("And then it, it rained.", "And then it rained. "),
        ("You know, like it, it never starts.", "You know, like it never starts. "),
        ("You, you can go.", "You can go. "),
    ])
    def test_a_short_word_said_twice_by_accident_is_kept_once(self, spoken: str, expected: str) -> None:
        assert _batch(spoken, options=DictionaryOptions(remove_fillers=True)) == expected

    @pytest.mark.parametrize("spoken", [
        "He had had enough.",
        "He said that that was fine.",
        "What it is is a plan.",
        "Give her her keys.",
        "Blah blah blah.",
        "Very very quiet.",
        "Born in nineteen nineteen.",
        "The plug-in in the box.",
        "Bora Bora.",
        "When you click on it, it plays.",
        "I like it, it works.",
        "Take the ladder unless you, you know, have one.",
        "He said that, that was fine.",
        "What it is, is a plan.",
        "Don't, don't touch the paint.",
    ])
    def test_doubles_that_can_be_meant_stay(self, spoken: str) -> None:
        assert _batch(spoken, options=DictionaryOptions(remove_fillers=True)) == spoken + " "

    def test_stutters_stay_with_filler_removal_off(self) -> None:
        assert _batch("the the gate") == "the the gate"

    def test_stutters_collapse_in_live_mode_too(self) -> None:
        config = DictionaryConfig(options=DictionaryOptions(remove_fillers=True))
        assert TextPipeline.for_streaming(config).process("so the the gate") == "so the gate"

    @pytest.mark.parametrize(("spoken", "expected"), [
        ("we were working on we were working on", "we were working on"),
        ("We were working on we were working on the build.", "We were working on the build. "),
        ("I don't, I don't think", "I don't think"),
        ("I don’t, I don’t think so.", "I don’t think so. "),
        ("for the, for the team", "for the team"),
        ("For the, for the team.", "For the team. "),
        ("in the, in the, in the log", "in the log"),
        ("we we were working on we were working on", "we were working on"),
        ("so I, so I checked", "so I checked"),
    ])
    def test_accidental_short_phrase_repeats_collapse_to_one(self, spoken: str, expected: str) -> None:
        assert _batch(spoken, options=DictionaryOptions(remove_fillers=True)) == expected

    @pytest.mark.parametrize("spoken", [
        "It was very, very quiet.",
        "That is really, really helpful.",
        "No, no, no.",
        "No, no, no, no.",
        "No no no no.",
        "It is extremely, extremely fast.",
        "I know, I know.",
        "My bad, my bad.",
        "It takes a lot, a lot.",
        "It is so good, so good.",
        "Testing one two, one two.",
    ])
    def test_deliberate_emphasis_and_content_repeats_never_collapse(self, spoken: str) -> None:
        assert _batch(spoken, options=DictionaryOptions(remove_fillers=True)) == spoken + " "

    def test_phrase_stutters_stay_when_filler_removal_is_off_and_collapse_in_streaming(self) -> None:
        assert _batch("for the, for the team") == "for the, for the team"
        config = DictionaryConfig(options=DictionaryOptions(remove_fillers=True))
        assert TextPipeline.for_streaming(config).process("for the, for the team") == "for the team"

    def test_thousands_of_phrase_stutters_collapse_cleanly(self) -> None:
        spoken = " ".join(["For the, for the team."] * 1000)
        result = _batch(spoken, options=DictionaryOptions(remove_fillers=True))
        assert result.count("For the team.") == 1000
        assert "for the, for the" not in result.lower()

    @pytest.mark.parametrize(("spoken", "expected"), [
        ("I want, I want to go.", "I want to go. "),
        ("The parcel went to the depot the depot on Friday.", "The parcel went to the depot on Friday. "),
        ("Grab the blue folder, the blue folder from the shelf.", "Grab the blue folder from the shelf. "),
        ("It wasn't the, the cable.", "It wasn't the cable. "),
        ("The Ünïcode café café is open.", "The Ünïcode café is open. "),
        ("Paint paint the fence.", "Paint the fence. "),
    ])
    def test_any_short_repeat_said_straight_after_itself_is_kept_once(self, spoken: str, expected: str) -> None:
        assert _batch(spoken, options=DictionaryOptions(remove_fillers=True)) == expected

    @pytest.mark.parametrize("spoken", [
        "We met in October, twenty twenty six.",
        "It costs four hundred, four hundred and ten.",
        "Order the cake, cake makes everyone happy.",
        "Always, always, always check.",
        "That's it. It was fine.",
        "That's done. That's done.",
        "If they stay, they stay.",
        "If it's there, it's there.",
        "It sank lower and lower, and then it stopped.",
        "We need a whole L L M for that.",
        "From time to time to check in.",
        "Bora Bora was lovely.",
        "Haan haan, theek hai.",
        "یہ یہ ٹھیک ہے",
        "Okay okay, fine.",
        "Something something, you know.",
    ])
    def test_repeats_that_are_meant_names_numbers_and_sentence_seams_stay(self, spoken: str) -> None:
        assert _batch(spoken, options=DictionaryOptions(remove_fillers=True)).strip() == spoken

    def test_repeat_rule_keeps_line_breaks_and_double_spaces_where_they_were(self) -> None:
        spoken = "Fix the the lamp.\nSend send it.  Then rest."
        assert _batch(spoken, options=DictionaryOptions(remove_fillers=True)).strip() == (
            "Fix the lamp.\nSend it.  Then rest."
        )

    def test_repeat_rule_leaves_thousands_of_plain_sentences_and_blanks_untouched(self) -> None:
        sentences = ["Pick up the milk on the way home.", "", "Tell Ana the build passed.", "   "] * 1000
        for sentence in sentences:
            assert _batch(sentence, options=DictionaryOptions(remove_fillers=True)).strip() == sentence.strip()

    def test_repeats_stay_with_filler_removal_off(self) -> None:
        assert _batch("I want, I want to go") == "I want, I want to go"


class TestSpokenCommands:
    @pytest.mark.parametrize(("spoken", "expected"), [
        ("comma", "hello, world"),
        ("period", "hello. World"),
        ("question mark", "hello? World"),
        ("exclamation mark", "hello! World"),
        ("colon", "hello: world"),
        ("semicolon", "hello; world"),
        ("dash", "hello- world"),
    ])
    def test_should_insert_attached_punctuation(
        self, spoken: str, expected: str,
    ) -> None:
        options = DictionaryOptions(spoken_commands=True)

        result = _batch(f"hello {spoken} world", options=options)

        assert result == expected

    @pytest.mark.parametrize(("spoken", "expected"), [
        ("new line", "first\nsecond"),
        ("new paragraph", "first\n\nSecond"),
        ("tab", "first\tsecond"),
    ])
    def test_should_trim_spaces_around_layout_commands(
        self, spoken: str, expected: str,
    ) -> None:
        options = DictionaryOptions(spoken_commands=True)

        result = _batch(f"first {spoken} second", options=options)

        assert result == expected

    def test_should_reverse_spacing_for_openers_and_attach_closers(self) -> None:
        options = DictionaryOptions(spoken_commands=True)

        result = _batch(
            "say open quote hello close quote and open paren yes close paren",
            options=options,
        )

        assert result == 'say "hello" and (yes)'

    def test_should_recognize_commands_case_insensitively(self) -> None:
        options = DictionaryOptions(spoken_commands=True)

        assert _batch("hello PERIOD next", options=options) == "hello. Next"

    def test_should_escape_a_single_command_word(self) -> None:
        options = DictionaryOptions(spoken_commands=True)

        result = _batch("say literal comma then comma", options=options)

        assert result == "say comma then,"

    def test_should_escape_an_entire_multi_word_command(self) -> None:
        options = DictionaryOptions(spoken_commands=True)

        result = _batch("literal question mark then period", options=options)

        assert result == "question mark then. "

    def test_should_keep_literal_and_the_next_word_when_no_command_follows(
        self,
    ) -> None:
        options = DictionaryOptions(spoken_commands=True)

        result = _batch("a literal interpretation", options=options)

        assert result == "a literal interpretation"

    def test_should_still_apply_later_commands_after_an_unused_literal(self) -> None:
        options = DictionaryOptions(spoken_commands=True)

        result = _batch("a literal interpretation comma really", options=options)

        assert result == "a literal interpretation, really"

    def test_should_capitalize_after_an_opener_following_a_terminal(self) -> None:
        options = DictionaryOptions(spoken_commands=True)

        result = _batch(
            "hello period open quote next close quote", options=options,
        )

        assert result == 'hello. "Next"'

    @pytest.mark.parametrize(("spoken", "expected"), [
        ("Question mark.", "? "),
        ("Stop period.", "Stop. "),
        ("Hello comma, world.", "Hello, world. "),
        ("Hello, comma world", "Hello, world"),
        ("Is it done question mark?", "Is it done? "),
        ("Hello period. New line next", "Hello.\nNext"),
        ("Stop period comma", "Stop.,"),
    ])
    def test_should_drop_the_transcript_punctuation_next_to_a_spoken_mark(
        self, spoken: str, expected: str,
    ) -> None:
        options = DictionaryOptions(spoken_commands=True)

        assert _batch(spoken, options=options) == expected

    def test_should_preserve_commands_when_the_module_is_off(self) -> None:
        assert _batch("hello comma world") == "hello comma world"


class TestTrailingSentenceSpace:
    @pytest.mark.parametrize("terminator", [".", "?", "!"])
    def test_should_append_a_space_after_a_sentence_terminator(
        self, terminator: str,
    ) -> None:
        assert _batch(f"testing 1 2 3{terminator}") == f"testing 1 2 3{terminator} "

    def test_should_separate_back_to_back_dictations(self) -> None:
        first = _batch("testing one two three.")
        second = _batch("and then I stopped.")

        assert first + second == "testing one two three. and then I stopped. "

    def test_should_not_append_a_space_without_a_terminator(self) -> None:
        assert _batch("no terminator here") == "no terminator here"

    def test_should_not_double_an_existing_trailing_space(self) -> None:
        assert _batch("already spaced. ") == "already spaced. "

    def test_should_leave_a_comma_ended_phrase_alone(self) -> None:
        assert _batch("a clause,") == "a clause,"

    def test_should_leave_empty_text_alone(self) -> None:
        assert _batch("") == ""


class TestPauseBreaks:
    @pytest.mark.parametrize(
        ("heard", "expected"),
        [
            ("Make a plan and. Do adversarial reviews.", "Make a plan and do adversarial reviews. "),
            ("Opus 5 isn't like. As smart as Fable.", "Opus 5 isn't like as smart as Fable. "),
            ("Send it to the? Team chat.", "Send it to the team chat. "),
            ("Is this your. Laptop?", "Is this your laptop? "),
        ],
    )
    def test_should_carry_the_sentence_on_through_a_mark_after_a_word_it_never_ends_on(
        self, heard: str, expected: str,
    ) -> None:
        assert _batch(heard) == expected

    def test_should_drop_the_mark_at_the_end_so_the_next_dictation_carries_on(self) -> None:
        assert _batch("Make a plan and.") == "Make a plan and "

    @pytest.mark.parametrize(
        "heard",
        [
            "I don't know what it's like. ",
            "What's it like? I'd love to know. ",
            "Do you want tea or? ",
            "And? So what. ",
            "Plan A. Then plan B. ",
            "We went home. The end. ",
        ],
    )
    def test_should_keep_a_mark_that_can_end_the_sentence(self, heard: str) -> None:
        assert _batch(heard) == heard

    @pytest.mark.parametrize(
        ("heard", "expected"),
        [
            ("Ask the. Claude team, Claude knows.", "Ask the Claude team, Claude knows. "),
            ("Use the. API key.", "Use the API key. "),
            ("Me and. I think so.", "Me and I think so. "),
        ],
    )
    def test_should_keep_the_capital_of_a_name(self, heard: str, expected: str) -> None:
        assert _batch(heard) == expected

    def test_should_keep_a_full_stop_the_speaker_said(self) -> None:
        options = DictionaryOptions(spoken_commands=True)

        assert _batch("this and period", options=options) == "this and. "

    def test_should_join_after_a_filler_is_gone(self) -> None:
        options = DictionaryOptions(remove_fillers=True)

        assert _batch("Make a plan and um. Do it.", options=options) == "Make a plan and do it. "

    @pytest.mark.parametrize(
        ("heard", "expected"),
        [
            ("I stayed home because. It was raining.", "I stayed home because it was raining. "),
            ("We shipped it although. There was one warning.", "We shipped it although there was one warning. "),
            ("Hold the merge unless. Checks pass.", "Hold the merge unless checks pass. "),
            ("Run the script while. We wait for the build.", "Run the script while we wait for the build. "),
            ("Check whether. The server is up.", "Check whether the server is up. "),
            ("Find the account whose. Token expired.", "Find the account whose token expired. "),
            ("Look into. The memory spike.", "Look into the memory spike. "),
            ("Copy it onto. The backup drive.", "Copy it onto the backup drive. "),
            ("Walk through. The release checklist.", "Walk through the release checklist. "),
            ("Choose between. Plan one and plan two.", "Choose between plan one and plan two. "),
            ("Split the load among. The workers.", "Split the load among the workers. "),
            ("It stalled during. The migration.", "It stalled during the migration. "),
            ("Ship it without. Breaking older builds.", "Ship it without breaking older builds. "),
            ("Test it against. The staging cluster.", "Test it against the staging cluster. "),
            ("Move toward. A simpler layout.", "Move toward a simpler layout. "),
            ("Point it towards. The new host.", "Point it towards the new host. "),
            ("Cap requests at ten per. Minute.", "Cap requests at ten per minute. "),
            ("Nothing changed since. Last Tuesday.", "Nothing changed since last Tuesday. "),
            ("Let me know if. You need anything.", "Let me know if you need anything. "),
            ("Look into. API latency.", "Look into API latency. "),
            ("Check whether. I have access.", "Check whether I have access. "),
        ],
    )
    def test_should_join_non_final_pause_breaks_when_followed_by_more_words(
        self, heard: str, expected: str,
    ) -> None:
        assert _batch(heard) == expected

    @pytest.mark.parametrize(
        "heard",
        [
            "Turn it off. Then unplug it. ",
            "Fix that. Then deploy. ",
            "What is it like? Tell me. ",
            "That is what it is. Move on. ",
            "I went in. It was warm. ",
            "It took a while. Then it finished. ",
            "Wait a little while. We can check later. ",
            "As if. That would ever happen. ",
            "Things changed ever since. Now it is fast. ",
            "Somewhere in between. We found a bug. ",
            "Just because. ",
            "What are you into? Tell me. ",
            "Because. I said so. ",
        ],
    )
    def test_should_not_break_legitimate_sentence_endings_on_widened_words(self, heard: str) -> None:
        assert _batch(heard) == heard


class TestTrailingOff:
    @pytest.mark.parametrize(
        ("heard", "typed"),
        [
            ("You can sort of take the. I mean, it works.", "You can sort of take the... I mean, it works. "),
            ("It was cheaper, but. Still.", "It was cheaper, but... still. "),
            ("Ask the. Thandiwe team.", "Ask the... Thandiwe team. "),
            ("The emails are just. Asking for something.", "The emails are just... Asking for something. "),
            ("Give her access, and then. We can talk.", "Give her access, and then... we can talk. "),
            ("Take the. And then. Maybe café.", "Take the... and then... maybe café. "),
        ],
    )
    def test_a_full_stop_after_a_word_that_cannot_end_a_sentence_becomes_three_dots(
        self, heard: str, typed: str,
    ) -> None:
        assert _batch(heard, options=DictionaryOptions(trailing_off=True)) == typed

    @pytest.mark.parametrize(
        "heard",
        [
            "Show me what it looks like. That's it. ",
            "Use as many as you'd like. Use them for coding. ",
            "I want you to think this through. Look at it again. ",
            "Ignore the video then. Move on. ",
            "It took a while. Then it finished. ",
            "Then. We left. ",
            "",
        ],
    )
    @pytest.mark.parametrize("trailing_off", [True, False])
    def test_real_sentence_endings_keep_their_full_stop(self, heard: str, trailing_off: bool) -> None:
        assert _batch(heard, options=DictionaryOptions(trailing_off=trailing_off)) == heard

    def test_a_dictation_that_stops_mid_sentence_gets_no_dots_so_the_next_one_carries_on(self) -> None:
        assert _batch("Make a plan and.", options=DictionaryOptions(trailing_off=True)) == "Make a plan and "

    def test_trailing_off_into_a_texting_shortcut_reads_as_one_thought(self) -> None:
        typed = _batch("We could use the. I don't know. Fix this.", _TEXTING_RULES, DictionaryOptions(trailing_off=True))

        assert typed == "We could use the... idk, fix this. "

    def test_thousands_of_trail_offs_in_one_dictation_are_all_typed(self) -> None:
        typed = _batch("Take the. I mean it. " * 3000, options=DictionaryOptions(trailing_off=True))

        assert typed.count("Take the... I mean it.") == 3000


class TestCleanupMasterSwitch:
    _ALL_ON = DictionaryOptions(remove_fillers=True, spoken_commands=True, numbers=True, trailing_off=True)
    _HEARD = "Um, take the. I mean twenty five. I don't know. Fix this new line now."

    def test_on_applies_every_switch_that_is_on(self) -> None:
        assert _batch(self._HEARD, _TEXTING_RULES, self._ALL_ON) == "Take the... I mean 25, idk, fix this\nnow. "

    def test_off_types_the_words_as_heard_and_still_applies_the_dictionary(self) -> None:
        options = replace(self._ALL_ON, cleanup=False)

        assert _batch(self._HEARD, _TEXTING_RULES, options) == (
            "Um, take the I mean twenty five. idk. Fix this new line now. "
        )

    def test_off_leaves_fillers_in_live_mode_too(self) -> None:
        pipeline = TextPipeline.for_streaming(DictionaryConfig(options=replace(self._ALL_ON, cleanup=False)))

        assert pipeline.process("um hello") == "um hello"


class TestRuleStage:
    def test_should_apply_the_longest_multi_alias_literal_match(self) -> None:
        rules = (
            LiteralRule(("git",), "Git"),
            LiteralRule(("git hub", "get hub"), "GitHub"),
        )

        result = _batch("git hub and get hub use git", rules)

        assert result == "GitHub and GitHub use Git"

    def test_should_match_case_insensitively_and_emit_verbatim(self) -> None:
        rules = (LiteralRule(("git hub",), "GitHub"),)

        assert _batch("GIT HUB", rules) == "GitHub"

    def test_should_respect_case_sensitive_literal_rules(self) -> None:
        rules = (LiteralRule(("god",), "God", case_sensitive=True),)

        assert _batch("god GOD", rules) == "God GOD"

    def test_should_allow_unbounded_literal_rules(self) -> None:
        rules = (LiteralRule(("cat",), "dog", whole_words=False),)

        assert _batch("concatenate cat", rules) == "condogenate dog"

    def test_should_glue_aliases_with_edge_spaces_to_their_neighbours(self) -> None:
        rules = (LiteralRule((" underscore ",), "_"),)

        assert _batch("hello underscore world", rules) == "hello_world"
        assert _batch("underscore world", rules) == "_world"
        assert _batch("hello underscore", rules) == "hello_"

    def test_should_glue_only_across_horizontal_whitespace(self) -> None:
        rules = (LiteralRule((" underscore ",), "_"),)

        assert _batch("foo\n\nunderscore bar", rules) == "foo\n\n_bar"

    def test_should_glue_only_the_side_the_alias_marks(self) -> None:
        assert (
            _batch("hello underscore world", (LiteralRule(("underscore ",), "_"),))
            == "hello _world"
        )
        assert (
            _batch("hello underscore world", (LiteralRule((" underscore",), "_"),))
            == "hello_ world"
        )

    def test_should_let_an_alias_starting_with_a_comma_swallow_that_comma(self) -> None:
        rules = (
            LiteralRule((" underscore ",), "_"),
            LiteralRule((", underscore ",), "_"),
        )

        assert _batch("snake, underscore case", rules) == "snake_case"
        assert _batch("snake underscore case", rules) == "snake_case"

    def test_should_glue_across_tabs(self) -> None:
        rules = (LiteralRule((" underscore ",), "_"),)

        assert _batch("hello \t underscore \t world", rules) == "hello_world"

    def test_should_keep_whole_word_matching_for_glued_aliases(self) -> None:
        rules = (LiteralRule((" underscore ",), "_"),)

        assert _batch("hello underscored world", rules) == "hello underscored world"

    def test_should_glue_mid_word_when_whole_words_is_off(self) -> None:
        rules = (LiteralRule((" underscore ",), "_", whole_words=False),)

        assert _batch("hello underscored world", rules) == "hello_d world"

    def test_should_apply_regex_capture_replacements(self) -> None:
        rules = (RegexRule(r"(\d{2})-(\d{2})", r"\2/\1"),)

        assert _batch("Date 12-31", rules) == "Date 31/12"

    def test_should_skip_disabled_rules(self) -> None:
        rules = (
            LiteralRule(("one",), "two", enabled=False),
            RegexRule("three", "four", enabled=False),
        )

        assert _batch("one three", rules) == "one three"

    def test_should_apply_literal_and_regex_rules_in_one_non_cascading_pass(
        self,
    ) -> None:
        rules = (
            LiteralRule(("foo",), "bar"),
            RegexRule("bar", "baz"),
        )

        assert _batch("foo bar", rules) == "bar baz"

    @pytest.mark.parametrize(
        ("spoken", "rule", "expected"),
        [
            ("My site link.", LiteralRule(("my site link",), "https://example.com"), "https://example.com "),
            ("Check out my site link.", LiteralRule(("my site link",), "https://example.com"), "Check out https://example.com "),
            ("Check out my site link", LiteralRule(("my site link",), "https://example.com"), "Check out https://example.com"),
            ("Check out my site link?", LiteralRule(("my site link",), "https://example.com"), "Check out https://example.com? "),
            ("Check out my site link, please.", LiteralRule(("my site link",), "https://example.com"), "Check out https://example.com, please. "),
            ("Check out my site link...", LiteralRule(("my site link",), "https://example.com"), "Check out https://example.com... "),
            ("Check out my site link. Then reply.", LiteralRule(("my site link",), "https://example.com"), "Check out https://example.com Then reply. "),
            ("Write to my email.", LiteralRule(("my email",), "alex@example.com"), "Write to alex@example.com "),
            ("Thumbs up.", LiteralRule(("thumbs up",), "👍"), "👍 "),
            ("Step one right arrow.", LiteralRule(("right arrow",), "->"), "Step one -> "),
        ],
    )
    def test_url_email_emoji_and_symbol_rules_consume_a_sentence_final_period(
        self, spoken: str, rule: LiteralRule, expected: str,
    ) -> None:
        assert _batch(spoken, (rule,)) == expected

    @pytest.mark.parametrize(
        ("spoken", "rule", "expected"),
        [
            ("Send it over text.", LiteralRule(("over text",), "by sms"), "Send it by sms. "),
            ("We use node js.", LiteralRule(("node js",), "Node.js"), "We use Node.js. "),
            ("my site link.", LiteralRule(("my site link",), "https://example.com", whole_words=False), "https://example.com. "),
        ],
    )
    def test_word_rules_and_non_whole_word_rules_keep_their_trailing_period(
        self, spoken: str, rule: LiteralRule, expected: str,
    ) -> None:
        assert _batch(spoken, (rule,)) == expected

    def test_explicit_punctuation_bearing_rules_stay_compatible_and_take_precedence(self) -> None:
        explicit_only = (LiteralRule(("my site link.",), "https://example.com"),)
        assert _batch("My site link.", explicit_only) == "https://example.com "

        both_rules = (
            LiteralRule(("my site link",), "https://example.com"),
            LiteralRule(("my site link.",), "https://custom.example"),
        )
        assert _batch("My site link.", both_rules) == "https://custom.example "
        assert _batch("My site link", both_rules) == "https://example.com"


_TEXTING_RULES = (
    LiteralRule(("i don't know",), "idk"),
    LiteralRule(("let me know",), "lmk"),
    LiteralRule(("by the way",), "btw"),
    LiteralRule(("we are",), "we're"),
    LiteralRule(("application programming interface",), "API"),
)


class TestTextingWords:
    @pytest.mark.parametrize(
        ("spoken", "typed"),
        [
            ("It links to the list, potentially. I don't know.", "It links to the list, potentially, idk "),
            ("It would be great if we could like, I don't know. Fix this.", "It would be great if we could like, idk, fix this. "),
            ("It feels weird. I don't know. I think it broke.", "It feels weird, idk, I think it broke. "),
            ("It feels weird. I don't know. 3 of them broke.", "It feels weird, idk, 3 of them broke. "),
            ("I don't know. What do you think?", "idk, what do you think? "),
            ("All done. I don't know. Let me know.", "All done, idk, lmk "),
            ("Push it, and let me know.", "Push it, and lmk "),
            ("Café résumé größe. I don't know. Maybe naïve.", "Café résumé größe, idk, maybe naïve. "),
            ("Use the new one by the way.", "Use the new one btw "),
        ],
    )
    def test_full_stops_around_a_texting_word_become_commas_and_the_closing_one_goes(
        self, spoken: str, typed: str,
    ) -> None:
        assert _batch(spoken, _TEXTING_RULES) == typed

    @pytest.mark.parametrize(
        ("spoken", "typed"),
        [
            ("It broke. I don't know if that helps.", "It broke. Idk if that helps. "),
            ("It broke. By the way, call me.", "It broke. Btw, call me. "),
            ("This is fine, right? I don't know. You tell me.", "This is fine, right? Idk, you tell me. "),
            ("Is it done? Let me know.", "Is it done? Lmk "),
        ],
    )
    def test_a_texting_word_that_still_opens_a_sentence_takes_a_capital(self, spoken: str, typed: str) -> None:
        assert _batch(spoken, _TEXTING_RULES) == typed

    def test_a_possible_name_after_a_texting_word_keeps_its_capital_and_full_stop(self) -> None:
        assert _batch("It broke. I don't know. Thandiwe can look.", _TEXTING_RULES) == "It broke, idk. Thandiwe can look. "

    @pytest.mark.parametrize(
        ("spoken", "typed"),
        [
            ("Well... I don't know...", "Well... idk..."),
            ("Do you, or I don't know?", "Do you, or idk? "),
            ("It broke. We are. Maybe.", "It broke. we're. Maybe. "),
            ("Read the docs. Application programming interface. Maybe.", "Read the docs. API. Maybe. "),
            ("", ""),
            ("   ", "   "),
        ],
    )
    def test_ellipses_questions_and_ordinary_rules_keep_their_marks(self, spoken: str, typed: str) -> None:
        assert _batch(spoken, _TEXTING_RULES).rstrip() == typed.rstrip()

    def test_with_texting_shortcuts_off_the_words_are_swapped_and_the_full_stops_stay(self) -> None:
        options = DictionaryOptions(texting_shortcuts=False)

        assert _batch("It broke. I don't know. Fix this.", _TEXTING_RULES, options) == "It broke. idk. Fix this. "

    def test_a_disabled_texting_rule_changes_no_punctuation(self) -> None:
        rules = (LiteralRule(("i don't know",), "idk", enabled=False),)

        assert _batch("It broke. idk. Maybe.", rules) == "It broke. idk. Maybe. "

    @pytest.mark.parametrize(
        ("before", "after", "typed"),
        [
            ("It broke. ", "", "Not sure, idk "),
            ("It broke. ", "\nNext line", "Not sure, idk "),
            ("It broke. ", "Then it worked.", "Not sure, idk. "),
        ],
    )
    def test_the_closing_full_stop_stays_only_when_text_follows_on_the_line(
        self, before: str, after: str, typed: str,
    ) -> None:
        pipeline = TextPipeline.for_batch(
            DictionaryConfig(rules=_TEXTING_RULES), caret_context=lambda: CaretContext(before, "", after),
        )

        assert pipeline.process("Not sure. I don't know.") == typed

    @pytest.mark.parametrize("space", [" ", "\u00a0"])
    @pytest.mark.parametrize(
        ("spoken", "typed"),
        [("Thandiwe can look.", "Thandiwe can look. "), ("This seems wrong.", "this seems wrong. ")],
    )
    def test_the_next_dictation_after_a_closing_texting_word_runs_on_but_a_name_keeps_its_capital(
        self, spoken: str, typed: str, space: str,
    ) -> None:
        pipeline = TextPipeline.for_batch(
            DictionaryConfig(rules=_TEXTING_RULES), caret_context=lambda: CaretContext("Not sure, idk" + space, "", ""),
        )

        assert pipeline.process(spoken) == typed

    def test_thousands_of_texting_words_in_one_dictation_are_all_joined(self) -> None:
        typed = _batch("It broke. I don't know. Maybe later. " * 3000, _TEXTING_RULES)

        assert typed.count("It broke, idk, maybe later.") == 3000


class TestPeopleAndTerms:
    def test_heard_as_spellings_are_swapped_for_the_entry(self) -> None:
        terms = (Term("Skryb", note="the app", heard_as=("Skribe", "Scryb")), Term("Qwen", heard_as=("Quinn",)))

        result = TextPipeline.for_batch(DictionaryConfig(), terms=terms).process("Skribe runs Quinn; scryb too")

        assert result == "Skryb runs Qwen; Skryb too"

    def test_an_entry_without_heard_as_spellings_changes_nothing_however_it_is_cased(self) -> None:
        terms = (Term("Slack"), Term("Skryb", note="the app"))

        result = TextPipeline.for_batch(DictionaryConfig(), terms=terms).process("cut me some slack, scribe")

        assert result == "cut me some slack, scribe"

    def test_an_entry_marked_sounds_alike_catches_a_spelling_not_listed(self) -> None:
        terms = (Term("Thandiwe", heard_as=("Tandiwe",), phonetic=True),)

        result = TextPipeline.for_batch(DictionaryConfig(), terms=terms).process("ask Thandeewe")

        assert result == "ask Thandiwe"

    @pytest.mark.parametrize(("heard", "typed"), [
        ("is Thandiwe a better name", "is Thandiwe a better name"),
        ("ask Thandeewe a question", "ask Thandiwe a question"),
        ("there's Sindiwe", "there's Sindiwe"),
        ("is that a Adaeze I know", "is that a Adaeze I know"),
    ])
    def test_an_entry_marked_sounds_alike_takes_no_word_beside_the_name_with_it(self, heard: str, typed: str) -> None:
        names = {"Thandiwe": "Tandiwe", "Sindiwe": "Cindiwe", "Adaeze": "Adeze"}
        terms = tuple(Term(name, heard_as=(other,), phonetic=True) for name, other in names.items())

        assert TextPipeline.for_batch(DictionaryConfig(), terms=terms).process(heard) == typed

    def test_a_name_that_is_an_entry_itself_is_not_taken_for_another_one_that_sounds_alike(self) -> None:
        terms = (Term("Katryna", heard_as=("Katrina",), phonetic=True), Term("Catrina", heard_as=("Catriona",), phonetic=True))

        assert TextPipeline.for_batch(DictionaryConfig(), terms=terms).process("Katryna met Catrina") == "Katryna met Catrina"

    def test_a_dictionary_rule_wins_over_an_entry_for_the_same_words(self) -> None:
        config = DictionaryConfig(rules=(LiteralRule(("quinn",), "Quinn Ellery"),))
        terms = (Term("Qwen", heard_as=("Quinn",)),)

        assert TextPipeline.for_batch(config, terms=terms).process("ask quinn") == "ask Quinn Ellery"


class TestRuleCounting:
    def test_each_rule_that_fires_is_reported_once_per_replacement(self) -> None:
        rules = (
            LiteralRule(("teh",), "the"),
            RegexRule(r"\bissue (\d+)\b", r"#\1"),
            LiteralRule(("never",), "Never Fires"),
            LiteralRule(("github",), "GitHub", phonetic=True),
        )
        fired: list[list[object]] = []

        TextPipeline.for_batch(DictionaryConfig(rules=rules), on_fired=fired.append).process(
            "teh fix for issue 12 and teh get hub link",
        )

        assert sorted(rule.replacement for rule in fired[0]) == ["#\\1", "GitHub", "the", "the"]

    def test_nothing_fired_reports_nothing(self) -> None:
        fired: list[object] = []
        TextPipeline.for_batch(DictionaryConfig(rules=(LiteralRule(("teh",), "the"),)), on_fired=fired.append).process("fine")
        assert fired == []

    def test_live_mode_counts_a_firing_against_the_rule_as_saved(self) -> None:
        rule = LiteralRule(("git hub", "github"), "GitHub")
        fired: list[list[object]] = []

        TextPipeline.for_streaming(DictionaryConfig(rules=(rule,)), on_fired=fired.append).process("github")

        assert fired == [[rule]]


class TestPhoneticRules:
    def test_should_correct_a_phonetic_multi_word_candidate(
        self, app_caplog: pytest.LogCaptureFixture,
    ) -> None:
        rules = (LiteralRule(("github",), "GitHub", phonetic=True),)

        result = _batch("open get hub now", rules)

        assert result == "open GitHub now"
        assert "phonetic replacement applied" in app_caplog.messages
        assert "get hub" not in app_caplog.text
        assert "GitHub" not in app_caplog.text

    def test_should_use_alias_and_replacement_metaphone_keys(self) -> None:
        rules = (LiteralRule(("repository",), "GitHub", phonetic=True),)

        assert _batch("get hub", rules) == "GitHub"

    def test_should_not_change_an_existing_replacement(self) -> None:
        rules = (LiteralRule(("get hub",), "GitHub", phonetic=True),)

        assert _batch("github", rules) == "github"

    def test_should_not_phonetically_replace_single_function_words(self) -> None:
        rules = (LiteralRule(("too",), "Two", phonetic=True),)

        assert _batch("to", rules) == "to"

    def test_should_let_an_exact_match_win_any_overlap(self) -> None:
        rules = (
            LiteralRule(("gethub",), "GitHub", phonetic=True),
            LiteralRule(("hub",), "HUB"),
        )

        assert _batch("get hub", rules) == "get HUB"

    def test_should_choose_the_strictly_closer_rule_for_the_same_span(self) -> None:
        rules = (
            LiteralRule(("github",), "GitHub", phonetic=True),
            LiteralRule(("gathub",), "Other", phonetic=True),
        )

        assert _batch("get hub", rules) == "GitHub"

    def test_should_skip_a_span_when_different_rules_tie(self) -> None:
        rules = (
            LiteralRule(("github",), "First", phonetic=True),
            LiteralRule(("github",), "Second", phonetic=True),
        )

        assert _batch("get hub", rules) == "get hub"

    def test_should_limit_candidates_to_four_words(self) -> None:
        rules = (LiteralRule(("one two three four five",), "Matched", phonetic=True),)

        assert _batch("won two three four five", rules) == "won two three four five"


class TestNumbers:
    def test_should_run_alpha2digit_for_english(self) -> None:
        options = DictionaryOptions(numbers=True)

        assert _batch("I need twenty one items", options=options) == "I need 21 items"

    @pytest.mark.parametrize(("spoken", "expected"), [
        ("twenty percent", "20%"),
        ("five dollars and six cents", "$5.06"),
        ("five dollars", "$5"),
        ("twelve point five dollars", "$12.5"),
    ])
    def test_should_apply_only_the_supported_wrappers(
        self, spoken: str, expected: str,
    ) -> None:
        assert _batch(spoken, options=DictionaryOptions(numbers=True)) == expected

    def test_a_rule_that_types_number_words_keeps_them_as_words(self) -> None:
        rules = (LiteralRule(("a score",), "twenty"),)

        assert _batch(
            "a score percent", rules, DictionaryOptions(numbers=True),
        ) == "twenty percent"

    def test_should_leave_number_words_when_the_module_is_off(self) -> None:
        assert _batch("twenty percent") == "twenty percent"

    @pytest.mark.parametrize(("spoken", "expected"), [
        ("one point seven billion", "1.7 billion"),
        ("one billion percent", "one billion percent"),
        ("hundreds of emails", "hundreds of emails"),
        ("thousands of users", "thousands of users"),
        ("millions of rows", "millions of rows"),
        ("billions of tokens", "billions of tokens"),
        ("tens of thousands", "tens of thousands"),
        ("thanks a million", "thanks a million"),
        ("number ten hundred percent", "number 10 100%"),
        ("number 10 hundred percent", "number 10 100%"),
        ("a hundred grams", "100 grams"),
        ("A hundred grams", "100 grams"),
        ("Done. A hundred grams.", "Done. 100 grams. "),
        ("Option A hundred percent", "Option A 100%"),
        ("a thousand miles", "1000 miles"),
        ("a hundred and twenty", "120"),
        ("a hundred percent", "100%"),
        ("a hundred million", "100 million"),
        ("a couple hundred", "a couple hundred"),
        ("a few thousand", "a few thousand"),
        ("half a hundred", "half a hundred"),
        ("a hundred-dollar bill", "a hundred-dollar bill"),
        ("two point five million dollars", "2.5 million dollars"),
        ("one point five thousand", "1.5 thousand"),
        ("1.7 billion", "1.7 billion"),
        ("5 thousand", "5 thousand"),
        ("number one hundred", "number 100"),
        ("two hundred percent", "200%"),
        ("fifty dollars", "$50"),
        ("twenty percent", "20%"),
        ("zero point seventeen point one", "0.17.1"),
        ("he has a point", "he has a point"),
    ])
    def test_scale_words_idioms_and_articles_are_formatted_without_mangling(
        self, spoken: str, expected: str,
    ) -> None:
        assert _batch(spoken, options=DictionaryOptions(numbers=True)) == expected

    def test_a_long_dictation_mixing_scales_idioms_and_quantities_formats_every_one(self) -> None:
        sentence = "Thanks a million for the hundreds of emails on one point seven billion and a hundred grams."
        spoken = " ".join([sentence] * 1000)

        typed = _batch(spoken, options=DictionaryOptions(numbers=True))

        assert typed.count(
            "Thanks a million for the hundreds of emails on 1.7 billion and 100 grams."
        ) == 1000
        assert "1000000" not in typed
        assert "a 100" not in typed


_DIGIT_RULES = (
    LiteralRule(("V 3 lab",), "V3 Lab"),
    LiteralRule(("K 5 cli",), "K5 CLI"),
    LiteralRule(("21 clouds",), "Twenty-One Clouds"),
)


def _numbers_then_rules(
    spoken: str,
    context: CaretContext | None = None,
    options: DictionaryOptions = DictionaryOptions(numbers=True),
) -> str:
    return TextPipeline.for_batch(
        DictionaryConfig(options=options, rules=_DIGIT_RULES),
        caret_context=lambda: context or CaretContext("", "", ""),
    ).process(spoken)


class TestNumbersAreTypedBeforeDictionaryRules:
    @pytest.mark.parametrize(("spoken", "typed"), [
        ("We moved to V three lab.", "We moved to V3 Lab. "),
        ("Install the K five cli first", "Install the K5 CLI first"),
        ("Book twenty one clouds", "Book Twenty-One Clouds"),
    ])
    def test_a_rule_written_with_digits_matches_the_number_said_as_words(self, spoken: str, typed: str) -> None:
        assert _numbers_then_rules(spoken) == typed

    def test_a_rule_written_with_digits_does_not_fire_on_number_words_when_numbers_are_off(self) -> None:
        assert _numbers_then_rules("We moved to V three lab", options=DictionaryOptions()) == (
            "We moved to V three lab"
        )

    def test_a_replacement_spelling_out_a_number_is_not_turned_back_into_digits(self) -> None:
        assert _numbers_then_rules("Book twenty one clouds and twenty one seats") == (
            "Book Twenty-One Clouds and 21 seats"
        )

    @pytest.mark.parametrize(("before", "after"), [
        ("I use ", " every day."),
        ("I use ", ""),
        ("Tools: K5 CLI, ", " and more."),
    ])
    def test_a_rule_landing_mid_sentence_keeps_its_capitals(self, before: str, after: str) -> None:
        typed = _numbers_then_rules("V three lab.", CaretContext(before, "", after))

        assert typed.strip(" .") == "V3 Lab"

    @pytest.mark.parametrize(("spoken", "typed"), [
        ("Park in bay zero", "Park in bay zero"),
        ("Park in bay one", "Park in bay one"),
        ("Park in bay two", "Park in Bay Two"),
        ("Park in bay three", "Park in Bay 3"),
        ("Park in bay forty two", "Park in Bay 42"),
    ])
    def test_zero_to_two_stay_words_for_the_rules_and_three_up_are_digits(self, spoken: str, typed: str) -> None:
        rules = (LiteralRule(("bay two",), "Bay Two"), RegexRule(r"\bbay (\d+)\b", r"Bay \1"))

        assert _batch(spoken, rules, DictionaryOptions(numbers=True)) == typed

    @pytest.mark.parametrize(("selected", "spoken", "typed"), [
        ("3", "Two.", "2"),
        ("42", "twenty five", "25"),
        ("three", "Two.", "two"),
    ])
    def test_a_number_said_over_a_selected_number_still_follows_the_selection(
        self, selected: str, spoken: str, typed: str,
    ) -> None:
        assert _numbers_then_rules(spoken, CaretContext("Row ", selected, " is free")) == typed

    def test_spoken_numbers_still_carry_on_a_comma_list_at_the_caret(self) -> None:
        assert _numbers_then_rules("Nine, ten, eleven.", CaretContext("Seats 7, 8", "", "")) == ", 9, 10, 11. "

    def test_spoken_commands_numbers_and_rules_work_together(self) -> None:
        options = DictionaryOptions(numbers=True, spoken_commands=True)

        typed = _numbers_then_rules("install K five cli comma then book twenty one clouds period", options=options)

        assert typed == "install K5 CLI, then book Twenty-One Clouds. "

    def test_repeats_and_unicode_around_a_rule_are_each_handled(self) -> None:
        assert _numbers_then_rules("Café V three lab, naïve V three lab — V three lab.") == (
            "Café V3 Lab, naïve V3 Lab — V3 Lab. "
        )

    @pytest.mark.parametrize("spoken", ["", "   "])
    def test_a_blank_dictation_stays_blank(self, spoken: str) -> None:
        assert _numbers_then_rules(spoken).strip() == ""

    def test_a_long_dictation_applies_every_rule_after_its_numbers(self) -> None:
        spoken = " ".join(["Use V three lab with K five cli for twenty one clouds and thirty jobs."] * 1000)

        typed = _numbers_then_rules(spoken)

        assert typed.count("Use V3 Lab with K5 CLI for Twenty-One Clouds and 30 jobs.") == 1000
        assert "three" not in typed and "five" not in typed


class TestNumbersSaidInHalves:
    @pytest.mark.parametrize(("spoken", "typed"), [
        ("My monitor is fourteen forty p", "My monitor is 1440 p"),
        ("We opened in twenty twenty six.", "We opened in 2026. "),
        ("Nineteen eighty four is on my desk", "1984 is on my desk"),
        ("It costs one thirty one a month", "It costs 131 a month"),
        ("Buy a two fifty dollar gift card", "Buy a 250 dollar gift card"),
        ("She bought an RTX fifty ninety", "She bought an RTX 5090"),
        ("The code is four seven one", "The code is 471"),
        ("Meet in room two oh five", "Meet in room 205"),
        ("Update to zero dot one seven dot one", "Update to 0.17.1"),
    ])
    def test_a_number_said_in_two_halves_or_digit_by_digit_is_one_number(self, spoken: str, typed: str) -> None:
        assert _batch(spoken, options=DictionaryOptions(numbers=True)) == typed

    @pytest.mark.parametrize(("spoken", "typed"), [
        ("Meet me at nine thirty", "Meet me at 9:30"),
        ("Open from two thirty to four forty five", "Open from 2:30 to 4:45"),
        ("The call is ten fifteen pm", "The call is 10:15 pm"),
    ])
    def test_a_time_of_day_gets_a_colon(self, spoken: str, typed: str) -> None:
        assert _batch(spoken, options=DictionaryOptions(numbers=True)) == typed

    @pytest.mark.parametrize(("spoken", "typed"), [
        ("It takes ten twenty hours", "It takes 10 20 hours"),
        ("Give it five ten minutes", "Give it 5 10 minutes"),
        ("Some eight ten people came", "Some 8 10 people came"),
        ("The odds are fifty fifty", "The odds are 50 50"),
        ("We won twenty one seventeen", "We won 21 17"),
        ("Count one two three", "Count 1 2 3"),
        ("fourteen forty sixteen", "14 40 16"),
    ])
    def test_guesses_odds_scores_and_counting_stay_separate_numbers(self, spoken: str, typed: str) -> None:
        assert _batch(spoken, options=DictionaryOptions(numbers=True)) == typed

    @pytest.mark.parametrize(("spoken", "typed"), [
        ("Let's do one thirty minute call", "Let's do 1 30 minute call"),
        ("Move it to one thirty minute call", "Move it to 1 30 minute call"),
        ("Let's do one thirty-minute call", "Let's do one thirty-minute call"),
        ("Book two twenty minute sessions", "Book 2 20 minute sessions"),
        ("I have five twenty dollar bills", "I have 5 20 dollar bills"),
    ])
    def test_a_few_things_of_so_many_minutes_or_dollars_each_stay_two_numbers(self, spoken: str, typed: str) -> None:
        assert _batch(spoken, options=DictionaryOptions(numbers=True)) == typed

    def test_halves_stay_words_when_number_formatting_is_off(self) -> None:
        assert _batch("My monitor is fourteen forty p") == "My monitor is fourteen forty p"

    def test_a_long_dictation_joins_every_one(self) -> None:
        typed = _batch(" ".join(["Naïve café, fourteen forty p at nine thirty."] * 2000), options=DictionaryOptions(numbers=True))

        assert typed.count("Naïve café, 1440 p at 9:30.") == 2000


class TestLabelsAndLoneNumbers:
    @pytest.mark.parametrize(("spoken", "typed"), [
        ("One A.", "1A. "),
        ("two b", "2b"),
        ("Do one a and two a and three a and stuff.", "Do 1a and 2a and 3a and stuff. "),
        ("Let's go with two B.", "Let's go with 2B. "),
        ("Pick option one a, please.", "Pick option 1a, please. "),
    ])
    def test_the_number_and_letter_of_an_item_are_typed_together(self, spoken: str, typed: str) -> None:
        assert _numbers_then_rules(spoken) == typed

    @pytest.mark.parametrize("spoken", [
        "I take one a day",
        "I only need one a",
        "Which one I want",
        "How should one A M own an email",
        "Ask one or two A. M. s to try it",
        "Give me one a, a big one",
        "She bought one T shirt",
        "one of them and two others",
    ])
    def test_a_number_before_an_ordinary_word_stays_a_word(self, spoken: str) -> None:
        assert _numbers_then_rules(spoken) == spoken

    def test_labels_stay_words_when_number_formatting_is_off(self) -> None:
        assert _batch("One A and two B") == "One A and two B"

    @pytest.mark.parametrize(("before", "spoken", "typed"), [
        ("1A. ", "to a", "2A"),
        ("1a\n", "To a.", "2a "),
        ("2A, ", "to b", "2B"),
        ("3b ", "For B.", "4b. "),
        ("7A. ", "to a", "To a"),
        ("I gave it ", "to a", "to a"),
        ("", "to a", "to a"),
    ])
    def test_a_misheard_number_is_mended_only_where_it_is_the_next_label(self, before: str, spoken: str, typed: str) -> None:
        assert _numbers_then_rules(spoken, CaretContext(before, "", "")) == typed

    @pytest.mark.parametrize(("before", "after", "typed"), [
        ("", "", "2. "),
        ("Which one?\n", "", "2. "),
        ("I want ", " of them", "two"),
        ("I want ", "", "two. "),
    ])
    def test_a_small_number_said_alone_is_digits_unless_it_goes_into_a_sentence(
        self, before: str, after: str, typed: str,
    ) -> None:
        assert _numbers_then_rules("Two.", CaretContext(before, "", after)) == typed

    @pytest.mark.parametrize(("selected", "after", "spoken", "typed"), [
        ("To ", "a", "Two.", "2 "),
        ("Five ", "b.", "One.", "1 "),
        ("to ", "apples.", "Two.", "two "),
    ])
    def test_a_number_said_over_the_first_word_of_a_label_is_digits(
        self, selected: str, after: str, spoken: str, typed: str,
    ) -> None:
        assert _numbers_then_rules(spoken, CaretContext("I have ", selected, after)) == typed


class TestSpokenVersionNumbers:
    @pytest.mark.parametrize(("spoken", "typed"), [
        ("Version zero point three point one or something.", "Version 0.3.1 or something. "),
        ("Zero dot three dot one.", "0.3.1. "),
        ("Update to version twenty one point four point zero", "Update to version 21.4.0"),
        ("It needs Python three dot twelve", "It needs Python 3.12"),
        ("Seventeen dot two came out", "17.2 came out"),
        ("Ship 0.3 point one today", "Ship 0.3.1 today"),
        ("zero point three point one, then zero dot four.", "0.3.1, then 0.4. "),
    ])
    def test_spoken_versions_are_typed_as_numbers(self, spoken: str, typed: str) -> None:
        assert _batch(spoken, options=DictionaryOptions(numbers=True)) == typed

    @pytest.mark.parametrize(("spoken", "typed"), [
        ("zero point seventeen point one", "0.17.1"),
        ("Zero point seventeen point one.", "0.17.1. "),
        ("version one point two point three", "version 1.2.3"),
        ("The release is zero point seventeen", "The release is 0.17"),
        ("It needs Python three point twelve", "It needs Python 3.12"),
        ("Bump it to two point twenty five", "Bump it to 2.25"),
        ("Ship 0.17 point one today", "Ship 0.17.1 today"),
        ("Rated 4 point five, then two point 5", "Rated 4.5, then 2.5"),
        ("We're at one point two point three now", "We're at 1.2.3 now"),
        ("zero point seventeen point one and zero point seventeen point one", "0.17.1 and 0.17.1"),
    ])
    def test_versions_said_with_point_are_typed_as_numbers(self, spoken: str, typed: str) -> None:
        assert _batch(spoken, options=DictionaryOptions(numbers=True)) == typed

    @pytest.mark.parametrize(("spoken", "typed"), [
        ("two point five", "2.5"),
        ("three point one four", "3.14"),
        ("ten point zero", "10.0"),
        ("zero point zero five", "0.05"),
        ("Pi is three point one four one five", "Pi is 3.1415"),
    ])
    def test_a_single_point_is_still_a_decimal(self, spoken: str, typed: str) -> None:
        assert _batch(spoken, options=DictionaryOptions(numbers=True)) == typed

    @pytest.mark.parametrize("spoken", [
        "that is a good point one of them made",
        "the point is",
        "at one point two people left",
        "At one point, two people left",
        "point taken",
        "At one point",
        "Oh yeah, he has a point.",
        "He has a point, two of them actually.",
        "At this point 3 people left.",
        "The 3 point shot went in.",
        "Point one, the cost. Point two, the time.",
        "From point A to point B.",
        "There's no point.",
        "Good point, 2 more to go.",
        "The point is 0.5 is too low.",
    ])
    def test_point_in_ordinary_prose_keeps_its_words(self, spoken: str) -> None:
        assert _batch(spoken, options=DictionaryOptions(numbers=True)).rstrip() == spoken

    @pytest.mark.parametrize(("spoken", "typed"), [
        ("My point is we need three of them.", "My point is we need 3 of them."),
        ("I see your point one hundred percent.", "I see your point 100%."),
        ("He scored a three point play.", "He scored a 3 point play."),
    ])
    def test_a_number_beside_the_word_point_is_formatted_and_point_stays_a_word(self, spoken: str, typed: str) -> None:
        assert _batch(spoken, options=DictionaryOptions(numbers=True)).rstrip() == typed

    @pytest.mark.parametrize("spoken", [
        "zero point seventeen point one",
        "It needs Python three point twelve",
        "two point five",
        "at one point two people left",
    ])
    def test_points_stay_words_when_number_formatting_is_off(self, spoken: str) -> None:
        assert _batch(spoken) == spoken

    def test_unicode_around_a_version_is_left_as_it_was(self) -> None:
        spoken = "Café zero point seventeen point one — naïve point taken"

        assert _batch(spoken, options=DictionaryOptions(numbers=True)) == "Café 0.17.1 — naïve point taken"

    def test_a_long_dictation_mixing_versions_and_moments_reads_each_one_right(self) -> None:
        sentence = "At one point two people left, so zero point seventeen point one shipped at two point five times."
        spoken = " ".join([sentence] * 1000)

        typed = _batch(spoken, options=DictionaryOptions(numbers=True))

        assert typed.count("At one point two people left, so 0.17.1 shipped at 2.5 times.") == 1000
        assert " point seventeen" not in typed

    def test_a_blank_dictation_stays_blank(self) -> None:
        assert _batch("", options=DictionaryOptions(numbers=True)) == ""

    @pytest.mark.parametrize("spoken", [
        "Go to one dot com",
        "I have one dot on my screen",
        "Dot the i's and cross the t's",
        "What's the point",
        "Café dot crème, naïve point",
    ])
    def test_dots_and_points_that_are_not_numbers_stay_words(self, spoken: str) -> None:
        assert _batch(spoken, options=DictionaryOptions(numbers=True)) == spoken

    def test_versions_stay_words_when_number_formatting_is_off(self) -> None:
        assert _batch("zero point three point one") == "zero point three point one"

    def test_a_long_dictation_full_of_versions_formats_every_one(self) -> None:
        spoken = " ".join(f"version {word} dot {word} dot zero" for word in ("one", "two", "three", "nine") * 500)

        typed = _batch(spoken, options=DictionaryOptions(numbers=True))

        assert typed.count("version 1.1.0") == 500
        assert typed.count("version 9.9.0") == 500
        assert " dot " not in typed


class TestOtherLanguages:
    _EVERYTHING = DictionaryOptions(remove_fillers=True, numbers=True, trailing_off=True)

    @pytest.mark.parametrize("spoken", [
        "Este é um bom livro para as crianças.",
        "Um momento, por favor.",
        "Ich fahre nach Hause, um mit den Kindern zu essen.",
        "Das sind Leute, die die Regeln kennen.",
        "Wir fangen damit an. Wie geht es weiter?",
        "Nous nous sommes levés tôt.",
        "Dat zijn de mensen die die regels kennen.",
        "W ten sposób zrobimy to jutro.",
        "Il faut faire faire les travaux avant le six mai.",
    ])
    def test_a_right_sentence_in_another_language_stays_as_it_is(self, spoken: str) -> None:
        config = DictionaryConfig(options=self._EVERYTHING)

        assert _batch(spoken, options=self._EVERYTHING) == spoken + " "
        assert TextPipeline.for_streaming(config).process(spoken) == spoken

    @pytest.mark.parametrize(("spoken", "typed"), [
        ("Um, send the résumé to Zoë by the the end of June.", "Send the résumé to Zoë by the end of June. "),
        ("Uh, the die is cast, so call the the van der Berg team at nine thirty.",
         "The die is cast, so call the van der Berg team at 9:30. "),
        ("Fix the bugs, um, run tests, push.", "Fix the bugs, run tests, push. "),
    ])
    def test_an_english_text_with_a_word_or_a_name_from_elsewhere_is_still_cleaned_up(self, spoken: str, typed: str) -> None:
        assert _batch(spoken, options=self._EVERYTHING) == typed

    @pytest.mark.parametrize(("spoken", "language", "typed"), [
        ("Comprei um livro ontem.", "pt", "Comprei um livro ontem. "),
        ("Kto ten pan?", "pl", "Kto ten pan? "),
        ("Um, ten books.", "en", "10 books. "),
        ("Um, ten books.", "ar", "10 books. "),  # nothing else in English letters is said there
        ("Um, ten books.", None, "10 books. "),
    ])
    def test_what_the_model_names_settles_a_sentence_too_short_to_tell(self, spoken: str, language: str | None, typed: str) -> None:
        pipeline = TextPipeline.for_batch(DictionaryConfig(options=self._EVERYTHING))

        assert pipeline.process(spoken, language) == typed

    def test_a_long_text_in_another_language_loses_no_word(self) -> None:
        spoken = " ".join(["Ele comprou um carro e um barco com o dinheiro."] * 2000)

        assert _batch(spoken, options=self._EVERYTHING) == spoken + " "


class TestStreamingPipeline:
    def test_should_keep_right_glue_between_writer_updates(self) -> None:
        from tests.fakes import FakeTextOutputHandler
        from skryb.output.text_filter_decorator import TextFilterDecorator
        from skryb.transcription.streaming.streaming_output_writer import (
            StreamingOutputWriter,
        )

        config = DictionaryConfig(rules=(LiteralRule((" underscore ",), "_"),))
        output = FakeTextOutputHandler()
        writer = StreamingOutputWriter(TextFilterDecorator(
            output, TextPipeline.for_streaming(config),
        ))

        for text in ("foo", "foo underscore", "foo underscore bar"):
            writer.emit(text)

        assert "".join(output.outputs) == "foo_bar"
        writer.emit("foo underscore bar underscore")
        writer.reset()
        writer.emit("new")
        writer.emit("new dictation")
        assert "".join(output.outputs) == "foo_bar_new dictation"

    @pytest.mark.parametrize("spoken", ["underscore underscore", "underscore dash"])
    def test_should_replace_adjacent_glued_aliases(self, spoken: str) -> None:
        config = DictionaryConfig(rules=(
            LiteralRule((" underscore ",), "_"),
            LiteralRule((" dash ",), "-"),
        ))

        expected = "__" if spoken.endswith("underscore") else "_-"
        for mode in (PipelineMode.BATCH, PipelineMode.STREAMING):
            assert build_pipeline(config, mode).process(spoken) == expected

    def test_should_keep_fillers_single_token_literals_and_regex(self) -> None:
        config = DictionaryConfig(
            options=DictionaryOptions(remove_fillers=True, spoken_commands=True),
            rules=(
                LiteralRule(("git", "git hub"), "Git"),
                RegexRule(r"\bissue (\d+)\b", r"#\1"),
            ),
        )

        result = build_pipeline(config, PipelineMode.STREAMING).process(
            "um git hub issue 42 comma"
        )

        assert result == "Git hub #42 comma"

    def test_should_keep_alias_glue_in_streaming(self) -> None:
        config = DictionaryConfig(rules=(LiteralRule((" underscore ",), "_"),))

        result = build_pipeline(config, PipelineMode.STREAMING).process(
            " underscore"
        )

        assert result == "_"

    def test_should_keep_phrase_rules_and_commands_in_batch(self) -> None:
        config = DictionaryConfig(
            options=DictionaryOptions(spoken_commands=True),
            rules=(LiteralRule(("git hub",), "GitHub"),),
        )

        result = build_pipeline(config, PipelineMode.BATCH).process(
            "git hub comma yes"
        )

        assert result == "GitHub, yes"

    def test_should_exclude_numbers_and_phonetic_rules(self) -> None:
        config = DictionaryConfig(
            options=DictionaryOptions(numbers=True, punctuation_model=True),
            rules=(LiteralRule(("github",), "GitHub", phonetic=True),),
        )

        result = TextPipeline.for_streaming(config).process("get hub twenty percent")

        assert result == "get hub twenty percent"


_NUMBERS_ON = DictionaryOptions(numbers=True)


def _over(selected: str, spoken: str, options: DictionaryOptions = _NUMBERS_ON) -> str:
    return TextPipeline.for_batch(
        DictionaryConfig(options=options),
        caret_context=lambda: CaretContext("Row ", selected, " is free"),
    ).process(spoken)


class TestANumberSaidOverASelectedNumber:
    @pytest.mark.parametrize(("selected", "spoken", "typed"), [
        ("3", "Two.", "2"),
        ("3 ", "two", "2 "),
        ("1,000", "Zero.", "0"),
        ("0.17.1", "one", "1"),
        ("42", "twenty five", "25"),
        ("7", "two point five", "2.5"),
        ("12", "one hundred and two", "102"),
    ])
    def test_a_number_said_over_a_selected_number_is_typed_as_digits(
        self, selected: str, spoken: str, typed: str,
    ) -> None:
        assert _over(selected, spoken) == typed

    @pytest.mark.parametrize(("selected", "spoken", "typed"), [
        ("3", "two cats", "two cats"),
        ("3", "First.", "first"),
        ("three", "Two.", "two"),
        ("", "Two.", "two"),
        ("B2", "one", "one"),
    ])
    def test_a_small_number_stays_a_word_unless_it_is_all_that_replaces_a_number(
        self, selected: str, spoken: str, typed: str,
    ) -> None:
        assert _over(selected, spoken) == typed

    def test_a_number_over_a_number_stays_a_word_when_number_formatting_is_off(self) -> None:
        assert _over("3", "Two.", DictionaryOptions()) == "two"

    @pytest.mark.parametrize("spoken", ["", "   "])
    def test_a_blank_dictation_over_a_number_types_nothing(self, spoken: str) -> None:
        assert _over("3", spoken) == ""


class TestCaretContextStage:
    def test_should_fit_the_transcript_to_the_replaced_selection(self) -> None:
        pipeline = TextPipeline.for_batch(
            DictionaryConfig(),
            caret_context=lambda: CaretContext("Hello, I'm ", "here for water", ". "),
        )

        result = pipeline.process("Near harry potter.")

        assert result == "near harry potter"

    def test_should_let_a_dictionary_rule_recapitalise_afterwards(self) -> None:
        rules = (LiteralRule(spoken=("harry potter",), replacement="Harry Potter"),)
        pipeline = TextPipeline.for_batch(
            DictionaryConfig(rules=rules),
            caret_context=lambda: CaretContext("Hello, I'm ", "here for water", ". "),
        )

        result = pipeline.process("Near harry potter.")

        assert result == "near Harry Potter"

    @pytest.mark.parametrize(
        ("context", "expected"),
        [
            (CaretContext("Can you do this", ".", ""), " right? "),
            (CaretContext("Can you do this", ".", " Thanks."), " right?"),
            (CaretContext("", "", "\nThanks."), "Right? "),
        ],
        ids=["at the end", "before a spaced sentence", "before a newline"],
    )
    def test_should_space_after_a_sentence_unless_text_follows_on_the_same_line(
        self, context: CaretContext, expected: str,
    ) -> None:
        pipeline = TextPipeline.for_batch(
            DictionaryConfig(), caret_context=lambda: context,
        )

        assert pipeline.process("Right?") == expected

    @pytest.mark.parametrize(
        ("after", "expected"), [("", "? "), (" Thanks.", "?")],
        ids=["at the end", "before another sentence"],
    )
    def test_should_replace_a_selected_full_stop_with_a_spoken_question_mark(
        self, after: str, expected: str,
    ) -> None:
        pipeline = TextPipeline.for_batch(
            DictionaryConfig(options=DictionaryOptions(spoken_commands=True)),
            caret_context=lambda: CaretContext("Can you do this", ".", after),
        )

        assert pipeline.process("Question mark.") == expected

    def test_a_people_entry_without_heard_as_keeps_its_capital_when_replacing_a_lowercase_word(self) -> None:
        learned: list[tuple[str, str]] = []
        pipeline = TextPipeline.for_batch(
            DictionaryConfig(),
            caret_context=lambda: CaretContext("We use ", "cloud ", "for backups."),
            terms=(Term("Kestrel"),),
            on_correction=lambda heard, written: learned.append((heard, written)),
        )

        assert pipeline.process("Kestrel.") == "Kestrel "
        assert learned == [("cloud", "Kestrel")]

    def test_dictionary_swaps_run_before_caret_fitting_and_keep_intentional_casing(self) -> None:
        rules = (
            LiteralRule(spoken=("rep",), replacement="Account Manager"),
            LiteralRule(spoken=("Kestril",), replacement="Kestrel", case_sensitive=True),
            LiteralRule(spoken=("teh",), replacement="the"),
            LiteralRule(spoken=("my link",), replacement="https://example.com"),
            RegexRule(pattern=r"\bv(\d+)\b", replacement=r"Version \1"),
        )
        mid = lambda sel: CaretContext("Ask the ", sel, "tomorrow.")
        assert TextPipeline.for_batch(DictionaryConfig(rules=rules), caret_context=lambda: mid("rep ")).process("Rep.") == "Account Manager "
        assert TextPipeline.for_batch(DictionaryConfig(rules=rules), caret_context=lambda: mid("rep ")).process("Account Manager.") == "Account Manager "
        assert TextPipeline.for_batch(DictionaryConfig(rules=rules), caret_context=lambda: mid("cloud ")).process("Kestril.") == "Kestrel "
        assert TextPipeline.for_batch(DictionaryConfig(rules=rules), caret_context=lambda: mid("old ")).process("v2.") == "Version 2 "
        start = lambda: CaretContext("Done. ", "", "")
        assert TextPipeline.for_batch(DictionaryConfig(rules=rules), caret_context=start).process("Teh cat.") == "The cat. "
        assert TextPipeline.for_batch(DictionaryConfig(rules=rules), caret_context=start).process("My link.") == "https://example.com "

    def test_ordinary_replacements_over_capitalised_selections_lowercase_and_learn_nothing(self) -> None:
        learned: list[tuple[str, str]] = []
        for before, selected, after, spoken, expected in [
            ("Check your ", "DMs", " later.", "Messages.", "messages"),
            ("About an ", "R ", "ago.", "Hour.", "hour "),
            ("Ask the ", "W ", "today.", "Dev.", "dev "),
            ("Ask ", "Mikaela", " tomorrow.", "The temporary dev.", "the temporary dev"),
            ("Pick ", "this ", "one.", "These.", "these "),
        ]:
            pipeline = TextPipeline.for_batch(
                DictionaryConfig(),
                caret_context=lambda b=before, s=selected, a=after: CaretContext(b, s, a),
                terms=(Term("Mikaela"), Term("Dave")),
                on_correction=lambda heard, written: learned.append((heard, written)),
            )
            assert pipeline.process(spoken) == expected
        assert learned == []


@pytest.mark.parametrize(("dictated", "typed"), [
    ("متى نبدأ؟", "متى نبدأ؟ "),
    ("خلنا نراجع الـ budget قبل الاجتماع.", "خلنا نراجع الـ budget قبل الاجتماع. "),
    ("زين، زين، زين.", "زين، زين، زين. "),
])
def test_an_arabic_dictation_ending_a_sentence_leaves_a_space_for_the_next_one(dictated: str, typed: str) -> None:
    assert _batch(dictated) == typed


@pytest.mark.parametrize(
    ("context", "dictated", "expected"),
    [
        (CaretContext("", "", ""), "Open data.", "Open data"),
        (CaretContext("", "https://example.com", ""), "Open data.", "open data "),
        (CaretContext("I checked the logs. ", "", ""), "Looks good now.", "Looks good now. "),
        (CaretContext("", "", "Here is the rest."), "Hey there.", "Hey there. "),
        (CaretContext("", "", "\ufffc"), "Sounds good.", "Sounds good. "),
        (CaretContext("", "", "\n"), "Sounds good.", "Sounds good. "),
    ],
    ids=[
        "empty-browser-search-bar",
        "selected-url-in-address-bar",
        "short-sentence-at-end-of-browser-prose",
        "short-sentence-at-start-of-browser-prose",
        "short-sentence-in-rich-text-web-editor",
        "short-sentence-in-multiline-web-composer",
    ],
)
def test_browser_search_entry_stop_keeps_period_and_spacing_in_prose_boxes(
    context: CaretContext, dictated: str, expected: str,
) -> None:
    pipeline = TextPipeline.for_batch(
        DictionaryConfig(),
        caret_context=lambda: context,
        target_app=lambda: "zen.exe",
    )

    assert pipeline.process(dictated) == expected


class TestACrashingStageNeverCostsTheDictation:
    _DICTATED = "so um the Q3 numbers for Zoë are, are in the “Año Nuevo” sheet, cell B12"

    def test_a_stage_that_crashes_leaves_the_text_as_it_was_and_the_later_stages_still_run(self) -> None:
        def crashes(text: str) -> str:
            raise KeyError(text)

        pipeline = TextPipeline((str.strip, crashes, str.upper))

        assert pipeline.process(f"  {self._DICTATED}  ") == self._DICTATED.upper()

    def test_every_stage_crashing_still_returns_what_was_said(self) -> None:
        def crashes(text: str) -> str:
            raise RuntimeError("rule engine fell over")

        assert TextPipeline((crashes, crashes, crashes)).process(self._DICTATED) == self._DICTATED

    def test_a_crash_is_logged_with_the_stage_name_but_never_the_dictation(
        self, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        logged: list[str] = []
        monkeypatch.setattr(
            "skryb.output.text_pipeline._logger.error",
            lambda message, *args: logged.append(message % args),
        )

        def broken_rule_stage(text: str) -> str:
            raise ValueError(f"cannot handle {text!r}")

        TextPipeline((broken_rule_stage,)).process(self._DICTATED)

        assert len(logged) == 1
        assert "broken_rule_stage" in logged[0]
        assert "ValueError" in logged[0]
        assert "Zoë" not in logged[0]

    def test_a_ten_thousand_word_dictation_survives_a_crash_in_the_middle_stage(self) -> None:
        long_dictation = " ".join(f"word{index}" for index in range(10_000))

        def crashes(text: str) -> str:
            raise MemoryError

        assert TextPipeline((str.title, crashes, str.swapcase)).process(long_dictation) == long_dictation.title().swapcase()

    def test_a_real_batch_pipeline_whose_dictionary_stage_breaks_still_returns_the_dictation(
        self, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        def crashes(self: object, text: str) -> str:
            raise re.error("bad rule")

        monkeypatch.setattr("skryb.output.text_pipeline._RuleStage.apply", crashes)
        pipeline = TextPipeline.for_batch(DictionaryConfig())

        assert pipeline.process("there are twenty five of them") == "there are twenty five of them"
