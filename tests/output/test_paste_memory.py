import threading

import pytest

from skryb.output.caret_context import (
    CONTEXT_CHARS,
    NO_CONTEXT,
    PASSWORD_BOX,
    SELECTION_OUTSIDE_FIELD,
    CaretContext,
    fit_to_context,
)
from skryb.output.dictation_trace import begin_trace, end_trace
from skryb.output.paste_memory import (
    CaretContextPrefetcher,
    PasteMemory,
    read_or_remember,
    read_twice,
)

_OWN_TAG = 0x56325458
_INJECTED = 0x10
_CHAT = 101
_BROWSER = 202

_VK_LCONTROL = 0xA2
_VK_LSHIFT = 0xA0
_VK_LMENU = 0xA4
_VK_CAPITAL = 0x14
_VK_M = 0x4D
_VK_V = 0x56
_VK_A = 0x41
_VK_BACK = 0x08
_VK_TAB = 0x09
_VK_RETURN = 0x0D
_VK_LEFT = 0x25
_VK_SPACE = 0x20
_VK_F13 = 0x7C
_HOTKEY = (_VK_LCONTROL, _VK_LSHIFT, _VK_LMENU, _VK_M)
_SECOND_HOTKEY = (_VK_F13,)


class Desktop:
    def __init__(self) -> None:
        self.window = _CHAT
        self.clicks = 0


@pytest.fixture
def desktop() -> Desktop:
    return Desktop()


@pytest.fixture
def memory(desktop: Desktop) -> PasteMemory:
    memory = PasteMemory(lambda: desktop.window, lambda: desktop.clicks, _OWN_TAG)
    memory.set_hotkeys([_HOTKEY, _SECOND_HOTKEY])
    return memory


def press(memory: PasteMemory, vk: int, flags: int = 0, extra: int = 0) -> None:
    memory.observe_key(True, vk, flags, extra)


def release(memory: PasteMemory, vk: int) -> None:
    memory.observe_key(False, vk, 0, 0)


def press_hotkey(memory: PasteMemory) -> None:
    for vk in _HOTKEY:
        press(memory, vk)
    for vk in reversed(_HOTKEY):
        release(memory, vk)


class TestRemembering:
    def test_has_nothing_to_offer_before_anything_is_pasted(self, memory):
        assert memory.context() == NO_CONTEXT

    def test_offers_the_last_paste_while_the_caret_is_untouched(self, memory):
        memory.remember("okay")

        assert memory.context() == CaretContext("okay", "", "")

    def test_joins_back_to_back_pastes_into_the_same_window(self, memory):
        memory.remember("Okay. ")
        memory.remember("Okay. ")

        assert memory.context().before == "Okay. Okay. "

    def test_keeps_only_the_context_width_of_a_long_run_of_pastes(self, memory):
        for index in range(2000):
            memory.remember(f"café {index} ✓ ")

        before = memory.context().before
        assert len(before) == CONTEXT_CHARS
        assert before.endswith("café 1999 ✓ ")

    def test_starts_over_when_a_paste_lands_in_another_window(self, memory, desktop):
        memory.remember("in the chat")
        desktop.window = _BROWSER
        memory.remember("in the browser")

        assert memory.context().before == "in the browser"


class TestForgetting:
    @pytest.mark.parametrize(
        "vk", [_VK_A, _VK_RETURN, _VK_LEFT, _VK_SPACE],
        ids=["a letter the layout types nothing for", "enter", "an arrow", "space the layout types nothing for"],
    )
    def test_forgets_once_the_user_presses_a_key_it_cannot_follow(self, memory, vk):
        memory.remember("okay")

        press(memory, vk)

        assert memory.context() == NO_CONTEXT

    def test_forgets_a_paste_or_undo_the_user_types_themselves(self, memory):
        memory.remember("okay")

        press(memory, _VK_LCONTROL)
        press(memory, _VK_V)

        assert memory.context() == NO_CONTEXT

    def test_forgets_keys_another_program_types_into_the_box(self, memory):
        memory.remember("okay")

        press(memory, _VK_A, flags=_INJECTED)

        assert memory.context() == NO_CONTEXT

    def test_forgets_after_a_mouse_click(self, memory, desktop):
        memory.remember("okay")

        desktop.clicks += 1

        assert memory.context() == NO_CONTEXT

    def test_forgets_after_switching_windows_even_when_switching_back(
        self, memory, desktop,
    ):
        memory.remember("okay")

        desktop.window = _BROWSER
        assert memory.context() == NO_CONTEXT
        desktop.window = _CHAT

        assert memory.context() == NO_CONTEXT

    def test_offers_nothing_when_no_window_has_the_focus(self, memory, desktop):
        memory.remember("okay")

        desktop.window = 0

        assert memory.context() == NO_CONTEXT

    def test_forgets_the_hotkey_letter_typed_on_its_own(self, memory):
        memory.remember("okay")

        press(memory, _VK_M)

        assert memory.context() == NO_CONTEXT


_VK_PERIOD = 0xBE
_VK_SLASH = 0xBF
_VK_2 = 0x32
_VK_DELETE = 0x2E
_VK_Z = 0x5A


def us_layout(vk: int, shift: bool) -> str:
    """A US keyboard for the keys these tests press."""
    if 0x41 <= vk <= 0x5A:
        letter = chr(vk)
        return letter if shift else letter.lower()
    return {
        _VK_SPACE: " ", _VK_PERIOD: ">" if shift else ".", _VK_SLASH: "?" if shift else "/",
        _VK_2: "@" if shift else "2",
    }.get(vk, "")


@pytest.fixture
def typing_memory(desktop: Desktop) -> PasteMemory:
    memory = PasteMemory(lambda: desktop.window, lambda: desktop.clicks, _OWN_TAG, us_layout)
    memory.set_hotkeys([_HOTKEY, _SECOND_HOTKEY])
    return memory


def type_text(memory: PasteMemory, text: str) -> None:
    for character in text:
        shifted = character.isupper() or character in "?@>"
        if shifted:
            press(memory, _VK_LSHIFT)
        vk = {" ": _VK_SPACE, ".": _VK_PERIOD, "/": _VK_SLASH, "?": _VK_SLASH, "@": _VK_2}.get(
            character, ord(character.upper()),
        )
        press(memory, vk)
        release(memory, vk)
        if shifted:
            release(memory, _VK_LSHIFT)


class TestFollowingTyping:
    def test_keeps_up_with_letters_typed_after_a_paste(self, typing_memory):
        typing_memory.remember("Send it to ")

        type_text(typing_memory, "Omar")

        assert typing_memory.context().before == "Send it to Omar"

    def test_backspace_takes_the_last_character_off(self, typing_memory):
        typing_memory.remember("Okay. ")

        press(typing_memory, _VK_BACK)
        press(typing_memory, _VK_BACK)
        type_text(typing_memory, "?")

        assert typing_memory.context().before == "Okay?"

    def test_remembers_what_was_typed_when_nothing_was_pasted_yet(self, typing_memory):
        type_text(typing_memory, "the admin password")

        assert typing_memory.context().before == "the admin password"

    def test_typing_after_a_click_starts_over_from_the_new_caret(self, typing_memory, desktop):
        typing_memory.remember("first message ")
        desktop.clicks += 1

        type_text(typing_memory, "tobias")

        assert typing_memory.context().before == "tobias"

    def test_keeps_only_the_context_width_of_a_long_run_of_typing(self, typing_memory):
        type_text(typing_memory, "word " * 3000)

        before = typing_memory.context().before
        assert len(before) == CONTEXT_CHARS
        assert before.endswith("word word ")

    @pytest.mark.parametrize("vk", [_VK_RETURN, _VK_LEFT, _VK_DELETE], ids=["enter", "an arrow", "delete"])
    def test_forgets_on_a_key_that_moves_or_sends_the_text(self, typing_memory, vk):
        type_text(typing_memory, "hello")

        press(typing_memory, vk)

        assert typing_memory.context() == NO_CONTEXT

    def test_forgets_on_a_ctrl_shortcut_even_one_that_types_a_letter(self, typing_memory):
        type_text(typing_memory, "hello")

        press(typing_memory, _VK_LCONTROL)
        press(typing_memory, _VK_Z)

        assert typing_memory.context() == NO_CONTEXT

    def test_forgets_letters_another_program_injects(self, typing_memory):
        type_text(typing_memory, "hello")

        press(typing_memory, _VK_A, flags=_INJECTED)

        assert typing_memory.context() == NO_CONTEXT

    def test_backspacing_everything_away_knows_nothing(self, typing_memory):
        type_text(typing_memory, "ab")

        for _ in range(5):
            press(typing_memory, _VK_BACK)

        assert typing_memory.context() == NO_CONTEXT


class TestSpacingAfterTypingIntoAnUnreadableBox:
    def dictate(self, memory: PasteMemory, text: str) -> str:
        read = read_or_remember(lambda: NO_CONTEXT, memory, lambda: None)
        fitted = fit_to_context(text, read())
        memory.remember(fitted)
        return fitted

    def test_puts_a_space_before_a_dictation_that_follows_a_typed_word(self, typing_memory):
        type_text(typing_memory, "tobias")

        assert self.dictate(typing_memory, "Can we somehow just tell Rafael. ") == " can we somehow just tell Rafael. "

    def test_puts_a_space_after_retyping_a_character_that_was_backspaced(self, typing_memory):
        self.dictate(typing_memory, "Check the admin passwords. ")
        for _ in range(3):
            press(typing_memory, _VK_BACK)
        type_text(typing_memory, "d")

        assert self.dictate(typing_memory, "How about this? ") == " how about this? "

    def test_glues_nothing_after_a_typed_slash(self, typing_memory):
        type_text(typing_memory, "github.com/")

        assert self.dictate(typing_memory, "HuzPro") == "HuzPro"


class TestKeysThatLeaveTheCaretAlone:
    def test_keeps_the_paste_across_the_hotkey_that_starts_the_next_dictation(
        self, memory,
    ):
        memory.remember("okay")

        press_hotkey(memory)
        press_hotkey(memory)

        assert memory.context().before == "okay"

    def test_keeps_the_paste_across_every_other_dictation_shortcut(self, memory):
        memory.remember("okay")

        press(memory, _VK_F13)
        release(memory, _VK_F13)

        assert memory.context().before == "okay"

    def test_keeps_the_paste_across_its_own_ctrl_v(self, memory):
        memory.remember("okay")

        press(memory, _VK_LCONTROL, flags=_INJECTED, extra=_OWN_TAG)
        press(memory, _VK_V, flags=_INJECTED, extra=_OWN_TAG)

        assert memory.context().before == "okay"

    @pytest.mark.parametrize("vk", [_VK_LSHIFT, _VK_LCONTROL, _VK_CAPITAL])
    def test_keeps_the_paste_when_only_a_modifier_is_pressed(self, memory, vk):
        memory.remember("okay")

        press(memory, vk)
        release(memory, vk)

        assert memory.context().before == "okay"


class TestReadOrRemember:
    def test_uses_a_successful_read_without_waiting(self, memory):
        waits: list[None] = []
        read = CaretContext("Hello ", "", "")

        context = read_or_remember(lambda: read, memory, lambda: waits.append(None))

        assert context() == read
        assert waits == []

    def test_reads_once_more_after_a_short_wait(self, memory):
        reads = iter([NO_CONTEXT, CaretContext("Hello ", "", "")])
        waits: list[None] = []

        context = read_or_remember(
            lambda: next(reads), memory, lambda: waits.append(None),
        )

        assert context() == CaretContext("Hello ", "", "")
        assert len(waits) == 1

    def test_a_selection_outside_the_field_goes_straight_to_the_last_paste(self, memory):
        memory.remember("Ok, ")
        waits: list[None] = []

        context = read_or_remember(
            lambda: SELECTION_OUTSIDE_FIELD, memory, lambda: waits.append(None),
        )

        assert context() == CaretContext("Ok, ", "", "")
        assert waits == []

    def test_only_a_dictation_into_a_password_box_is_marked_as_one_to_keep_nowhere(self, memory):
        reads = iter([PASSWORD_BOX, CaretContext("Hello ", "", "")])
        waits: list[None] = []
        context = read_or_remember(lambda: next(reads), memory, lambda: waits.append(None))
        marked = []
        for _ in range(2):
            begin_trace()
            context()
            marked.append((end_trace().secret, memory.in_password_box))

        assert marked == [(True, True), (False, False)]
        assert waits == []

    def test_what_was_said_into_a_password_box_stays_one_to_keep_nowhere_when_it_is_typed_into_another_box(self, memory):
        context = read_or_remember(lambda: CaretContext("Hello ", "", ""), memory, lambda: None)
        begin_trace().secret = True

        assert context() == CaretContext("Hello ", "", "")

        assert end_trace().secret and memory.in_password_box

    def test_what_was_typed_or_pasted_into_a_password_box_does_not_change_the_next_dictation_into_it(self, typing_memory):
        type_text(typing_memory, "correct")

        context = read_or_remember(lambda: PASSWORD_BOX, typing_memory, lambda: None)

        assert fit_to_context("Horse battery. ", context()) == "Horse battery. "

    def test_falls_back_to_the_last_paste_when_both_reads_fail(self, memory):
        memory.remember("okay")

        context = read_or_remember(lambda: NO_CONTEXT, memory, lambda: None)

        assert context() == CaretContext("okay", "", "")

    def test_reports_no_context_when_the_box_is_unreadable_and_memory_is_stale(
        self, memory,
    ):
        memory.remember("okay")
        press(memory, _VK_A)

        context = read_or_remember(lambda: NO_CONTEXT, memory, lambda: None)

        assert context() == NO_CONTEXT


class TestReadingsThatDisagreeWithTheLastPaste:
    def read_after_pasting(self, memory: PasteMemory, pasted: str, read: CaretContext) -> CaretContext:
        memory.remember(pasted)
        return read_or_remember(lambda: read, memory, lambda: None)()

    @pytest.mark.parametrize(
        "read",
        [
            CaretContext("", "", "Editor content"),
            CaretContext("Some page text above the box.", "", ""),
            CaretContext("\ufeff", "", "\n"),
        ],
        ids=["an empty box with a label after it", "other text from the page", "an invisible marker only"],
    )
    def test_goes_by_the_last_paste_when_the_reading_does_not_end_with_it(self, memory, read):
        context = self.read_after_pasting(memory, "Pack the lantern, and ", read)

        assert context == CaretContext("Pack the lantern, and ", "", "")

    @pytest.mark.parametrize(
        ("pasted", "read_before"),
        [
            ("Pack the lantern, and ", "Pack the lantern, and "),
            ("Pack the lantern, and ", "Earlier line.\nPack the lantern, and"),
            ("Pack the lantern, and ", "Pack the lantern,\u00a0and\u00a0"),
            ("Don't wait for الطرد. ", "Don\u2019t wait for الطرد. "),
            ("naïve old mill ", "\ufeffnaïve old mill "),
            ("... ", "anything at all"),
        ],
        ids=[
            "the same text", "the trailing space dropped", "no-break spaces", "a curly apostrophe and Arabic",
            "an invisible marker in front", "a paste with no letters",
        ],
    )
    def test_keeps_a_reading_that_ends_with_the_letters_of_the_last_paste(self, memory, pasted, read_before):
        read = CaretContext(read_before, "", " and the rest.")

        assert self.read_after_pasting(memory, pasted, read) is read

    def test_keeps_a_reading_that_holds_a_selection(self, memory):
        read = CaretContext("", "old words", "")

        assert self.read_after_pasting(memory, "Pack the lantern, and ", read) is read

    def test_keeps_the_reading_once_a_click_may_have_moved_the_caret(self, memory, desktop):
        memory.remember("Pack the lantern, and ")
        desktop.clicks += 1
        read = CaretContext("Somewhere else entirely. ", "", "")

        assert read_or_remember(lambda: read, memory, lambda: None)() is read

    def test_a_long_run_of_dictations_into_a_box_that_reads_empty_stays_one_sentence(self, memory):
        context = read_or_remember(lambda: CaretContext("", "", "E"), memory, lambda: None)
        typed = ""
        for _ in range(2000):
            fitted = fit_to_context("And then the kettle ", context())
            memory.remember(fitted)
            typed += fitted

        assert typed == "And then the kettle " + "and then the kettle " * 1999


class TestDictatingIntoAnUnreadableBox:
    def dictate(self, memory: PasteMemory, text: str) -> str:
        read = read_or_remember(lambda: NO_CONTEXT, memory, lambda: None)
        fitted = fit_to_context(text, read())
        memory.remember(fitted)
        return fitted

    def test_spaces_and_lowercases_a_sentence_that_carries_on(self, memory):
        typed = self.dictate(memory, "okay") + self.dictate(memory, "Good luck. ")

        assert typed == "okay good luck. "

    def test_capitalises_after_a_finished_sentence(self, memory):
        typed = self.dictate(memory, "okay. ") + self.dictate(memory, "good luck. ")

        assert typed == "okay. Good luck. "

    def test_never_puts_a_space_at_the_start_of_the_first_dictation(self, memory):
        assert self.dictate(memory, "Good luck. ") == "Good luck. "

    def test_leaves_the_next_dictation_alone_after_the_user_clicks(
        self, memory, desktop,
    ):
        self.dictate(memory, "okay")
        desktop.clicks += 1

        assert self.dictate(memory, "Good luck. ") == "Good luck. "


class TestClicksOnTheRecordingPill:
    def test_a_click_on_the_pill_leaves_the_paste_in_place(self, memory, desktop):
        memory.remember("okay")
        memory.sync_clicks()

        desktop.clicks += 1
        memory.excuse_click()

        assert memory.context().before == "okay"

    def test_a_click_elsewhere_caught_by_a_frame_poll_is_never_excused(
        self, memory, desktop,
    ):
        memory.remember("okay")
        desktop.clicks += 1
        memory.sync_clicks()

        desktop.clicks += 1
        memory.excuse_click()

        assert memory.context() == NO_CONTEXT

    def test_polling_without_any_click_keeps_the_paste(self, memory):
        memory.remember("okay")

        for _ in range(1000):
            memory.sync_clicks()

        assert memory.context().before == "okay"

    def test_excusing_a_click_with_nothing_remembered_remembers_nothing(
        self, memory, desktop,
    ):
        desktop.clicks += 1

        memory.excuse_click()

        assert memory.context() == NO_CONTEXT


class TestTakeLastPaste:
    def test_claims_the_full_pasted_text_past_context_width_and_clears_it_once_claimed(
        self, memory,
    ):
        long_paste = "Grüße aus 東京, naïve café ✓ " * 120
        assert len(long_paste) > CONTEXT_CHARS
        memory.remember(long_paste)

        assert memory.peek_last_paste() == long_paste
        assert memory.take_last_paste() == long_paste
        assert memory.peek_last_paste() is None
        assert memory.take_last_paste() is None

    def test_taking_back_the_second_paste_restores_the_first_as_caret_context(
        self, memory,
    ):
        memory.remember("First sentence. ")
        memory.remember("Second sentence. ")

        assert memory.take_last_paste() == "Second sentence. "
        assert memory.context() == CaretContext("First sentence. ", "", "")
        assert memory.take_last_paste() is None

    @pytest.mark.parametrize(
        "action",
        ["type_letter", "backspace", "arrow", "ctrl_shortcut", "external_key", "click", "window"],
    )
    def test_invalidates_take_back_as_soon_as_the_user_types_clicks_or_moves(
        self, typing_memory, desktop, action,
    ):
        typing_memory.remember("Send it on Tuesday. ")

        if action == "type_letter":
            type_text(typing_memory, "x")
        elif action == "backspace":
            press(typing_memory, _VK_BACK)
        elif action == "arrow":
            press(typing_memory, _VK_LEFT)
        elif action == "ctrl_shortcut":
            press(typing_memory, _VK_LCONTROL)
            press(typing_memory, _VK_Z)
        elif action == "external_key":
            press(typing_memory, _VK_A, flags=_INJECTED)
        elif action == "click":
            desktop.clicks += 1
        elif action == "window":
            desktop.window = _BROWSER

        assert typing_memory.peek_last_paste() is None
        assert typing_memory.take_last_paste() is None

    def test_keeps_take_back_across_hotkeys_own_input_and_excused_pill_clicks(
        self, memory, desktop,
    ):
        memory.remember("Keep this ready. ")
        press_hotkey(memory)
        press(memory, _VK_LCONTROL, flags=_INJECTED, extra=_OWN_TAG)
        press(memory, _VK_V, flags=_INJECTED, extra=_OWN_TAG)
        desktop.clicks += 1
        memory.excuse_click()

        assert memory.take_last_paste() == "Keep this ready. "


class TestCaretContextPrefetcher:
    def test_reuses_prefetched_context_when_foreground_window_stays_the_same_and_discards_on_switch(
        self, memory, desktop,
    ) -> None:
        first = CaretContext("Already written ", "", "")
        stale = CaretContext("Stale window ", "", "")
        switched = CaretContext("New window ", "", "")
        responses = iter([first, stale, switched])
        done_second = threading.Event()

        def read() -> CaretContext:
            value = next(responses)
            if value is stale:
                done_second.set()
            return value

        prefetcher = CaretContextPrefetcher(read, lambda: desktop.window, memory.moves)
        context = read_or_remember(read, memory, lambda: None, prefetcher=prefetcher)

        prefetcher.start()
        assert context() is first

        prefetcher.start()
        assert done_second.wait(timeout=2.0)
        desktop.window = _BROWSER
        assert context() is switched

    @pytest.mark.parametrize("moves_on", ["with Tab", "with a click"])
    def test_a_password_box_reached_while_the_words_were_worked_out_is_seen(self, memory, desktop, moves_on) -> None:
        box = {"now": CaretContext("tobias", "", "")}
        read_the_name = threading.Event()

        def read() -> CaretContext:
            read_the_name.set()
            return box["now"]

        prefetcher = CaretContextPrefetcher(read, lambda: desktop.window, memory.moves)
        context = read_or_remember(read, memory, lambda: None, prefetcher=prefetcher)
        prefetcher.start()
        assert read_the_name.wait(timeout=2.0)

        if moves_on == "with Tab":
            press(memory, _VK_TAB)
        else:
            desktop.clicks += 1
        box["now"] = PASSWORD_BOX
        begin_trace()

        assert context() is PASSWORD_BOX
        assert end_trace().secret

    def test_letting_go_of_the_shortcut_does_not_make_the_paste_wait_for_a_second_reading(self, memory, desktop) -> None:
        reads: list[str] = []

        def read() -> CaretContext:
            reads.append(threading.current_thread().name)
            return CaretContext("Already written ", "", "")

        prefetcher = CaretContextPrefetcher(read, lambda: desktop.window, memory.moves)
        context = read_or_remember(read, memory, lambda: None, prefetcher=prefetcher)
        prefetcher.start()
        press_hotkey(memory)

        assert context().before == "Already written "
        assert [name.startswith("caret-prefetch") for name in reads] == [True]

    def test_a_box_that_reads_empty_at_first_is_read_again_before_the_paste_needs_it(self, memory, desktop) -> None:
        reads = iter([NO_CONTEXT, CaretContext("Pack the lantern ", "", "")])
        waits: list[str] = []
        read_again = threading.Event()

        def read() -> CaretContext:
            found = next(reads)
            if found != NO_CONTEXT:
                read_again.set()
            return found

        prefetcher = CaretContextPrefetcher(
            read_twice(read, lambda: waits.append("in the background")), lambda: desktop.window, memory.moves,
        )
        context = read_or_remember(read, memory, lambda: waits.append("in front of the paste"), prefetcher=prefetcher)

        prefetcher.start()
        assert read_again.wait(timeout=2.0)

        assert context().before == "Pack the lantern "
        assert waits == ["in the background"]

    def test_keeps_prefetched_context_across_long_transcriptions_while_window_and_caret_stay_put(
        self, memory, desktop,
    ) -> None:
        now = [100.0]
        stale_read = threading.Event()
        responses = iter([
            CaretContext("Prefetched ", "", ""),
            CaretContext("Stale ", "", ""),
            CaretContext("Expired fallback ", "", ""),
        ])

        def read() -> CaretContext:
            value = next(responses)
            if value.before == "Stale ":
                stale_read.set()
            return value

        prefetcher = CaretContextPrefetcher(
            read, lambda: desktop.window, memory.moves, clock=lambda: now[0],
        )
        context = read_or_remember(read, memory, lambda: None, prefetcher=prefetcher)

        prefetcher.start()
        now[0] += 15.0
        assert context().before == "Prefetched "

        prefetcher.start()
        assert stale_read.wait(timeout=2.0)
        now[0] += 61.0
        assert context().before == "Expired fallback "
