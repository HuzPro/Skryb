from dataclasses import replace
from pathlib import Path

import pytest

from skryb.output.caret_context import CaretContext
from skryb.output.dictionary_config import DictionaryConfig
from skryb.output.text_pipeline import TextPipeline
from skryb.people.repick import Repick, correction_pair, repick, suggest_correction, suggest_heard_as
from skryb.people.terms import Suggestion, Term, load_people, update_people

_PEOPLE = (Term("Mikaela"), Term("Skryb", note="the app I'm building"), Term("Michaela"), Term("Odile", heard_as=("Odeel",)))


def _dictated(text: str, before: str, selected: str, after: str = "") -> tuple[str, list[Repick]]:
    picks: list[Repick] = []
    pipeline = TextPipeline.for_batch(
        DictionaryConfig(), caret_context=lambda: CaretContext(before, selected, after), terms=_PEOPLE, on_repick=picks.append,
    )
    return pipeline.process(text), picks


def test_re_dictating_a_name_over_itself_picks_the_other_person_with_that_name() -> None:
    picked = repick("Mikaela. ", "Mikaela ", _PEOPLE)
    assert picked == Repick("Michaela. ", ("Mikaela",), "Michaela")


def test_doing_it_again_cycles_back_to_the_first_spelling() -> None:
    picked = repick("Mikaela.", "Michaela", _PEOPLE)
    assert picked is not None and picked.text == "Mikaela." and picked.written == "Mikaela"


def test_an_entry_dictated_over_itself_becomes_the_ordinary_word_the_model_heard() -> None:
    picked = repick("Scribe.", "Skryb", _PEOPLE)
    assert picked is not None and picked.text == "scribe." and picked.written is None


def test_the_ordinary_word_dictated_over_itself_becomes_the_entry_and_is_suggested_as_heard_as() -> None:
    picked = repick("Scribe. ", "scribe ", _PEOPLE)
    assert picked == Repick("Skryb. ", ("Scribe",), "Skryb")


def test_two_people_with_one_name_cycle_between_them_whatever_third_spelling_the_model_wrote() -> None:
    first = repick("Mikayla.", "Michaela", _PEOPLE)
    second = repick("Mikayla.", "Mikayla", _PEOPLE)
    assert first is not None and first.text == "Mikaela."
    assert second is not None and second.text == "Mikaela."


def test_a_heard_as_spelling_in_the_selection_counts_as_its_entry() -> None:
    picked = repick("Odeel", "Odeel", _PEOPLE)
    assert picked is not None and picked.written == "Odile"


def test_a_possessive_keeps_its_s() -> None:
    picked = repick("Mikaela's.", "Mikaela's ", _PEOPLE)
    assert picked is not None and picked.text == "Michaela's."


@pytest.mark.parametrize(("text", "selected"), [
    ("Mikaela said hi.", "Mikaela "),
    ("Michaela's.", "Michaela "),
    ("the the", "the the"),
    ("Mikaela", "Mikaela and Michaela and Odile too"),
    ("Mikaela", ""),
    ("...", "Mikaela"),
    ("Skryb", "Skryb"),
    ("Rafferty.", "Rafferty "),
])
def test_dictating_something_else_or_over_nothing_known_is_left_alone(text: str, selected: str) -> None:
    assert repick(text, selected, _PEOPLE) is None


def test_with_no_list_nothing_is_re_picked() -> None:
    assert repick("Mikaela.", "Mikaela ", ()) is None


def test_the_re_pick_keeps_the_double_clicked_selections_trailing_space_and_mid_sentence_case() -> None:
    text, picks = _dictated("Mikaela.", "I sent it to ", "Mikaela ", "yesterday.")
    assert text == "Michaela "
    assert [pick.written for pick in picks] == ["Michaela"]


def test_the_entry_keeps_its_capital_when_it_replaces_the_ordinary_word_mid_sentence() -> None:
    text, _picks = _dictated("Scribe.", "I opened ", "scribe ", "again.")
    assert text == "Skryb "


def test_the_ordinary_word_takes_lower_case_mid_sentence_and_a_capital_at_a_sentence_start() -> None:
    assert _dictated("Scribe.", "I opened ", "Skryb ", "again.")[0] == "scribe "
    assert _dictated("Scribe.", "Done. ", "Skryb ", "is open.")[0] == "Scribe "


def test_a_dictation_with_no_selection_is_never_re_picked() -> None:
    text, picks = _dictated("Thanks.", "Done. ", "", "")
    assert text == "Thanks. "
    assert picks == []


_SWAPPED = (
    Term("Skryb", note="the app I'm building", heard_as=("scribe",), phonetic=True),
    Term("Katryna", heard_as=("Katrina",), phonetic=True),
    Term("Catrina", phonetic=True),
)


def _dictated_with_swaps(text: str, before: str, selected: str, after: str = "") -> str:
    pipeline = TextPipeline.for_batch(
        DictionaryConfig(), caret_context=lambda: CaretContext(before, selected, after), terms=_SWAPPED,
    )
    return pipeline.process(text)


def test_the_ordinary_word_picked_over_an_entry_is_not_swapped_back_by_its_heard_as_spelling() -> None:
    assert _dictated_with_swaps("Scribe.", "We built ", "Skryb", ". ") == "scribe"
    assert _dictated_with_swaps("scribe.", "It works.  ", "Skryb", ". ") == "Scribe"
    assert _dictated_with_swaps("Scribe.", "I opened ", "Skryb ", "again.") == "scribe "


def test_the_other_person_picked_is_not_swapped_back_by_the_first_ones_sounds_alike() -> None:
    assert _dictated_with_swaps("Catrina.", "I sent it to ", "Catrina ", "yesterday.") == "Katryna "
    assert _dictated_with_swaps("Katryna.", "I sent it to ", "Katryna ", "yesterday.") == "Catrina "


def test_an_entry_the_model_wrote_over_itself_becomes_the_ordinary_word_it_is_heard_as() -> None:
    assert _dictated_with_swaps("Skryb.", "We built ", "Skryb", ". ") == "scribe"


def test_a_dictation_over_no_selection_still_has_its_heard_as_spellings_swapped() -> None:
    assert _dictated_with_swaps("We built a scribe.", "", "", "") == "We built a Skryb. "


def test_re_picks_become_suggestions_once_for_each_spelling_dictated_over(tmp_path: Path) -> None:
    path = tmp_path / "people.json"
    update_people(path, lambda people: replace(people, terms=_PEOPLE))

    suggest_heard_as(path, Repick("Skryb ", ("Scribe",), "Skryb"))
    suggest_heard_as(path, Repick("Skryb ", ("scribe",), "Skryb"))
    suggest_heard_as(path, Repick("Michaela ", ("Mikaela",), "Michaela"))
    suggest_heard_as(path, Repick("scribe ", ("Skryb",), None))

    assert load_people(path).suggestions == (Suggestion("scribe", "Skryb", 2),)


def test_short_clip_mishearings_of_a_known_term_snap_cleanly_to_its_written_form() -> None:
    terms = (
        Term("Kestrel"),
        Term("Qwen", heard_as=("Quinn",)),
        Term("Jean-Luc"),
        Term("Mikaela"),
        Term("Michaela"),
    )

    assert repick("Kestril.", "Castrol ", terms) == Repick("Kestrel.", ("Kestril", "Castrol"), "Kestrel")
    assert repick("Kestril.", "kestrel ", terms) == Repick("Kestrel.", ("Kestril",), "Kestrel")
    assert repick("Michaela.", "Mikala ", terms) == Repick("Michaela.", ("Mikala",), "Michaela")
    assert repick("Quin.", "Quin ", terms) == Repick("Qwen.", ("Quin",), "Qwen")
    assert repick("Jean Luc.", "Jean Luc ", terms) == Repick("Jean-Luc.", ("Jean Luc",), "Jean-Luc")
    assert repick("The Kestril.", "the Castrol ", terms) == Repick("The Kestrel.", ("Kestril", "Castrol"), "Kestrel")


def test_repick_never_hijacks_unrelated_short_ordinary_replacements_or_zero_metaphone_words() -> None:
    terms = (Term("Dave"), Term("Slack"), Term("Nadia"), Term("東京"))

    assert repick("Dev.", "W ", terms) is None
    assert repick("Slick.", "smooth ", terms) is None
    assert repick("Nada.", "nothing ", terms) is None
    assert repick("W.", "東京", terms) is None


@pytest.mark.parametrize(
    ("before", "selected", "raw", "fitted", "terms", "expected"),
    [
        ("We use ", "cloud ", "Kestrel.", "Kestrel ", (Term("Kestrel"),), ("cloud", "Kestrel")),
        ("Tell the ", "rep ", "Account Manager.", "Account Manager ", (), ("rep", "Account Manager")),
        ("Open ", "get hub ", "GitHub.", "GitHub ", (), ("get hub", "GitHub")),
        ("Call the ", "a pie ", "API.", "API ", (), ("a pie", "API")),
        ("We met ", "Tarik ", "Tariq.", "tariq ", (), ("Tarik", "Tariq")),
        ("We met ", "Tarik's ", "Tariq's.", "tariq's ", (), ("Tarik", "Tariq")),
        ("Ship ", "the cloud ", "The Kestrel.", "the Kestrel ", (), ("cloud", "Kestrel")),
        ("Use ", "pie test ", "pytest.", "pytest ", (), ("pie test", "pytest")),
        ("Run ", "quinn three ", "Qwen3-ASR.", "Qwen3-ASR ", (), ("quinn three", "Qwen3-ASR")),
        ("Deploy to ", "cube ", "K8s.", "K8s ", (), ("cube", "K8s")),
        ("Open ", "north wind ", "Northwind.", "northwind ", (), ("north wind", "northwind")),
        ("Visit ", "zurich ", "Zürich.", "Zürich ", (Term("Zürich"),), ("zurich", "Zürich")),
        ("Check ", "see eye ", "CI/CD.", "CI/CD ", (), ("see eye", "CI/CD")),
        ("Run ", "node ", "node.js.", "node.js ", (), ("node", "node.js")),
    ],
)
def test_correction_pair_detects_likely_asr_corrections(
    before: str, selected: str, raw: str, fitted: str, terms: tuple[Term, ...], expected: tuple[str, str],
) -> None:
    assert correction_pair(CaretContext(before, selected, ""), raw, fitted, terms) == expected


@pytest.mark.parametrize(
    ("before", "selected", "raw", "fitted", "terms"),
    [
        ("Check your ", "DMs", "Messages.", "messages", ()),
        ("About an ", "R ", "Hour.", "hour ", ()),
        ("Ask the ", "W ", "Dev.", "dev ", ()),
        ("Ask ", "Mikaela", "The temporary dev.", "the temporary dev", (Term("Mikaela"),)),
        ("Ask ", "the temporary dev ", "Mikaela.", "Mikaela ", (Term("Mikaela"),)),
        ("Pick ", "this ", "These.", "these ", ()),
        ("Tea ", "and ", "In.", "in ", ()),
        ("Use ", "this ", "Kestrel.", "Kestrel ", (Term("Kestrel"),)),
        ("We use ", "kestrel ", "Kestrel.", "Kestrel ", (Term("Kestrel"),)),
        ("Done. ", "Good ", "Better.", "Better ", ()),
        ("I have a ", "good ", "Better.", "better ", ()),
        ("Open the ", "file ", "Files.", "files ", ()),
        ("Make a ", "plan ", "Play.", "play ", ()),
        ("Row ", "3", "Two.", "2", ()),
        ("Done. ", "We went to the store", "They stayed at home.", "They stayed at home", ()),
        ("Open ", "old link ", "https://example.com", "https://example.com ", ()),
        ("I ", "cannot ", "Can't.", "can't ", ()),
        ("Take the ", "first ", "2nd.", "2nd ", ()),
        ("See ", "the cat ", "The dog.", "the dog ", ()),
    ],
)
def test_correction_pair_ignores_prose_rewrites_function_words_inflections_and_case_only_edits(
    before: str, selected: str, raw: str, fitted: str, terms: tuple[Term, ...],
) -> None:
    assert correction_pair(CaretContext(before, selected, ""), raw, fitted, terms) is None


def test_suggest_correction_records_brand_new_terms_in_people_json(tmp_path: Path) -> None:
    path = tmp_path / "people.json"

    suggest_correction(path, "cloud", "Kestrel")
    suggest_correction(path, "cloud", "Kestrel")
    suggest_correction(path, "rep", "Account Manager")

    assert load_people(path).suggestions == (
        Suggestion("cloud", "Kestrel", 2),
        Suggestion("rep", "Account Manager", 1),
    )
