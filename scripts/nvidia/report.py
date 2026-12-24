"""What scripts/check_nvidia.py found, in at most 80 lines of text to copy back."""

import collections
import itertools
import re
import statistics
from collections.abc import Iterator
from pathlib import Path

from scripts import check_npu as words

BLOCK_LINES = 80
COHERE, SPEAKERS = "Cohere", "the speaker engine"
ENGINES = {"qasr": "Qwen3-ASR", "npk": "Parakeet", "nd": SPEAKERS}
BEHIND = {"cohere": COHERE, "nano": COHERE, "ultra": "Parakeet", "phonon": "Parakeet"}  # the others are Qwen3-ASR's
# More than this isn't rounding any more: words and labels that differ from AMD's, and MB that ten loads leave behind.
# Reading along checks many words at once, which rounds differently than one by one: on AMD it changes 2 in 238.
# Live labels pass each small difference on to the next step: AMD's own two builds differ in 4% of them. Half of the
# meeting is silence, so an engine that hears nobody still has half of them right.
MOST_WORDS_APART, MOST_LABELS_APART, MOST_LEFT_BEHIND = 0.02, 0.1, 64
MOST_MISHEARD = 0.5  # of the words, where there is no text of AMD's


class Report:
    """The findings in words, and which of the engines they speak against."""

    def __init__(
        self, card: dict | None, results: dict[str, list[dict]], amd: dict, said: dict[str, str], about: dict[str, str],
    ) -> None:
        self._card, self._results, self._amd, self._spoken, self._about = card, results, amd, said, about
        clips = [fact for fact in results.get("clips", []) if "clip" in fact]
        self._lengths = {fact["clip"]: fact["seconds"] for fact in clips}
        self._other_sound = [fact["clip"] for fact in clips if amd["clips"].get(fact["clip"]) != fact["sound"]]
        self._wrong: dict[str, list[str]] = {engine: [] for engine in (COHERE, *ENGINES.values())}
        self._tried: set[str] = set()
        self._nonsense: set[str] = set()
        self._unchecked: list[str] = []
        self._collect_failures()
        self._body = [
            *self._speech("COHERE 2.0", "cohere", "cohere"), *self._habits("cohere-habits", COHERE), *self._second_reader("second-reader"),
            *self._speech("COHERE 2.0 NANO", "nano", "nano"),
            *self._speech("COHERE 2.0 WITH AS LITTLE MEMORY AS A 4 GB CARD HAS LEFT", "cohere-small", "cohere"), *self._second_reader("cohere-small"),
            *self._speech("QWEN3-ASR", "qwen", "qwen"), *self._no_copy(), *self._habits("qwen-habits"),
            *self._speech("QWEN3-ASR WITH AS LITTLE MEMORY AS A 4 GB CARD HAS LEFT", "qwen-small", "qwen"), *self._habits("qwen-small-habits"),
            *self._speech("QWEN3-ASR WITH 4 GB FREE, only the longest clips", "qwen-4gb", "qwen"),
            *self._speech("PARAKEET ULTRA", "ultra", "ultra"), *self._speech("PHONON 2.5", "phonon", "phonon"),
            *self._labelled("SPEAKERS", "speakers"), *self._together(), *self._speech("JAIS-ASR", "jais", "jais"),
        ] if card else []

    def anything_wrong(self) -> bool:
        return any(self._wrong.values()) or bool(self._unchecked)

    def lines(self) -> list[str]:
        """At most 80, the first of which says whether the engines work."""
        wrong = [f"{engine}: {what}" for engine, whats in self._wrong.items() for what in whats]
        troubles = [*(["WHAT WENT WRONG", *wrong] if wrong else []),
                    *(["NOT CHECKED", *self._unchecked] if self._unchecked else [])]
        lines = [self._headline(), *self._top(), *self._body]
        room = BLOCK_LINES - len(lines)
        if len(troubles) > room:
            troubles = [*troubles[:room - 1], f"and {len(troubles) - room + 1} more, in report.txt"]
        return [_without_paths(line)[:180] for line in lines + troubles]

    def _headline(self) -> str:
        if self._card is None:
            fine = "Building the engines, starting them, fetching and packing all worked." if not self.anything_wrong() \
                else "Something before that went wrong too, see below."
            return f"There is no NVIDIA card in this computer, so no engine was tried on one. {fine}"
        states = ", ".join(f"{engine} {self._state(engine)}" for engine in self._wrong)
        return f"Skryb's engines on a {self._card['name']}: {states}."

    def _state(self, engine: str) -> str:
        if engine in self._tried - self._nonsense:
            return "works, with trouble (see below)" if self._wrong[engine] else "works"
        return "does NOT work" if self._wrong[engine] else "was NOT TRIED"

    def _top(self) -> Iterator[str]:
        yield self._about["run"]
        if card := self._card:
            yield f"Card: {card['chip']}, {card['total']} MB, {card['free']} free, driver {card['driver']} for CUDA {card['cuda']}"
        built = [f"{fact['built']} {fact['seconds']} s" for fact in self._results.get("engines", []) if "built" in fact]
        yield f"Built: {', '.join(built) or 'nothing'}. Engine sources {self._is_amds('sources', self._about['sources'])}"
        checks: dict[str, list[str]] = {}
        for fact in self._results.get("card", []):
            if "checked" in fact:
                checks.setdefault("passed" if fact["passed"] else fact["said"], []).append(ENGINES[fact["checked"]])
        yield "Compared with the processor: " + ("; ".join(f"{', '.join(who)}: {what}" for what, who in checks.items()) or "nothing")
        packs = [(fact["model"], fact["pack"]) for facts in self._results.values() for fact in facts if fact.get("pack")]
        yield "Packed models: " + (", ".join(f"{name} {self._is_amds('packs', pack, name)}" for name, pack in packs) or "none")
        if self._other_sound:
            yield f"Clips that came out different from the ones on AMD, so not compared: {', '.join(self._other_sound)}"

    def _is_amds(self, what: str, here: str, name: str | None = None) -> str:
        there = self._amd[what] if name is None else self._amd[what].get(name)
        return "as on AMD" if here == there else "NOT as on AMD"

    def _collect_failures(self) -> None:
        steps: dict[tuple[str, str], list[str]] = {}
        for part, facts in self._results.items():
            for fact in facts:
                if "left_out" in fact:
                    self._unchecked.append(f"{part}, {fact['why']}")
                elif "failed" in fact:
                    steps.setdefault((part, " ".join(fact["why"].split())), []).append(fact["failed"])
                elif fact.get("passed") is False and self._card:
                    self._wrong[ENGINES[fact["checked"]]].append(f"refuses this card. {fact['said']}")
        for (part, why), failed in steps.items():
            more = f" and {len(failed) - 1} more" if len(failed) > 1 else ""
            engine, what = _engine_behind(part, failed[0]), f"{part}, {failed[0]}{more}: {why}"
            self._unchecked.append(what) if engine is None else self._wrong[engine].append(what)

    def _speech(self, title: str, part: str, model: str) -> list[str]:
        facts, engine = self._results.get(part, []), BEHIND.get(model, "Qwen3-ASR")
        alone, theirs = _reads(facts, "alone"), _reads(self._amd["shipped"][model], "alone")
        if not alone:
            return []
        self._tried.add(engine)
        if theirs:
            lines = self._like_amd(title, part, engine, model, alone)
        else:
            misheard = _words_apart(self._spoken, alone)
            lines = [f"{title}: read {len(alone)} clips. There is no text of AMD's for it, but {misheard:.1%} of the words "
                     "aren't as they were said"]
            if misheard > MOST_MISHEARD:
                self._nonsense.add(engine)
                self._wrong[engine].append(f"{part}, {misheard:.1%} of the words aren't as they were said")
        if makers := {name: fact["makers"] for name, fact in alone.items() if "makers" in fact}:
            unlike, on_amd = _words_apart(makers, alone), _words_apart(makers, theirs)
            lines.append(f"  The maker's {len(makers)} clips in 14 languages: {unlike:.1%} of the words aren't the ones the maker's own "
                         f"program writes, {on_amd:.1%} on AMD")
            if unlike > on_amd + MOST_WORDS_APART:
                self._wrong[engine].append(f"{part}, {unlike:.1%} of the words aren't the ones the maker's own program writes")
        loaded, end = _fact(facts, "loaded"), _fact(facts, "memory_most")
        guesses = {True: ", guesses ahead", False: ", doesn't guess ahead"}.get(end.get("guesses"), "") if engine == "Qwen3-ASR" else ""
        speed, amd_speed = self._ten_seconds(alone), self._ten_seconds(theirs)
        amds = "" if amd_speed == "?" else f" (AMD{', without guessing ahead,' if guesses else ''} {amd_speed})"
        speed = "" if speed == "?" else f". A 10-second clip takes {speed}{amds}"
        lines.append(f"  Loaded in {loaded.get('loaded', '?')} s, memory {loaded.get('memory', '?')} MB, at most "
                     f"{end.get('memory_most', '?')}{guesses}{speed}")
        return lines

    def _like_amd(self, title: str, part: str, engine: str, model: str, alone: dict[str, dict]) -> list[str]:
        theirs = _reads(self._amd["shipped"][model], "alone")
        plain = theirs | _reads(self._amd["plain"][model], "alone")
        clips, different = self._compare(alone, theirs)
        also = len(clips) - len(self._compare(alone, plain)[1])
        lines = [f"{title}: the same text as on AMD in {len(clips) - len(different)} of {len(clips)} clips, "
                 f"as AMD's plain arithmetic in {also}"]
        if different:
            lines.append(f"  First difference: {first_difference(different[0], alone[different[0]], theirs[different[0]])}")
        apart = _words_apart({name: theirs[name]["text"] for name in clips}, alone)
        if apart > MOST_WORDS_APART:
            self._nonsense.add(engine)
            self._wrong[engine].append(f"{part}, {apart:.1%} of the words differ from AMD's")
        named, named_different = self._compare(
            _reads(self._results[part], "names"), _reads(self._amd["shipped"][model], "names"))
        with_names = f". With names the same in {len(named) - len(named_different)} of {len(named)}" if named else ""
        if any(name in self._spoken for name in clips):
            lines.append(f"  Words not as they were said: {_words_apart(self._spoken, alone):.1%} here, "
                         f"{_words_apart(self._spoken, {name: theirs[name] for name in clips}):.1%} on AMD{with_names}")
        return lines

    def _compare(self, here: dict[str, dict], there: dict[str, dict]) -> tuple[list[str], list[str]]:
        """The clips both have read, and the ones among them that came out different."""
        both = [name for name in here if name in there and name not in self._other_sound]
        return both, [name for name in both if _tokens(here[name]) != _tokens(there[name])]

    def _ten_seconds(self, reads: dict[str, dict]) -> str:
        times = [fact["seconds"] for name, fact in reads.items() if 8 <= self._lengths.get(name, 0) <= 12]
        return f"{statistics.median(times):.2f} s" if times else "?"

    def _no_copy(self) -> Iterator[str]:
        without = _reads(self._results.get("qwen-no-copy", []), "alone")
        clips, different = self._compare(without, _reads(self._results.get("qwen", []), "alone"))
        if clips:
            yield (f"  Without the copy that guesses ahead: the same text in {len(clips) - len(different)} of {len(clips)}, "
                   f"a 10-second clip takes {self._ten_seconds(without)}")

    def _second_reader(self, part: str) -> Iterator[str]:
        """Qwen3-ASR beside Cohere: its texts, or that it had no room and stayed away."""
        facts = self._results.get(part, [])
        asked, after = [fact for fact in facts if "second" in fact], _fact(facts, "left_by_second")
        if not asked or not after:
            return
        found = [fact for fact in asked if fact["text"]]
        beside = (f"Qwen3-ASR read {len(found)} of {len(asked)} clips again beside it, the first after {asked[0]['seconds']:.1f} s with its load, "
                  f"the next after {asked[1]['seconds']:.1f}, {max(fact['memory'] for fact in asked)} MB more for that") if found \
            else f"no room for Qwen3-ASR beside it, so its own text stays, after {max(fact['seconds'] for fact in asked):.2f} s"
        yield f"  {beside}. {after['left_by_second']} MB left behind, and it writes {'as before' if after['same'] else 'DIFFERENTLY'} after that"
        if after["left_by_second"] > MOST_LEFT_BEHIND or not after["same"]:
            self._wrong[COHERE].append(f"{part}, a second model beside it leaves memory behind or changes what it writes")

    def _habits(self, part: str, engine: str = "Qwen3-ASR") -> Iterator[str]:
        facts = self._results.get(part, [])
        if along := {fact["along"]: fact for fact in facts if "along" in fact}:
            same = sum(fact["text"] == fact["at_once"] for fact in along.values())
            apart = _words_apart({name: fact["at_once"] for name, fact in along.items()}, along)
            clip, first = next(iter(along.items()))
            yield (f"  Reading along: ends as if read at once in {same} of {len(along)} ({apart:.1%} of the words differ), and the "
                   f"last look at {clip} takes {first['seconds']:.2f} s instead of {first['fresh_seconds']:.2f}")
            if apart > MOST_WORDS_APART:
                self._wrong[engine].append(f"{part}, reading along changed {apart:.1%} of the words")
        cancelled, rested, loads = _fact(facts, "cancelled"), _fact(facts, "rested"), _fact(facts, "left_behind")
        if cancelled:
            yield (f"  Cancelled: stops after {cancelled['cancelled']:.2f} s, and the next clip is "
                   f"{'as before' if cancelled['same'] else 'DIFFERENT'}")
            if not cancelled["same"] or cancelled["cancelled"] > 1:
                self._wrong[engine].append(f"{part}, a cancelled run goes on for too long or spoils the next one")
        if lines := {fact["line"]: fact for fact in facts if "line" in fact}:
            same, took = sum(fact["text"] == fact["alone"] for fact in lines.values()), _fact(facts, "several")
            yield (f"  A file's lines, up to eight at once: the same text as one by one in {same} of {len(lines)}, all of them after "
                   f"{took['several']:.1f} s instead of {took['one_by_one']:.1f}, {took['memory']} MB more")
            apart = _words_apart({name: fact["alone"] for name, fact in lines.items()}, lines)
            if apart > MOST_WORDS_APART:
                self._wrong[engine].append(f"{part}, writing several lines at once changed {apart:.1%} of the words")
        if rested:
            yield f"  After 90 seconds of rest: {rested['rested']:.2f} s for the 10-second clip, {rested['usual']:.2f} before"
        if loads:
            yield f"  Loaded and freed ten times: {loads['load_seconds']} s each, {loads['left_behind']} MB left behind"
            if loads["left_behind"] > MOST_LEFT_BEHIND:
                self._wrong[engine].append(f"{part}, ten loads leave {loads['left_behind']} MB behind")

    def _labelled(self, title: str, part: str) -> Iterator[str]:
        theirs = {fact["meeting"]: fact for fact in self._amd["shipped"]["speakers"]}
        plain = theirs | {fact["meeting"]: fact for fact in self._amd["plain"]["speakers"]}
        found = [fact for fact in self._results.get(part, []) if "meeting" in fact]
        for at, fact in enumerate(found):
            self._tried.add(SPEAKERS)
            here, *amd = (_labels(build[fact["meeting"]]["labels"]) for build in ({fact["meeting"]: fact}, theirs, plain))
            same = max(alike(here, there) for there in amd)
            yield (f"{f'{title}: ' if not at else '  '}{fact['meeting']}: {same:.1%} of the labels as on AMD, whose two builds agree on "
                   f"{alike(*amd):.1%}, {len(set(here) - {-1})} speakers, {fact['seconds']:.1f} s for {fact['sound_seconds']} s of sound "
                   f"(AMD {theirs[fact['meeting']]['seconds']:.1f}), slowest step {fact['slowest']:.2f} s, {fact['memory']} MB")
            if same < 1 - MOST_LABELS_APART:
                self._nonsense.add(SPEAKERS)
                self._wrong[SPEAKERS].append(f"{part}, {fact['meeting']}, {1 - same:.1%} of the labels differ from AMD's")

    def _together(self) -> Iterator[str]:
        facts = self._results.get("together", [])
        clips, different = self._compare(_reads(facts, "alone"), _reads(self._results.get("qwen", []), "alone"))
        alone = {fact["meeting"]: fact["labels"] for fact in self._results.get("speakers", []) if "meeting" in fact}
        labelled = [fact for fact in facts if "meeting" in fact]
        if clips and labelled:
            same = sum(fact["labels"] == alone.get(fact["meeting"]) for fact in labelled)
            yield (f"BOTH AT ONCE: the same text as alone in {len(clips) - len(different)} of {len(clips)} clips, the same speakers in "
                   f"{same} of {len(labelled)}. A 10-second clip takes {self._ten_seconds(_reads(facts, 'alone'))}, "
                   f"the slowest live step {max(fact['slowest'] for fact in labelled if fact['meeting'] == 'live'):.2f} s")


def _engine_behind(part: str, step: str) -> str | None:
    """The engine that a failed step speaks against; None where it only leaves something unchecked."""
    if part in ("packages", "clips") or part.startswith("model") or part == step == "engines":
        return None
    named = set(re.split(r"[ ,_-]+", f"{part} {step}"))
    if named & {"cohere", "nano", "second"}:
        return COHERE
    if named & {"ultra", "phonon", "npk"}:  # "engines, building npk_cuda.so" too
        return "Parakeet"
    return SPEAKERS if named & {"speakers", "nd", "live", "finished"} else "Qwen3-ASR"


def _fact(facts: list[dict], key: str) -> dict:
    return next((fact for fact in facts if key in fact), {})


def _reads(facts: list[dict], run: str) -> dict[str, dict]:
    return {fact["clip"]: fact for fact in facts if fact.get("run") == run}


def _tokens(fact: dict) -> list[str]:
    return fact.get("tokens", fact["text"]).split()


def _words_apart(texts: dict[str, str], reads: dict[str, dict]) -> float:
    """The share of the words in *texts* that *reads* has differently."""
    clips = [name for name in reads if name in texts]
    return (sum(words._word_errors(texts[name], reads[name]["text"]) for name in clips)
            / max(1, sum(len(words._words(texts[name])) for name in clips)))


def first_difference(clip: str, here: dict, there: dict) -> str:
    at = _where_apart(_tokens(here), _tokens(there))
    ours, theirs = here["text"].split(), there["text"].split()
    word = _where_apart(ours, theirs)
    if word is None:
        return f"{clip}, token {at + 1}, which reads the same"
    shown = [" ".join(text[max(0, word - 1):word + 3]) or "nothing" for text in (ours, theirs)]
    return f"{clip}, token {at + 1}: \"{shown[0]}\" here, \"{shown[1]}\" on AMD"


def alike(here: list[int], there: list[int]) -> float:
    """The share of the labels that say the same, whichever number each speaker got: that is chance."""
    pairs = collections.Counter(zip(here, there))
    speakers = sorted({*here, *there} - {-1})
    best = max(sum(count for (one, other), count in pairs.items() if named.get(one, one) == other)
               for named in (dict(zip(speakers, order)) for order in itertools.permutations(speakers)))
    return best / max(len(here), len(there), 1)


def run_lengths(labels: list[int]) -> str:
    """"-1x120 0x340": 1.2 seconds of silence, then the first speaker for 3.4."""
    return " ".join(f"{who}x{len(list(steps))}" for who, steps in itertools.groupby(labels))


def _labels(runs: str) -> list[int]:
    return [int(who) for who, steps in (run.split("x") for run in runs.split()) for _ in range(int(steps))]


def _where_apart(ours: list[str], theirs: list[str]) -> int | None:
    return next((at for at, (one, other) in enumerate(itertools.zip_longest(ours, theirs)) if one != other), None)


def _without_paths(line: str) -> str:
    """Folder names can hold somebody's name."""
    return re.sub(r"(?<![\w.])(?:[A-Za-z]:)?(?:[\\/][\w.+-]+)+[\\/]", "", line.replace(str(Path.home()), ""))
