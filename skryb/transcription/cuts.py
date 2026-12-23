"""A recording too long for one go is read in parts, and a model begins and ends each of them like a finished text. Where a
sentence went on across the cut, a full stop and a capital came into the middle of it."""

import re
from collections.abc import Callable
from itertools import pairwise
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np

_AROUND = 5 * 16_000  # with 3 s on each side, the words at the cut weren't heard again at every tenth
_WORDS_AROUND, _FEWEST_ALIKE = 4, 4


def mended(texts: "list[str]", parts: "list[np.ndarray]", read: "Callable[[np.ndarray, int], str]") -> list[str]:
    """The *texts* of *parts*, where each meets the next with the mark and the capital that *read* hears there.

    It is given the sound from 5 s before the cut to 5 s after it, and a number of its own for it, below zero. Where the words at
    the cut aren't in what it hears, they stay as they are. No word changes.
    """
    import numpy as np

    texts = list(texts)
    for at, (one, other) in enumerate(pairwise(parts[:len(texts)])):
        before, after = texts[at], texts[at + 1]
        if " " in before and after:  # a language written without spaces has no words to look for
            heard = read(np.concatenate([one[-_AROUND:], other[:_AROUND]]), -1 - at)
            texts[at], texts[at + 1] = _met(before, after, heard)
    return texts


def _met(before: str, after: str, heard: str) -> tuple[str, str]:
    ours, others, words = before.split(), after.split(), heard.split()
    back, on = [_bare(word) for word in reversed(ours[-_WORDS_AROUND:])], [_bare(word) for word in others[:_WORDS_AROUND]]
    bare = [_bare(word) for word in words]

    def alike(at: int) -> int:
        return sum(map(str.__eq__, reversed(bare[:at]), back)) + sum(map(str.__eq__, bare[at:], on))

    meet = max((at for at in range(1, len(bare)) if bare[at - 1:at + 1] == [*back[:1], *on[:1]]), key=alike, default=0)
    if not meet or alike(meet) < _FEWEST_ALIKE:
        return before, after
    return " ".join([*ours[:-1], words[meet - 1]]), " ".join([words[meet], *others[1:]])


def _bare(word: str) -> str:
    return re.sub(r"[^\w']", "", word.casefold())
