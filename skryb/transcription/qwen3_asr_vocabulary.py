"""The pieces Qwen3-ASR and Jais-ASR read and write words in, from the ``tokenizer.json`` of their download.

The ``tokenizers`` library takes 0.4 s to read that file, and nothing else in Skryb runs meanwhile, the microphone and the shortcut
included. Most of it is the list of the pieces that are joined and in which order. Their numbers say the same, so it isn't read here.
"""

import json
import re
import unicodedata
from collections.abc import Iterable, Iterator
from itertools import pairwise
from pathlib import Path
from typing import Any

from skryb.core.exceptions import TranscriptionError

# A piece has a letter for each byte: the one Latin-1 has where that can be seen, the others from U+0100 on.
_SEEN = {*range(0x21, 0x7F), *range(0xA1, 0xAD), *range(0xAE, 0x100)}
_LETTERS = {byte: chr(byte) for byte in _SEEN} | {
    byte: chr(0x100 + number) for number, byte in enumerate(byte for byte in range(0x100) if byte not in _SEEN)
}
_BYTES = {ord(letter): chr(byte) for byte, letter in _LETTERS.items()}
# How each of the two cuts a text into words, by the pattern in its file. In ours a character stands for its kind: L for a letter,
# M for a mark on one, N for a number, n for the end of a line, s for other white space than " ", and . for everything else.
_IN_THE_FILE = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?%s| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
_BY_KIND = r"[ s.M]?%s| ?[.M]+n*|[ sn]*n+|[ sn]+(?![LMN.])|[ sn]+"
_WORDS = {
    _IN_THE_FILE % r"\p{L}+|\p{N}": re.compile(_BY_KIND % "L+|N"),
    _IN_THE_FILE % r"(?:\p{L}|\p{M}|\u200C|\u200D)+|\p{N}{1,3}": re.compile(_BY_KIND % "[LM]+|N{1,3}"),
}
_SHORT_FORM = re.compile("'(?:s|t|re|ve|m|ll|d)", re.IGNORECASE)
_NO_PIECE = 1 << 31
# Under 20 ms on GitHub's machines.
_BYTES_AT_ONCE = 250_000


class _Kinds(dict[int, str]):
    """The kind of each character, as ``str.translate`` asks for it."""

    def __missing__(self, code: int) -> str:
        kind = unicodedata.category(chr(code))[0]
        self[code] = kind = "s" if kind == "Z" else kind if kind in "LMN" else "."
        return kind


_KINDS = _Kinds({
    ord(character): kind for characters, kind in ((" ", " "), ("\r\n", "n"), ("\t\v\f\x85", "s"), ("\u200c\u200d", "M"))
    for character in characters
})


class Vocabulary:
    """Text to the numbers of its pieces, and back: the same ones as the library's."""

    def __init__(self, snapshot: Path) -> None:
        raw = (snapshot / "tokenizer.json").read_bytes()  # others go on while this waits for the disk
        try:
            self._read(raw)
        except ValueError as exc:
            raise TranscriptionError(
                "The model is damaged. Delete it on the Model page, then download it again or pick another one."
            ) from exc

    def _read(self, raw: bytes) -> None:
        if not raw.endswith(b"\n}"):
            raise ValueError("tokenizer.json has lost its end")
        self._marks = {mark["content"]: mark["id"] for mark in _part(raw, "added_tokens", "normalizer")}
        self._words = _WORDS[_part(raw, "pre_tokenizer", "post_processor")["pretokenizers"][0]["pattern"]["Regex"]]
        self._numbers = _all_numbers(raw)
        self._pieces = {number: piece for piece, number in (self._numbers | self._marks).items()}
        self._any_mark = re.compile("|".join(map(re.escape, sorted(self._marks, key=len, reverse=True))))

    def encode(self, text: str) -> list[int]:
        numbers, at = [], 0
        for mark in self._any_mark.finditer(text):
            numbers += self._encoded(text[at:mark.start()])
            numbers.append(self._marks[mark[0]])
            at = mark.end()
        return numbers + self._encoded(text[at:])

    def decode(self, numbers: Iterable[int]) -> str:
        return in_bytes("".join(self._pieces.get(number, "") for number in numbers)).decode("utf-8", "replace")

    def _encoded(self, text: str) -> list[int]:
        return [number for word in self._cut(unicodedata.normalize("NFC", text)) for number in self._joined(word)]

    def _cut(self, text: str) -> Iterator[str]:
        kinds, at = text.translate(_KINDS), 0
        while found := _SHORT_FORM.match(text, at) or self._words.match(kinds, at):
            yield text[at:found.end()]
            at = found.end()

    def _joined(self, word: str) -> list[int]:
        """The pieces of *word*. It starts as single bytes, and the two neighbours that make the piece with the lowest number are
        joined, until none make one."""
        parts = [_LETTERS[byte] for byte in word.encode()]
        made = self._made_by_neighbours(parts)
        while made and (lowest := min(made)) != _NO_PIECE:
            at = made.index(lowest)
            parts[at:at + 2] = [parts[at] + parts[at + 1]]
            beside = max(0, at - 1)
            made[beside:at + 2] = self._made_by_neighbours(parts[beside:at + 2])
        return [self._numbers[part] for part in parts]

    def _made_by_neighbours(self, parts: list[str]) -> list[int]:
        return [self._numbers.get(first + second, _NO_PIECE) for first, second in pairwise(parts)]


def in_bytes(pieces: str) -> bytes:
    """What the letters of a piece, or of several one after the other, stand for."""
    return pieces.translate(_BYTES).encode("latin-1")


def _part(raw: bytes, name: str, following: str) -> Any:
    """What the file says for *name*, up to *following*."""
    start = raw.index(f'"{name}":'.encode()) + len(name) + 3
    return json.loads(raw[start:raw.index(f'"{following}":'.encode(), start)].rstrip(b", \r\n\t"))


def _all_numbers(raw: bytes) -> dict[str, int]:
    """The number of each piece, read some lines at a time so that others get a turn. A piece may be called "merges", too, but no
    list follows it."""
    at, end = raw.index(b'"vocab":') + len(b'"vocab":'), raw.rindex(b'"merges": [')
    numbers: dict[str, int] = {}
    while at < end:
        cut = raw.find(b"\n", at + _BYTES_AT_ONCE, end)
        cut = cut if cut > 0 else end
        numbers |= json.loads(b"{" + raw[at:cut].strip(b"{}, \r\n\t") + b"}")
        at = cut
    return numbers
