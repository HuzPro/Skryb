"""Build ``skryb/output/word_alternatives.zlib`` from permissive public corpora.

Inputs (downloaded into ``--corpora-dir`` if absent):
- CMU Pronouncing Dictionary (cmudict, BSD-2-Clause)
- OpenSLR 11 LibriSpeech 3-gram LM (3-gram.pruned.3e-7.arpa.gz, Public Domain)
- SymSpell English unigram and bigram frequency lists (MIT; Google Books Ngram, CC BY 3.0)
"""

import argparse
import gzip
import json
import math
import re
import struct
import urllib.request
import zlib
from collections import defaultdict
from pathlib import Path

_SOURCES = {
    "cmudict.dict": "https://raw.githubusercontent.com/cmusphinx/cmudict/master/cmudict.dict",
    "symspell_unigrams.txt": "https://raw.githubusercontent.com/wolfgarbe/SymSpell/master/SymSpell/frequency_dictionary_en_82_765.txt",
    "symspell_bigrams.txt": "https://raw.githubusercontent.com/wolfgarbe/SymSpell/master/SymSpell/frequency_bigramdictionary_en_243_342.txt",
    "3-gram.pruned.3e-7.arpa.gz": "https://www.openslr.org/resources/11/3-gram.pruned.3e-7.arpa.gz",
}

PHONEME_CODE = {
    "AA": "A", "AE": "a", "AH": "u", "AO": "O", "AW": "W", "AY": "Y",
    "B": "b", "CH": "C", "D": "d", "DH": "D", "EH": "e", "ER": "R",
    "EY": "E", "F": "f", "G": "g", "HH": "h", "IH": "i", "IY": "I",
    "JH": "J", "K": "k", "L": "l", "M": "m", "N": "n", "NG": "N",
    "OW": "o", "OY": "Q", "P": "p", "R": "r", "S": "s", "SH": "S",
    "T": "t", "TH": "T", "UH": "U", "UW": "w", "V": "v", "W": "V",
    "Y": "y", "Z": "z", "ZH": "Z",
}

NEAR_HOMOPHONE_GROUPS: tuple[tuple[str, ...], ...] = (
    ("affect", "effect"),
    ("accept", "except"),
    ("then", "than"),
    ("loose", "lose"),
    ("complement", "compliment"),
    ("advice", "advise"),
    ("device", "devise"),
    ("breath", "breathe"),
    ("cloth", "clothe"),
    ("quiet", "quite"),
    ("desert", "dessert"),
    ("later", "latter"),
    ("moral", "morale"),
    ("personal", "personnel"),
    ("ensure", "insure"),
    ("adapt", "adopt"),
    ("allusion", "illusion"),
    ("elicit", "illicit"),
    ("eminent", "imminent"),
    ("precede", "proceed"),
    ("persecute", "prosecute"),
    ("farther", "further"),
    ("formally", "formerly"),
    ("angel", "angle"),
    ("dairy", "diary"),
    ("wander", "wonder"),
    ("were", "we're", "where"),
    ("your", "you're"),
    ("its", "it's"),
    ("whose", "who's"),
    ("there", "their", "they're"),
    ("two", "to", "too"),
    ("for", "four", "fore"),
    ("our", "hour", "are"),
    ("off", "of"),
    ("conscious", "conscience"),
    ("statue", "stature", "statute"),
    ("metal", "medal"),
    ("pedal", "petal", "peddle"),
    ("lightning", "lightening"),
    ("lightning", "lighting"),
    ("capital", "capitol"),
    ("council", "counsel"),
    ("principal", "principle"),
    ("stationary", "stationery"),
    ("discrete", "discreet"),
    ("cite", "site", "sight"),
    ("write", "right", "rite"),
    ("buy", "by", "bye"),
    ("know", "no"),
    ("weather", "whether"),
    ("cache", "cash"),
    ("brake", "break"),
    ("piece", "peace"),
    ("hear", "here"),
    ("bare", "bear"),
    ("pair", "pear", "pare"),
    ("wait", "weight"),
    ("flour", "flower"),
    ("board", "bored"),
    ("lead", "led"),
    ("read", "red"),
    ("one", "won"),
    ("eight", "ate"),
)

_COMMON_CONTRACTIONS = frozenset({
    "they're", "you're", "it's", "who's", "we're", "there's", "where's",
    "he's", "she's", "that's", "what's", "let's", "here's",
    "don't", "can't", "won't", "isn't", "aren't", "wasn't", "weren't",
    "i'm", "i'll", "i've", "i'd", "we'll", "we've", "we'd",
    "you'll", "you've", "you'd", "they'll", "they've", "they'd",
})

_BLOCKED_HOMOPHONES = frozenset({
    "mon", "tue", "thu", "fri",
    "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "oct", "nov", "dec",
    "noe", "waite", "wright", "fer", "kash", "luce", "leed", "sait", "bord",
    "tew", "pease", "bi", "cy", "st", "rd", "nd", "th", "dr", "mr", "mrs", "ms", "jr", "sr", "vs", "etc",
    "tho", "thru", "u", "ur", "r", "y", "aah", "ooh", "uh", "um", "hm", "mm", "er", "eh",
    "al", "ed", "em", "en", "ex", "la", "le", "ma", "pa", "re", "se", "si", "te", "ti", "ye",
    "co", "de", "di", "du", "el", "es", "et", "fa", "fe", "fi", "fo", "fu", "ga", "ge", "gi", "gu",
    "ha", "ho", "hu", "ja", "je", "ji", "jo", "ju", "ka", "ke", "ki", "ko", "ku", "li", "lo", "lu",
    "mi", "mo", "mu", "na", "ne", "ni", "nu", "pe", "pi", "po", "pu", "ra", "ri", "ro", "ru",
    "sa", "su", "ta", "tu", "va", "ve", "vi", "vo", "vu", "wa", "wi", "wo", "wu", "ya", "yi", "yo", "yu",
    "za", "ze", "zi", "zo", "zu",
    "b", "c", "d", "e", "f", "g", "h", "j", "k", "l", "m", "n", "o", "p", "q", "s", "t", "v", "w", "x", "z",
    "les", "des", "der", "das", "ein", "une", "von", "van",
    "che", "chi", "con", "del", "las", "los", "por", "que", "sur", "una", "uno",
    "lee", "wei", "wu", "xu", "don", "jon", "ron", "dan", "ben", "ken", "len", "sam", "tim", "tom", "jim",
    "joe", "ann", "kim", "kay", "fay", "ray", "jay", "lou", "mac", "max", "ned", "ted",
    "russ", "ross", "kyle", "lyle", "neal", "neil", "owen", "paul", "pete", "todd", "troy", "walt", "webb",
    "kahn", "kohn", "cohn", "cohen", "kerr", "burr", "carr", "barr", "dunn", "finn", "gill",
    "holt", "howe", "hull", "kemp", "kidd", "koch", "lang", "lewis", "lynn", "mann", "mays",
    "nash", "ness", "pratt", "pugh", "quinn", "reid", "ryan", "sims", "wong", "york",
    "greene", "browne", "clarke", "hayes", "byrne",
    "meed", "lief", "ween", "yore", "knave", "hie", "caye", "quoin", "sough", "o'er", "nigh",
})

_REDUCED_SKIP = {
    ("for", "fR"), ("for", "fr"), ("for", "frR"),
    ("to", "tu"), ("to", "ti"),
    ("the", "Du"), ("the", "Di"),
    ("a", "u"), ("of", "uv"), ("and", "un"), ("or", "R"), ("our", "Ar"),
    ("are", "R"), ("her", "R"), ("your", "yR"), ("you're", "yR"),
    ("been", "bin"), ("from", "frum"), ("into", "intu"), ("some", "sum"),
}

_NUMBER_WORDS = frozenset({
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
    "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen",
    "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety", "hundred", "thousand",
})


def _fetch_missing(corpora_dir: Path) -> None:
    corpora_dir.mkdir(parents=True, exist_ok=True)
    for name, url in _SOURCES.items():
        dest = corpora_dir / name
        if dest.exists():
            continue
        req = urllib.request.Request(url, headers={"User-Agent": "Skryb-asset-builder/1.0"})
        with urllib.request.urlopen(req, timeout=120) as resp:
            dest.write_bytes(resp.read())


def _encode_pron(phones: list[str]) -> str:
    return "".join(PHONEME_CODE[re.sub(r"[012]", "", p)] for p in phones)


def build(corpora_dir: Path, output_path: Path) -> None:
    _fetch_missing(corpora_dir)

    sym_uni: dict[str, int] = {}
    sym_total = 0
    for line in (corpora_dir / "symspell_unigrams.txt").read_text(encoding="utf-8-sig").splitlines():
        parts = line.strip().split()
        if len(parts) == 2:
            word, count = parts[0].lower(), int(parts[1])
            sym_uni[word] = count
            sym_total += count

    sym_bi: dict[tuple[str, str], int] = {}
    sym_bi_left: defaultdict[str, int] = defaultdict(int)
    for line in (corpora_dir / "symspell_bigrams.txt").read_text(encoding="utf-8-sig").splitlines():
        parts = line.strip().split()
        if len(parts) == 3:
            w1, w2, count = parts[0].lower(), parts[1].lower(), int(parts[2])
            sym_bi[(w1, w2)] = count
            sym_bi_left[w1] += count

    arpa_uni: dict[str, float] = {}
    arpa_bow: dict[str, float] = {}
    arpa_bi: dict[tuple[str, str], float] = {}
    section = 0
    with gzip.open(corpora_dir / "3-gram.pruned.3e-7.arpa.gz", "rt", encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            if stripped == "\\1-grams:":
                section = 1
                continue
            if stripped == "\\2-grams:":
                section = 2
                continue
            if stripped == "\\3-grams:":
                break
            if section == 1:
                parts = stripped.split("\t")
                if len(parts) >= 2:
                    word = parts[1].lower()
                    arpa_uni[word] = float(parts[0])
                    if len(parts) >= 3:
                        arpa_bow[word] = float(parts[2])
            elif section == 2:
                parts = stripped.split("\t")
                if len(parts) >= 2:
                    pair = parts[1].lower().split()
                    if len(pair) == 2:
                        arpa_bi[(pair[0], pair[1])] = float(parts[0])

    word_all_prons: dict[str, list[str]] = defaultdict(list)
    variant = re.compile(r"\(\d+\)$")
    for line in (corpora_dir / "cmudict.dict").read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        parts = line.split()
        word = variant.sub("", parts[0]).lower()
        if not re.fullmatch(r"[a-z][a-z']*", word):
            continue
        if word.endswith("'s") and word not in _COMMON_CONTRACTIONS:
            continue
        code = _encode_pron(parts[1:])
        if (word, code) in _REDUCED_SKIP:
            continue
        if code not in word_all_prons[word]:
            word_all_prons[word].append(code)

    curated_words = {word for group in NEAR_HOMOPHONE_GROUPS for word in group}
    vocab_words: set[str] = set()
    for word in word_all_prons:
        if word in curated_words or word in _NUMBER_WORDS or word in _COMMON_CONTRACTIONS:
            vocab_words.add(word)
        elif sym_uni.get(word, 0) >= 1_200_000:
            vocab_words.add(word)
        elif arpa_uni.get(word, -99.0) >= -5.5 and sym_uni.get(word, 0) >= 200_000:
            vocab_words.add(word)

    def blended_uni(word: str) -> float:
        arpa = arpa_uni.get(word)
        sym_count = sym_uni.get(word)
        sym_lp = math.log10(sym_count / sym_total) if sym_count else None
        if arpa is not None and sym_lp is not None:
            return 0.55 * arpa + 0.45 * sym_lp
        if arpa is not None:
            return arpa
        if sym_lp is not None:
            return sym_lp
        return -7.5

    pron_to_homophones: defaultdict[str, list[str]] = defaultdict(list)
    for word in vocab_words:
        if word in _BLOCKED_HOMOPHONES:
            continue
        is_modern = (
            word in curated_words
            or word in _COMMON_CONTRACTIONS
            or (sym_uni.get(word, 0) >= 1_200_000 and word in arpa_uni and arpa_uni[word] >= -5.9)
            or sym_uni.get(word, 0) >= 12_000_000
        )
        if not is_modern:
            continue
        for code in word_all_prons[word]:
            if word in ("for", "to", "a", "of", "the", "and", "or", "our", "your", "you're") and code != word_all_prons[word][0] and len(code) <= 2:
                continue
            pron_to_homophones[code].append(word)

    homophone_sets: dict[str, list[str]] = {}
    confusable_words: set[str] = set()
    for code, members in pron_to_homophones.items():
        if len(members) >= 2:
            ranked = sorted(members, key=lambda word: -blended_uni(word))
            homophone_sets[code] = ranked
            confusable_words.update(ranked)

    near_map: defaultdict[str, list[str]] = defaultdict(list)
    for group in NEAR_HOMOPHONE_GROUPS:
        for word in group:
            confusable_words.add(word)
            for other in group:
                if other != word and other not in near_map[word]:
                    near_map[word].append(other)
    confusable_words.update(_NUMBER_WORDS)

    left_of: defaultdict[str, list[tuple[str, float]]] = defaultdict(list)
    right_of: defaultdict[str, list[tuple[str, float]]] = defaultdict(list)
    seen_bi: set[tuple[str, str]] = set()

    for (w1, w2), lp in arpa_bi.items():
        if w1 in confusable_words or w2 in confusable_words:
            if (w1, w2) in sym_bi and sym_bi_left[w1] > 0:
                sp = math.log10(sym_bi[(w1, w2)] / sym_bi_left[w1])
                lp = 0.65 * lp + 0.35 * sp
            if w2 in confusable_words:
                left_of[w2].append((w1, lp))
            if w1 in confusable_words:
                right_of[w1].append((w2, lp))
            seen_bi.add((w1, w2))

    for (w1, w2), count in sym_bi.items():
        if (w1, w2) in seen_bi:
            continue
        if w1 in confusable_words or w2 in confusable_words:
            if sym_bi_left[w1] <= 0:
                continue
            lp = math.log10(count / sym_bi_left[w1])
            if lp < -4.0:
                continue
            if w2 in confusable_words:
                left_of[w2].append((w1, lp))
            if w1 in confusable_words:
                right_of[w1].append((w2, lp))

    kept_bi_pairs: dict[tuple[str, str], int] = {}
    for w2, items in left_of.items():
        items.sort(key=lambda item: (item[0] != "<s>", -item[1]))
        for w1, lp in items[:100]:
            kept_bi_pairs[(w1, w2)] = max(-999, min(0, round(lp * 100)))
    for w1, items in right_of.items():
        items.sort(key=lambda item: (item[0] != "</s>", -item[1]))
        for w2, lp in items[:100]:
            kept_bi_pairs[(w1, w2)] = max(-999, min(0, round(lp * 100)))

    all_words = set(vocab_words) | {"<s>", "</s>"}
    for w1, w2 in kept_bi_pairs:
        all_words.add(w1)
        all_words.add(w2)
    word_list = sorted(all_words)
    if len(word_list) >= 65535:
        raise ValueError(f"Vocabulary too large for uint16 ids: {len(word_list)}")
    word_id = {word: index for index, word in enumerate(word_list)}

    meta = {
        "words": word_list,
        "prons": {word: word_all_prons[word] for word in vocab_words if word in word_all_prons},
        "hom": homophone_sets,
        "near": dict(near_map),
    }
    meta_bytes = json.dumps(meta, separators=(",", ":")).encode("utf-8")
    uni_arr = struct.pack(f"<{len(word_list)}h", *(max(-999, min(0, round(blended_uni(word) * 100))) for word in word_list))
    bow_arr = struct.pack(f"<{len(word_list)}h", *(max(-999, min(0, round(arpa_bow.get(word, -0.35) * 100))) for word in word_list))
    sorted_bi = sorted((word_id[w1], word_id[w2], score) for (w1, w2), score in kept_bi_pairs.items())
    bi_buf = bytearray(len(sorted_bi) * 6)
    pack_into = struct.Struct("<HHh").pack_into
    for idx, (left_id, right_id, score) in enumerate(sorted_bi):
        pack_into(bi_buf, idx * 6, left_id, right_id, score)

    header = struct.pack("<4sIIII", b"SKWA", len(meta_bytes), len(word_list), len(sorted_bi), 1)
    compressed = zlib.compress(header + meta_bytes + uni_arr + bow_arr + bytes(bi_buf), level=9)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(compressed)
    print(f"Wrote {output_path} ({len(compressed) / 1024:.1f} KB, {len(word_list)} words, {len(homophone_sets)} homophone groups, {len(sorted_bi)} bigrams)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpora-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("skryb/output/word_alternatives.zlib"))
    args = parser.parse_args()
    build(args.corpora_dir, args.output)


if __name__ == "__main__":
    main()
