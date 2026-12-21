"""Text normalisation used before computing WER (so casing/punctuation/number style
do not count as errors), similar in spirit to Whisper's English normaliser."""

from __future__ import annotations

import re
import unicodedata
from typing import List

_UNITS = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
    "seventeen eighteen nineteen".split())}
_TENS = {w: 10 * (i + 2) for i, w in enumerate("twenty thirty forty fifty sixty seventy eighty ninety".split())}
_SCALES = {"hundred": 100, "thousand": 1000, "million": 1_000_000, "billion": 1_000_000_000}

_SPELLINGS = {
    # British -> American and common variants
    "colour": "color", "colours": "colors", "favour": "favor", "favourite": "favorite", "honour": "honor",
    "neighbour": "neighbor", "neighbours": "neighbors", "labour": "labor", "humour": "humor",
    "centre": "center", "theatre": "theater", "metre": "meter", "metres": "meters", "realise": "realize",
    "recognise": "recognize", "organise": "organize", "grey": "gray", "travelling": "traveling",
    "travelled": "traveled", "cheque": "check", "defence": "defense", "offence": "offense",
    "okay": "ok", "o.k.": "ok", "mr": "mister", "mrs": "missus", "dr": "doctor", "st": "saint",
}

_CONTRACTIONS = [
    (r"\bwon't\b", "will not"), (r"\bcan't\b", "can not"), (r"\bcannot\b", "can not"), (r"\bain't\b", "is not"),
    (r"n't\b", " not"), (r"'re\b", " are"), (r"'ll\b", " will"), (r"'ve\b", " have"), (r"'m\b", " am"),
    (r"'d\b", " would"),
]

_FILLERS = {"um", "uh", "hmm", "mm", "mhm", "ah", "eh", "er", "erm", "uhm", "huh"}


def _kind(w: str):
    if w in _UNITS:
        v = _UNITS[w]
        return ("unit" if v < 10 else "teen"), v
    if w in _TENS:
        return "tens", _TENS[w]
    if w in _SCALES:
        return ("hundred" if w == "hundred" else "scale"), _SCALES[w]
    return None, None


def _words_to_numbers(words: List[str]) -> List[str]:
    """Convert spelled-out numbers to digits ("twenty five" -> "25", "one two" -> "1 2")."""
    out: List[str] = []
    i = 0
    while i < len(words):
        kind, val = _kind(words[i])
        if kind is None or kind in ("hundred", "scale"):
            out.append(words[i])
            i += 1
            continue
        total, current, last = 0, 0, None
        j = i
        while j < len(words):
            kind, val = _kind(words[j])
            if kind == "unit" and last in (None, "tens", "hundred", "scale"):
                current += val
            elif kind in ("teen", "tens") and last in (None, "hundred", "scale"):
                current += val
            elif kind == "hundred" and last in ("unit", "teen", "tens"):
                current *= 100
            elif kind == "scale" and last in ("unit", "teen", "tens", "hundred"):
                total += current * val
                current = 0
            elif words[j] == "and" and last in ("hundred", "scale") and j + 1 < len(words) and \
                    _kind(words[j + 1])[0] in ("unit", "teen", "tens"):
                j += 1
                continue
            else:
                break
            last = kind
            j += 1
        out.append(str(total + current))
        i = j
    return out


def _merge_digit_runs(words: List[str]) -> List[str]:
    """Join digits read one by one ("4 5 6" -> "456") and years ("19 90" -> "1990")."""
    out: List[str] = []
    digit_run: List[bool] = []  # out[k] consists only of single digits joined together
    for w in words:
        if out and w.isdigit() and out[-1].isdigit():
            if len(w) == 1 and digit_run[-1]:
                out[-1] += w
                continue
            if len(out[-1]) == 2 and len(w) == 2 and 10 <= int(out[-1]) <= 20 and not digit_run[-1]:
                out[-1] += w
                digit_run[-1] = False
                continue
        out.append(w)
        digit_run.append(w.isdigit() and len(w) == 1)
    return out


class EnglishTextNormalizer:
    def __init__(self, numbers: bool = True, remove_fillers: bool = True):
        self.numbers = numbers
        self.remove_fillers = remove_fillers

    def __call__(self, s: str) -> str:
        s = unicodedata.normalize("NFKC", s).lower()
        s = s.replace("\u2019", "'").replace("\u2018", "'")
        s = re.sub(r"[<\[][^>\]]*[>\]]", " ", s)  # [noise], <unk>
        s = re.sub(r"\(([^)]+?)\)", r" \1 ", s)
        for pat, rep in _CONTRACTIONS:
            s = re.sub(pat, rep, s)
        s = re.sub(r"(\d),(\d)", r"\1\2", s)  # 1,000 -> 1000
        s = re.sub(r"\$(\d+)", r"\1 dollars", s)
        s = re.sub(r"(\d+)%", r"\1 percent", s)
        s = s.replace("&", " and ")
        s = re.sub(r"(\d)\.(\d)", r"\1 point \2", s)
        s = re.sub(r"[-/]", " ", s)
        s = re.sub(r"'s\b", "s", s)
        s = re.sub(r"[^\w\s]", " ", s)
        s = re.sub(r"(\d)([a-z])", r"\1 \2", s)
        s = re.sub(r"([a-z])(\d)", r"\1 \2", s)
        words = [_SPELLINGS.get(w, w) for w in s.split()]
        if self.remove_fillers:
            words = [w for w in words if w not in _FILLERS]
        if self.numbers:
            words = _merge_digit_runs(_words_to_numbers(words))
        return " ".join(words)


class BasicTextNormalizer:
    def __call__(self, s: str) -> str:
        s = unicodedata.normalize("NFKC", s).lower()
        s = re.sub(r"[^\w\s']", " ", s)
        return " ".join(s.split())
