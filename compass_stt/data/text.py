"""Text corpus utilities: turning raw books into clean training sentences."""

from __future__ import annotations

import random
import re
from typing import Iterable, List

_ALLOWED = re.compile(r"^[A-Za-z0-9 ,.;:?!'\"\-()$%&]+$")
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[\"'A-Z0-9])")


def _strip_gutenberg_boilerplate(text: str) -> str:
    # drop license blocks and headers between "*** START" / "*** END" markers and similar
    text = re.sub(r"^.*\*\*\*.*$", " ", text, flags=re.M)
    return text


def clean_sentence(s: str) -> str:
    s = s.replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"')
    s = s.replace("--", ", ").replace("_", "")
    s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(r"\s+([,.;:?!])", r"\1", s)
    s = re.sub(r",\s*,", ",", s)
    # unbalanced quotes / brackets are noise for speech: drop quotes, keep words
    s = s.replace('"', "")
    if s.count("(") != s.count(")"):
        s = s.replace("(", "").replace(")", "")
    return s.strip(" ,;:")


def sentences_from_text(text: str, min_words: int = 3, max_words: int = 32) -> List[str]:
    text = _strip_gutenberg_boilerplate(text)
    # paragraphs -> sentences
    paragraphs = re.split(r"\n\s*\n", text)
    out: List[str] = []
    for para in paragraphs:
        para = " ".join(para.split())
        if not para:
            continue
        for s in _SENT_SPLIT.split(para):
            s = clean_sentence(s)
            if not s or not _ALLOWED.match(s):
                continue
            words = s.split()
            if not (min_words <= len(words) <= max_words):
                continue
            letters = sum(c.isalpha() for c in s)
            if letters < 0.6 * len(s):
                continue
            upper = sum(c.isupper() for c in s)
            if upper > 0.3 * letters:  # headings, ALL CAPS
                continue
            if re.search(r"(gutenberg|ebook|copyright|www\.|http|\.txt|\.zip|chapter [ivxlc]+\b)", s, re.I):
                continue
            if s[-1] not in ".?!":
                s += "."
            s = s[0].upper() + s[1:]
            out.append(s)
    return out


def dedupe(items: Iterable[str]) -> List[str]:
    seen, out = set(), []
    for s in items:
        k = s.lower()
        if k not in seen:
            seen.add(k)
            out.append(s)
    return out


_ONES = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven",
         "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"]
_TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]


def number_to_words(n: int) -> str:
    if n < 20:
        return _ONES[n]
    if n < 100:
        return _TENS[n // 10] + ("" if n % 10 == 0 else "-" + _ONES[n % 10])
    if n < 1000:
        return _ONES[n // 100] + " hundred" + ("" if n % 100 == 0 else " and " + number_to_words(n % 100))
    if n < 1_000_000:
        return number_to_words(n // 1000) + " thousand" + ("" if n % 1000 == 0 else " " + number_to_words(n % 1000))
    return str(n)


_TEMPLATES = [
    "Please call me at {phone}.", "The meeting starts at {hour} o'clock.", "I paid {money} dollars for it.",
    "Turn left after {num} meters.", "The total comes to {money} dollars.", "Set a timer for {num} minutes.",
    "My order number is {digits}.", "We need {num} more chairs for the room.", "It was built in {year}.",
    "The temperature today is {num} degrees.", "Flight {digits} is now boarding at gate {num}.",
    "Remind me in {num} minutes to check the oven.", "There are {num} people waiting outside.",
    "Transfer {money} dollars to my savings account.", "The code is {digits}.",
    "Room {num} is on the second floor.", "Add {num} apples to the shopping list.",
]


def synthetic_command_sentences(n: int, seed: int = 0) -> List[str]:
    """Short everyday sentences with numbers, to cover digits/money/time in the vocabulary."""
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        t = rng.choice(_TEMPLATES)
        out.append(t.format(
            phone="-".join(str(rng.randint(100, 999)) for _ in range(2)) + "-" + str(rng.randint(1000, 9999)),
            hour=number_to_words(rng.randint(1, 12)),
            money=str(rng.randint(2, 999)),
            num=str(rng.randint(2, 120)),
            digits=str(rng.randint(100, 99999)),
            year=str(rng.randint(1800, 2030)),
        ))
    return out
