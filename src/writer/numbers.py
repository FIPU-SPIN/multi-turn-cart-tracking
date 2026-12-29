"""How quantities are said, and finding every quantity in a text."""
from __future__ import annotations

import random
import re
from dataclasses import dataclass

from sim.catalog import MEASURE_UNITS

_ONES = (
    "one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
    "fifteen sixteen seventeen eighteen nineteen"
).split()
_WORDS = {
    **{word: i for i, word in enumerate(_ONES, start=1)},
    "twenty": 20,
    **{f"twenty-{word}": 20 + i for i, word in enumerate(_ONES[:9], start=1)},
    "thirty": 30,
}
_IN_WORDS = {number: word for word, number in _WORDS.items()}

SPECIAL = {2: "a couple of", 6: "half a dozen", 12: "a dozen", 24: "two dozen"}
SPECIAL_SHARE = 1 / 3
ARTICLE_SHARE = 0.1  # each of "a" and "a single", for a quantity of 1

_word = "|".join(word.replace("-", "[- ]") for word in sorted(_WORDS, key=len, reverse=True))
_NUMBER = re.compile(
    rf"""\b(?:
    (?P<half>half[ ]a[ ]dozen|(?:a[ ])?half[- ]dozen)
    |(?P<two>(?:two|2)[ ]dozen)
    |(?P<dozen>(?:(?:a|one|1)[ ])?dozen)
    |(?P<couple>(?:a[ ])?couple(?:[ ]of)?)
    |(?P<single>(?:a[ ])?single)
    |(?P<digits>\d+)(?!\d|st\b|nd\b|rd\b|th\b)
    |(?P<word>{_word})\b
    )""",
    re.IGNORECASE | re.VERBOSE,
)
_FIXED = {"half": 6, "two": 24, "dozen": 12, "couple": 2, "single": 1}
# "the second one", "that one": here "one" is not a number.
_NOT_A_NUMBER = re.compile(
    r"\b(?:first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|\d+(?:st|nd|rd|th)"
    r"|that|this|which|another|other|last|the|same|no|each|every|any|previous|latest)\s$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Found:
    value: int
    start: int
    end: int


def in_words(number: int) -> str:
    return _IN_WORDS[number]


def find_numbers(text: str) -> list[Found]:
    found = []
    for match in _NUMBER.finditer(text):
        kind, said = match.lastgroup, match.group().lower()
        if said == "one" and _NOT_A_NUMBER.search(text[: match.start()]):
            continue
        if kind == "digits":
            value = int(said)
        elif kind == "word":
            value = _WORDS[said.replace(" ", "-")]
        else:
            value = _FIXED[kind]
        found.append(Found(value, match.start(), match.end()))
    return found


def choose_wording(
    number: int, unit: str | None, action: str, singular: bool, rng: random.Random
) -> str:
    """singular: whether "a" fits before the unit, or before the product if there is no unit."""
    if unit in ("g", "ml") or number not in _IN_WORDS:
        return str(number)
    measured = unit in MEASURE_UNITS
    if not measured and rng.random() < SPECIAL_SHARE:
        if number in SPECIAL and not (number == 2 and action == "update"):
            return SPECIAL[number]
    if number == 1 and singular and not measured and action != "update":
        draw = rng.random()
        if draw < 2 * ARTICLE_SHARE:
            return "a" if draw < ARTICLE_SHARE else "a single"
    return rng.choice((str(number), in_words(number)))
