"""Noise tier 1, rebuilt from the noisy-parsing paper's published pairs.

Lowercase, no punctuation, vowels lost from some words, and sometimes slang at the end.
"""
from __future__ import annotations

import random
import re
from collections.abc import Iterable

from sim.catalog import COUNT_UNITS, SIZES, Product
from writer.numbers import _WORDS

WORD_SHARE = 0.18  # of words longer than 3 letters
SLANG_SHARE = 0.29
SLANG = ("pls", "thx", "asap", "rn")
VOWELS = "aeiou"
_COMMON = """a all also and another as at be but by can cart different drop each extra for forget
four from get give had have her here him his how if in instead into is it item items its just last
let like list make many me mine more my need never new no not of off old on one or order other our
out over please put remove same scratch set some take than thanks that the them then there these
they thing this those three to too two undo up us want was way what will with you your""".split()


def known_words(products: Iterable[Product]) -> frozenset[str]:
    """Words that a damaged word must not turn into."""
    texts = [*_WORDS, *SIZES, *COUNT_UNITS, *(unit + "s" for unit in COUNT_UNITS), *_COMMON, *SLANG]
    for product in products:
        texts += [product.name, *product.brands, *product.variants]
    words = {word for text in texts for word in re.findall(r"[a-z]+", text)}
    return frozenset(words | {word.removesuffix("s") for word in words})


def lexical(text: str, known: frozenset[str], rng: random.Random) -> str:
    text = text.lower().replace("\u2019", "'").replace("'", "")
    text = re.sub(r"(?<=[a-z])-(?=[a-z]{2})", " ", text)  # twenty-four, but usb-c stays
    text = re.sub(r"[^\w\s-]", " ", text)
    words = [_damage(word, known, rng) for word in text.split() if word.strip("-")]
    if rng.random() < SLANG_SHARE:
        words.append(rng.choice(SLANG))
    return " ".join(words)


def _damage(word: str, known: frozenset[str], rng: random.Random) -> str:
    vowels = [i for i, letter in enumerate(word) if letter in VOWELS]
    if len(word) <= 3 or not vowels or rng.random() >= WORD_SHARE:
        return word
    for _ in range(5):
        lost = set(rng.sample(vowels, rng.randint(1, len(vowels))))
        damaged = "".join(letter for i, letter in enumerate(word) if i not in lost)
        if len(damaged) >= 3 and damaged not in known:  # "undo" as "nd" could not be understood
            return damaged
    return word
