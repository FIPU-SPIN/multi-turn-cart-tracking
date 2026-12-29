import random
import re

import pytest

from sim.catalog import load_catalog
from writer.noise import SLANG, known_words, lexical
from writer.numbers import _WORDS

CATALOGS = [load_catalog(f"data/catalog/{name}.json") for name in ("train", "heldout")]
PRODUCTS = [product for catalog in CATALOGS for product in catalog]
KNOWN = known_words(PRODUCTS)
TEXT = "Please add twenty-four jars of cheddar cheese to my basket, don't forget!"


def keeps(clean, noisy):
    """Whether noisy is clean without some of its vowels."""
    at = 0
    for letter in clean:
        if at < len(noisy) and noisy[at] == letter:
            at += 1
        elif letter not in "aeiou":
            return False
    return at == len(noisy)


def runs(text, n=4000):
    rng = random.Random(1)
    return [lexical(text, KNOWN, rng) for _ in range(n)]


def test_only_case_punctuation_vowels_and_slang_change():
    clean = "please add twenty four jars of cheddar cheese to my basket dont forget".split()
    for noisy in runs(TEXT, 300):
        words = noisy.split()
        assert len(words) - len(clean) in (0, 1)
        assert all(keeps(a, b) and b for a, b in zip(clean, words))
        assert all(a == b for a, b in zip(clean, words) if len(a) <= 3)
        assert words[len(clean):] in ([], *([word] for word in SLANG))


def test_the_rates_are_those_of_the_noisy_paper():
    noisy = [text.split() for text in runs("purchase seventeen lettuce basket")]
    changed = sum(a != b for words in noisy for a, b in zip("purchase seventeen lettuce basket".split(), words))
    assert abs(changed / (4 * len(noisy)) - 0.18) < 0.015
    assert abs(sum(len(words) == 5 for words in noisy) / len(noisy) - 0.29) < 0.03


def test_brand_and_number_digits_survive():
    assert all("500 g" in text for text in runs("Add 500 g flour.", 50))


def test_a_noisy_word_is_never_another_known_word():
    rng = random.Random(2)
    words = {w for p in PRODUCTS for w in re.findall(r"[a-z]+", p.name)} | {w for w in _WORDS if "-" not in w}
    for word in sorted(words):
        for _ in range(40):
            first = lexical(word, KNOWN, rng).split()[0]
            assert first == word or first not in KNOWN, (word, first)


def test_number_words_stay_apart():
    rng = random.Random(3)
    forms = {}
    for word in (w for w in _WORDS if "-" not in w):
        for _ in range(200):
            forms.setdefault(lexical(word, KNOWN, rng).split()[0], set()).add(word)
    assert all(len(sources) == 1 for sources in forms.values())


@pytest.mark.parametrize("text, expected", [("AA batteries", "aa"), ("usb-c cable", "usb-c|sb-c")])
def test_names_with_marks_stay_readable(text, expected):
    assert all(noisy.split()[0] in expected.split("|") for noisy in runs(text, 30))


def test_a_noisy_word_keeps_at_least_three_letters():
    """"undo" as "nd" or "four" as "fr" could not be understood."""
    rng = random.Random(3)
    for _ in range(400):
        for word in lexical("undo four raise edit also take", frozenset(), rng).split()[:6]:
            assert len(word) >= 3
