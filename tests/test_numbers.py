import random
from collections import Counter

import pytest

from writer.numbers import choose_wording, find_numbers, in_words


@pytest.mark.parametrize(
    "number, text", [(1, "one"), (12, "twelve"), (20, "twenty"), (24, "twenty-four"), (30, "thirty")]
)
def test_numbers_in_words(number, text):
    assert in_words(number) == text


@pytest.mark.parametrize(
    "text, expected",
    [
        ("Add 12 figs", [12]),
        ("Add twelve figs", [12]),
        ("add twenty four figs and Twenty-one limes", [24, 21]),
        ("a dozen eggs", [12]),
        ("one dozen eggs", [12]),
        ("half a dozen eggs", [6]),
        ("two dozen eggs", [24]),
        ("a couple of figs, a couple more", [2, 2]),
        ("a single fig", [1]),
        ("500g flour and 2kg figs", [500, 2]),
        ("make it 3, no, 5", [3, 5]),
        ("one fig", [1]),
        ("the second one, that one, this one, another one, the other one", []),
        ("the 2nd item", []),
        ("someone and everyone in Boston", []),
        ("no numbers", []),
    ],
)
def test_finds_every_number_and_nothing_else(text, expected):
    assert [found.value for found in find_numbers(text)] == expected


def test_every_wording_is_found_again():
    rng = random.Random(1)
    for number in [*range(1, 31), 100, 550, 1000]:
        for _ in range(20):
            wording = choose_wording(number, None, "add", True, rng)
            if wording != "a":
                assert [f.value for f in find_numbers(f"get {wording} figs")] == [number]


def shares(number, unit="bottle", action="add", singular=True):
    rng = random.Random(3)
    counts = Counter(choose_wording(number, unit, action, singular, rng) for _ in range(6000))
    return {wording: count / 6000 for wording, count in counts.items()}


def test_digits_and_words_come_about_equally_often():
    found = shares(7)
    assert set(found) == {"7", "seven"} and abs(found["7"] - 0.5) < 0.03


@pytest.mark.parametrize(
    "number, special", [(2, "a couple of"), (6, "half a dozen"), (12, "a dozen"), (24, "two dozen")]
)
def test_a_third_of_the_dozens_are_said_as_dozens(number, special):
    assert abs(shares(number)[special] - 1 / 3) < 0.03


def test_one_can_be_an_article_only_before_a_singular_noun():
    assert {"1", "one", "a", "a single"} == set(shares(1))
    assert {"1", "one"} == set(shares(1, unit=None, singular=False))


def test_grams_and_millilitres_are_always_digits():
    assert set(shares(100, unit="g")) == {"100"} and set(shares(500, unit="ml")) == {"500"}


def test_weights_and_updates_have_no_couple():
    assert set(shares(2, unit="kg")) == {"2", "two"}
    assert set(shares(2, action="update")) == {"2", "two"}
    assert set(shares(1, action="update")) == {"1", "one"}
    assert "a dozen" in shares(12, action="update")
