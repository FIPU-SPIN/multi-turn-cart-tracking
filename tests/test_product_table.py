"""The real product table. Its values must leave every sentence with one meaning."""
import json
import re
from itertools import combinations
from pathlib import Path

import pytest

from replay import replay_problems
from sim.catalog import COUNT_UNITS, MEASURE_UNITS, SIZES, load_catalog
from sim.conversation import Spec, conversation_to_dict
from sim.generate import generate_cell
from sim.schema import normalize_text
from sim.validate import check_conversation

DATA = Path(__file__).resolve().parents[1] / "data"
TABLES = ("train", "heldout")
NAMED_AFTER_A_BRAND = {"nutella", "ziploc bags", "tupperware", "band-aids"}
# Words that could be read as an operation, a number, a unit, an undo or a filler.
MISLEADING = set(
    "add remove update undo clear change swap switch drop cancel delete put take make keep "
    "one two three four five six seven eight nine ten half double single triple pair dozen "
    "original previous first second third last next other another same more less extra "
    "fine cool ok okay right well actually no not "
    "pack box bag bunch piece".split()
)


@pytest.fixture(scope="module")
def tables():
    return {name: load_catalog(DATA / "catalog" / f"{name}.json") for name in TABLES}


@pytest.fixture(scope="module")
def everything(tables):
    return [product for name in TABLES for product in tables[name]]


def words(text):
    return tuple(re.split(r"[\s-]+", text))


def parts(text):
    """Every run of whole words in the text."""
    found = words(text)
    return {found[i:j] for i in range(len(found)) for j in range(i + 1, len(found) + 1)}


def singulars(name):
    yield name
    for ending, new in (("ies", "y"), ("es", ""), ("s", "")):
        if name.endswith(ending):
            yield name[: -len(ending)] + new


def consonants(text):
    """What is left if noise deletes every vowel."""
    return re.sub(r"[aeiou]", "", text)


def attribute_values(product):
    return (*product.brands, *product.sizes, *product.variants)


def test_the_products_are_those_of_the_noisy_paper(tables):
    raw = json.loads((DATA / "raw" / "noisy_products.json").read_text(encoding="utf-8"))
    assert (len(raw["train"]), len(raw["heldout"])) == (250, 176)
    for name in TABLES:
        assert sorted(p.name for p in tables[name]) == sorted(map(normalize_text, raw[name]))


def test_every_product_has_at_least_two_kinds_of_attributes(everything):
    for product in everything:
        choices = [len(v) >= 2 for v in (product.brands, product.sizes, product.variants)]
        if product.name in NAMED_AFTER_A_BRAND:
            assert product.brands == () and any(choices), product.name
        else:
            assert choices[0] and any(choices[1:]), product.name


def test_a_unit_never_repeats_a_word_of_the_name(everything):
    """"2 bottles of water bottles" and "2 cans of canned tuna" are confusing."""
    for product in everything:
        for unit in product.units:
            assert not {unit, f"{unit}s", f"{unit}ned"} & set(words(product.name)), product.name


@pytest.mark.parametrize("name", TABLES)
def test_more_than_half_of_the_products_have_a_unit(tables, name):
    assert sum(bool(product.units) for product in tables[name]) / len(tables[name]) > 0.5


def test_no_container_with_an_unclear_number_of_pieces(everything):
    """How many eggs are in a carton, or balls in a can?"""
    units = {product.name: product.units for product in everything}
    assert units["eggs"] == units["tennis balls"] == ()


def test_sizes_only_where_they_mean_something(everything):
    """"300 ml large olive oil" means nothing. "2 kg large apples" does, but not family size."""
    for product in everything:
        if product.sizes and set(product.units) & {"ml", "l"}:
            pytest.fail(f"{product.name}: sizes next to ml or l")
        if set(product.units) & set(MEASURE_UNITS):
            assert "family size" not in product.sizes, product.name


def test_no_attribute_value_names_another_product(everything):
    names = {words(product.name) for product in everything}
    forbidden = {words(form) for product in everything for form in singulars(product.name)}
    for product in everything:
        for value in attribute_values(product):
            assert not parts(value) & forbidden, (product.name, value)
        own = parts(product.name) & names
        for brand in (*product.brands, ""):
            for variant in (*product.variants, ""):
                phrase = " ".join(filter(None, (brand, variant, product.name)))
                assert parts(phrase) & names == own, phrase


def test_no_attribute_value_can_be_misread(everything):
    taken = MISLEADING | set(COUNT_UNITS) | set(MEASURE_UNITS)
    for product in everything:
        for value in (*product.brands, *product.variants):
            assert re.fullmatch(r"[a-z]+( [a-z]+)?", value), (product.name, value)
            assert not set(words(value)) & (taken | set(SIZES)), (product.name, value)
            assert not set(words(value)) & set(words(product.name)), (product.name, value)


def test_the_values_of_one_product_stay_apart_under_noise(everything):
    for product in everything:
        for a, b in combinations(attribute_values(product), 2):
            assert consonants(a) != consonants(b), (product.name, a, b)
            assert words(b) not in parts(a) and words(a) not in parts(b), (product.name, a, b)


def test_brands_are_not_shared_between_training_and_test(tables):
    train, heldout = ({b for p in tables[name] for b in p.brands} for name in TABLES)
    assert not train & heldout
    skeletons = [consonants(brand) for brand in train | heldout]
    assert len(set(skeletons)) == len(skeletons)


@pytest.mark.parametrize("name", TABLES)
def test_the_simulator_can_use_the_table(tables, name):
    products = {p.name: p for p in tables[name]}
    for spec in (
        Spec(10, "L3", "mixed"),
        Spec(5, "L3", "mixed", ("product", "same")),
        Spec(5, "L2", "mixed", None, (4, 5)),
    ):
        for conv in generate_cell(spec, tables[name], 60, f"table:{name}:{spec}", "t"):
            assert check_conversation(conv, products) == []
            assert replay_problems(conversation_to_dict(conv)) == []
