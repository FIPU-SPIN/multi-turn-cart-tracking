import json

import pytest

from sim.catalog import Product, load_catalog, options, quantities

MILK = {
    "name": "Oat  Milk",
    "units": ["carton", "ml"],
    "brands": ["Alba"],
    "sizes": ["small", "large"],
    "variants": [],
}


def write(tmp_path, *entries):
    path = tmp_path / "catalog.json"
    path.write_text(json.dumps(entries), encoding="utf-8")
    return path


def test_quantity_ranges():
    assert (min(quantities(None)), max(quantities(None))) == (1, 30)
    assert quantities("bottle") == quantities(None)
    assert list(quantities("g"))[:2] == [100, 150] and max(quantities("ml")) == 1000
    assert list(quantities("kg")) == [1, 2, 3, 4, 5]
    assert quantities("l") == quantities("kg")


def test_names_and_values_are_normalized_on_loading(tmp_path):
    assert load_catalog(write(tmp_path, MILK)) == (
        Product("oat milk", ("carton", "ml"), ("alba",), ("small", "large"), ()),
    )


def test_options_by_field(tmp_path):
    (milk,) = load_catalog(write(tmp_path, MILK))
    assert options(milk, "brand") == ("alba",)
    assert options(milk, "size") == ("small", "large")
    assert options(milk, "variant") == ()


def test_a_product_may_have_no_units(tmp_path):
    (product,) = load_catalog(write(tmp_path, {**MILK, "units": []}))
    assert product.units == ()


@pytest.mark.parametrize(
    "entries",
    [
        [MILK, {**MILK, "name": "oat milk"}],
        [{**MILK, "units": ["barrel"]}],
        [{**MILK, "units": ["pack"]}],
        [{**MILK, "units": ["box"]}],
        [{**MILK, "units": ["bag"]}],
        [{**MILK, "units": ["bunch"]}],
        [{**MILK, "sizes": ["small", "gigantic"]}],
        [{**MILK, "brands": ["Alba", "alba"]}],
        [{**MILK, "sizes": ["small"]}],
        [{"name": "oat milk", "units": []}],
    ],
)
def test_bad_entries_are_rejected_by_name(tmp_path, entries):
    with pytest.raises(ValueError, match="oat milk"):
        load_catalog(write(tmp_path, *entries))
