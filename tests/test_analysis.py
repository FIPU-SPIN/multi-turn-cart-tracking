"""The numbers of the final analysis."""
import pytest

from evaluation.analysis import alive, drops, field_f1, limit
from sim.schema import Attributes, Line


def test_the_limit_stops_at_the_first_length_below_the_line():
    assert limit({1: 0.99, 3: 0.95, 5: 0.90, 10: 0.80}, 0.90) == 5
    assert limit({1: 0.99, 3: 0.85, 5: 0.95, 10: 0.80}, 0.90) == 1
    assert limit({1: 0.80, 3: 0.99}, 0.90) == 0
    assert limit({10: 0.9, 1: 0.9, 3: 0.9, 5: 0.9}, 0.90) == 10


def test_a_conversation_is_alive_until_its_first_wrong_cart():
    talk = lambda name, marks: [{"id": name, "correct": m == "x"} for m in marks]
    assert alive(talk("a", "xxx") + talk("b", "x-x")) == [1.0, 0.5, 0.5]


def test_drops_are_easy_minus_hard():
    right = lambda t, level, refs: 10 - (t == 10) * 2 - (level == "L3") * 4 - (refs == "mixed")
    cells = {(t, l, r): [(right(t, l, r), 10)] * 5 for t in (3, 5, 10) for l in ("L1", "L2", "L3") for r in ("explicit", "mixed")}
    found = drops(cells, 20)
    assert found["length"] == pytest.approx((0.2, 0.2, 0.2))
    assert found["schema"] == pytest.approx((0.4, 0.4, 0.4))
    assert found["references"] == pytest.approx((0.1, 0.1, 0.1))


def test_a_value_counts_with_its_product_and_null_is_no_value():
    tea = Line("tea", 2, None, Attributes(brand="alba"))
    figs = Line("figs", 3, "kg", Attributes())
    f1 = field_f1([((tea, figs), (Line("tea", 2, "g", Attributes(brand="alba")), Line("fig", 3, "kg", Attributes())))])
    assert f1["product"] == f1["quantity"] == 0.5
    assert f1["brand"] == 1.0
    assert f1["unit"] == 0.0
    assert f1["size"] is None
