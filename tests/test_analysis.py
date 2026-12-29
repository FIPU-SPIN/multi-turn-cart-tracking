"""The numbers of the final analysis."""
import pytest

from evaluation.analysis import alive, average, by_length, combine, compare, drops, field_f1, limit, seed_folders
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


def test_seeds_are_averaged_value_by_value():
    one = {"core": 0.8, "by message": [1.0, 0.5], "f1": {"unit": None}, "mistakes": {"correct": 3, "shortened": 1}}
    two = {"core": 0.6, "by message": [0.0, 0.5], "f1": {"unit": None}, "mistakes": {"correct": 4}}
    found = average([one, two])
    assert found["core"] == pytest.approx(0.7)
    assert found["by message"] == [0.5, 0.5]
    assert found["f1"] == {"unit": None}
    assert found["mistakes"] == {"correct": 3.5, "shortened": 0.5}


def test_a_value_that_only_one_seed_has_is_an_error():
    with pytest.raises(ValueError):
        average([{"core": 0.8}, {"core": None}])


def _run(right_at_ten):
    """One seed: every conversation right, except 10 messages at L1 with this many right carts of 10."""
    cells, talks = {}, {}
    for t in (1, 3, 5, 10):
        for level in ("L1", "L2", "L3"):
            for refs in ("explicit",) if t == 1 else ("explicit", "mixed"):
                right = right_at_ten if (t, level) == (10, "L1") else t
                name = f"core-t{t}-{level}-{refs}"
                cells[name] = right / t
                talks |= {f"{name}-{n}": (right, t) for n in (1, 2)}
    core = sum(r for r, _ in talks.values()) / sum(n for _, n in talks.values())
    return {"core": core, "core interval": (0.0, 0.0), "cells": cells, "limits": {}, "drops": {}, "talks": talks}


def test_limits_and_intervals_come_from_the_mean_of_the_seeds():
    found = combine([_run(10), _run(10), _run(7)])
    assert found["cells"]["core-t10-L1-mixed"] == pytest.approx(0.9)
    assert found["limits"]["L1 mixed"]["0.90"] == 10  # the mean of the three limits would be 8.3
    assert found["limits"]["L1 mixed"]["0.95"] == 5
    assert found["drops"]["length"][0] == pytest.approx(1 / 30)
    assert found["core interval"][0] <= found["core"] <= found["core interval"][1]
    assert "talks" not in found


def test_setups_are_compared_on_the_same_conversations_in_every_seed():
    a = [{"x": (5, 10), "y": (5, 10)}, {"x": (6, 10), "y": (6, 10)}]
    b = [{"x": (7, 10), "y": (7, 10)}, {"x": (5, 10), "y": (5, 10)}]
    found = compare(a, b, 50)
    assert found["by seed"] == pytest.approx([0.2, -0.1])
    assert found["difference"] == pytest.approx(0.05)
    assert found["interval"] == pytest.approx((0.05, 0.05))


def test_seeds_are_named_on_the_command_line():
    assert seed_folders("results/x") == {"": "results/x"}
    assert seed_folders("42:results/x,43:results/y") == {"42": "results/x", "43": "results/y"}


def test_carts_are_shared_out_by_the_length_of_the_conversation():
    carts = lambda cell, marks: [{"cell": cell, "correct": m == "x"} for m in marks]
    found = by_length(carts("core-t1-L1-explicit", "xx") + carts("core-t10-L1-mixed", "x-") + carts("core-t10-L3-mixed", "--"))
    assert found == {1: 1.0, 10: 0.25}
