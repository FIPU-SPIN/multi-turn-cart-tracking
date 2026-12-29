"""Naming slips are counted apart from other mistakes. The main score stays strict."""
import pytest

from evaluation.naming import kind
from sim.schema import Attributes, Line


def line(product, quantity=2, unit=None, **said):
    return Line(product, quantity, unit, Attributes(**said))


@pytest.mark.parametrize(
    "gold, got, want",
    [
        (line("fresh basil"), line("fresh basil"), "correct"),
        (line("e reader"), line("e-reader"), "written differently"),
        (line("bread crumbs"), line("breadcrumbs"), "written differently"),
        (line("tuna steaks"), line("tuna steak"), "written differently"),
        (line("fresh basil"), line("basil"), "shortened"),
        (line("basmati rice"), line("rice", variant="basmati"), "shortened"),
        (line("basmati rice", variant="white"), line("rice", variant="white basmati"), "shortened"),
        (line("basmati rice", variant="white"), line("rice", variant="basmati"), "other mistake"),
        (line("fresh basil"), line("basil", 3), "other mistake"),
        (line("fresh basil"), line("basil", unit="g"), "other mistake"),
        (line("rosemary sprigs"), line("rosemary"), "other mistake"),
        (line("parsnips"), line("parmesan"), "other mistake"),
        (line("tea", brand="alba"), line("tea"), "other mistake"),
        (line("tea", brand="toskelle"), line("tea", brand="tibrelle"), "wrong brand"),
        (line("green tea", brand="toskelle"), line("tea", brand="tibrelle"), "wrong brand"),
        (line("tea"), line("tea", brand="alba"), "other mistake"),
    ],
)
def test_one_line(gold, got, want):
    assert kind((gold,), (got,), True) == want


def test_the_whole_cart_counts():
    a, b = line("fresh basil"), line("e reader")
    assert kind((a, b), (line("e-reader"), line("basil")), True) == "shortened"
    assert kind((a, b), (line("basil"),), True) == "other mistake"
    assert kind((a, b), (a, b), False) == "other mistake"
    assert kind((line("tuna"), line("canned tuna")), (line("tuna"), line("tuna")), True) == "shortened"
