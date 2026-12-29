"""Naming slips are counted apart from other mistakes. The main score stays strict."""
import pytest

from evaluation.naming import kind
from evaluation.score import same_words
from sim.cart import same_cart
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
        (line("basmati rice"), line("rice", variant="basmati"), "split differently"),
        (line("basmati rice", variant="white"), line("rice", variant="white basmati"), "split differently"),
        (line("label maker", variant="handheld"), line("handheld label maker"), "split differently"),
        (line("label maker", variant="handheld"), line("handheld label makers"), "written differently"),
        (line("label maker", variant="handheld"), line("label maker"), "other mistake"),
        (line("label maker", brand="alba", variant="handheld"), line("handheld label maker", brand="toskelle"), "wrong brand"),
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
    c, d = line("jasmine tea"), line("tea", variant="jasmine")
    assert kind((c, b), (d, b), True) == "split differently"
    assert kind((c, b), (d, line("e-reader")), True) == "written differently"
    assert kind((c, a), (d, line("basil")), True) == "shortened"
    assert kind((c,), (d,), False) == "other mistake"


@pytest.mark.parametrize(
    "gold, got, want",
    [
        ([line("jasmine tea")], [line("tea", variant="jasmine")], True),
        ([line("tea", variant="jasmine")], [line("Jasmine  Tea")], True),
        ([line("tea", variant="green"), line("figs")], [line("figs"), line("green tea")], True),
        ([line("jasmine tea")], [line("tea")], False),
        ([line("tea tea")], [line("tea")], False),
        ([line("jasmine tea")], [line("tea", 3, variant="jasmine")], False),
        ([line("jasmine tea")], [line("tea", unit="g", variant="jasmine")], False),
        ([line("jasmine tea")], [line("tea", brand="jasmine")], False),
        ([line("jasmine tea")], [line("tea", size="small", variant="jasmine")], False),
        ([line("jasmine tea")], [line("tea", variant="jasmine")] * 2, False),
        ([line("e reader")], [line("e-reader")], False),
    ],
)
def test_the_lenient_score_only_forgives_the_split_of_name_and_variant(gold, got, want):
    assert same_words(tuple(gold), tuple(got)) is want
    assert same_words(tuple(got), tuple(gold)) is want
    assert not same_cart(tuple(gold), tuple(got))
