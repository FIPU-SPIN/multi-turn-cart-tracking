"""The strict and the lenient score next to each other."""
from evaluation.two_scores import both, detail_over_length


def test_both_scores_with_the_lowest_and_highest_seed():
    assert both([0.5], [0.75]) == "50.0 > 75.0"
    assert both([0.5, 0.7, 0.6], [0.8, 0.8, 0.95]) == "60.0 (50.0 to 70.0) > 85.0 (80.0 to 95.0)"


def test_runs_where_detail_costs_more_than_length():
    run = lambda length, schema: {"free": {"drops": {"length": [length, 0, 0], "schema": [schema, 0, 0]}}}
    models = {"x": {"A": run(0.1, 0.2), "B": run(0.2, 0.2)}, "y": {"A": run(0.3, 0.1), "B": run(-0.1, 0.0)}}
    assert detail_over_length(models) == (2, 4)
