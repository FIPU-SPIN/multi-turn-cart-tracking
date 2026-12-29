import pytest

from sim.schema import (
    Attributes,
    Line,
    Op,
    SchemaError,
    cart_from_json,
    cart_to_json,
    ops_from_json,
    ops_to_json,
)

MILK = Line("oat milk", 2, "bottle", Attributes(variant="barista"))


def test_each_level_has_exactly_the_designed_keys():
    assert cart_to_json((MILK,), "L1") == {"cart": [{"product": "oat milk", "quantity": 2}]}
    assert cart_to_json((MILK,), "L2") == {
        "cart": [{"product": "oat milk", "quantity": 2, "unit": "bottle"}]
    }
    assert cart_to_json((MILK,), "L3") == {
        "cart": [
            {
                "product": "oat milk",
                "quantity": 2,
                "unit": "bottle",
                "attributes": {"brand": None, "size": None, "variant": "barista"},
            }
        ]
    }


def test_undo_keeps_all_keys():
    assert ops_to_json((Op("undo"),), "L2") == {
        "operations": [{"action": "undo", "product": None, "quantity": None, "unit": None}]
    }


def test_round_trip():
    ops = (Op("add", "oat milk", 2, "bottle", Attributes(size="large")), Op("undo"))
    assert ops_from_json(ops_to_json(ops, "L3"), "L3") == ops
    assert cart_from_json(cart_to_json((MILK,), "L3"), "L3") == (MILK,)


def test_case_and_spaces_do_not_matter():
    cart = cart_from_json({"cart": [{"product": " Oat  Milk", "quantity": 2}]}, "L1")
    assert cart == (Line("oat milk", 2),)
    ops = ops_from_json(
        {
            "operations": [
                {
                    "action": "Add",
                    "product": "Oat Milk",
                    "quantity": 2,
                    "unit": "Bottle",
                    "attributes": {"brand": None, "size": "LARGE", "variant": None},
                }
            ]
        },
        "L3",
    )
    assert ops == (Op("add", "oat milk", 2, "bottle", Attributes(size="large")),)


@pytest.mark.parametrize(
    "line",
    [
        {"product": "milk"},
        {"product": "milk", "quantity": 2, "unit": None},
        {"product": "milk", "quantity": "3"},
        {"product": "milk", "quantity": 2.0},
        {"product": "milk", "quantity": True},
        {"product": "milk", "quantity": None},
        {"product": "", "quantity": 1},
        {"product": 5, "quantity": 1},
        "milk",
    ],
)
def test_bad_lines_are_schema_errors(line):
    with pytest.raises(SchemaError):
        cart_from_json({"cart": [line]}, "L1")


@pytest.mark.parametrize("obj", [[], None, {"cart": {}}, {"cart": [], "note": ""}])
def test_bad_top_level_is_a_schema_error(obj):
    with pytest.raises(SchemaError):
        cart_from_json(obj, "L1")


@pytest.mark.parametrize("action", ["buy", None, 3])
def test_unknown_action_is_a_schema_error(action):
    with pytest.raises(SchemaError):
        ops_from_json(
            {"operations": [{"action": action, "product": "milk", "quantity": 1}]}, "L1"
        )


@pytest.mark.parametrize("attributes", [None, {}, {"brand": 1, "size": None, "variant": None}])
def test_bad_attributes_are_schema_errors(attributes):
    line = {"product": "milk", "quantity": 1, "unit": None, "attributes": attributes}
    with pytest.raises(SchemaError):
        cart_from_json({"cart": [line]}, "L3")
