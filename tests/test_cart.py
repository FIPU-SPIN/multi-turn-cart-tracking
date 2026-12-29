import pytest

from sim.cart import OpResult, apply_op, apply_turn, same_cart, targets
from sim.schema import Attributes, Line, Op

WHITE = Attributes(variant="white")
WHOLE = Attributes(variant="whole wheat")
RYE = Attributes(variant="rye")

M2 = Line("milk", 2)
B1 = Line("bread", 1)
MB = Line("milk", 2, "bottle")
WB = Line("bread", 1, None, WHITE)
WW = Line("bread", 1, None, WHOLE)


@pytest.mark.parametrize(
    "cart, op, expected, effect, index",
    [
        ((M2,), Op("add", "bread", 1), (M2, B1), "appended", 1),
        ((M2, B1), Op("add", "milk", 3), (Line("milk", 5), B1), "merged", 0),
        ((MB,), Op("add", "milk", 1), (MB, Line("milk", 1)), "appended", 1),
        ((WB,), Op("add", "bread", 1, None, WHOLE), (WB, WW), "appended", 1),
        ((M2, B1), Op("remove", "milk"), (B1,), "removed", 0),
        ((M2,), Op("remove", "milk", 1), (Line("milk", 1),), "reduced", 0),
        ((M2,), Op("remove", "milk", 2), (), "removed", 0),
        ((M2,), Op("remove", "milk", 5), (), "removed", 0),
        ((WB, WW), Op("remove", "bread", None, None, WHITE), (WW,), "removed", 0),
        ((MB,), Op("remove", "milk", None, "g"), (), "removed", 0),
        ((M2,), Op("update", "milk", 3), (Line("milk", 3),), "changed", 0),
        ((MB,), Op("update", "milk", 500, "ml"), (Line("milk", 500, "ml"),), "changed", 0),
        ((MB,), Op("update", "milk", 3), (Line("milk", 3, "bottle"),), "changed", 0),
        ((WB,), Op("update", "bread", None, None, WHOLE), (WW,), "changed", 0),
        (
            (WB, WW),
            Op("update", "bread", 3, None, WHOLE),
            (WB, Line("bread", 3, None, WHOLE)),
            "changed",
            1,
        ),
        ((M2, B1), Op("clear"), (), "cleared", None),
    ],
)
def test_valid_operations(cart, op, expected, effect, index):
    assert apply_op(cart, op) == OpResult(expected, effect, index, None)


@pytest.mark.parametrize(
    "cart, op, error",
    [
        ((M2,), Op("add", "bread"), "missing_quantity"),
        ((M2,), Op("add", "milk", 0), "bad_quantity"),
        ((M2,), Op("add", "milk", -1), "bad_quantity"),
        ((M2,), Op("update", "milk", 0), "bad_quantity"),
        ((M2,), Op("remove", "milk", 0), "bad_quantity"),
        ((M2,), Op("add", None, 1), "missing_product"),
        ((M2,), Op("remove"), "missing_product"),
        ((M2,), Op("remove", "bread"), "no_target"),
        ((M2,), Op("update", "bread", 2), "no_target"),
        ((WB, WW), Op("remove", "bread"), "several_targets"),
        ((WB, WW), Op("update", "bread", 2), "several_targets"),
        ((MB,), Op("remove", "milk", 1, "g"), "unit_mismatch"),
        ((WB, WW), Op("update", "bread", None, None, RYE), "no_target"),
        ((M2,), Op("update", "milk"), "nothing_to_change"),
        ((WB,), Op("update", "bread", None, None, WHITE), "nothing_to_change"),
    ],
)
def test_invalid_operations_leave_the_cart_alone(cart, op, error):
    assert apply_op(cart, op) == OpResult(cart, None, None, error)


def test_an_empty_text_counts_as_stated():
    blank = Attributes(brand="", variant="white")
    assert apply_op((WB,), Op("remove", "bread", None, None, blank)).error == "no_target"
    updated = apply_op((WB,), Op("update", "bread", None, None, blank)).cart
    assert updated == (Line("bread", 1, None, blank),)


def test_targets_agree_with_every_stated_attribute():
    assert targets((M2, WB, WW), Op("remove", "bread")) == (1, 2)
    assert targets((M2, WB, WW), Op("remove", "bread", None, None, WHOLE)) == (2,)
    assert targets((M2, WB, WW), Op("remove", "eggs")) == ()


def test_undo_needs_the_history():
    with pytest.raises(ValueError):
        apply_op((M2,), Op("undo"))


def test_undo_restores_the_cart_before_the_previous_turn():
    carts = [(), (M2,), (M2, B1)]
    result = apply_turn(carts, [Op("undo")])
    assert result.cart == (M2,)
    assert result.results[0].effect == "undone" and result.results[0].index is None
    assert apply_turn(carts, [Op("undo"), Op("add", "eggs", 6)]).cart == (M2, Line("eggs", 6))


def test_undo_in_the_first_turn_is_invalid():
    result = apply_turn([()], [Op("undo")])
    assert result.cart == () and result.errors == ("nothing_to_undo",)


def test_one_invalid_op_does_not_block_the_others():
    result = apply_turn([(), (M2,)], [Op("remove", "eggs"), Op("add", "bread", 1)])
    assert result.cart == (M2, B1) and result.errors == ("no_target",)


def test_order_is_ignored_but_duplicates_are_not():
    assert same_cart((M2, B1), (B1, M2))
    assert not same_cart((M2, M2), (M2,))


def test_worked_example():
    three_milk = Line("milk", 3, "bottle")
    carts = [()]
    for ops, expected in [
        ([Op("add", "milk", 2, "bottle"), Op("add", "bread", 1, None, WHITE)], (MB, WB)),
        ([Op("update", "milk", 3)], (three_milk, WB)),
        ([Op("add", "bread", 1, None, WHOLE)], (three_milk, WB, WW)),
        ([Op("remove", "bread", None, None, WHITE)], (three_milk, WW)),
        ([Op("undo"), Op("remove", "bread", None, None, WHOLE)], (three_milk, WB)),
    ]:
        result = apply_turn(carts, ops)
        assert result.errors == () and result.cart == expected
        carts.append(result.cart)
