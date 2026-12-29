from dataclasses import replace

import pytest

from sim.cart import apply_turn
from sim.catalog import Product
from sim.conversation import Conversation, Correction, Reference, Spec, Turn
from sim.schema import Attributes, Line, Op
from sim.validate import check_conversation

PRODUCTS = {
    name: Product(name, units, ("alba", "borealis"), ("small", "large"), ("plain", "sweet"))
    for name, units in [
        ("milk", ("bottle", "ml")),
        ("bread", ("jar",)),
        ("eggs", ()),
        ("sugar", ("jar", "g")),
    ]
}

UNDO_OP = Op("undo")
NAMED = Reference("explicit")
UNDO = Reference("undo")
FIXED = Reference("correction")
IT = Reference("pronoun")
PLAIN = Attributes(variant="plain")
SWEET = Attributes(variant="sweet")


def add(product, quantity=1, unit=None, attributes=Attributes()):
    return Op("add", product, quantity, unit, attributes)


def turn(*ops, refs=None, correction=None):
    return ops, refs or tuple(UNDO if op.action == "undo" else NAMED for op in ops), correction


def make(spec, *turns):
    """Build a conversation with the right carts and tags, so that only the tested rule breaks."""
    carts = [()]
    built = []
    for ops, refs, correction in turns:
        result = apply_turn(carts, ops)
        effects = {r.effect for r in result.results}
        tags = ("arithmetic",) * bool(effects & {"merged", "reduced"}) + ("undo",) * (
            "undone" in effects
        )
        carts.append(result.cart)
        built.append(Turn(tuple(ops), tuple(refs), result.cart, tags, correction))
    return Conversation("test-0001", spec, tuple(built))


def check(conv):
    return check_conversation(conv, PRODUCTS)


VALID = make(
    Spec(5, "L3", "mixed"),
    turn(add("bread", 1, "jar", PLAIN)),
    turn(
        add("bread", 1, "jar", SWEET),
        refs=(Reference("same_but", base=Line("bread", 1, "jar", PLAIN), changed="variant"),),
    ),
    turn(Op("update", "bread", 4, None, SWEET), refs=(Reference("ordinal", position=2),)),
    turn(add("bread", 2, "jar", SWEET), refs=(IT,)),
    turn(Op("undo")),
)


def test_a_valid_conversation_has_no_problems():
    assert check(VALID) == []


def test_valid_corrections_have_no_problems():
    same = make(
        Spec(2, "L1", "explicit", ("action", "same")),
        turn(add("milk", 5)),
        turn(Op("remove", "milk", 2), correction=Correction("action", "same", add("milk", 2))),
    )
    across = make(
        Spec(2, "L1", "mixed", ("product", "across")),
        turn(add("milk", 5)),
        turn(
            Op("undo"),
            add("eggs", 5),
            refs=(FIXED, FIXED),
            correction=Correction("product", "across", add("milk", 5)),
        ),
    )
    assert check(same) == [] and check(across) == []


def test_several_operations_and_clear_have_no_problems():
    several = make(
        Spec(2, "L1", "mixed", None, (2, 3)),
        turn(add("milk"), add("eggs")),
        turn(
            Op("remove", "milk"),
            add("bread"),
            refs=(NAMED, Reference("same_but", base=Line("eggs", 1), changed="product")),
        ),
    )
    cleared = make(
        Spec(3, "L1", "explicit"), turn(add("milk")), turn(add("eggs")), turn(Op("clear"))
    )
    assert check(several) == [] and check(cleared) == []


L1 = Spec(1, "L1", "explicit")
L1x2 = Spec(2, "L1", "explicit")
L1x3 = Spec(3, "L1", "mixed")
PAIR = Spec(1, "L1", "explicit", None, (2, 3))
QTY_SAME = Spec(1, "L1", "explicit", ("quantity", "same"))
QTY_ACROSS = Spec(2, "L1", "explicit", ("quantity", "across"))


def same_but(base, changed="product"):
    return (Reference("same_but", base=base, changed=changed),)


@pytest.mark.parametrize(
    "conv, problems",
    [
        (make(L1, turn(Op("remove", "milk"))), ["turn 1: invalid_op"]),
        (make(L1x2, turn(add("milk", 2)), turn(Op("update", "milk", 2))), ["turn 2: no_change"]),
        (make(L1x2, turn(add("milk"))), ["turn 0: turn_count"]),
        (make(L1, turn(add("milk"), add("eggs"))), ["turn 1: op_count"]),
        (make(PAIR, turn(add("milk"))), ["turn 1: op_count"]),
        (make(L1, turn(add("milk", 1, "bottle"))), ["turn 1: level_fields"]),
        (
            make(Spec(1, "L2", "explicit"), turn(add("milk", 1, "bottle", PLAIN))),
            ["turn 1: level_fields"],
        ),
        (make(L1, turn(add("tea"))), ["turn 1: unknown_product"]),
        (
            make(Spec(1, "L2", "explicit"), turn(add("milk", 1, "jar"))),
            ["turn 1: unknown_value"],
        ),
        (
            make(
                Spec(1, "L3", "explicit"), turn(add("milk", 1, None, Attributes(size="medium")))
            ),
            ["turn 1: unknown_value"],
        ),
        (
            make(
                Spec(1, "L1", "explicit", ("product", "same")),
                turn(add("milk"), correction=Correction("product", "same", add("tea"))),
            ),
            ["turn 1: unknown_product"],
        ),
        (make(L1, turn(add("milk", 31))), ["turn 1: quantity_range"]),
        (make(L1x2, turn(add("milk", 20)), turn(add("milk", 20))), ["turn 2: quantity_range"]),
        (
            make(Spec(1, "L2", "explicit"), turn(add("milk", 120, "ml"))),
            ["turn 1: quantity_range"],
        ),
        (
            make(
                Spec(2, "L2", "explicit"),
                turn(add("milk", 500, "ml")),
                turn(Op("remove", "milk", 30)),
            ),
            ["turn 2: quantity_range"],
        ),
        (
            make(
                Spec(2, "L2", "explicit"),
                turn(add("milk", 2, "bottle")),
                turn(add("milk", 100, "ml")),
            ),
            ["turn 2: two_units"],
        ),
        (make(PAIR, turn(add("milk", 1), add("milk", 2))), ["turn 1: repeated_product"]),
        (make(L1x2, turn(add("milk")), turn(Op("undo"))), ["turn 2: reference_style"]),
        (
            make(L1x3, turn(add("milk")), turn(add("eggs")), turn(Op("undo"), refs=(NAMED,))),
            ["turn 3: reference_style"],
        ),
        (
            make(L1x3, turn(add("milk")), turn(add("eggs")), turn(add("bread"), refs=(FIXED,))),
            ["turn 3: reference_style"],
        ),
        (make(L1, turn(add("milk"), refs=(NAMED, NAMED))), ["turn 1: reference_style"]),
        (
            make(
                L1x3,
                turn(add("milk")),
                turn(add("eggs")),
                turn(Op("remove", "milk"), refs=(Reference("ordinal", position=2),)),
            ),
            ["turn 3: bad_ordinal"],
        ),
        (
            make(
                Spec(4, "L1", "mixed"),
                turn(add("milk"), refs=(NAMED,)),
                turn(add("eggs")),
                turn(Op("undo")),
                turn(Op("remove", "milk"), refs=(Reference("ordinal", position=1),)),
            ),
            ["turn 4: bad_ordinal"],
        ),
        (
            make(
                L1x3,
                turn(add("milk")),
                turn(add("eggs")),
                turn(Op("remove", "milk"), refs=(IT,)),
            ),
            ["turn 3: bad_pronoun"],
        ),
        (
            make(L1x3, turn(add("milk")), turn(add("eggs")), turn(add("bread"), refs=(IT,))),
            ["turn 3: bad_pronoun"],
        ),
        (
            make(
                Spec(2, "L1", "mixed"),
                turn(add("milk", 2)),
                turn(add("eggs", 3), refs=same_but(Line("milk", 2))),
            ),
            ["turn 2: bad_same_but"],
        ),
        (
            make(
                Spec(2, "L1", "mixed"),
                turn(add("milk", 2)),
                turn(add("eggs", 3), refs=same_but(Line("milk", 3))),
            ),
            ["turn 2: bad_same_but"],
        ),
        (
            make(
                Spec(2, "L3", "mixed"),
                turn(add("milk", 2)),
                turn(add("eggs", 2), refs=same_but(Line("milk", 2))),
            ),
            ["turn 2: bad_same_but"],
        ),
        (
            make(
                Spec(2, "L3", "mixed"),
                turn(add("milk", 2)),
                turn(
                    add("milk", 2, None, PLAIN), refs=same_but(Line("milk", 2), "variant")
                ),
            ),
            ["turn 2: bad_same_but"],
        ),
        (
            make(
                Spec(4, "L1", "mixed"),
                turn(add("milk")),
                turn(add("eggs")),
                turn(Op("undo")),
                turn(Op("undo")),
            ),
            ["turn 4: undo_sequence"],
        ),
        (
            make(
                Spec(3, "L1", "mixed", ("quantity", "across")),
                turn(add("milk", 2)),
                turn(
                    Op("undo"),
                    add("milk", 3),
                    refs=(FIXED, FIXED),
                    correction=Correction("quantity", "across", add("milk", 2)),
                ),
                turn(Op("undo")),
            ),
            ["turn 3: undo_sequence"],
        ),
        (
            make(L1x2, turn(add("milk", 2)), turn(Op("remove", "milk", 5))),
            ["turn 2: removes_too_much"],
        ),
        (
            make(
                Spec(3, "L3", "mixed"),
                turn(add("milk", 1, None, PLAIN)),
                turn(
                    add("milk", 1, None, SWEET),
                    refs=same_but(Line("milk", 1, None, PLAIN), "variant"),
                ),
                turn(Op("update", "milk", None, None, Attributes(brand="alba", variant="sweet"))),
            ),
            ["turn 3: invalid_op"],
        ),
        (make(QTY_SAME, turn(add("milk", 2))), ["turn 0: bad_correction"]),
        (
            make(
                L1, turn(add("milk", 2), correction=Correction("quantity", "same", add("milk", 3)))
            ),
            ["turn 0: bad_correction"],
        ),
        (
            make(
                QTY_SAME,
                turn(add("milk", 2), correction=Correction("product", "same", add("eggs", 2))),
            ),
            ["turn 0: bad_correction"],
        ),
        (
            make(
                QTY_SAME,
                turn(add("milk", 2), correction=Correction("quantity", "same", add("eggs", 3))),
            ),
            ["turn 1: bad_correction"],
        ),
        (
            make(
                QTY_SAME,
                turn(add("milk", 2), correction=Correction("quantity", "same", add("milk", 2))),
            ),
            ["turn 1: bad_correction"],
        ),
        (
            make(
                Spec(1, "L1", "explicit", ("action", "same")),
                turn(
                    add("milk", 2),
                    correction=Correction("action", "same", Op("remove", "milk", 2)),
                ),
            ),
            ["turn 1: bad_correction"],
        ),
        (
            make(
                Spec(2, "L1", "explicit", ("action", "same")),
                turn(add("milk", 4)),
                turn(
                    Op("remove", "milk", 2),
                    correction=Correction("action", "same", Op("update", "milk", 2)),
                ),
            ),
            ["turn 2: bad_correction"],
        ),
        (
            make(
                QTY_ACROSS,
                turn(add("milk", 2)),
                turn(
                    Op("undo"),
                    add("milk", 3),
                    refs=(FIXED, FIXED),
                    correction=Correction("quantity", "across", add("milk", 4)),
                ),
            ),
            ["turn 2: bad_correction"],
        ),
        (
            make(
                QTY_ACROSS,
                turn(add("milk", 2)),
                turn(
                    Op("update", "milk", 3),
                    refs=(FIXED,),
                    correction=Correction("quantity", "across", add("milk", 2)),
                ),
            ),
            ["turn 2: bad_correction"],
        ),
    ],
)
def test_each_broken_rule_is_reported(conv, problems):
    assert check(conv) == problems


PAIRS = Spec(2, "L1", "mixed", None, (2, 3))


@pytest.mark.parametrize(
    "conv, problems",
    [
        # "The second one" and "it" have no single meaning next to other operations.
        (
            make(
                PAIRS,
                turn(add("milk"), add("eggs"), add("bread")),
                turn(
                    Op("remove", "milk"),
                    Op("remove", "eggs"),
                    refs=(NAMED, Reference("ordinal", position=2)),
                ),
            ),
            ["turn 2: reference_style"],
        ),
        (
            make(
                Spec(3, "L1", "mixed", None, (2, 3)),
                turn(add("milk"), add("eggs")),
                turn(UNDO_OP, add("milk", 5)),
                turn(Op("remove", "milk"), add("bread"), refs=(IT, NAMED)),
            ),
            ["turn 3: reference_style"],
        ),
        # Which bread? Only "the same but ..." may add a second line of a product.
        (
            make(
                Spec(2, "L3", "mixed"),
                turn(add("milk", 1, None, PLAIN)),
                turn(add("milk", 1, None, SWEET)),
            ),
            ["turn 2: second_line"],
        ),
        # "Make eggs 5 and add the same amount of bread": 1 or 5?
        (
            make(
                PAIRS,
                turn(add("milk"), add("eggs")),
                turn(
                    Op("update", "eggs", 5),
                    add("bread"),
                    refs=(NAMED, *same_but(Line("eggs", 1))),
                ),
            ),
            ["turn 2: bad_same_but"],
        ),
        (
            make(
                PAIRS,
                turn(add("milk"), add("eggs")),
                turn(Op("update", "milk", 1), Op("remove", "eggs")),
            ),
            ["turn 2: no_change"],
        ),
        (
            make(
                Spec(2, "L3", "explicit"),
                turn(add("milk", 1, None, PLAIN)),
                turn(Op("update", "milk", 4, None, SWEET)),
            ),
            ["turn 2: two_changes"],
        ),
        # "Add 3, no, 2 milk" then "undo that": back to 3, or no milk at all?
        (
            make(
                Spec(2, "L1", "mixed", ("quantity", "same")),
                turn(add("milk", 2), correction=Correction("quantity", "same", add("milk", 3))),
                turn(UNDO_OP),
            ),
            ["turn 2: undo_sequence"],
        ),
        (
            make(
                Spec(2, "L2", "explicit", ("product", "same")),
                turn(add("milk", 2, "bottle")),
                turn(
                    add("sugar", 2),
                    correction=Correction("product", "same", add("milk", 2)),
                ),
            ),
            ["turn 2: bad_correction"],
        ),
        (
            make(
                Spec(2, "L1", "explicit", ("action", "same")),
                turn(add("milk", 20)),
                turn(
                    Op("remove", "milk", 15),
                    correction=Correction("action", "same", add("milk", 15)),
                ),
            ),
            ["turn 2: bad_correction"],
        ),
        # "Make it 1 milk" says nothing when there is 1 milk already.
        (
            make(
                Spec(2, "L1", "explicit", ("action", "same")),
                turn(add("milk", 1)),
                turn(
                    add("milk", 1),
                    correction=Correction("action", "same", Op("update", "milk", 1)),
                ),
            ),
            ["turn 2: bad_correction"],
        ),
    ],
)
def test_turns_with_two_readings_are_reported(conv, problems):
    assert check(conv) == problems


def test_a_stored_cart_must_be_the_replayed_cart():
    conv = make(L1, turn(add("milk", 2)))
    wrong = replace(conv.turns[0], cart=(Line("milk", 3),))
    assert check(replace(conv, turns=(wrong,))) == ["turn 1: wrong_cart"]
    conv = make(PAIR, turn(add("milk"), add("eggs")))
    swapped = replace(conv.turns[0], cart=conv.turns[0].cart[::-1])
    assert check(replace(conv, turns=(swapped,))) == ["turn 1: wrong_cart"]


def test_two_corrections_are_too_many():
    fix = Correction("quantity", "same", add("milk", 3))
    fix2 = Correction("quantity", "same", add("eggs", 3))
    conv = make(
        Spec(2, "L1", "explicit", ("quantity", "same")),
        turn(add("milk", 2), correction=fix),
        turn(add("eggs", 2), correction=fix2),
    )
    assert check(conv) == ["turn 0: bad_correction"]


def test_a_correction_right_after_an_undo_is_reported():
    conv = make(
        Spec(4, "L1", "mixed", ("quantity", "across")),
        turn(add("milk", 2)),
        turn(add("eggs", 2)),
        turn(Op("undo")),
        turn(
            Op("undo"),
            add("eggs", 3),
            refs=(FIXED, FIXED),
            correction=Correction("quantity", "across", add("eggs", 2)),
        ),
    )
    assert "turn 4: undo_sequence" in check(conv)


@pytest.mark.parametrize("tags", [(), ("undo",), ("arithmetic", "undo")])
def test_tags_must_match_what_happens(tags):
    conv = make(L1x2, turn(add("milk", 2)), turn(add("milk", 3)))
    assert conv.turns[1].tags == ("arithmetic",)
    wrong = replace(conv.turns[1], tags=tags)
    assert check(replace(conv, turns=(conv.turns[0], wrong))) == ["turn 2: bad_tags"]
