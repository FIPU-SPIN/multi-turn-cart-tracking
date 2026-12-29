from collections import Counter
from dataclasses import replace

import pytest

from sim.catalog import load_catalog
from sim.cells import BASE, CORRECTIONS
from sim.conversation import Conversation, Correction, Reference, Spec, Turn
from sim.generate import generate_cell
from sim.schema import Attributes, Line, Op
from sim.trace import Trace
from writer.plan import plan_conversation

NAMED = Reference("explicit")


def talk(level, *steps, references="mixed"):
    """Build a conversation from (op, reference) pairs, or (ops, refs, correction)."""
    trace, turns = Trace(), []
    for step in steps:
        ops, refs = step[0], step[1]
        ops = ops if isinstance(ops, tuple) else (ops,)
        refs = refs if isinstance(refs, tuple) else (refs,)
        correction = step[2] if len(step) > 2 else None
        turns.append(Turn(ops, refs, trace.play(ops).cart, (), correction))
    return Conversation("x-0001", Spec(len(turns), level, references), tuple(turns))


def many(level, *steps, n=60):
    """The last turn's plan under n different seeds."""
    return [plan_conversation(talk(level, *steps), seed)[-1] for seed in range(n)]


RAW = Attributes(brand="alba", variant="raw")
HONEY = Op("add", "honey", 3, "jar", RAW)


def test_a_new_product_says_everything_the_operation_states():
    (part,) = many("L3", (HONEY, NAMED), n=1)[0].parts
    assert (part.name, part.number, part.unit) == ("honey", 3, "jar")
    assert part.attributes == (("brand", "alba"), ("variant", "raw"))
    assert part.effect == "appended" and part.before is None


def test_removing_a_whole_line_says_no_quantity_and_no_unit():
    gone = Op("remove", "honey", None, "jar", RAW)
    for plan in many("L3", (HONEY, NAMED), (gone, NAMED)):
        assert plan.parts[0].quantity is None and plan.parts[0].unit is None


def test_a_line_that_is_alone_is_named_with_and_without_its_attributes():
    gone = Op("remove", "honey", None, "jar", RAW)
    said = Counter(p.parts[0].attributes for p in many("L3", (HONEY, NAMED), (gone, NAMED)))
    assert set(said) == {(), (("brand", "alba"), ("variant", "raw"))}
    assert min(said.values()) > 15


def test_attributes_are_always_said_when_the_product_has_two_lines():
    plain = replace(HONEY, attributes=Attributes(variant="plain"))
    gone = Op("remove", "honey", None, "jar", RAW)
    for plan in many("L3", (HONEY, NAMED), (plain, NAMED), (gone, NAMED)):
        assert plan.parts[0].attributes == (("brand", "alba"), ("variant", "raw"))


def test_adding_more_by_name_says_every_attribute_because_it_would_be_a_new_line_otherwise():
    for plan in many("L3", (HONEY, NAMED), (replace(HONEY, quantity=2), NAMED)):
        assert plan.parts[0].attributes == (("brand", "alba"), ("variant", "raw"))
        assert plan.parts[0].effect == "merged"


@pytest.mark.parametrize("ref", [Reference("pronoun"), Reference("ordinal", 1)])
def test_a_reference_says_neither_name_nor_attributes(ref):
    for plan in many("L3", (HONEY, NAMED), (replace(HONEY, quantity=2), ref)):
        (part,) = plan.parts
        assert part.name is None and part.attributes == ()
        assert (part.number, part.unit) == (2, "jar")


def test_a_reference_says_the_attribute_it_changes():
    change = Op("update", "honey", attributes=Attributes(variant="plain"))
    (part,) = many("L3", (HONEY, NAMED), (change, Reference("pronoun")), n=1)[0].parts
    assert part.changes == "variant" and part.attributes == (("variant", "plain"),)


def test_same_but_says_the_change_and_no_quantity():
    base = Line("honey", 3, "jar", RAW)
    other = replace(HONEY, attributes=replace(RAW, variant="plain"))
    ref = Reference("same_but", base=base, changed="variant")
    plans = many("L3", (HONEY, NAMED), (other, ref))
    assert {p.parts[0].base_named for p in plans} == {True, False}
    for plan in plans:
        (part,) = plan.parts
        assert part.quantity is None and part.unit is None
        assert part.attributes == (("variant", "plain"),)


def test_same_but_names_a_base_that_the_previous_turn_was_not_about():
    base = Line("honey", 3)
    steps = [
        (Op("add", "honey", 3), NAMED),
        (Op("add", "figs", 5), NAMED),
        (Op("add", "limes", 3), Reference("same_but", base=base, changed="product")),
    ]
    for plan in many("L1", *steps):
        assert plan.parts[0].base_named and plan.parts[0].name == "limes"


def test_corrections_carry_the_wrong_operation():
    wrong = Op("add", "honey", 5)
    fix = Correction("quantity", "same", wrong)
    plan = many("L1", (Op("add", "honey", 3), NAMED, fix), n=1)[0]
    assert plan.where == "same" and plan.target == "quantity"
    assert (plan.wrong.number, plan.parts[0].number) == (5, 3)

    ref = Reference("correction")
    fix = Correction("quantity", "across", wrong)
    plan = many("L1", (wrong, NAMED), ((Op("undo"), Op("add", "honey", 3)), (ref, ref), fix), n=1)[0]
    assert plan.where == "across" and [p.op.action for p in plan.parts] == ["add"]


def test_the_plan_knows_the_carts_around_the_turn():
    conv = talk("L1", (Op("add", "honey", 3), NAMED), (Op("add", "figs", 5), NAMED))
    first, second = plan_conversation(conv, 1)
    assert first.cart == () and second.cart == conv.turns[0].cart


def test_the_same_seed_gives_the_same_plan():
    conv = talk("L3", (HONEY, NAMED), (Op("undo"), Reference("undo")))
    assert plan_conversation(conv, 4) == plan_conversation(conv, 4)


def test_real_conversations_of_every_type_can_be_planned():
    catalog = load_catalog("data/catalog/train.json")
    specs = [replace(BASE, correction=c) for c in CORRECTIONS]
    specs += [replace(BASE, ops_per_turn=(2, 3)), Spec(10, "L3", "mixed"), Spec(10, "L1", "explicit")]
    wordings = Counter()
    for i, spec in enumerate(specs):
        for conv in generate_cell(spec, catalog, 40, f"plan{i}", "p"):
            for turn, plan in zip(conv.turns, plan_conversation(conv, 9), strict=True):
                assert plan.parts and plan.correction == turn.correction
                wordings.update(part.quantity for part in plan.parts if part.quantity)
    special = sum(wordings[w] for w in ("a couple of", "half a dozen", "a dozen", "two dozen"))
    assert 0.03 < special / wordings.total() < 0.07


@pytest.mark.parametrize("change", [replace(HONEY, quantity=2), replace(HONEY, action="remove", quantity=1)])
def test_the_same_amount_names_its_item_when_the_turn_before_said_another_number(change):
    """After "3 honey" and "2 more", "the same amount" could be 2 or 5."""
    total = 5 if change.action == "add" else 2
    base = Line("honey", total, "jar", RAW)
    same = Op("add", "limes", total, "jar", Attributes())
    for plan in many("L3", (HONEY, NAMED), (change, NAMED), (same, Reference("same_but", base=base, changed="product"))):
        assert plan.parts[0].base_named
