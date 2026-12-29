from dataclasses import replace

import pytest

from sim.catalog import Product, load_catalog
from sim.cells import BASE, CORRECTIONS
from sim.conversation import Correction, Reference, Spec
from sim.generate import generate_cell
from sim.schema import Attributes, Line, Op
from test_plan import talk
from writer.plan import plan_conversation
from writer.prompts import WORDINGS
from writer.rules import EFFECTS, check, has
from writer.templates import sentence


def product(name, *units):
    return Product(name, units, ("alba", "borealis"), ("small", "large"), ("plain", "raw"))


NAMES = [("honey", "jar", "g"), ("figs", "kg"), ("limes",), ("cheddar cheese", "g"), ("ring",)]
PRODUCTS = {name: product(name, *units) for name, *units in NAMES}
NAMED, IT, FIX = Reference("explicit"), Reference("pronoun"), Reference("correction")
FIGS = Op("add", "figs", 5)
RAW = Attributes(brand="alba", variant="raw")


def plan_for(level, *steps, wants=lambda plan: True):
    """The last turn's plan, under the first seed for which it says what the test needs."""
    for seed in range(500):
        plan = plan_conversation(talk(level, *steps), seed)[-1]
        if wants(plan):
            return plan
    raise AssertionError("no such plan")


def digits(plan):
    return all(p.quantity in (None, str(p.number)) for p in (*plan.parts, plan.wrong) if p)


ADD = plan_for("L1", (FIGS, NAMED), wants=digits)
JARS = plan_for("L3", (Op("add", "honey", 3, "jar", RAW), NAMED), wants=digits)
MORE = plan_for("L1", (FIGS, NAMED), (Op("add", "figs", 3), NAMED), wants=digits)
LESS = plan_for("L1", (FIGS, NAMED), (Op("remove", "figs", 3), NAMED), wants=digits)
GONE = plan_for("L1", (FIGS, NAMED), (Op("remove", "figs"), NAMED))
SET = plan_for("L1", (FIGS, NAMED), (Op("update", "figs", 3), IT), wants=digits)
UNDO = plan_for("L1", (FIGS, NAMED), (Op("undo"), Reference("undo")))
TWO = ((FIGS, NAMED), (Op("add", "cheddar cheese", 2), NAMED))
SECOND = plan_for("L1", *TWO, (Op("remove", "cheddar cheese"), Reference("ordinal", 2)))
SAME = plan_for(
    "L1", *TWO,
    (Op("add", "limes", 5), Reference("same_but", base=Line("figs", 5), changed="product")),
)
DOZEN = plan_for("L1", (Op("add", "figs", 12), NAMED), wants=lambda p: p.parts[0].quantity == "a dozen")
SEVERAL = plan_for("L1", ((FIGS, Op("add", "limes", 2)), (NAMED, NAMED)), wants=digits)
SET_TWO = plan_for(
    "L1", ((FIGS, Op("add", "limes", 2)), (NAMED, NAMED)),
    ((Op("update", "figs", 3), Op("remove", "limes")), (NAMED, NAMED)), wants=digits,
)
SET_MORE = plan_for(
    "L1", ((FIGS, Op("add", "limes", 2)), (NAMED, NAMED)),
    ((Op("update", "figs", 3), Op("add", "limes", 4)), (NAMED, NAMED)), wants=digits,
)
NOT_REMOVED = plan_for(
    "L1", (FIGS, NAMED),
    (Op("update", "figs", 3), NAMED, Correction("action", "same", Op("remove", "figs", 3))), wants=digits,
)
SET_AFTER_ALL = plan_for(
    "L1", (Op("add", "figs", 9), NAMED), (Op("remove", "figs", 3), NAMED),
    ((Op("undo"), Op("update", "figs", 3)), (FIX, FIX), Correction("action", "across", Op("remove", "figs", 3))),
    wants=digits,
)
WRONG_SAME = plan_for(
    "L1", (FIGS, NAMED, Correction("quantity", "same", Op("add", "figs", 7))), wants=digits
)
WRONG_ACROSS = plan_for(
    "L1", (Op("add", "limes", 5), NAMED),
    ((Op("undo"), FIGS), (FIX, FIX), Correction("product", "across", Op("add", "limes", 5))),
)


@pytest.mark.parametrize(
    "plan, text",
    [
        (ADD, "Add 5 figs, please."),
        (ADD, "5 figs"),
        (ADD, "Can you put 5 figs in my cart?"),
        (JARS, "I'd like 3 jars of the raw alba honey."),
        (MORE, "Throw in 3 more figs"),
        (LESS, "Take 3 figs back out."),
        (GONE, "I don't need the figs anymore."),
        (GONE, "Also, please remove the figs too."),
        (LESS, "Also take 3 figs out, by the way."),
        (SET_TWO, "Make the figs 3 and remove the limes."),
        (SET, "Make it 3 instead."),
        (UNDO, "Actually, undo that."),
        (UNDO, "Never mind that last change."),
        (SECOND, "Drop the second item."),
        (SAME, "Also give me the same number of limes as figs."),
        (DOZEN, "a dozen figs please"),
        (SEVERAL, "Get me 5 figs and 2 limes."),
        (WRONG_SAME, "Add 7 figs, no wait, 5."),
        (WRONG_ACROSS, "Sorry, I meant figs, not limes."),
        (LESS, "I'd like to remove 3 figs from my cart and keep the rest."),
        (LESS, "I need to take away 3 figs."),
        (SET_MORE, "Set the figs to 3 and increase the limes by 4."),
        (SET_MORE, "Reduce the figs to 3 and add 4 more limes."),
        (NOT_REMOVED, "Remove 3 figs, no, sorry, make the figs 3."),
        (SET_AFTER_ALL, "Sorry, I meant set the figs to 3."),
    ],
)
def test_good_messages_pass(plan, text):
    assert check(plan, text, PRODUCTS) == []


@pytest.mark.parametrize(
    "plan, text",
    [
        (ADD, ""),
        (ADD, "Add 5 fig."),  # not the exact name
        (ADD, "Add 6 figs."),
        (ADD, "Add five figs."),  # not the wording asked for
        (ADD, "Add 5 boxes of figs."),
        (ADD, "Add 5 kg of figs."),
        (ADD, "Add 5 large figs."),
        (ADD, "Add 5 alba figs."),
        (ADD, "Add 5 figs and some limes."),
        (ADD, "Add 5 figs and a few extras."),
        (ADD, "Remove 5 figs."),
        (ADD, "Change the figs to 5."),
        (ADD, "Add 7, no wait, 5 figs."),
        (JARS, "Add 3 alba honey, raw."),  # no unit
        (JARS, "Add 3 jars of alba honey."),  # variant missing
        (MORE, "Set the figs to 3."),
        (MORE, "3 figs"),  # does not say it is on top of the 5
        (LESS, "Cut the figs down to 3."),
        (LESS, "Remove the figs."),
        (GONE, "Remove 5 figs."),
        (GONE, "Tell me about the figs."),
        (SET, "Make the figs 3 instead."),  # names the product
        (SET, "Add 3 more of them."),
        (UNDO, "Remove the figs."),
        (UNDO, "Thanks!"),
        (SECOND, "Drop the first item."),
        (SECOND, "Drop the second item, the cheddar."),
        (SECOND, "Drop the last item."),
        (SECOND, "Drop the cheddar cheese."),
        (SAME, "Also give me 5 limes, the same as the figs."),
        (SAME, "Also give me limes."),
        (SAME, "Swap the figs for the same number of limes."),
        (DOZEN, "12 figs please"),
        (SEVERAL, "Get me 5 figs."),
        (WRONG_SAME, "Add 5 figs."),
        (WRONG_SAME, "Add 5 figs, no wait, 7."),
        (WRONG_SAME, "Add 7 figs and 5 figs."),
        (WRONG_ACROSS, "Sorry, I meant something else than limes."),
        (WRONG_ACROSS, "Figs."),
        (LESS, "Reduce the figs to 3."),
        (LESS, "Take figs out and leave me with 3."),
        (ADD, "I've added 5 figs."),
        (ADD, "Adding 5 figs to your cart."),
        (ADD, "Do you want to add 5 figs?"),
        (SET_MORE, "Reduce the figs by 3 and add 4 more limes."),
        (SET_MORE, "Figs set to the previous amount minus 3, and 4 more limes."),
        (SET_MORE, "Deduct 3 from the figs and add 4 more limes."),
        (NOT_REMOVED, "Set the figs to 3. Sorry, I meant remove 3 figs."),
        (SET_AFTER_ALL, "Sorry, I meant to take away 3 figs."),
        (WRONG_ACROSS, "Sorry, wrong one, remove the figs."),
        (SET_TWO, "Remove 3 figs and remove the limes."),
        (SET_TWO, "Take away 3 figs, change that, and drop the limes."),
    ],
)
def test_wrong_messages_are_caught(plan, text):
    assert check(plan, text, PRODUCTS)


def test_a_verb_that_is_also_a_product_is_fine():
    assert check(ADD, "Ring up 5 figs.", PRODUCTS) == []


SPECS = [Spec(10, level, "mixed") for level in ("L1", "L2", "L3")]
SPECS += [Spec(5, "L3", "explicit"), replace(BASE, ops_per_turn=(2, 3)), replace(BASE, ops_per_turn=(4, 5))]
SPECS += [replace(BASE, correction=c) for c in CORRECTIONS]


SPECS = pytest.mark.parametrize("spec", SPECS, ids=str)


@pytest.mark.parametrize("effect", EFFECTS)
def test_the_suggested_wordings_pass_the_rules(effect):
    needs, bans, _ = EFFECTS[effect]
    assert len(set(WORDINGS[effect])) >= 5
    for wording in WORDINGS[effect]:
        text = wording.replace("...", "#num figs" if effect != "undone" else "")
        assert all(has(need, text) for need in needs), wording
        assert not any(has(ban, text) for ban in bans), wording


def test_every_effect_has_suggested_wordings():
    assert set(WORDINGS) == set(EFFECTS)


@SPECS
def test_the_template_sentence_of_every_plan_passes(spec):
    catalog = load_catalog("data/catalog/train.json")
    products = {p.name: p for p in catalog}
    for conv in generate_cell(spec, catalog, 60, "rules", "r"):
        for plan in plan_conversation(conv, 5):
            text = sentence(plan)
            assert check(plan, text, products) == [], (text, plan)
