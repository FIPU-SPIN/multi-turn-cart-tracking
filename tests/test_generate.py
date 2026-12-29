import os
import random
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

from replay import replay_problems
from sim.conversation import Spec, conversation_to_dict
from sim.generate import (
    CORRECTION_SHARES,
    EFFECT_SHARES,
    KIND_SHARES,
    MULTI_KIND_SHARES,
    _Mixes,
    generate_cell,
)
from sim.schema import LEVELS, Attributes
from sim.validate import check_conversation

ONE_TURN = [Spec(1, level, "explicit") for level in LEVELS]
LONGER = [
    Spec(turns, level, references)
    for turns in (3, 5, 10)
    for level in LEVELS
    for references in ("explicit", "mixed")
]


def name(spec):
    return f"t{spec.turns}-{spec.level}-{spec.references}"


@pytest.fixture(scope="module")
def catalog(make_catalog):
    return make_catalog("item")


@pytest.fixture(scope="module")
def products(catalog):
    return {p.name: p for p in catalog}


@pytest.fixture(scope="module")
def core(catalog):
    return {
        spec: generate_cell(spec, catalog, 200, f"7:{name(spec)}", name(spec))
        for spec in ONE_TURN + LONGER
    }


def later_ops(convs):
    """(op, reference) for every op after the first turn."""
    return [pair for c in convs for t in c.turns[1:] for pair in zip(t.ops, t.refs)]


def shares(values):
    counts = Counter(values)
    return {value: count / sum(counts.values()) for value, count in counts.items()}


def test_every_conversation_passes_the_checker(core, products):
    problems = {
        conv.id: found
        for convs in core.values()
        for conv in convs
        if (found := check_conversation(conv, products))
    }
    assert problems == {}


def test_size_and_ids(core):
    assert all(len(convs) == 200 for convs in core.values())
    first = core[ONE_TURN[0]]
    assert [c.id for c in first[:2]] == ["t1-L1-explicit-0001", "t1-L1-explicit-0002"]


@pytest.mark.parametrize("spec", [s for s in LONGER if s.references == "mixed"], ids=name)
def test_reference_shares(core, spec):
    found = shares(ref.kind for op, ref in later_ops(core[spec]) if op.action != "clear")
    assert found == pytest.approx(KIND_SHARES, abs=0.05)


def effects(convs):
    """What every turn after the first does to the cart, for one operation per turn."""
    for conv in convs:
        for before, turn in zip(conv.turns, conv.turns[1:]):
            (op,) = turn.ops
            if op.action == "add":
                yield "new" if len(turn.cart) > len(before.cart) else "top_up"
            elif op.action == "remove":
                yield "drop" if len(turn.cart) < len(before.cart) else "reduce"
            elif op.action == "update":
                yield "update"


@pytest.mark.parametrize("spec", LONGER, ids=name)
def test_effect_shares(core, spec):
    assert shares(effects(core[spec])) == pytest.approx(EFFECT_SHARES[spec.references], abs=0.05)


PAIRED = [(turns, level) for turns in (3, 5, 10) for level in LEVELS]


@pytest.mark.parametrize("turns, level", PAIRED)
def test_references_do_not_change_the_cart_size(core, turns, level):
    named, mixed = (
        sum(len(c.turns[-1].cart) for c in core[Spec(turns, level, references)]) / 200
        for references in ("explicit", "mixed")
    )
    assert mixed == pytest.approx(named, rel=0.12)


@pytest.mark.parametrize("turns, level", PAIRED)
def test_references_do_not_change_the_amount_of_arithmetic(core, turns, level):
    named, mixed = (
        sum("arithmetic" in t.tags for c in core[Spec(turns, level, references)] for t in c.turns)
        / (200 * (turns - 1))
        for references in ("explicit", "mixed")
    )
    assert mixed == pytest.approx(named, abs=0.03)


def test_no_duplicates(core):
    convs = core[Spec(1, "L1", "explicit")]
    assert len({tuple(t.ops for t in c.turns) for c in convs}) == 200


def test_operations_already_used_elsewhere_are_not_repeated(catalog):
    spec = Spec(1, "L1", "explicit")
    seen = set()
    first = generate_cell(spec, catalog[:2], 30, "a", "a", seen)
    second = generate_cell(spec, catalog[:2], 30, "b", "b", seen)
    assert len({tuple(t.ops for t in c.turns) for c in first + second}) == 60
    with pytest.raises(RuntimeError, match="turns=1"):
        generate_cell(spec, catalog[:2], 1, "c", "c", seen)


def new_products_by_name(convs):
    for conv in convs:
        cart = ()
        for turn in conv.turns:
            for op, ref in zip(turn.ops, turn.refs):
                in_cart = any(line.product == op.product for line in cart)
                if op.action == "add" and ref.kind == "explicit" and not in_cart:
                    yield op
            cart = turn.cart


@pytest.mark.parametrize("spec", ONE_TURN[1:] + [s for s in LONGER if s.level != "L1"], ids=name)
def test_unstated_values_occur(core, products, spec):
    ops = list(new_products_by_name(core[spec]))
    with_units = [op for op in ops if products[op.product].units]
    assert 0.15 < sum(op.unit is None for op in with_units) / len(with_units) < 0.35
    if spec.level == "L3":
        assert 0.10 < sum(op.attributes == Attributes() for op in ops) / len(ops) < 0.35


def test_clear_is_rare_and_only_in_long_conversations(core):
    for spec, convs in core.items():
        clears = [
            sum(op.action == "clear" for t in c.turns for op in t.ops) for c in convs
        ]
        assert max(clears) <= 1
        if spec.turns < 5:
            assert sum(clears) == 0
    long = [c for spec, convs in core.items() if spec.turns >= 5 for c in convs]
    cleared = sum(op.action == "clear" for c in long for t in c.turns for op in t.ops)
    assert 0.02 < cleared / len(long) < 0.07


HASH_SCRIPT = """
import hashlib, json
from sim.catalog import Product
from sim.conversation import Spec, conversation_to_dict
from sim.generate import generate_cell
catalog = [Product(f"p{i}", ("jar", "g"), ("a", "b"), ("small", "large"), ("x", "y")) for i in range(40)]
convs = generate_cell(Spec(10, "L3", "mixed"), catalog, 50, "seed", "x")
text = json.dumps([conversation_to_dict(c) for c in convs])
print(hashlib.sha256(text.encode()).hexdigest())
"""


def test_same_seed_same_data_in_another_process():
    src = str(Path(__file__).parents[1] / "src")
    digests = {
        subprocess.run(
            [sys.executable, "-c", HASH_SCRIPT],
            env={**os.environ, "PYTHONPATH": src, "PYTHONHASHSEED": hash_seed},
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        for hash_seed in ("1", "2")
    }
    assert len(digests) == 1 and len(digests.pop().strip()) == 64


CORRECTIONS = [
    (target, where)
    for target in ("quantity", "product", "action")
    for where in ("same", "across")
]


@pytest.fixture(scope="module")
def corrected(catalog):
    return {
        spec: generate_cell(spec, catalog, 200, f"7:{spec}", "corr")
        for level in LEVELS
        for pair in CORRECTIONS
        for spec in [Spec(5, level, "mixed", pair)]
    }


@pytest.fixture(scope="module")
def several(catalog):
    return {
        spec: generate_cell(spec, catalog, 200, f"7:{spec}", "ops")
        for level in LEVELS
        for ops_per_turn in ((2, 3), (4, 5))
        for spec in [Spec(5, level, "mixed", None, ops_per_turn)]
    }


def problems_in(groups, products):
    return {
        (spec, conv.id): found
        for spec, convs in groups.items()
        for conv in convs
        if (found := check_conversation(conv, products))
    }


def test_corrections_pass_the_checker(corrected, products):
    assert problems_in(corrected, products) == {}


def test_correction_turns_vary(corrected):
    for spec, convs in corrected.items():
        places = Counter(i for c in convs for i, t in enumerate(c.turns, 1) if t.correction)
        assert sum(places.values()) == 200
        assert len(places) >= 3 and min(places.values()) >= 20, (spec, places)


def corrected_ops(convs):
    """(wrong action, right action) of every correction."""
    fixes = [t for c in convs for t in c.turns if t.correction]
    return [(t.correction.wrong.action, t.ops[-1].action) for t in fixes]


def test_action_corrections_cover_all_pairs_equally(corrected):
    for spec, convs in corrected.items():
        if spec.correction[0] == "action":
            pairs = Counter(corrected_ops(convs))
            assert len(pairs) == 6 and min(pairs.values()) >= 30, (spec, pairs)


@pytest.mark.parametrize("pair", CORRECTIONS)
def test_the_shortest_conversations_with_a_correction(catalog, products, pair):
    turns = 3 if pair == ("action", "across") else 2
    for length in (turns, turns + 1):
        spec = Spec(length, "L3", "mixed", pair)
        convs = generate_cell(spec, catalog, 40, f"7:{spec}", "short")
        assert problems_in({spec: convs}, products) == {}
        assert replayed({spec: convs}) == {}


def test_other_corrections_have_the_usual_action_mix(corrected):
    for spec, convs in corrected.items():
        if spec.correction[0] != "action":
            found = shares(right for _, right in corrected_ops(convs))
            assert found == pytest.approx(CORRECTION_SHARES, abs=0.05), spec


def replayed(groups):
    return {
        (spec, conv.id): found
        for spec, convs in groups.items()
        for conv in convs
        if (found := replay_problems(conversation_to_dict(conv)))
    }


def test_a_second_implementation_gives_the_same_carts(core):
    assert replayed(core) == {}


def test_a_second_implementation_agrees_on_corrections(corrected):
    assert replayed(corrected) == {}


def test_a_second_implementation_agrees_on_several_operations(several):
    assert replayed(several) == {}


def test_several_operations_pass_the_checker(several, products):
    assert problems_in(several, products) == {}
    for spec, convs in several.items():
        assert {len(t.ops) for c in convs for t in c.turns} == set(spec.ops_per_turn)


def test_action_shares_hold_with_several_operations(several):
    mixed = EFFECT_SHARES["mixed"]
    expected = {
        "add": mixed["new"] + mixed["top_up"],
        "update": mixed["update"],
        "remove": mixed["reduce"] + mixed["drop"],
    }
    for spec, convs in several.items():
        found = shares(op.action for op, _ in later_ops(convs) if op.action != "undo")
        assert found == pytest.approx(expected, abs=0.05), spec


def test_references_with_several_operations(several):
    for spec, convs in several.items():
        turns = [t for c in convs for t in c.turns[1:]]
        plain = [t for t in turns if t.ops[0].action != "undo"]
        assert 0.10 < 1 - len(plain) / len(turns) < 0.20, spec
        found = shares(ref.kind for t in plain for ref in t.refs)
        assert found == pytest.approx(MULTI_KIND_SHARES, abs=0.05), spec


@pytest.mark.parametrize(
    "spec",
    [
        Spec(1, "L1", "explicit", ("quantity", "across")),
        Spec(1, "L1", "explicit", ("quantity", "same")),
        Spec(2, "L1", "explicit", ("action", "across")),
        Spec(5, "L1", "mixed", ("quantity", "same"), (2, 3)),
    ],
)
def test_impossible_spec_fails_clearly(catalog, spec):
    with pytest.raises(ValueError, match="correction"):
        generate_cell(spec, catalog, 1, "x", "x")


def test_a_catalog_that_is_too_small_fails_clearly(catalog):
    with pytest.raises(ValueError, match="products"):
        generate_cell(Spec(3, "L1", "explicit", None, (4, 5)), catalog[:6], 20, "x", "x")


def test_saved_shares_can_be_restored_more_than_once():
    mixes = _Mixes(Spec(5, "L1", "mixed"))
    saved = mixes.counts()
    for _ in range(3):
        mixes.restore(saved)
        assert sum(mixes.effects.counts.values()) == 0
        mixes.effects.pick(["new"], random.Random("x"))
