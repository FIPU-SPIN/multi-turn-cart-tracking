"""Checks a conversation against the rules of the task.

It does not know the generator, but it does compute carts with sim.cart and sim.trace.
tests/replay.py checks those two independently.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace

from sim.cart import OpResult, apply_op, same_cart
from sim.catalog import Product, options, quantities
from sim.conversation import Conversation, Correction, Reference, Spec, Turn
from sim.schema import ATTRIBUTE_FIELDS, Attributes, Cart, Line, Op
from sim.trace import Trace

NO_ATTRIBUTES = Attributes()


def check_conversation(conv: Conversation, products: Mapping[str, Product]) -> list[str]:
    """One "turn <n>: <code>" per broken rule. Turn 0 stands for the whole conversation."""
    problems = []
    if len(conv.turns) != conv.spec.turns:
        problems.append("turn 0: turn_count")
    corrections = [(t.correction.target, t.correction.where) for t in conv.turns if t.correction]
    if corrections != ([conv.spec.correction] if conv.spec.correction else []):
        problems.append("turn 0: bad_correction")
    trace = Trace()
    previous: Turn | None = None
    for number, turn in enumerate(conv.turns, start=1):
        codes = _check_turn(conv.spec, turn, previous, trace, products)
        problems.extend(f"turn {number}: {code}" for code in dict.fromkeys(codes))
        previous = turn
    return problems


def _check_turn(
    spec: Spec, turn: Turn, previous: Turn | None, trace: Trace, products: Mapping[str, Product]
) -> list[str]:
    start = trace.carts[-1]
    positions, it = trace.ordinal_positions(), trace.previous_line()
    before_previous = trace.carts[-2] if len(trace.carts) > 1 else ()
    result = trace.play(turn.ops)

    codes = []
    if turn.cart != result.cart:
        codes.append("wrong_cart")
    if not _op_count_fits(spec, turn):
        codes.append("op_count")
    if result.errors:
        return [*codes, "invalid_op"]
    if same_cart(start, result.cart):
        codes.append("no_change")
    carts_before = [start, *(r.cart for r in result.results)]
    for op, cart, op_result in zip(turn.ops, carts_before, result.results):
        codes += _check_effect(op, cart, op_result)

    said = turn.ops if turn.correction is None else (*turn.ops, turn.correction.wrong)
    for op in said:
        codes += _check_fields(spec, op, products)
    named = [op.product for op in turn.ops if op.product is not None]
    if len(set(named)) != len(named):
        codes.append("repeated_product")

    if not _reference_kinds_fit(spec, turn):
        codes.append("reference_style")
    else:
        for op, ref, cart, op_result in zip(turn.ops, turn.refs, carts_before, result.results):
            line = _changed_line(cart, op_result)
            codes += _check_reference(spec, op, ref, line, start, positions, it)
            if ref.kind == "same_but" and named.count(ref.base.product) > (
                ref.base.product == op.product
            ):
                codes.append("bad_same_but")  # the base changes in this very turn
            if ref.kind != "same_but" and _is_second_line(op, cart, op_result):
                codes.append("second_line")
    if _has_undo(turn) and previous is not None:
        if _has_undo(previous) or previous.correction is not None:
            codes.append("undo_sequence")
    if turn.correction is not None:
        codes += _check_correction(turn, turn.correction, previous, start, before_previous)

    effects = {r.effect for r in result.results}
    expected_tags = set()
    if effects & {"merged", "reduced"}:
        expected_tags.add("arithmetic")
    if "undone" in effects:
        expected_tags.add("undo")
    if len(turn.tags) != len(expected_tags) or set(turn.tags) != expected_tags:
        codes.append("bad_tags")
    return codes


def _is_across(turn: Turn) -> bool:
    return turn.correction is not None and turn.correction.where == "across"


def _has_undo(turn: Turn) -> bool:
    return any(op.action == "undo" for op in turn.ops)


def _op_count_fits(spec: Spec, turn: Turn) -> bool:
    count = len(turn.ops)
    if _is_across(turn) and _has_undo(turn):
        count -= 1
    if count == 1 and turn.ops[-1].action == "clear":
        return True
    low, high = spec.ops_per_turn
    return low <= count <= high


def _check_fields(spec: Spec, op: Op, products: Mapping[str, Product]) -> list[str]:
    codes = []
    if (spec.level == "L1" and op.unit is not None) or (
        spec.level != "L3" and op.attributes != NO_ATTRIBUTES
    ):
        codes.append("level_fields")
    if op.product is None:
        return codes
    product = products.get(op.product)
    if product is None:
        return [*codes, "unknown_product"]
    stated = [(getattr(op.attributes, f), options(product, f)) for f in ATTRIBUTE_FIELDS]
    if any(
        value is not None and value not in allowed
        for value, allowed in [(op.unit, product.units), *stated]
    ):
        codes.append("unknown_value")
    return codes


def _changed_line(cart: Cart, result: OpResult) -> Line | None:
    """The line as it was before the op, or None if the op did not work on an existing line."""
    if result.index is None or result.effect == "appended":
        return None
    return cart[result.index]


def _is_second_line(op: Op, cart: Cart, result: OpResult) -> bool:
    """A new line next to one that differs only in its attributes."""
    return result.effect == "appended" and any(
        (line.product, line.unit) == (op.product, op.unit) for line in cart
    )


def _check_effect(op: Op, cart: Cart, result: OpResult) -> list[str]:
    """What a valid operation did to the cart."""
    line = _changed_line(cart, result)
    codes = _check_quantity(op, line)
    if same_cart(cart, result.cart):
        codes.append("no_change")
    if result.effect == "changed" and _count_changes(line, result.cart[result.index]) > 1:
        codes.append("two_changes")
    if any(line.quantity not in quantities(line.unit) for line in result.cart):
        codes.append("quantity_range")
    units: dict[str, str | None] = {}
    if any(units.setdefault(line.product, line.unit) != line.unit for line in result.cart):
        codes.append("two_units")
    return codes


def _count_changes(old: Line, new: Line) -> int:
    fields = [(old.quantity, new.quantity), (old.unit, new.unit)]
    fields += [(getattr(old.attributes, f), getattr(new.attributes, f)) for f in ATTRIBUTE_FIELDS]
    return sum(before != after for before, after in fields)


def _check_quantity(op: Op, line: Line | None) -> list[str]:
    if op.quantity is None:
        return []
    codes = []
    unit = op.unit if op.unit is not None or line is None else line.unit
    if op.quantity not in quantities(unit):
        codes.append("quantity_range")
    if op.action == "remove" and line is not None and op.quantity > line.quantity:
        codes.append("removes_too_much")
    return codes


def _reference_kinds_fit(spec: Spec, turn: Turn) -> bool:
    if len(turn.refs) != len(turn.ops):
        return False
    for op, ref in zip(turn.ops, turn.refs):
        if (ref.kind == "correction") != _is_across(turn):
            return False
        if ref.kind == "correction":
            continue
        if (ref.kind == "undo") != (op.action == "undo"):
            return False
        if spec.references == "explicit" and ref.kind != "explicit":
            return False
        # With several operations per turn, "it" and "the second one" have no single meaning.
        if spec.ops_per_turn != (1, 1) and ref.kind in ("pronoun", "ordinal"):
            return False
    return True


def _check_reference(
    spec: Spec,
    op: Op,
    ref: Reference,
    line: Line | None,
    start: Cart,
    positions: tuple[int, ...],
    it: int | None,
) -> list[str]:
    if ref.kind == "ordinal":
        if ref.position not in positions or line != start[ref.position - 1]:
            return ["bad_ordinal"]
    elif ref.kind == "pronoun":
        if it is None or line != start[it]:
            return ["bad_pronoun"]
    elif ref.kind == "same_but":
        if op.action != "add" or not _is_same_but(spec, op, ref, start):
            return ["bad_same_but"]
    return []


def _is_same_but(spec: Spec, op: Op, ref: Reference, start: Cart) -> bool:
    base = ref.base
    if base is None or base not in start or op.quantity is None:
        return False
    new = Line(op.product, op.quantity, op.unit, op.attributes)
    if ref.changed == "product":
        return spec.level != "L3" and new != base and replace(new, product=base.product) == base
    if spec.level != "L3" or ref.changed not in ATTRIBUTE_FIELDS:
        return False
    old_value = getattr(base.attributes, ref.changed)
    new_value = getattr(op.attributes, ref.changed)
    if old_value is None or new_value in (None, old_value):
        return False
    return replace(new, attributes=replace(new.attributes, **{ref.changed: old_value})) == base


def _check_correction(
    turn: Turn,
    correction: Correction,
    previous: Turn | None,
    start: Cart,
    before_previous: Cart,
) -> list[str]:
    wrong = correction.wrong
    if correction.where == "across":
        if previous is None or previous.ops != (wrong,) or len(turn.ops) != 2:
            return ["bad_correction"]
        if turn.ops[0].action != "undo":
            return ["bad_correction"]
        cart = before_previous
    else:
        if len(turn.ops) != 1:
            return ["bad_correction"]
        cart = start
    right = turn.ops[-1]
    if "undo" in (right.action, wrong.action):
        return ["bad_correction"]
    same_except_target = replace(
        wrong, **{correction.target: getattr(right, correction.target)}
    )
    wrong_result, right_result = apply_op(cart, wrong), apply_op(cart, right)
    if (
        same_except_target != right
        or wrong_result.error
        or right_result.error
        or same_cart(wrong_result.cart, right_result.cart)
    ):
        return ["bad_correction"]
    codes = _check_quantity(wrong, _changed_line(cart, wrong_result))
    if codes:
        return codes
    sensible = not _check_effect(wrong, cart, wrong_result)
    return [] if sensible and not _is_second_line(wrong, cart, wrong_result) else ["bad_correction"]
