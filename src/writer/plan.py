"""Decides what each user message says. The writer model only decides how it says it."""
from __future__ import annotations

import random
from dataclasses import dataclass

from sim.cart import apply_op
from sim.conversation import Conversation, Correction, Reference, Turn
from sim.schema import ATTRIBUTE_FIELDS, Attributes, Cart, Line, Op
from sim.trace import Trace
from writer.numbers import choose_wording

EXPLICIT = Reference("explicit")


@dataclass(frozen=True)
class Part:
    """What the message says about one operation. None or empty: it must not be said.

    before: the line the operation works on, as it was. changes: the one attribute an
    update or a "same but" replaces. unit is said only together with a quantity.
    """

    op: Op
    ref: Reference
    effect: str
    before: Line | None = None
    name: str | None = None
    quantity: str | None = None
    number: int | None = None
    unit: str | None = None
    attributes: tuple[tuple[str, str], ...] = ()
    changes: str | None = None
    base_named: bool = False


@dataclass(frozen=True)
class Plan:
    """cart: before this turn. wrong: what a correction takes back."""

    parts: tuple[Part, ...]
    cart: Cart
    correction: Correction | None = None
    wrong: Part | None = None

    @property
    def target(self) -> str | None:
        return self.correction and self.correction.target

    @property
    def where(self) -> str | None:
        return self.correction and self.correction.where


def plan_conversation(conv: Conversation, seed: int | str) -> list[Plan]:
    rng = random.Random(f"{seed}:{conv.source_id or conv.id}")
    trace = Trace()
    plans = []
    said = None  # the last amount of the turn before
    for turn in conv.turns:
        plans.append(_plan_turn(turn, trace, said, rng))
        trace.play(turn.ops)
        said = turn.ops[-1].quantity
    return plans


def _plan_turn(turn: Turn, trace: Trace, said: int | None, rng: random.Random) -> Plan:
    start = trace.carts[-1]
    it = trace.previous_line()
    previous = None if it is None or len(turn.ops) > 1 else start[it]
    if previous and said not in (None, previous.quantity):
        previous = None  # after "3 more", "the same amount" could be the 3 or the new total
    fix = turn.correction
    steps = list(zip(turn.ops, turn.refs))
    cart = start
    parts = []
    if steps[0][0].action == "undo":
        cart = trace.carts[-2]
        if fix is None:
            parts.append(Part(Op("undo"), steps[0][1], "undone"))
        steps = steps[1:]
    before_fix = cart
    for op, ref in steps:
        parts.append(_part(op, ref, cart, previous, rng))
        cart = apply_op(cart, op).cart
    wrong = fix and _part(fix.wrong, EXPLICIT, before_fix, None, rng)
    return Plan(tuple(parts), start, fix, wrong)


def _part(op: Op, ref: Reference, cart: Cart, previous: Line | None, rng: random.Random) -> Part:
    result = apply_op(cart, op)
    if op.action == "clear":
        return Part(op, ref, "cleared")
    before = None if result.effect == "appended" else cart[result.index]
    if ref.kind == "same_but":
        named = ref.base != previous or rng.random() < 0.5
        said = _stated(op.attributes) if ref.changed == "product" else ()
        if ref.changed != "product":
            said = ((ref.changed, getattr(op.attributes, ref.changed)),)
        name = op.product if ref.changed == "product" else None
        return Part(
            op, ref, "appended", name=name, attributes=said, changes=ref.changed, base_named=named
        )
    changes = _changed_attribute(op, before) if op.action == "update" else None
    by_name = ref.kind in ("explicit", "correction")
    if changes:
        said = ((changes, getattr(op.attributes, changes)),)
    elif by_name:
        said = _stated(op.attributes)
        alone = sum(line.product == op.product for line in cart) == 1
        if op.action != "add" and said and alone and rng.random() < 0.5:
            said = ()
    else:
        said = ()
    unit = op.unit if op.quantity is not None else None
    quantity = None
    if op.quantity is not None:
        singular = unit is not None or (by_name and not op.product.endswith("s"))
        quantity = choose_wording(op.quantity, unit, op.action, singular, rng)
    return Part(
        op, ref, result.effect, before, op.product if by_name else None,
        quantity, op.quantity, unit, said, changes,
    )


def _stated(attributes: Attributes) -> tuple[tuple[str, str], ...]:
    pairs = ((field, getattr(attributes, field)) for field in ATTRIBUTE_FIELDS)
    return tuple((field, value) for field, value in pairs if value is not None)


def _changed_attribute(op: Op, before: Line) -> str | None:
    for field, value in _stated(op.attributes):
        if value != getattr(before.attributes, field):
            return field
    return None
