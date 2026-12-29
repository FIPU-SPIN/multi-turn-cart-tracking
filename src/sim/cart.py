"""What each operation does to a cart. Every gold cart comes from here."""
from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, replace

from sim.schema import ATTRIBUTE_FIELDS, Cart, Line, Op


@dataclass(frozen=True)
class OpResult:
    """`index` is the line's position before the op, or its new position for "appended"."""

    cart: Cart
    effect: str | None
    index: int | None
    error: str | None


@dataclass(frozen=True)
class TurnResult:
    cart: Cart
    results: tuple[OpResult, ...]

    @property
    def errors(self) -> tuple[str, ...]:
        return tuple(r.error for r in self.results if r.error is not None)


def targets(cart: Cart, op: Op) -> tuple[int, ...]:
    """Positions of the lines that have the op's product and every attribute it states."""
    return tuple(
        i
        for i, line in enumerate(cart)
        if line.product == op.product
        and all(
            getattr(op.attributes, field) in (None, getattr(line.attributes, field))
            for field in ATTRIBUTE_FIELDS
        )
    )


def apply_op(cart: Cart, op: Op) -> OpResult:
    if op.action == "undo":
        raise ValueError("undo needs the earlier carts, use apply_turn")
    if op.action == "clear":
        return OpResult((), "cleared", None, None)
    if op.product is None:
        return _invalid(cart, "missing_product")
    if op.quantity is not None and op.quantity < 1:
        return _invalid(cart, "bad_quantity")
    return {"add": _add, "remove": _remove, "update": _update}[op.action](cart, op)


def _invalid(cart: Cart, error: str) -> OpResult:
    return OpResult(cart, None, None, error)


def _with_line(cart: Cart, index: int, line: Line) -> Cart:
    return (*cart[:index], line, *cart[index + 1 :])


def _add(cart: Cart, op: Op) -> OpResult:
    if op.quantity is None:
        return _invalid(cart, "missing_quantity")
    new = Line(op.product, op.quantity, op.unit, op.attributes)
    for i, line in enumerate(cart):
        if replace(line, quantity=new.quantity) == new:
            merged = replace(line, quantity=line.quantity + new.quantity)
            return OpResult(_with_line(cart, i, merged), "merged", i, None)
    return OpResult((*cart, new), "appended", len(cart), None)


def _remove(cart: Cart, op: Op) -> OpResult:
    found = targets(cart, op)
    if len(found) != 1:
        return _invalid(cart, "several_targets" if found else "no_target")
    i = found[0]
    line = cart[i]
    if op.quantity is not None and op.unit not in (None, line.unit):
        return _invalid(cart, "unit_mismatch")
    if op.quantity is None or op.quantity >= line.quantity:
        return OpResult((*cart[:i], *cart[i + 1 :]), "removed", i, None)
    reduced = replace(line, quantity=line.quantity - op.quantity)
    return OpResult(_with_line(cart, i, reduced), "reduced", i, None)


def _update(cart: Cart, op: Op) -> OpResult:
    found = targets(cart, op)
    if len(found) > 1:
        return _invalid(cart, "several_targets")
    changes: dict = {}
    if op.quantity is not None:
        changes["quantity"] = op.quantity
    if op.unit is not None:
        changes["unit"] = op.unit
    if found:
        i = found[0]
    else:
        same_product = [i for i, line in enumerate(cart) if line.product == op.product]
        if len(same_product) != 1:
            return _invalid(cart, "no_target")
        i = same_product[0]
        stated = {
            field: getattr(op.attributes, field)
            for field in ATTRIBUTE_FIELDS
            if getattr(op.attributes, field) is not None
        }
        changes["attributes"] = replace(cart[i].attributes, **stated)
    if not changes:
        return _invalid(cart, "nothing_to_change")
    return OpResult(_with_line(cart, i, replace(cart[i], **changes)), "changed", i, None)


def apply_turn(carts: Sequence[Cart], ops: Sequence[Op]) -> TurnResult:
    """Apply one turn. `carts` holds the empty cart and the cart after every finished turn."""
    cart = carts[-1]
    results = []
    for op in ops:
        if op.action != "undo":
            result = apply_op(cart, op)
        elif len(carts) < 2:
            result = _invalid(cart, "nothing_to_undo")
        else:
            result = OpResult(carts[-2], "undone", None, None)
        cart = result.cart
        results.append(result)
    return TurnResult(cart, tuple(results))


def same_cart(a: Cart, b: Cart) -> bool:
    return Counter(a) == Counter(b)
