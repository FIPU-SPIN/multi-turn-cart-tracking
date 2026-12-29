"""Compares carts. Line order does not count."""
from __future__ import annotations

import random
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from dataclasses import replace

from sim.cart import same_cart
from sim.conversation import conversation_from_dict
from sim.schema import ATTRIBUTE_FIELDS, Cart, Line, cart_from_json, normalize_text


def same_words(a: Cart, b: Cart) -> bool:
    """The lenient score: like same_cart, but "jasmine tea" is the same as "tea" with the variant "jasmine".
    The words of product and variant are compared together, in any order."""
    return same_cart(tuple(map(_unsplit, a)), tuple(map(_unsplit, b)))


def _unsplit(line: Line) -> Line:
    words = normalize_text(line.product + " " + (line.attributes.variant or "")).split()
    return replace(line, product=" ".join(sorted(words)), attributes=replace(line.attributes, variant=None))


def turns(rows: Sequence[dict], results: Sequence[dict], same: Callable[[Cart, Cart], bool] = same_cart) -> list[dict]:
    """One record per turn, in the order of the results. rows may hold more conversations."""
    by_id = {row["conversation"]["id"]: row for row in rows}
    out = []
    for result in results:
        conv = conversation_from_dict(by_id[result["id"]]["conversation"])
        for t, (turn, got) in enumerate(zip(conv.turns, result["turns"], strict=True), start=1):
            cart = cart_from_json(got["cart"], conv.spec.level)
            correct = got["valid"] and same(cart, turn.cart)
            kinds = "correction" if turn.correction else "+".join(dict.fromkeys(r.kind for r in turn.refs))
            unsaid, made_up = _made_up(turn.cart, cart, conv.spec.level)
            out.append({
                "id": conv.id, "cell": conv.id.rsplit("-", 1)[0], "turn": t, "correct": correct, "kind": kinds,
                "action": "+".join(dict.fromkeys(op.action for op in turn.ops)),
                "error": None if correct else _error(turn.cart, cart, got),
                "unsaid": unsaid, "made_up": made_up,
            })
    return out


def _error(gold: Cart, cart: Cart, got: dict) -> str:
    """The most basic thing that went wrong in the cart."""
    if not got["valid"]:
        return "format"
    if got["invalid_ops"]:
        return "invalid operation"
    want, have = Counter(x.product for x in gold), Counter(x.product for x in cart)
    if want - have and have - want:
        return "wrong product"
    if want - have:
        return "missing item"
    if have - want:
        return "extra item"
    for name, key in (
        ("quantity", lambda x: (x.product, x.quantity)), ("unit", lambda x: (x.product, x.unit)),
        ("attribute", lambda x: (x.product, x.attributes)),
    ):
        if Counter(map(key, gold)) != Counter(map(key, cart)):
            return name
    return "mixed up lines"


def _made_up(gold: Cart, cart: Cart, level: str) -> tuple[int, int]:
    """Fields that the user never stated, and how many of them have a value. Products with one line only."""
    if level == "L1":
        return 0, 0
    alone = lambda c: {x.product: x for x in c if sum(y.product == x.product for y in c) == 1}
    mine, unsaid, filled = alone(cart), 0, 0
    for product, line in alone(gold).items():
        if product in mine:
            fields = [(line.unit, mine[product].unit)]
            if level == "L3":
                fields += [(getattr(line.attributes, f), getattr(mine[product].attributes, f)) for f in ATTRIBUTE_FIELDS]
            unsaid += sum(g is None for g, _ in fields)
            filled += sum(g is None and h is not None for g, h in fields)
    return unsaid, filled


def summary(scored: Sequence[dict]) -> dict:
    talks = _by_talk(scored)
    unsaid = sum(s["unsaid"] for s in scored)
    return {
        "turns": sum(s["correct"] for s in scored) / len(scored),
        "conversations": sum(all(s["correct"] for s in talk) for talk in talks) / len(talks),
        "made_up": sum(s["made_up"] for s in scored) / unsaid if unsaid else None,
        "errors": dict(Counter(s["error"] for s in scored if s["error"]).most_common()),
    }


def interval(scored: Sequence[dict], value: Callable[[Sequence[dict]], float], n: int = 1000) -> tuple[float, float]:
    """95% interval from drawing whole conversations again."""
    talks, rng = _by_talk(scored), random.Random(0)
    values = sorted(value([s for talk in rng.choices(talks, k=len(talks)) for s in talk]) for _ in range(n))
    return values[int(0.025 * n)], values[int(0.975 * n) - 1]


def _by_talk(scored: Sequence[dict]) -> list[list[dict]]:
    talks = defaultdict(list)
    for s in scored:
        talks[s["id"]].append(s)
    return list(talks.values())
