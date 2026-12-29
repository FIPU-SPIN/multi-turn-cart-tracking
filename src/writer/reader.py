"""The second model reads each message back into operations. Its cart must match the gold cart."""
from __future__ import annotations

import json
import re
from collections.abc import Sequence

from sim.cart import apply_turn, same_cart
from sim.catalog import COUNT_UNITS, MEASURE_UNITS
from sim.schema import ATTRIBUTE_FIELDS, Attributes, Cart, Line, Op, SchemaError
from sim.schema import cart_to_json, normalize_text, ops_from_json, ops_to_json
from writer.prompts import system_prompt

_KEYS = {
    "L1": '"action", "product", "quantity"',
    "L2": '"action", "product", "quantity", "unit"',
    "L3": '"action", "product", "quantity", "unit", "attributes" (with the keys "brand", "size", "variant")',
}
_UNITS = ", ".join((*MEASURE_UNITS, *COUNT_UNITS))
_RULES = {
    "L1": "",
    "L2": f"\n- A unit is one of: {_UNITS}.",
    "L3": f"\n- A unit is one of: {_UNITS}.\n- A size is small, medium, large or family size. A brand "
    "is an unusual made-up name. Any other property is the variant.",
}


_MARBLES, _BUTTONS = Line("marbles", 15), Line("buttons", 4)
_CHALK = Line("chalk", 2, None, Attributes(brand="tolvane", variant="white"))
_GLASS = Attributes(brand="tolvane", size="small", variant="glass")
# (first level that shows it, cart before, previous message, cart now, new message, answer).
# The products are in neither product list.
EXAMPLES = (
    ("L1", None, None, (), "Fifteen marbles please.", (Op("add", "marbles", 15),)),
    ("L1", (), "Get me 15 marbles.", (_MARBLES,), "And 5 more of those.", (Op("add", "marbles", 5),)),
    ("L1", (), "Get me 15 marbles.", (_MARBLES,), "I need three chalk, no, sorry, six chalk.",
     (Op("add", "chalk", 6),)),
    ("L1", (_MARBLES,), "Add 4 buttons.", (_MARBLES, _BUTTONS), "Oops, I meant 9 buttons.",
     (Op("undo"), Op("add", "buttons", 9))),
    ("L1", (_MARBLES,), "Add 4 buttons.", (_MARBLES, _BUTTONS),
     "Make the marbles a dozen and drop the buttons.",
     (Op("update", "marbles", 12), Op("remove", "buttons"))),
    ("L1", (_MARBLES,), "Add 4 buttons.", (_MARBLES, _BUTTONS), "Also as many chalk as marbles.",
     (Op("add", "chalk", 15),)),
    ("L1", (_MARBLES,), "Add 4 buttons.", (_MARBLES, _BUTTONS), "Never mind that.", (Op("undo"),)),
    ("L1", (_MARBLES,), "Remove the marbles.", (), "I would like to add 3 chalk to my cart.",
     (Op("add", "chalk", 3),)),
    ("L1", (_MARBLES,), "Add 4 buttons.", (_MARBLES, _BUTTONS),
     "Put in six chalk, hold on, that should be 8 chalk.", (Op("add", "chalk", 8),)),
    ("L1", (_MARBLES,), "Add 4 buttons.", (_MARBLES, _BUTTONS), "Take 2 out of it, please.",
     (Op("remove", "buttons", 2),)),
    ("L1", (_MARBLES,), "Add 4 buttons.", (_MARBLES, _BUTTONS),
     "Add 5 marbles and set the buttons to three.",
     (Op("add", "marbles", 5), Op("update", "buttons", 3))),
    ("L2", None, None, (), "Two cans of lamp oil and 500 g chalk.",
     (Op("add", "lamp oil", 2, "can"), Op("add", "chalk", 500, "g"))),
    ("L3", None, None, (), "Three small tolvane glass marbles.", (Op("add", "marbles", 3, None, _GLASS),)),
    ("L3", (), "2 white tolvane chalk", (_CHALK,), "The same again, but in blue.",
     (Op("add", "chalk", 2, None, Attributes(brand="tolvane", variant="blue")),)),
)


def reader_chat(level: str, before: Cart | None, previous: str | None, now: Cart, text: str) -> list[dict]:
    system = system_prompt("reader").replace("KEYS", _KEYS[level]).replace("LEVEL_RULES", _RULES[level])
    chat = [{"role": "system", "content": system}]
    for first, *example, ops in EXAMPLES:
        if first <= level:
            chat.append({"role": "user", "content": _question(level, *example)})
            answer = json.dumps(ops_to_json(ops, level), ensure_ascii=False)
            chat.append({"role": "assistant", "content": answer})
    return [*chat, {"role": "user", "content": _question(level, before, previous, now, text)}]


def _question(level: str, before: Cart | None, previous: str | None, now: Cart, text: str) -> str:
    show = lambda cart: json.dumps(cart_to_json(cart, level)["cart"], ensure_ascii=False)
    rows = []
    if previous is not None:
        rows = [f"Cart before the previous message: {show(before)}", f"Previous message: {previous}"]
    rows += [f"Cart now: {show(now)}", f"New message: {text}"]
    return "\n".join(rows)


def agrees(answer: str, level: str, carts: Sequence[Cart], gold: Cart) -> bool:
    """carts: the empty cart and the correct cart after every earlier turn."""
    try:
        names = {line.product for cart in (*carts, gold) for line in cart}
        ops = ops_from_json(_complete(json.loads(_json_part(answer)), level, names), level)
    except (ValueError, SchemaError, TypeError, AttributeError, KeyError):
        return False
    result = apply_turn(carts, ops)
    return bool(ops) and not result.errors and same_cart(result.cart, gold)


def _json_part(answer: str) -> str:
    match = re.search(r"\{.*\}|\[.*\]", answer, re.DOTALL)
    return match.group() if match else ""


def _complete(data: dict | list, level: str, names: set[str]) -> dict:
    """Accept a bare list, missing keys and "fig" for "figs": the form is not being checked here."""
    ops = []
    for op in data if isinstance(data, list) else data["operations"]:
        product = op.get("product")
        if product and normalize_text(product) not in names:
            forms = (product + "s", product.removesuffix("s"))
            product = next((form for form in forms if normalize_text(form) in names), product)
        full = {"action": op["action"], "product": product, "quantity": op.get("quantity")}
        if level != "L1":
            full["unit"] = op.get("unit")
        if level == "L3":
            full["attributes"] = {f: (op.get("attributes") or {}).get(f) for f in ATTRIBUTE_FIELDS}
        ops.append(full)
    return {"operations": ops}
