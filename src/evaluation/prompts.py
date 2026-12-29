"""System prompts and inputs of the three setups."""
from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import replace
from functools import lru_cache

from sim.cart import apply_turn
from sim.schema import Attributes, Cart, Op, cart_to_json, ops_to_json
from writer.prompts import ROOT

VERSION = "e3"
SETUPS = ("A", "B", "C")  # full cart, operations from history, operations from the own cart

TASK = {
    "A": "You keep track of the shopping cart of a user. After each message of the user, answer with the "
    "whole cart as it is after that message.",
    "B": "You keep track of the shopping cart of a user. After each message of the user, answer with the "
    "operations that this message asks for. Do not repeat operations of earlier messages.",
    "C": "You keep track of the shopping cart of a user. You get the current cart, the previous message with "
    "its operations, and the new message. Answer with the operations that the new message asks for. Do not "
    "repeat the previous operations.",
}
LINE = {
    "L1": "\"product\": text, \"quantity\": whole number",
    "L2": "\"product\": text, \"quantity\": whole number, \"unit\": text or null",
    "L3": "\"product\": text, \"quantity\": whole number, \"unit\": text or null, \"attributes\": "
    "{\"brand\": text or null, \"size\": text or null, \"variant\": text or null}",
}
UNIT = "- unit is one of g, kg, ml, l, bottle, can, jar, carton, always in this form. If the user says no unit, it is null. Keep the quantity in the unit that the user says."
ATTRIBUTES = (
    "- product is only the name of the item. Brand, size and variant go into attributes, never into product: "
    "for \"red apples from mirdane\" the product is \"apples\", the brand \"mirdane\" and the variant \"red\". Fixed "
    "names such as \"hot dogs\" stay whole.\n"
    "- size is one of small, medium, large, family size. variant is the kind, such as a colour, flavour or "
    "material. What the user does not say is null. Never guess."
)
CART_RULES = (
    "- New products go at the end of the cart. If the user adds more of an item that is there, add up the quantities.",
    "- If the user takes back the last change, the cart is again as it was before the previous message.",
    "- If the user corrects the previous message, the correction replaces it.",
    "- An empty cart is {\"cart\": []}.",
)
OP_RULES = (
    "- action is one of add, remove, update, undo, clear.",
    "- add: a new item, or more of an item. quantity is what is added.",
    "- remove: take an item out. quantity is what is taken away, or null for the whole item.",
    "- update: set a new quantity or change the item. What stays the same is null or repeated.",
    "- undo: take back all changes of the previous message. clear: empty the cart. Everything else is null for both.",
    "- If the user corrects the previous message, answer with undo and then the right operation.",
    "- If the user points at an item without naming it, find it in the {place} and write its product.",
)
OP_ITEM = {
    "L1": "",
    "L2": "- To add more of an item, repeat its unit.",
    "L3": "- To add more of an item, repeat its unit and attributes. To remove or update an item, repeat its attributes.",
}


def system(setup: str, level: str, shown: bool = True) -> str:
    """shown: with the example conversations. Trained models get the same rules without them."""
    key = "cart" if setup == "A" else "operations"
    item = LINE[level] if setup == "A" else "\"action\": text, " + LINE[level].replace("whole number", "whole number or null")
    rules = [f"- Answer only with JSON of this form, without any other text. Stop after it. The form: {{\"{key}\": [{{{item}}}, ...]}}"]
    rules.append("- Always write every key. Write product names as the user does, but correct spelling mistakes.")
    if level != "L1":
        rules.append(UNIT)
    if level == "L3":
        rules.append(ATTRIBUTES)
    rules.append("- \"The first one\", \"the second one\" and so on mean the position in the cart.")
    if setup == "A":
        rules += CART_RULES
    else:
        place = "cart" if setup == "C" else "conversation"
        rules += [rule.replace("{place}", place) for rule in OP_RULES]
        if OP_ITEM[level]:
            rules.append(OP_ITEM[level])
    if setup == "C" or not shown:  # the examples of C are separate messages, see opening
        return "\n\n".join([TASK[setup], "Rules:\n" + "\n".join(rules)])
    talks = [f"Example {n}\n{_example(talk, setup, level)}" for n, talk in enumerate(examples(level), start=1)]
    return "\n\n".join([TASK[setup], "Rules:\n" + "\n".join(rules), *talks])


@lru_cache
def examples(level: str) -> tuple[tuple[tuple[str, tuple[Op, ...]], ...], ...]:
    talks = json.loads((ROOT / "prompts/eval_examples.json").read_text(encoding="utf-8"))[level]
    return tuple(tuple((text, tuple(_op(*op) for op in ops)) for text, ops in talk) for talk in talks)


def _op(action, product=None, quantity=None, unit=None, attributes=None) -> Op:
    return Op(action, product, quantity, unit, Attributes(**(attributes or {})))


def opening(setup: str, level: str, shown: bool = True) -> list[dict]:
    """What stands before the conversation. In setup C every turn is a request of its own, so its examples
    are earlier requests. In A and B they are part of the system prompt, or they would look like the start
    of the conversation."""
    messages = [{"role": "system", "content": system(setup, level, shown)}]
    if setup == "C" and shown:
        for talk in examples(level):
            for question, answer in _exchanges(talk, setup, level):
                messages += [{"role": "user", "content": question}, {"role": "assistant", "content": answer}]
    return messages


def _example(talk, setup: str, level: str) -> str:
    return "\n".join(f"User: {question}\nAnswer: {answer}" for question, answer in _exchanges(talk, setup, level))


def _exchanges(talk, setup: str, level: str) -> list[tuple[str, str]]:
    carts: list[Cart] = [()]
    out, previous = [], None
    for text, ops in talk:
        carts.append(apply_turn(carts, ops).cart)
        answer = dump(cart_to_json(carts[-1], level) if setup == "A" else ops_to_json(ops, level))
        question = own_cart_input(dump(cart_to_json(carts[-2], level)), previous, text) if setup == "C" else text
        out.append((question, answer))
        previous = (text, answer)
    return out


def own_cart_input(cart: str, previous: tuple[str, str] | None, text: str) -> str:
    """The whole input of setup C. previous: the message before and the answer to it."""
    before = previous or ("none", "none")
    return (
        f"Current cart: {cart}\nPrevious message: {before[0]}\nPrevious operations: {before[1]}\n"
        f"New message: {text}"
    )


def said_ops(ops: Sequence[Op]) -> tuple[Op, ...]:
    """Correct operations as an answer shows them: no unit where no quantity is said."""
    return tuple(replace(op, unit=None) if op.quantity is None else op for op in ops)


def dump(data: dict) -> str:
    return json.dumps(data, ensure_ascii=False)
