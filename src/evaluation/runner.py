"""Plays whole conversations with a model, turn by turn. The model is passed in, so tests need no GPU."""
from __future__ import annotations

import json
import re
from collections.abc import Callable, Sequence
from typing import NamedTuple

from evaluation.prompts import dump, opening, own_cart_input, said_ops
from sim.cart import apply_turn
from sim.conversation import conversation_from_dict
from sim.schema import Cart, Op, SchemaError, cart_from_json, cart_to_json, ops_from_json, ops_to_json


class Answer(NamedTuple):
    text: str
    prompt_tokens: int
    tokens: int
    finish: str
    cached: int | None = None  # prompt tokens that were still in memory


Model = Callable[[list[list[dict]]], list[Answer]]
_FENCE = re.compile(r"\A```(?:json)?\s*(.*?)\s*```\Z", re.DOTALL)


def read_answer(text: str, setup: str, level: str) -> Cart | tuple[Op, ...] | None:
    """The cart or operations of an answer. A code block around the JSON is fine, other text is not."""
    text = text.strip()
    fenced = _FENCE.match(text)
    try:
        data = json.loads(fenced[1] if fenced else text)
        return cart_from_json(data, level) if setup == "A" else ops_from_json(data, level)
    except (ValueError, SchemaError, RecursionError):
        return None


def run_setup(rows: Sequence[dict], setup: str, mode: str, model: Model, shown: bool = True) -> list[dict]:
    """mode "free": the model goes on from its own answers. "gold": from the correct ones.
    shown: with the example conversations in the prompt."""
    talks = [Talk(row, setup, mode, shown) for row in rows]
    for t in range(max(len(talk.conv.turns) for talk in talks)):
        active = [talk for talk in talks if t < len(talk.conv.turns)]
        for talk, answer in zip(active, model([talk.chat(t) for talk in active]), strict=True):
            talk.take(t, answer)
    return [{"id": talk.conv.id, "turns": talk.turns} for talk in talks]


class Talk:
    """One conversation: what the model sees at each message, and what its answers do to the cart."""

    def __init__(self, row: dict, setup: str, mode: str, shown: bool = True) -> None:
        self.conv = conversation_from_dict(row["conversation"])
        self.texts = [m["text"] for m in row["messages"]]
        self.setup, self.free, self.level = setup, mode == "free", self.conv.spec.level
        self.shown = shown
        self.carts: list[Cart] = [()]  # what the next turn starts from
        self.answers: list[str] = []  # what the model is shown as its earlier answers
        self.turns: list[dict] = []

    def chat(self, t: int) -> list[dict]:
        messages = opening(self.setup, self.level, self.shown)
        if self.setup == "C":
            previous = (self.texts[t - 1], self.answers[-1]) if t else None
            cart = dump(cart_to_json(self.carts[-1], self.level))
            return [*messages, {"role": "user", "content": own_cart_input(cart, previous, self.texts[t])}]
        for text, answer in zip(self.texts[:t], self.answers, strict=True):
            messages += [{"role": "user", "content": text}, {"role": "assistant", "content": answer}]
        return [*messages, {"role": "user", "content": self.texts[t]}]

    def take(self, t: int, answer: Answer) -> None:
        read = read_answer(answer.text, self.setup, self.level)
        errors: tuple[str, ...] = ()
        if read is None:
            cart = self.carts[-1]
        elif self.setup == "A":
            cart = read
        else:
            result = apply_turn(self.carts, read)
            cart, errors = result.cart, result.errors
        self.turns.append({
            "answer": answer.text, "valid": read is not None, "cart": cart_to_json(cart, self.level),
            "invalid_ops": list(errors), "prompt_tokens": answer.prompt_tokens, "tokens": answer.tokens,
            "finish": answer.finish,
        })
        gold = self.conv.turns[t]
        if self.free:
            self.carts.append(cart)
            self.answers.append(answer.text.strip())
        else:
            self.carts.append(gold.cart)
            data = (
                cart_to_json(gold.cart, self.level) if self.setup == "A"
                else ops_to_json(said_ops(gold.ops), self.level)
            )
            self.answers.append(dump(data))
