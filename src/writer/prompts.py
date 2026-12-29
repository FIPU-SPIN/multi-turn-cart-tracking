"""Prompts for the writer model. The facts come from the plan, the voice from a style card."""
from __future__ import annotations

import json
import random
import re
from pathlib import Path

from sim.schema import Line
from writer.plan import Part, Plan
from writer.templates import ORDINALS, describe_line

ROOT = Path(__file__).resolve().parents[2]
VERSION = "v3"
EARLIER = 4  # messages shown for context
# How people correct themselves. The script picks one as a starting point, so that they vary.
SLIPS = (
    "no, wait", "sorry, I meant", "oops, no", "scratch that", "actually, no", "I mean",
    "hold on, that should be", "no, sorry", "my mistake", "wait, not that",
)
MISTAKES = (
    "sorry, I meant", "oops, that was wrong", "no, not that", "my mistake", "I got that wrong",
    "actually, it should be", "wait, that's not right", "I said the wrong thing",
)
# Ways to say each kind of request. The script suggests one, so that the messages vary.
WORDINGS = {
    "appended": (
        "I need ...", "get me ...", "can I have ...", "add ...", "I'd like ...", "put ... in the cart",
        "throw in ...", "let me get ...", "I'll take ...", "I want to order ...", "...",
    ),
    "merged": (
        "add ... more", "I need ... more", "throw in ... extra", "get me ... more",
        "also ... on top of what I have", "I'd like an additional ...", "... more",
    ),
    "changed": (
        "change ... to", "make ...", "set ... to", "... should be", "go with ... instead",
        "adjust ... to", "I only want ...", "update ... to", "let's switch ... to",
    ),
    "reduced": (
        "take ... out", "remove ...", "take away ...", "drop ...", "... fewer", "I need ... less",
        "put ... back",
    ),
    "removed": (
        "drop ...", "take ... out", "I don't need ... anymore", "remove ...", "get rid of ...",
        "leave out ...", "skip ...", "I no longer want ...",
    ),
    "undone": (
        "undo that", "never mind that", "scratch that", "forget that last change",
        "go back to how it was", "take that back", "put it back the way it was", "revert that",
    ),
    "cleared": (
        "empty the cart", "clear the cart", "let's start over", "clear everything",
        "get rid of everything", "I want to start fresh",
    ),
    "same_but": (
        "add as many ...", "I also want the same amount of ...", "get me the same amount of ...",
        "... too, same amount", "I need just as many ...", "also the same, but ...",
    ),
}
_FRAGMENT = re.compile("without a full|no full|fragments")


def system_prompt(name: str) -> str:
    return (ROOT / f"prompts/{name}_{VERSION}.txt").read_text(encoding="utf-8").strip()


def load_cards(name: str) -> list[dict]:
    return json.loads((ROOT / f"data/styles/{name}.json").read_text(encoding="utf-8"))


def pick_style(cards: list[dict], plan: Plan, conv_id: str, turn: int) -> tuple[dict, str]:
    """One card per conversation, and one of its sentence forms per turn."""
    card = random.Random(f"card:{conv_id}").choice(cards)
    fragments_fit = not plan.where and all(p.effect == "appended" and p.name for p in plan.parts)
    forms = [f for f in card["forms"] if fragments_fit or not _FRAGMENT.search(f)]
    return card, random.Random(f"form:{conv_id}:{turn}").choice(forms)


def writer_chat(
    plan: Plan, card: dict, form: str, earlier: list[str], rejected: str | None, problems: list[str]
) -> list[dict]:
    lines = [f"Voice: {card['voice']}", f"Sentence form: {form}", ""]
    if earlier:
        lines += ["Earlier messages of this shopper:", *(f"- {t}" for t in earlier[-EARLIER:]), ""]
    lines += ["Facts of the new message:", *(f"- {fact}" for fact in facts(plan))]
    lines += _feedback(rejected, problems)
    return _chat("writer", lines)


def noise_chat(plan: Plan, clean: str, rejected: str | None, problems: list[str]) -> list[dict]:
    lines = [f"Message: {clean}", *_feedback(rejected, problems)]
    return _chat("noise2", lines)


def _chat(name: str, lines: list[str]) -> list[dict]:
    return [
        {"role": "system", "content": system_prompt(name)},
        {"role": "user", "content": "\n".join(lines)},
    ]


def _feedback(rejected: str | None, problems: list[str]) -> list[str]:
    if not problems:
        return []
    return ["", f"Your last draft was rejected: {rejected}", "Fix this:", *(f"- {p}" for p in problems)]


def facts(plan: Plan) -> list[str]:
    pick = random.Random(repr(plan)).choice
    if plan.where == "same":
        return [
            "The shopper makes a slip and corrects it at once, within this one message.",
            "What they say first, by mistake: " + _wish(plan.wrong),
            "What they then correct it to: " + _wish(plan.parts[-1]),
            f"Only the {plan.target} was wrong. Say the wrong version first and end with the right one. "
            f'In between, make the slip clear with words such as "{pick(SLIPS)}".',
        ]
    if plan.where == "across":
        return [
            "Their previous message was a mistake. In this message they correct it.",
            "What they had said by mistake: " + _wish(plan.wrong),
            "What they really want instead: " + _wish(plan.parts[-1]),
            f"Only the {plan.target} was wrong, so the {plan.target} is what they must correct. "
            "It must be clear that the right version replaces the wrong one and does not come on top. "
            f'Make the mistake clear with words such as "{pick(MISTAKES)}".',
        ]
    if len(plan.parts) == 1:
        return [_wish(plan.parts[0]) + _wording(plan.parts[0], pick)]
    wishes = (_wish(part) + _wording(part, pick) for part in plan.parts)
    return ["Several things in this one message, in this order:", *wishes]


def _wording(part: Part, pick) -> str:
    kind = "same_but" if part.ref.kind == "same_but" else part.effect
    return f' One way to say it: "{pick(WORDINGS[kind])}". Adapt it to the voice and the sentence form.'


def _wish(part: Part) -> str:
    if part.ref.kind == "same_but":
        return _same_but(part)
    if part.effect == "undone":
        return (
            "Undo the last change to the cart, so that the cart is as it was before it. Do not name "
            "a product or an amount, and do not say remove or add."
        )
    if part.effect == "cleared":
        return "Empty the whole cart. Name no products."
    what = _what(part)
    if part.effect == "appended":
        return f"Add something new to the cart: {_amount(part)} {what}.{_silence(part)}"
    if part.op.action == "add":
        return (
            f"Order more of an item that they already have: {_amount(part)} {what}. It must be clear "
            f"that they want this much extra.{_silence(part)}"
        )
    if part.effect == "reduced" or part.quantity is not None:
        return (
            f"Take away part of an item that is in the cart: {_amount(part)} {what}. Do "
            f"not mention what stays in the cart.{_silence(part)}"
        )
    if part.effect == "removed":
        return f"Take an item out of the cart completely: {what}. Say no quantity.{_silence(part)}"
    if part.changes:
        ((field, value),) = part.attributes
        old = getattr(part.before.attributes, field)
        was = f" (it was {old})" if old else ""
        return (
            f'Change an item that is in the cart: {_what(part, False)}. Its {field} becomes "{value}"'
            f"{was}. Say no quantity.{_silence(part)}"
        )
    return (
        f"Set an item that is in the cart to a new amount: {what}. The new amount is "
        f"{_amount(part)} as in make it 12 or change it to 12. Nothing is added or removed, so do "
        f"not say that.{_silence(part)}"
    )


def _amount(part: Part) -> str:
    said = f'quantity written as "{part.quantity}"'
    return f'{said} with the unit "{part.unit}",' if part.unit else f"{said},"


def _what(part: Part, attributes: bool = True) -> str:
    if part.ref.kind == "ordinal":
        return (
            f'the item meant by "the {ORDINALS[part.ref.position - 1]} one" (point at it only by '
            "this position in the cart, do not name the product)"
        )
    if part.name is None:
        return (
            'the item of the previous message (point at it only with a word like "it" or "those", '
            "do not name the product)"
        )
    text = f'product "{part.name}"'
    for field, value in part.attributes if attributes else ():
        text += f', {field} "{value}"'
    return text


def _silence(part: Part) -> str:
    """What the writer model is most tempted to make up."""
    if part.quantity is not None and part.unit is None:
        return " The shopper leaves the unit open: do not mention any unit or container."
    return ""


def _same_but(part: Part) -> str:
    base: Line = part.ref.base
    if part.base_named:
        source = f'the "{describe_line(base)}" in the cart (name it exactly like that)'
    else:
        source = "the item of the previous message (do not name it)"
    if part.changes == "product":
        change = f'a further product, "{part.name}", in the same amount as {source}'
    else:
        ((field, value),) = part.attributes
        change = f'the same product again in the same amount as {source}, but with {field} "{value}"'
    return (
        f"Add {change}. Use a phrase like the same or as many. Say no number and no unit. The old "
        "item stays in the cart, so do not say instead, switch or change."
    )
