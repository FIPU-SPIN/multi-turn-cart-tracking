"""Fills sentences written in advance (data/sentences/) with what each message must say.

The wording is chosen at random, preferring what was used least, and every message must pass
the rule checker. No model is needed.
"""
from __future__ import annotations

import json
import random
import re
from collections import Counter
from collections.abc import Mapping, Sequence

from sim.catalog import MEASURE_UNITS, Product
from sim.conversation import conversation_from_dict
from sim.schema import Line
from writer.numbers import find_numbers
from writer.plan import Part, Plan, plan_conversation
from writer.prompts import ROOT
from writer.rules import check
from writer.templates import ORDINALS

TRIES = 500
UNIT_WORDS = {"g": ("g", "g", "g", "grams"), "kg": ("kg", "kg", "kg", "kilos"), "l": ("l", "l", "liters")}


def load_bank(name: str) -> dict:
    return json.loads((ROOT / f"data/sentences/{name}.json").read_text(encoding="utf-8"))


def fill(
    rows: Sequence[dict], bank: dict, products: Mapping[str, Product], seed: int,
    used: Counter | None = None,
) -> None:
    """Write every message. Each conversation keeps one voice."""
    used = Counter() if used is None else used
    for row in rows:
        conv = conversation_from_dict(row["conversation"])
        rng = random.Random(f"{seed}:bank:{conv.id}")
        voice = rng.choice(bank["voices"])
        for t, (plan, message) in enumerate(zip(plan_conversation(conv, seed), row["messages"], strict=True)):
            several = t > 0 and len(conv.turns[t - 1].ops) > 1
            for _ in range(TRIES):
                words = _Words(bank, rng, used, several)
                text = words.message(plan, voice)
                if text and not check(plan, text, products):
                    break
            else:
                raise ValueError(f"no sentence fits {plan}")
            used.update(words.chosen)
            message.update(text=text, source="bank", voice=voice["name"])


def fill_spoken(rows: Sequence[dict], bank: dict, products: Mapping[str, Product], seed: int) -> None:
    """Noise tier 2: fillers, hesitations and politeness around the clean message."""
    for row in rows:
        conv = conversation_from_dict(row["conversation"])
        rng = random.Random(f"{seed}:spoken:{conv.id}")
        for plan, message in zip(plan_conversation(conv, seed), row["messages"], strict=True):
            for _ in range(TRIES):
                text = _spoken(message["clean"], bank["spoken"], rng)
                if text != message["clean"] and not check(plan, text, products):
                    break
            else:
                raise ValueError(f"no filler fits {message['clean']}")
            message.update(text=text, source="bank")


class _Unfit(Exception):
    """The sentence needs something that this message does not say."""


class _Words:
    """One attempt at a message. chosen: the sentences it used. several: the turn before had several operations."""

    def __init__(self, bank: dict, rng: random.Random, used: Counter, several: bool = False) -> None:
        self.bank, self.rng, self.used, self.several = bank, rng, used, several
        self.chosen: list[tuple[str, str]] = []

    def pick(self, kind: str, form: str) -> str:
        options = self.bank[kind][form]
        some = self.rng.sample(options, min(3, len(options)))
        template = min(some, key=lambda t: self.used[kind, t])
        self.chosen.append((kind, template))
        return template

    def message(self, plan: Plan, voice: dict) -> str | None:
        try:
            text = self._corrected(plan) if plan.where else self._request(plan, voice)
        except _Unfit:
            return None
        if len(plan.parts) == 1 and not plan.where and len(re.findall(r"\bcart\b", text)) > 1:
            return None
        return _finish(text, voice)

    def _request(self, plan: Plan, voice: dict) -> str:
        form = self.rng.choice(("do", "say"))
        parts = plan.parts
        if len(parts) > 1 and self.rng.random() < 0.5 and all(self._kind(p) == "appended" for p in parts):
            items = [self._slots(p)["nx"] for p in parts]
            clause = self.pick("appended", form).replace("{nx}", _listed(items))
        elif form == "do":
            clause = _listed([self.clause(p, "do") for p in parts])
        else:
            clauses = [self.clause(p, self.rng.choice(("do", "say"))) for p in parts]
            if any(c.endswith("?") for c in clauses[:-1]):
                raise _Unfit
            clause = self.rng.choice((". ", ", ", ". Then ", ". Also, ")).join(clauses)
        return _framed(self.rng.choice(voice[form]), clause, self.rng.choice(self.bank["remarks"]))

    def _corrected(self, plan: Plan) -> str:
        kind = "slip" if plan.where == "same" else "mistake"
        right, wrong = plan.parts[-1], plan.wrong
        form = self.rng.choice(("any", plan.target)) if plan.target in self.bank[kind] else "any"
        template = self.pick(kind, form)
        new, old = self._slots(right), self._slots(wrong)
        slots = {"n": new["n"], "wn": old["n"], "p": described(right, None), "wp": described(wrong, None)}
        if "{wrong}" in template:
            slots["wrong"] = self.clause(wrong, "do")
        if "{right}" in template:
            slots["right"] = self.clause(right, "do")
        return _fit(template, slots)

    def clause(self, part: Part, form: str) -> str:
        kind = self._kind(part)
        if kind == "undone" and self.several and "undone_all" in self.bank:
            kind = "undone_all"
        template = self.pick(kind, form)
        slots = self._slots(part)
        if re.search(r"(?:but|only) \{but\}", template) and part.changes != "brand":
            slots["but"] = self.rng.choice((slots["but"], part.attributes[0][1]))
        if template.startswith("{x}") and slots["x"] == "them":
            slots["x"] = "those"
        return _fit(template, slots)

    @staticmethod
    def _kind(part: Part) -> str:
        if part.ref.kind == "same_but":
            kind = "same_product" if part.changes == "product" else "same_value"
            return kind + ("_named" if part.base_named else "")
        if part.effect == "removed" and part.quantity is not None:
            return "reduced"
        return "attribute" if part.changes else part.effect

    def _slots(self, part: Part) -> dict[str, str | None]:
        rng = self.rng
        slots = dict.fromkeys(("n", "nx", "of", "more", "x", "to", "but", "p", "b", "mm"))
        if part.effect in ("undone", "cleared"):
            return slots
        if part.changes in ("brand", "size", "variant"):
            value = part.attributes[0][1]
            to = {"brand": "the {} brand", "size": "size {}", "variant": "the {} kind"}
            but = {
                "brand": ("from {}", "by {}", "from the brand {}"),
                "size": ("in {}", "in size {}"),
                "variant": ("in the {} version", "of the {} kind"),
            }
            slots["to"] = rng.choice((value, to[part.changes].format(value)))
            slots["but"] = rng.choice(but[part.changes]).format(value)
        if part.ref.kind == "same_but":
            slots["p"] = part.name and described(part, rng)
            slots["b"] = "the " + _line(part.ref.base)
            slots["mm"] = "much" if part.op.unit in MEASURE_UNITS else "many"
            return slots
        several = part.before is not None and part.before.unit is None and part.before.quantity > 1
        if part.name:
            name = part.name if part.changes else described(part, rng)
            slots["x"] = the = f"the {name}"
        elif part.ref.kind == "ordinal":
            place = ORDINALS[part.ref.position - 1]
            slots["x"] = the = rng.choice((f"the {place} one", f"the {place} item", f"the {place} one in my cart"))
        else:
            slots["x"] = the = rng.choice(("those", "them", "those") if several else ("it", "that"))
        if part.quantity is None:
            return slots
        amount, bare = self._amount(part), part.quantity.removesuffix(" of")
        if part.name:
            link = " of " if part.unit and (part.unit not in MEASURE_UNITS or rng.random() < 0.5) else " "
            slots["nx"] = _article(f"{amount}{link}{name}")
        else:
            slots["nx"] = f"{amount.removesuffix(' of')} of {the}"
        if part.quantity not in ("a", "a single") or part.unit:
            slots["n"] = amount.removesuffix(" of")
            slots["of"] = f"{slots['n']} of {the}"
        if part.quantity not in ("a", "a single"):
            if part.unit in MEASURE_UNITS:
                more, link = f"{amount} more", " "
            elif part.unit:
                more, link = f"{bare} more {amount.rsplit(' ', 1)[1]}", " of "
            else:
                more, link = f"{bare} more", " "
            if part.number > 1 and not bare.startswith(("a ", "half", "two dozen")) and rng.random() < 0.25:
                more, link = f"another {amount}", " of " if part.unit else " "
            slots["more"] = more + (f"{link}{name}" if part.name else f" of {the}")
        return slots

    def _amount(self, part: Part) -> str:
        if part.unit is None:
            return part.quantity
        unit = self.rng.choice(UNIT_WORDS.get(part.unit, (part.unit,)))
        if part.number == 1:
            unit = {"kilos": "kilo", "liters": "liter", "grams": "gram"}.get(unit, unit)
        elif part.unit not in MEASURE_UNITS:
            unit += "s"
        glued = part.quantity.isdigit() and len(unit) <= 2 and self.rng.random() < 0.2
        return f"{part.quantity}{'' if glued else ' '}{unit}"


def described(part: Part, rng: random.Random | None) -> str | None:
    """The product with its brand, size and variant. The brand may also follow: "honey from alba"."""
    if part.name is None:
        return None
    values = dict(part.attributes)
    after = ""
    if rng and "brand" in values and rng.random() < 0.35:
        after = rng.choice((" from ", " by ")) + values.pop("brand")
    return " ".join([*values.values(), part.name]) + after


def _line(line: Line) -> str:
    return " ".join([*(v for v in vars(line.attributes).values() if v), line.product])


def _article(text: str) -> str:
    return re.sub(r"^a (?=[aeio]|u[mn](?!i))(?!one)", "an ", text)


def _listed(items: Sequence[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def _fit(template: str, slots: Mapping[str, str | None]) -> str:
    if any(slots.get(name) is None for name in re.findall(r"\{(\w+)\}", template)):
        raise _Unfit
    return template.format_map(slots)


def _framed(frame: str, clause: str, remark: str) -> str:
    if clause.endswith("?"):
        clause = clause[:-1]
        frame = frame.rstrip(".!") + "?"
    return frame.replace("{v}", clause).replace("{s}", clause).replace("{remark}", remark)


def _finish(text: str, voice: dict) -> str:
    if voice.get("lower"):
        return text.lower().rstrip(".!?")
    if not text.endswith((".", "!", "?")) and voice["name"] != "hurried":
        text += "."
    return re.sub(r"(^|[.!?] )([a-z])", lambda m: m[1] + m[2].upper(), text)


def _spoken(clean: str, words: Mapping[str, Sequence[str]], rng: random.Random) -> str:
    text = clean
    start, middle, end = rng.random() < 0.55, rng.random() < 0.5, rng.random() < 0.35
    if middle:
        places = [f.start for f in find_numbers(text)]
        places += [m.start() for m in re.finditer(r"(?<= )(?:the|that|those|it|everything)\b", text)]
        places = [p for p in places if p > 0]
        if places:
            place = rng.choice(places)
            before = text[:place].rstrip()
            comma = "" if before.endswith((",", ".", "!", "?", ":")) else ","
            text = f"{before}{comma} {rng.choice(words['middle'])} {text[place:]}"
    if start:
        if not re.match(r"I\b", text):
            text = text[0].lower() + text[1:]
        filler = rng.choice(words["start"])
        text = f"{filler if clean == clean.lower() else filler.capitalize()} {text}"
    elif re.match(r"I ", text) and rng.random() < 0.5:
        text = "I, " + text
    if end:
        mark = text[-1] if text[-1] in ".!?" else ""
        text = f"{text.rstrip('.!?')}, {rng.choice(words['end'])}{mark}"
    return text
