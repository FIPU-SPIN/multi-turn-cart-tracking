"""Rule checker: does a message say what its plan says, and nothing else?

check() returns the broken rules in plain words. The writer model gets them back for its
next draft, so they are written as instructions.
"""
from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Mapping

from sim.catalog import SIZES, Product, options
from sim.schema import ATTRIBUTE_FIELDS, Line
from writer.numbers import find_numbers
from writer.plan import Part, Plan
from writer.templates import ORDINALS

MAX_WORDS = 70
MASK = "#"
# Product names that are also ordinary words in a request.
ALSO_WORDS = {"ring", "watch", "monitor", "tape", "belt"}

UNITS = {
    "g": r"(?:\d\s?|\b)g\b|\bgrams?\b",
    "kg": r"(?:\d\s?|\b)kgs?\b|\bkilos?\b|\bkilograms?\b",
    "ml": r"(?:\d\s?|\b)mls?\b|\bmillilit(?:er|re)s?\b",
    "l": r"(?:\d\s?|\b)l\b|\blit(?:er|re)s?\b",
    "bottle": r"\bbottles?\b",
    "can": r"\bcans\b|\bcan of\b|(?:\d|\b(?:a|one|single|more|extra|another))\s(?:\S+\s)?can\b",
    "jar": r"\bjars?\b",
    "carton": r"\bcartons?\b",
}
OTHER_CONTAINERS = re.compile(
    r"\b(?:packs?|packets?|packages?|box|boxes|bags?|bunch|bunches|pieces?|pairs?|tubs?|loaf"
    r"|loaves|tins?|tubes?|rolls|sticks|containers?|crates?|trays?|punnets?|units?|servings?"
    r"|ounces?|oz|pounds?|lbs?|items of)\b"
)
VAGUE = re.compile(
    r"\b(?:few|several|some|dozens|lots|plenty|double|twice|triple|both|half|an extra"
    r"|(?<!as )(?<!how )(?<!the same )many)\b"
)
ANOTHER = re.compile(r"\banother\b(?! (?:thing|\d|#num))")

ADDS = r"add|also|too|as well|another|get|want|need|give|grab|put|plus|order|take|like|throw|toss|include|have|bring|buy|pick up|pop|slip|stick|more|extra|additional|on top|please"
MORE = r"more|another|extra|additional|add|on top|plus|as well|too|further|also"
REMOVES = (
    r"remov\w*|delet\w*|drop|get rid|rid of|ditch|scrap|cancel|lose|leave out|leave off|discard"
    r"|dump|bin|eliminate|erase|subtract|deduct|minus|reduce|fewer|less|cut|trim|shave|strike"
    r"|don't (?:need|want)|do not (?:need|want)|no longer|without|skip|return|cross"
    r"|(?:take|knock|pull|toss|throw|kick|get|put|move|chuck|leave)\b.{0,80}\b(?:out|off|away|back)"
)
CHANGES = (
    r"chang\w*|make|set|switch|swap|updat\w*|instead|adjust\w*|modif\w*|bump|lower|raise|increase"
    r"|decrease|turn|should|alter|edit|revise|to be|bring|drop|rather|go with|to|only|just|in total"
)
# Outright removal. "Take" alone is also how people order.
TAKES = (
    r"remov\w*|delet\w*|get rid|discard|(?:take|taking|took|get|throw) (?:out|off|away)"
    r"|(?:take|taking|took|get)\b[^,.;]{0,60}\b(?:out|off|away)"
)
# "Reduce the figs by 3" does not set them to 3
LESS_BY = r"(?:reduc|lower|decreas)\w*\b[^,.;]{0,60}\bby\b(?! the way)|deduct\w*|subtract\w*|minus"
MORE_BY = r"(?:increas|rais|bump)\w*\b[^,.;]{0,60}\bby\b(?! the way)"
SETS = (
    r"chang\w*|make|set|switch|updat\w*|adjust\w*|should be|to be|(?:to|at|only|just) #num|in total"
)
# What the shopper would say to name each action, for the order of a slip and its correction
SAYS = {"add": r"add\w*|more|extra|want|need|get me", "update": SETS, "remove": REMOVES}
# The shopper asks; only the assistant reports, offers or says "your cart"
ASSISTANT = re.compile(
    r"\byour (?:shopping )?(?:cart|basket|order|list)\b|\bgot it,|\b(?:do you want|would you like)\b"
    r"|\b(?:shall|should) we\b"
)
REPORTS = re.compile(
    r"\b(?:i|we)(?:'ve| have)? (?:just )?(?:added|removed|updated|changed|adjusted|deleted)\b"
    r"|\b(?:i|we)(?:'ve| have) (?:just )?(?:set|put|taken|made)\b"
)
ADDS_MORE = r"more|extra|additional|on top|add"
CLAUSES = re.compile(r"[,.;!?]|\b(?:and|then|also|plus)\b")
REPLACES = r"chang\w*|switch|swap\w*|updat\w*|instead|adjust\w*|modif\w*|alter|replace|make (?:it|that|them|those)"
UNDOES = (
    r"undo|revert|reverse|scratch|never ?mind|forget|take (?:that|it) back|go back|back to"
    r"|roll \w* ?back|(?:as|how|like|the way) it was|restore|put (?:it|that|things|everything) back"
)
EMPTIES = r"empty|clear|everything|whole|entire|all of it|start (?:over|fresh|again)|from scratch"
CORRECTS = (
    r"no|not|wait|actually|sorry|mean|meant|scratch|rather|correction|make that|oops|mistake"
    r"|second thought|wrong|instead|should|supposed"
)
SLIPS = (
    r"i mean|meant|scratch that|oops|on second thought|correction|no,? wait|wait,? no|or rather"
    r"|no,? sorry|sorry,? no|my mistake"
)
SAME = r"same|as many|as much|match\w*|identical|equal"
POINTS = r"it|them|that|those|these|this|ones?"
TO_NUMBER = re.compile(
    r"\b(?:to|at|leaving|leave|keep|keeping)\b(?: (?:just|only|exactly|about|me|with|it|them|those))* ?#num"
)


def check(plan: Plan, text: str, products: Mapping[str, Product]) -> list[str]:
    if not text.strip():
        return ["Write a message."]
    if "\n" in text.strip() or len(text.split()) > MAX_WORDS or re.search(r"[{}\[\]<>|*_#]", text):
        return [f"Write one plain message of at most {MAX_WORDS} words, without any markup."]
    message = _Message(plan, text, products)
    message.names()
    message.attributes()
    message.numbers()
    message.units()
    message.wording()
    return list(dict.fromkeys(message.problems))


def tidy(text: str) -> str:
    text = text.lower().translate({0x2019: "'", 0x2018: "'", 0x2010: "-", 0x2011: "-", 0xA0: " ", 0x202F: " "})
    return " ".join(text.split())


def _word(value: str) -> str:
    return rf"(?<![\w-]){re.escape(value)}(?![\w-])"


def has(pattern: str, text: str) -> bool:
    return re.search(rf"\b(?:{pattern})\b", text) is not None


def _values(line: Line | None) -> set[str]:
    return set() if line is None else {v for v in vars(line.attributes).values() if v}


class _Message:
    def __init__(self, plan: Plan, text: str, products: Mapping[str, Product]) -> None:
        self.plan = plan
        self.text = self.whole = tidy(text)
        self.products = products
        self.problems: list[str] = []
        self.said = [*plan.parts, *([plan.wrong] if plan.wrong else [])]

    def _mask(self, value: str) -> bool:
        """Hide a value from the later checks. Returns whether it was there."""
        if value not in self.text:
            return False
        self.text, count = re.subn(_word(value), lambda m: MASK * len(m.group()), self.text)
        return count > 0

    # Which products are named

    def names(self) -> None:
        plan = self.plan
        needed = {part.name for part in plan.parts if part.name}
        allowed = set(needed)
        if plan.where == "same":
            allowed.add(plan.wrong.name)
            if plan.target == "product":
                needed.add(plan.wrong.name)
                self._order(plan.wrong.name, plan.parts[-1].name)
        elif plan.where == "across":
            allowed.add(plan.wrong.name)
            if plan.target != "product":
                needed = set()
        for part in plan.parts:
            if part.base_named:
                needed.add(part.ref.base.product)
                allowed.add(part.ref.base.product)
        in_cart = {line.product for line in plan.cart}
        hidden = {part.op.product for part in self.said if part.op.product} - allowed
        for name in sorted(self.products, key=len, reverse=True):
            there = self._mask(name)
            if name in needed and not there:
                self.problems.append(f'Name the product exactly as "{name}".')
            if there and name not in allowed and (name not in ALSO_WORDS or name in in_cart | hidden):
                self.problems.append(f'Do not mention "{name}".')
        for name in hidden:
            for word in set(re.findall(r"[a-z]{4,}", name)) - set(ORDINALS):
                if re.search(rf"\b{word.removesuffix('s')}s?\b", self.text):
                    self.problems.append(f'Do not hint at the product with "{word}".')

    def _order(self, first: str, last: str) -> None:
        a, b = re.search(_word(first), self.text), list(re.finditer(_word(last), self.text))
        if a and b and a.start() > b[-1].start():
            self.problems.append(f'Say "{first}" first by mistake, then correct it to "{last}".')

    # Brands, sizes and variants

    def attributes(self) -> None:
        needed = [value for part in self.plan.parts for _, value in part.attributes]
        if self.plan.where == "across" and self.plan.target != "product":
            needed = []
        allowed = {value for part in self.said for _, value in part.attributes}
        if self.plan.where:
            allowed |= {value for part in self.said for value in _values(part.op)}
        for part in self.plan.parts:
            old = part.ref.base if part.ref.kind == "same_but" else part.before
            if part.base_named:
                needed += sorted(_values(part.ref.base) - set(self._changed(part, old)))
                allowed |= _values(part.ref.base)
            allowed |= set(self._changed(part, old))
        for value in needed:
            if not re.search(_word(value), self.text):
                self.problems.append(f'Say "{value}".')
        for value in sorted(allowed, key=len, reverse=True):
            self._mask(value)
        for value in sorted(self._known_values() - allowed, key=len, reverse=True):
            if self._mask(value):
                self.problems.append(f'Do not say "{value}": the user has not chosen that.')

    @staticmethod
    def _changed(part: Part, old: Line | None) -> list[str]:
        """The value an attribute change replaces. It may be said, but need not be."""
        if part.changes in ATTRIBUTE_FIELDS and old is not None:
            value = getattr(old.attributes, part.changes)
            return [value] if value else []
        return []

    def _known_values(self) -> set[str]:
        values = {brand for product in self.products.values() for brand in product.brands} | set(SIZES)
        for part in self.said:
            if part.op.product in self.products:
                product = self.products[part.op.product]
                values |= {v for field in ATTRIBUTE_FIELDS for v in options(product, field)}
        return values

    # Quantities

    def numbers(self) -> None:
        plan = self.plan
        found = find_numbers(self.text)
        values = [f.value for f in found]
        parts = [part for part in plan.parts if part.number is not None]
        if plan.where:
            self._corrected_numbers(values)
        else:
            expected = Counter(p.number for p in parts if p.quantity != "a")
            if Counter(values) != expected:
                wanted = ", ".join(f'"{p.quantity}"' for p in parts) or "no number at all"
                self.problems.append(f"Say each quantity once and no other number. Needed: {wanted}.")
        plain = self.text.replace("-", " ")
        for part in parts:
            optional = plan.where == "across" and plan.target != "quantity"
            wording = part.quantity.replace("-", " ").removesuffix(" of")
            if part.number in values and optional and wording not in ("a",):
                continue
            if not optional and not re.search(rf"(?<!\w){wording}(?![0-9])(?:\b|(?=[a-z]))", plain):
                self.problems.append(f'Write the quantity as "{part.quantity}".')
        for f in reversed(found):
            self.text = f"{self.text[:f.start]}#num{self.text[f.end:]}"
        if VAGUE.search(self.text):
            word = VAGUE.search(self.text).group()
            self.problems.append(f'Do not use the vague amount "{word}".')
        if ANOTHER.search(self.text) and all(p.ref.kind != "same_but" for p in plan.parts):
            self.problems.append('Do not use "another" without a number.')

    def _corrected_numbers(self, values: list[int]) -> None:
        plan, right, wrong = self.plan, self.plan.parts[-1].number, self.plan.wrong.number
        extra = set(values) - {right, wrong}
        if extra:
            self.problems.append(f"Do not say the number {min(extra)}.")
        if plan.target == "quantity":
            if right not in values and self.plan.parts[-1].quantity != "a":
                self.problems.append(f'Say the right quantity "{plan.parts[-1].quantity}".')
            if plan.where == "same" and self.plan.wrong.quantity != "a":
                if wrong not in values or (right in values and values[0] != wrong):
                    self.problems.append(
                        f'First say the wrong quantity "{plan.wrong.quantity}", then correct it to '
                        f'"{plan.parts[-1].quantity}".'
                    )
            if plan.where == "same" and values and values[-1] == wrong != right:
                self.problems.append("End with the right quantity, not with the wrong one.")
        elif plan.where == "same" and right is not None and not values:
            if self.plan.parts[-1].quantity != "a":
                self.problems.append(f'Say the quantity "{plan.parts[-1].quantity}".')

    # Units and containers

    def units(self) -> None:
        text = self.text.replace("#num", "1 ")
        text = re.sub(r"\s+", " ", re.sub(r"#+ ?", "", text))
        found = {unit for unit, pattern in UNITS.items() if re.search(pattern, text)}
        needed = {part.unit for part in self.plan.parts if part.unit}
        if self.plan.where == "across":
            needed = set()
        allowed = {part.unit for part in self.said} | {
            part.before.unit for part in self.said if part.before and part.number is not None
        }
        for unit in sorted(needed - found):
            self.problems.append(f'Say the unit "{unit}" with the quantity.')
        for unit in sorted(found - allowed):
            self.problems.append(f'Do not say the unit "{unit}": the user has not chosen one.')
        container = OTHER_CONTAINERS.search(text)
        if container:
            self.problems.append(f'Do not use the word "{container.group()}".')

    # What the user wants, and how they point at it

    def wording(self) -> None:
        text, plan = self.text, self.plan
        for part in plan.parts:
            self._reference(part)
        self._removals()
        if ASSISTANT.search(self.whole) or (not plan.where and REPORTS.search(self.whole)):
            self.problems.append(
                'Write as the shopper who asks for something, not as the assistant. It is "my cart".'
            )
        if plan.where:
            if not has(CORRECTS, text):
                self.problems.append("Make clear that the user corrects a mistake.")
            if plan.target == "action":
                sides = [plan.parts[-1]] + ([plan.wrong] if plan.where == "same" else [])
                for part in sides:
                    self._effect(part, strict=False)
                    if part.effect == "changed" and not has(SETS, text):
                        self.problems.append(EFFECTS["changed"][2])
                if plan.where == "same":
                    self._slip_first()
            elif plan.where == "same":
                self._effect(plan.parts[-1], strict=False)
            return
        for part in plan.parts:
            self._effect(part, strict=len(plan.parts) == 1)
        if all(part.effect != "undone" for part in plan.parts) and has(SLIPS, text):
            self.problems.append("Do not let the user correct themselves.")

    def _slip_first(self) -> None:
        """The right action must be said after the wrong one."""
        wrong = re.search(rf"\b(?:{SAYS[self.plan.wrong.op.action]})\b", self.text)
        right = list(re.finditer(rf"\b(?:{SAYS[self.plan.parts[-1].op.action]})\b", self.text))
        if wrong and right and right[-1].start() < wrong.start():
            self.problems.append("Say the wrong version first and end with the right one.")

    def _removals(self) -> None:
        """Nothing may sound removed that is not, also when another item of the message is."""
        actions = {part.op.action for part in self.said}
        if not actions & {"remove", "clear"} and has(TAKES, self.text):
            self.problems.append("Nothing is removed here. Do not say remove, delete or take away.")
        if self.plan.where:
            return
        for part in self.plan.parts:
            if part.name and part.op.action != "remove":
                clauses = [c for c in CLAUSES.split(self.whole) if re.search(_word(part.name), c)]
                bans = f"{TAKES}|{LESS_BY}" + (f"|{MORE_BY}" if part.op.action == "update" else "")
                if any(has(bans, self._without_names(clause)) for clause in clauses):
                    self.problems.append(f'Do not say that "{part.name}" is removed, reduced or increased by an amount.')

    def _without_names(self, clause: str) -> str:
        """A product may be called \"makeup remover\"."""
        for name in {p.name for p in self.plan.parts if p.name} | {line.product for line in self.plan.cart}:
            clause = re.sub(_word(name), MASK, clause)
        return clause

    def _reference(self, part: Part) -> None:
        text, kind = self.text, part.ref.kind
        found = set(re.findall(rf"\b(?:{'|'.join(ORDINALS)}|\d+(?:st|nd|rd|th))\b", text))
        wanted: set[str] = set()
        if kind == "ordinal":
            k = part.ref.position
            wanted = {ORDINALS[k - 1], f"{k}{ {1: 'st', 2: 'nd', 3: 'rd'}.get(k, 'th') }"}
            if not found & wanted:
                self.problems.append(f'Point at the item only as "the {ORDINALS[k - 1]} one" or similar.')
            if has("last|latest|final", text):
                self.problems.append('Do not say "last".')
        if kind == "pronoun" and not has(POINTS, text):
            self.problems.append('Point at the item only with a word like "it" or "those".')
        if found - wanted:
            self.problems.append(f'Do not say "{min(found - wanted)}".')

    def _effect(self, part: Part, strict: bool) -> None:
        text = self.text
        needs, bans, say = EFFECTS["same_but" if part.ref.kind == "same_but" else part.effect]
        if needs and not all(has(need, text) for need in needs):
            self.problems.append(say)
        elif strict and any(has(ban, text) for ban in bans):
            self.problems.append(say)
        elif strict and part.effect == "reduced" and TO_NUMBER.search(text):
            self.problems.append(say)


EFFECTS: dict[str, tuple[Iterable[str], Iterable[str], str]] = {
    "appended": ((), (REMOVES, REPLACES), "Make clear that the user adds something to the cart."),
    "merged": (
        (rf"{MORE}|{MORE_BY}",),
        (REMOVES, REPLACES),
        "Make clear that this amount comes on top of what is already in the cart.",
    ),
    "reduced": (
        (REMOVES,),
        (ADDS_MORE,),
        "Make clear that the user takes this amount away. Do not say what is left or kept.",
    ),
    "removed": ((REMOVES,), (ADDS_MORE,), "Make clear that the user wants the item gone completely."),
    "changed": (
        (CHANGES,),
        (rf"{ADDS_MORE}|fewer|less|by (?:just |only )?#num|{TAKES}",),
        "Make clear that the user sets the item to this new value, not adds or removes something.",
    ),
    "undone": (
        (UNDOES,),
        (r"remov\w*|delet\w*|drop|take (?:it|that) (?:out|off)|add",),
        "Make clear that the user undoes the last change, with words such as undo, never mind or "
        "scratch that. Do not say remove or add.",
    ),
    "cleared": ((EMPTIES,), (), "Make clear that the user empties the whole cart."),
    "same_but": (
        (SAME, ADDS),
        (REMOVES, REPLACES),
        "Make clear that the user adds a further item with the same amount as before, and keeps "
        "the old one.",
    ),
}
