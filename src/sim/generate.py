"""Draws random conversations as structured operations. The carts come from sim.cart."""
from __future__ import annotations

import random
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import replace
from itertools import permutations

from sim.cart import TurnResult, apply_op, apply_turn, same_cart, targets
from sim.catalog import MEASURE_UNITS, Product, options, quantities
from sim.conversation import Conversation, Correction, Reference, Spec, Turn
from sim.schema import ATTRIBUTE_FIELDS, Attributes, Cart, Line, Op
from sim.trace import Trace

KIND_SHARES = {"explicit": 0.40, "ordinal": 0.15, "pronoun": 0.15, "same_but": 0.15, "undo": 0.15}
# What an operation does to the cart: a new line, more or less of a line, another value, or a
# line gone. Undo takes lines away and needs no arithmetic, so "mixed" has more new lines and
# fewer updates. Carts and arithmetic then come out the same in both styles.
EFFECT_SHARES = {
    "explicit": {"new": 0.43, "top_up": 0.10, "update": 0.32, "reduce": 0.075, "drop": 0.075},
    "mixed": {"new": 0.58, "top_up": 0.12, "update": 0.14, "reduce": 0.08, "drop": 0.08},
}
# With several operations per turn "it" and "the second one" have no single meaning.
MULTI_KIND_SHARES = {"explicit": 0.80, "same_but": 0.20}
MULTI_UNDO_SHARE = 0.15  # of turns after the first

CORRECTION_SHARES = {"add": 0.60, "update": 0.25, "remove": 0.15}  # the corrected action
CORRECTION_TOP_UP_SHARE = 0.15  # of adds, when a line can take more
CORRECTION_DROP_SHARE = 0.50  # of removals

NO_UNIT_SHARE = 0.25
ATTRIBUTE_STATED_SHARE = 0.40
ATTRIBUTE_UPDATE_SHARE = 0.30
CLEAR_SHARE = 0.05  # of conversations with at least CLEAR_MIN_TURNS turns
CLEAR_MIN_TURNS = 5
MAX_ATTEMPTS = 1000
MAX_DRAWS = 100

EXPLICIT = Reference("explicit")


class _Restart(Exception):
    """This conversation cannot be finished; start it again."""


class Mix:
    """Picks names at random while keeping their running shares close to the targets."""

    def __init__(self, shares: Mapping[str, float]) -> None:
        self.shares = dict(shares)
        self.counts: Counter = Counter()

    def pick(self, allowed: Sequence[str], rng: random.Random) -> str:
        total = sum(self.counts.values()) + 1
        weights = [max(self.shares[k] * total - self.counts[k], 0.0) for k in allowed]
        choice = rng.choices(allowed, weights)[0] if sum(weights) > 0 else rng.choice(allowed)
        self.counts[choice] += 1
        return choice


def generate_cell(
    spec: Spec,
    catalog: Sequence[Product],
    n: int,
    seed: str,
    prefix: str,
    seen: set | None = None,
) -> list[Conversation]:
    """Generate n different conversations. `seen` holds operation sequences already used."""
    _correction_places(spec)  # fails early if the spec is impossible
    seen = set() if seen is None else seen
    rng = random.Random(seed)
    mixes = _Mixes(spec)
    convs = []
    for number in range(1, n + 1):
        for _ in range(MAX_ATTEMPTS):
            saved = mixes.counts()
            try:
                turns = _Writer(spec, catalog, rng, mixes).turns()
            except _Restart:
                mixes.restore(saved)
                continue
            key = tuple(turn.ops for turn in turns)
            if key not in seen:
                break
            mixes.restore(saved)
        else:
            raise RuntimeError(f"no new conversation after {MAX_ATTEMPTS} attempts for {spec}")
        seen.add(key)
        convs.append(Conversation(f"{prefix}-{number:04d}", spec, turns))
    return convs


class _Mixes:
    """The running shares of one cell."""

    def __init__(self, spec: Spec) -> None:
        self.several = spec.ops_per_turn != (1, 1)
        if spec.references == "explicit":
            self.kinds = Mix({"explicit": 1.0})
        else:
            self.kinds = Mix(MULTI_KIND_SHARES if self.several else KIND_SHARES)
        undo_share = MULTI_UNDO_SHARE if spec.references == "mixed" else 0.0
        self.openings = Mix({"undo": undo_share, "other": 1.0 - undo_share})
        self.effects = Mix(EFFECT_SHARES[spec.references])
        self.corrections = Mix(_correction_shares(spec))
        self._all = (self.kinds, self.openings, self.effects, self.corrections)

    def counts(self) -> list[Counter]:
        return [Counter(mix.counts) for mix in self._all]

    def restore(self, counts: list[Counter]) -> None:
        for mix, saved in zip(self._all, counts):
            mix.counts = Counter(saved)


def _correction_shares(spec: Spec) -> dict:
    """What a correction can be about: the right action, or (wrong, right) if that is corrected."""
    if spec.correction is None or spec.correction[0] != "action":
        return CORRECTION_SHARES
    pairs = list(permutations(CORRECTION_SHARES, 2))
    return {pair: 1 / len(pairs) for pair in pairs}


def _lines_needed(target: str, about: str | tuple[str, str]) -> int:
    """How many lines the cart must have before the corrected operation."""
    if target == "action":
        return 1  # one of the two actions changes an existing line
    if about == "add":
        return 0
    return 2 if target == "product" else 1


def _correction_places(spec: Spec) -> dict[str | tuple[str, str], range]:
    """For everything a correction can be about, the turns (1-based) it can fall on."""
    if spec.correction is None:
        return {}
    if spec.ops_per_turn != (1, 1):
        raise ValueError(f"a correction needs one operation per turn: {spec}")
    target, where = spec.correction
    places = {}
    for about in _correction_shares(spec):
        # Every earlier turn adds one line at most; the wrong turn itself does not help.
        first = max(2, 1 + (where == "across") + _lines_needed(target, about))
        if first <= spec.turns:
            places[about] = range(first, spec.turns + 1)
    if not places:
        raise ValueError(f"too few turns for this correction: {spec}")
    return places


def _steps_up(line: Line) -> list[int]:
    allowed = quantities(line.unit)
    return [q for q in allowed if line.quantity + q in allowed]


def _steps_down(line: Line) -> list[int]:
    allowed = quantities(line.unit)
    return [q for q in allowed if line.quantity - q in allowed]


def _tags(result: TurnResult) -> tuple[str, ...]:
    effects = {r.effect for r in result.results}
    tags = []
    if effects & {"merged", "reduced"}:
        tags.append("arithmetic")
    if "undone" in effects:
        tags.append("undo")
    return tuple(tags)


class _Writer:
    """Writes one conversation."""

    def __init__(
        self, spec: Spec, catalog: Sequence[Product], rng: random.Random, mixes: _Mixes
    ) -> None:
        self.spec = spec
        self.catalog = catalog
        self.products = {product.name: product for product in catalog}
        self.rng = rng
        self.mixes = mixes
        self.trace = Trace()
        self.done: list[Turn] = []
        self.clear_from = self._draw_clear_turn()
        # Chosen once per conversation. Choosing again after a failed draw would favour the
        # corrections that fit easily.
        places = _correction_places(spec)
        self.correct_about = mixes.corrections.pick(list(places), rng) if places else None
        self.correct_at = rng.choice(places[self.correct_about]) if places else None

    def turns(self) -> tuple[Turn, ...]:
        while len(self.done) < self.spec.turns:
            if self._turns_before_correction() == 0:
                self._play_correction()
            else:
                self._play(self._draw_turn())
        return tuple(self.done)

    def _turns_before_correction(self) -> int | None:
        """Turns left before the wrong operation is said, None if no correction is to come."""
        if self.correct_at is None:
            return None
        return self.correct_at - (self.spec.correction[1] == "across") - 1 - len(self.done)

    def _play(
        self, steps: Sequence[tuple[Op, Reference]], correction: Correction | None = None
    ) -> None:
        ops = tuple(op for op, _ in steps)
        refs = tuple(ref for _, ref in steps)
        result = self.trace.play(ops)
        if result.errors:
            raise AssertionError(f"generated an invalid operation: {ops} {result.errors}")
        self.done.append(Turn(ops, refs, result.cart, _tags(result), correction))

    # One turn

    def _draw_turn(self) -> list[tuple[Op, Reference]]:
        cart = self.trace.carts[-1]
        count = self.rng.randint(*self.spec.ops_per_turn)
        if not self.done:
            return self._draw_steps(cart, count, self._new_product_step)
        if self._must_grow(cart):
            self.mixes.kinds.pick(["explicit"], self.rng)
            self.mixes.effects.pick(["new"], self.rng)
            return [self._new_product_step(cart, set())]
        if self._is_clear_turn():
            self.clear_from = None
            return [(Op("clear"), EXPLICIT)]
        if not self.mixes.several:
            return [self._draw_step(cart, set())]
        openings = ["undo", "other"] if self._can_undo() else ["other"]
        if self.mixes.openings.pick(openings, self.rng) == "other":
            return self._draw_steps(cart, count, self._draw_step)
        undo = (Op("undo"), Reference("undo"))
        saved = self.mixes.counts()
        for _ in range(MAX_DRAWS):
            steps = [undo, *self._draw_steps(self.trace.carts[-2], count - 1, self._named_step)]
            after = apply_turn(self.trace.carts, [op for op, _ in steps]).cart
            if not same_cart(after, cart):
                return steps
            self.mixes.restore(saved)
        raise _Restart

    def _draw_steps(self, cart: Cart, count: int, draw) -> list[tuple[Op, Reference]]:
        """Draw operations on different products, all worded against the same cart."""
        steps: list[tuple[Op, Reference]] = []
        used: set[str] = set()
        for _ in range(count):
            op, ref = draw(cart, used)
            used.add(op.product)
            if ref.base is not None:
                used.add(ref.base.product)
            steps.append((op, ref))
        return steps

    def _must_grow(self, cart: Cart) -> bool:
        """Whether every turn left before the correction has to add a line for it."""
        turns = self._turns_before_correction()
        if turns is None:
            return False
        missing = _lines_needed(self.spec.correction[0], self.correct_about) - len(cart)
        return missing > 0 and missing >= turns

    def _draw_clear_turn(self) -> int | None:
        if self.mixes.several or self.spec.turns < CLEAR_MIN_TURNS:
            return None
        return self.rng.randint(3, self.spec.turns) if self.rng.random() < CLEAR_SHARE else None

    def _is_clear_turn(self) -> bool:
        return (
            self.clear_from is not None
            and len(self.done) + 1 >= self.clear_from
            and len(self.trace.carts[-1]) >= 2
        )

    def _can_undo(self) -> bool:
        """After an undo or a correction, "undo that" could mean two things."""
        previous = self.done[-1]
        return previous.correction is None and all(op.action != "undo" for op in previous.ops)

    # One operation with its reference. `used` holds products this turn already works on.

    def _draw_step(self, cart: Cart, used: set[str]) -> tuple[Op, Reference]:
        possible = self._possible(cart, used)
        kind = self.mixes.kinds.pick(
            [k for k in self.mixes.kinds.shares if k in possible], self.rng
        )
        if kind == "undo":
            return Op("undo"), Reference("undo")
        effect = self._pick_effect(possible[kind])
        choices = possible[kind][effect]
        if kind == "same_but":
            return self._same_but(cart, used, self.rng.choice(choices))
        if kind == "ordinal":
            position = self.rng.choice(choices)
            op = self._change(cart, effect, cart[position - 1])
            return op, Reference("ordinal", position)
        if kind == "pronoun":
            return self._change(cart, effect, self.rng.choice(choices)), Reference("pronoun")
        return self._named(cart, used, effect, choices), EXPLICIT

    def _named_step(self, cart: Cart, used: set[str]) -> tuple[Op, Reference]:
        possible = self._named_effects(cart, used)
        effect = self._pick_effect(possible)
        return self._named(cart, used, effect, possible[effect]), EXPLICIT

    def _new_product_step(self, cart: Cart, used: set[str]) -> tuple[Op, Reference]:
        return self._new_product(cart, used), EXPLICIT

    def _pick_effect(self, possible: Mapping[str, list]) -> str:
        effects = self.mixes.effects
        return effects.pick([effect for effect in effects.shares if effect in possible], self.rng)

    def _possible(self, cart: Cart, used: set[str]) -> dict[str, dict[str, list]]:
        """What can be said now: kind of reference -> effect -> lines (positions for ordinals)."""
        possible = {"explicit": self._named_effects(cart, used)}
        by_effect: dict[str, list] = {}
        for position in self.trace.ordinal_positions():
            for effect in self._effects_on([cart[position - 1]], used):
                by_effect.setdefault(effect, []).append(position)
        if by_effect:
            possible["ordinal"] = by_effect
        it = self.trace.previous_line()
        if it is not None:
            possible["pronoun"] = self._effects_on([cart[it]], used)
        bases = [line for line in cart if self._same_but_choices(cart, used, line)]
        if bases:
            possible["same_but"] = {"new": bases}
        if self._can_undo():
            possible["undo"] = {}
        return possible

    def _named_effects(self, cart: Cart, used: set[str]) -> dict[str, list[Line]]:
        return {"new": [], **self._effects_on(cart, used)}  # a new product is always possible

    def _effects_on(self, lines: Sequence[Line], used: set[str]) -> dict[str, list[Line]]:
        free = [line for line in lines if line.product not in used]
        by_effect = {
            "top_up": [line for line in free if _steps_up(line)],
            "update": free,
            "reduce": [line for line in free if _steps_down(line)],
            "drop": free,
        }
        return {effect: found for effect, found in by_effect.items() if found}

    # Drawing operations

    def _named(self, cart: Cart, used: set[str], effect: str, lines: Sequence[Line]) -> Op:
        if effect == "new":
            return self._new_product(cart, used)
        return self._change(cart, effect, self.rng.choice(lines))

    def _new_product(self, cart: Cart, used: set[str]) -> Op:
        taken = used | {line.product for line in cart}
        free = [product for product in self.catalog if product.name not in taken]
        if not free:
            raise ValueError(f"the catalog has too few products for {self.spec}")
        product = self.rng.choice(free)
        unit = None
        if self.spec.level != "L1" and product.units and self.rng.random() >= NO_UNIT_SHARE:
            unit = self.rng.choice(product.units)
        attributes = Attributes()
        if self.spec.level == "L3":
            attributes = Attributes(
                **{
                    field: self.rng.choice(options(product, field))
                    for field in ATTRIBUTE_FIELDS
                    if options(product, field) and self.rng.random() < ATTRIBUTE_STATED_SHARE
                }
            )
        return Op("add", product.name, self.rng.choice(quantities(unit)), unit, attributes)

    def _change(self, cart: Cart, effect: str, line: Line) -> Op:
        """Top up, update, reduce or drop an existing line."""
        if effect == "top_up":
            quantity = self.rng.choice(_steps_up(line))
            return Op("add", line.product, quantity, line.unit, line.attributes)
        if effect in ("reduce", "drop"):
            quantity = self.rng.choice(_steps_down(line)) if effect == "reduce" else None
            return Op("remove", line.product, quantity, line.unit, line.attributes)
        changes = self._attribute_changes(cart, line)
        if changes and self.rng.random() < ATTRIBUTE_UPDATE_SHARE:
            field, value = self.rng.choice(changes)
            return Op("update", line.product, attributes=Attributes(**{field: value}))
        quantity = self.rng.choice([q for q in quantities(line.unit) if q != line.quantity])
        unit = line.unit if line.unit in MEASURE_UNITS else None
        return Op("update", line.product, quantity, unit, line.attributes)

    def _attribute_changes(self, cart: Cart, line: Line) -> list[tuple[str, str]]:
        if self.spec.level != "L3" or sum(o.product == line.product for o in cart) > 1:
            return []
        product = self.products[line.product]
        return [
            (field, value)
            for field in ATTRIBUTE_FIELDS
            for value in options(product, field)
            if value != getattr(line.attributes, field)
        ]

    def _same_but_choices(
        self, cart: Cart, used: set[str], base: Line
    ) -> list[tuple[str, Line]]:
        """(changed field, new line) for every line that differs from the base in one thing."""
        if base.product in used:
            return []
        if self.spec.level != "L3":
            taken = used | {line.product for line in cart}
            return [
                ("product", replace(base, product=product.name))
                for product in self.catalog
                if product.name not in taken and base.unit in (None, *product.units)
            ]
        product = self.products[base.product]
        existing = {(line.product, line.unit, line.attributes) for line in cart}
        found = []
        for field in ATTRIBUTE_FIELDS:
            if getattr(base.attributes, field) is None:
                continue
            for value in options(product, field):
                line = replace(base, attributes=replace(base.attributes, **{field: value}))
                if (line.product, line.unit, line.attributes) not in existing:
                    found.append((field, line))
        return found

    def _same_but(self, cart: Cart, used: set[str], base: Line) -> tuple[Op, Reference]:
        changed, line = self.rng.choice(self._same_but_choices(cart, used, base))
        op = Op("add", line.product, line.quantity, line.unit, line.attributes)
        return op, Reference("same_but", base=base, changed=changed)

    # Corrections. They do not count in the shares of the other turns.

    def _play_correction(self) -> None:
        target, where = self.spec.correction
        self.correct_at = None
        wrong, right = self._draw_correction(self.trace.carts[-1], target)
        correction = Correction(target, where, wrong)
        if where == "same":
            self._play([(right, EXPLICIT)], correction)
            return
        self._play([(wrong, EXPLICIT)])
        fixed = Reference("correction")
        self._play([(Op("undo"), fixed), (right, fixed)], correction)

    def _draw_correction(self, cart: Cart, target: str) -> tuple[Op, Op]:
        """A wrong and a right operation that differ only in the target field."""
        action = self.correct_about
        if target == "action":
            wrong_action, action = action
        possible = self._named_effects(cart, set())
        for _ in range(MAX_DRAWS):
            effect = self._corrected_effect(action, possible)
            if effect not in possible:
                raise _Restart
            right = self._named(cart, set(), effect, possible[effect])
            if target == "action":
                wrong = replace(right, action=wrong_action)
            else:
                wrong = replace(right, **{target: self._other_value(cart, right, target)})
            if not (self._fits(cart, right) and self._fits(cart, wrong)):
                continue
            if not same_cart(apply_op(cart, wrong).cart, apply_op(cart, right).cart):
                return wrong, right
        raise _Restart

    def _corrected_effect(self, action: str, possible: Mapping[str, list]) -> str:
        if action == "add":
            top_up = "top_up" in possible and self.rng.random() < CORRECTION_TOP_UP_SHARE
            return "top_up" if top_up else "new"
        if action == "remove":
            drop = "reduce" not in possible or self.rng.random() < CORRECTION_DROP_SHARE
            return "drop" if drop else "reduce"
        return action

    def _other_value(self, cart: Cart, op: Op, target: str):
        if target == "quantity":
            if op.quantity is None:
                return None
            line_units = [line.unit for line in cart if line.product == op.product]
            unit = op.unit or (line_units[0] if line_units else None)
            return self.rng.choice([q for q in quantities(unit) if q != op.quantity])
        in_cart = {line.product for line in cart}
        others = [
            product.name
            for product in self.catalog
            if product.name != op.product and (op.action == "add" or product.name in in_cart)
        ]
        return self.rng.choice(others) if others else op.product

    def _fits(self, cart: Cart, op: Op) -> bool:
        """Whether a user could sensibly say this about the cart, with only one meaning."""
        product = self.products[op.product]
        if op.unit not in (None, *product.units):
            return False
        for field in ATTRIBUTE_FIELDS:
            if getattr(op.attributes, field) not in (None, *options(product, field)):
                return False
        result = apply_op(cart, op)
        if result.error or same_cart(result.cart, cart):
            return False
        if result.effect == "appended":
            unit = op.unit
            if any(line.product == op.product for line in cart):
                return False
        else:
            line = cart[result.index]
            unit = line.unit
            if op.unit not in (None, unit):
                return False
            if op.action == "remove" and op.quantity is not None and op.quantity > line.quantity:
                return False
            if op.action == "update" and op.quantity is not None and not targets(cart, op):
                return False
        return (op.quantity is None or op.quantity in quantities(unit)) and all(
            line.quantity in quantities(line.unit) for line in result.cart
        )
