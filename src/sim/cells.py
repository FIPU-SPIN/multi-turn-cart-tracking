"""The test cells, pilot, training and validation sets."""
from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass, replace

from sim.catalog import Product
from sim.conversation import Conversation, Reference, Spec, Turn
from sim.generate import generate_cell
from sim.schema import LEVELS, Line, Op

TARGETS = ("quantity", "product", "action")
CORRECTIONS = tuple((target, where) for target in TARGETS for where in ("same", "across"))
SEVERAL = ((2, 3), (4, 5))
BASE = Spec(5, "L2", "mixed")  # everything outside the core grid varies one thing from this

TRAIN_SIZE, VAL_SIZE = 4000, 400
CORRECTION_SHARE = 0.25  # of training conversations with 3 or more turns
SEVERAL_SHARE = 0.15  # of the training conversations without a correction


@dataclass(frozen=True)
class Cell:
    """products: "heldout" or "train". source: the cell a noisy cell copies."""

    name: str
    spec: Spec
    n: int
    products: str
    noise_tier: int = 0
    source: str | None = None


def _core_spec(turns: int, level: str, references: str) -> tuple[str, Spec]:
    return f"core-t{turns}-{level}-{references}", Spec(turns, level, references)


def _test_cells() -> tuple[Cell, ...]:
    core = [_core_spec(1, level, "explicit") for level in LEVELS]
    core += [
        _core_spec(turns, level, references)
        for turns in (3, 5, 10)
        for level in LEVELS
        for references in ("explicit", "mixed")
    ]
    cells = [Cell(name, spec, 200, "heldout") for name, spec in core]
    for target, where in CORRECTIONS:
        spec = replace(BASE, correction=(target, where))
        cells.append(Cell(f"corr-{target}-{where}", spec, 200, "heldout"))
    for low, high in SEVERAL:
        spec = replace(BASE, ops_per_turn=(low, high))
        cells.append(Cell(f"ops-{low}-{high}", spec, 200, "heldout"))
    for tier in (1, 2):
        for turns in (1, 3, 5, 10):
            source, spec = _core_spec(turns, "L2", "explicit" if turns == 1 else "mixed")
            cells.append(Cell(f"noise{tier}-t{turns}", spec, 200, "heldout", tier, source))
    cells.append(Cell("seen", BASE, 200, "train"))
    return tuple(cells)


TEST_CELLS = _test_cells()
PILOT_CELLS = tuple(
    Cell(
        f"pilot-t{turns}-{level}",
        Spec(turns, level, "explicit" if turns == 1 else "mixed"),
        40,
        "train",
    )
    for turns, level in ((1, "L1"), (1, "L3"), (5, "L2"), (10, "L1"), (10, "L3"))
)


def build_cells(
    cells: Sequence[Cell], train: Sequence[Product], heldout: Sequence[Product], seed: int
) -> list[Conversation]:
    """Build the cells in order. Each depends only on the seed, its own name and its products."""
    shared = {product.name for product in train} & {product.name for product in heldout}
    if shared:
        raise ValueError(f"held-out products are also training products: {sorted(shared)}")
    built: dict[str, list[Conversation]] = {}
    for cell in cells:
        if cell.source is None:
            catalog = train if cell.products == "train" else heldout
            built[cell.name] = generate_cell(
                cell.spec, catalog, cell.n, f"{seed}:{cell.name}", cell.name
            )
        else:
            built[cell.name] = [
                replace(
                    conv,
                    id=f"{cell.name}-{number:04d}",
                    noise_tier=cell.noise_tier,
                    source_id=conv.id,
                )
                for number, conv in enumerate(built[cell.source], start=1)
            ]
    return [conv for convs in built.values() for conv in convs]


def build_train_val(
    train: Sequence[Product], seed: int, sizes: tuple[int, int] = (TRAIN_SIZE, VAL_SIZE)
) -> tuple[list[Conversation], list[Conversation]]:
    """Mixed conversations of every type. No operation sequence occurs twice in the two sets."""
    seen: set = set()
    training = _mixed_set("train", sizes[0], train, seed, seen)
    return training, _mixed_set("val", sizes[1], train, seed, seen)


def _mixed_set(
    name: str, size: int, catalog: Sequence[Product], seed: int, seen: set
) -> list[Conversation]:
    rng = random.Random(f"{seed}:{name}")
    drawn = [(_draw_spec(rng), rng.randrange(3)) for _ in range(size)]
    places: dict[Spec, list[int]] = {}
    for place, (spec, _) in enumerate(drawn):
        places.setdefault(spec, []).append(place)
    result: list[Conversation | None] = [None] * size
    for spec, indices in places.items():
        convs = generate_cell(spec, catalog, len(indices), f"{seed}:{name}:{spec}", name, seen)
        for place, conv in zip(indices, convs):
            result[place] = replace(conv, id=f"{name}-{place + 1:04d}", noise_tier=drawn[place][1])
    return result


def _draw_spec(rng: random.Random) -> Spec:
    turns = rng.randint(1, 10)
    references = "explicit" if turns == 1 else rng.choice(("explicit", "mixed"))
    spec = Spec(turns, rng.choice(LEVELS), references)
    if turns >= 3 and rng.random() < CORRECTION_SHARE:
        return replace(spec, correction=rng.choice(CORRECTIONS))
    if rng.random() < SEVERAL_SHARE:
        return replace(spec, ops_per_turn=rng.choice(SEVERAL))
    return spec


def describe(conv: Conversation) -> str:
    """The conversation as readable text, one block per turn."""
    spec = conv.spec
    head = f"{conv.id}  ({spec.turns} turns, {spec.level}, {spec.references} references"
    head += f", noise tier {conv.noise_tier})" if conv.noise_tier else ")"
    rows = [head]
    for number, turn in enumerate(conv.turns, start=1):
        rows.append(f"  turn {number}: {_describe_steps(turn)}")
        rows.append(f"    cart: {'; '.join(_item(line) for line in turn.cart) or 'empty'}")
    return "\n".join(rows)


def _describe_steps(turn: Turn) -> str:
    text = " + ".join(f"{_operation(op)} [{_how(ref)}]" for op, ref in zip(turn.ops, turn.refs))
    if turn.correction is None:
        return text
    fix = turn.correction
    place = "said earlier in this turn" if fix.where == "same" else "said in the turn before"
    return f"{text}  (corrects the {fix.target}; {place}: {_operation(fix.wrong)})"


def _operation(op: Op) -> str:
    if op.product is None:
        return op.action
    if op.action == "remove" and op.quantity is None:
        return f"remove all {_item(op)}"
    return f"{op.action} {_item(op)}"


def _item(item: Line | Op) -> str:
    values = vars(item.attributes).values()
    words = [item.quantity, item.unit, item.product]
    text = " ".join(str(word) for word in words if word is not None)
    stated = ", ".join(value for value in values if value is not None)
    return f"{text} ({stated})" if stated else text


def _how(ref: Reference) -> str:
    if ref.kind == "ordinal":
        return f"as number {ref.position}"
    if ref.kind == "same_but":
        return f"same as {_item(ref.base)}, other {ref.changed}"
    return {"explicit": "by name", "pronoun": 'as "it"'}.get(ref.kind, ref.kind)
