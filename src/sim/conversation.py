"""Records for generated conversations, and their JSON form."""
from __future__ import annotations

from dataclasses import asdict, dataclass

from sim.schema import Attributes, Cart, Line, Op


@dataclass(frozen=True)
class Reference:
    """How the user points at what an operation is about.

    kind: "explicit", "ordinal", "pronoun", "same_but", "undo" or "correction".
    position: 1-based, for ordinals. base and changed: for same-but, the line it
    starts from and the one field that differs.
    """

    kind: str
    position: int | None = None
    base: Line | None = None
    changed: str | None = None


@dataclass(frozen=True)
class Correction:
    """target: "quantity", "product" or "action". where: "same" turn or "across" turns."""

    target: str
    where: str
    wrong: Op


@dataclass(frozen=True)
class Turn:
    """One user message as structured data: one reference per op, and the cart afterwards."""

    ops: tuple[Op, ...]
    refs: tuple[Reference, ...]
    cart: Cart
    tags: tuple[str, ...]
    correction: Correction | None = None


@dataclass(frozen=True)
class Spec:
    turns: int
    level: str
    references: str
    correction: tuple[str, str] | None = None
    ops_per_turn: tuple[int, int] = (1, 1)


@dataclass(frozen=True)
class Conversation:
    id: str
    spec: Spec
    turns: tuple[Turn, ...]
    noise_tier: int = 0
    source_id: str | None = None


def conversation_to_dict(conv: Conversation) -> dict:
    return asdict(conv)


def conversation_from_dict(data: dict) -> Conversation:
    spec = dict(data["spec"])
    spec["ops_per_turn"] = tuple(spec["ops_per_turn"])
    if spec["correction"] is not None:
        spec["correction"] = tuple(spec["correction"])
    return Conversation(
        id=data["id"],
        spec=Spec(**spec),
        turns=tuple(_turn(turn) for turn in data["turns"]),
        noise_tier=data["noise_tier"],
        source_id=data["source_id"],
    )


def _turn(data: dict) -> Turn:
    correction = data["correction"]
    return Turn(
        ops=tuple(_op(op) for op in data["ops"]),
        refs=tuple(_reference(ref) for ref in data["refs"]),
        cart=tuple(_line(line) for line in data["cart"]),
        tags=tuple(data["tags"]),
        correction=correction
        and Correction(correction["target"], correction["where"], _op(correction["wrong"])),
    )


def _reference(data: dict) -> Reference:
    return Reference(**{**data, "base": data["base"] and _line(data["base"])})


def _op(data: dict) -> Op:
    return Op(**{**data, "attributes": Attributes(**data["attributes"])})


def _line(data: dict) -> Line:
    return Line(**{**data, "attributes": Attributes(**data["attributes"])})
